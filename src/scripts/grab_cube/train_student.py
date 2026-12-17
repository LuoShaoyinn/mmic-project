"""Train student policy via DAgger + PPO distillation from privileged teacher.

Student receives ONLY:
  - 16 history frames of noisy (qpos, qvel, qtor, gripper_pose)
  - 1 wrist-mounted camera direct segmented image: [cube_mask, gripper_mask]
    with randomized per-episode mount offset and pixel noise (no RGB rendering).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from mmic_project.grab_cube.env import GrabCubeConfig, GrabCubeEnv
from mmic_project.grab_cube.models import StudentActorCritic, TeacherActorCritic


def train_student(args: argparse.Namespace) -> None:
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    teacher_ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True)

    cfg = GrabCubeConfig(
        n_envs=args.n_envs,
        render_seg=True,
        seg_res=(32, 32),
        seed=args.seed,
    )
    env = GrabCubeEnv(cfg)
    device = env.device

    teacher = TeacherActorCritic(
        obs_dim=teacher_ckpt["obs_dim"], action_dim=teacher_ckpt["action_dim"]
    ).to(device)
    teacher.load_state_dict(teacher_ckpt["model"])
    teacher.eval()

    student = StudentActorCritic(
        proprio_dim=env.student_proprio_dim, seg_channels=2, action_dim=env.ACTION_DIM
    ).to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)

    rollout_steps = args.rollout_steps
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2

    obs_dict = env.reset(randomize_first_episode=True)
    prop_buf = torch.zeros((rollout_steps, cfg.n_envs, env.student_proprio_dim), device=device)
    seg_buf = torch.zeros((rollout_steps, cfg.n_envs, 2, 32, 32), device=device)
    t_act_buf = torch.zeros((rollout_steps, cfg.n_envs, env.ACTION_DIM), device=device)
    s_act_buf = torch.zeros((rollout_steps, cfg.n_envs, env.ACTION_DIM), device=device)
    logp_buf = torch.zeros((rollout_steps, cfg.n_envs), device=device)
    rew_buf = torch.zeros((rollout_steps, cfg.n_envs), device=device)
    done_buf = torch.zeros((rollout_steps, cfg.n_envs), device=device)
    val_buf = torch.zeros((rollout_steps, cfg.n_envs), device=device)

    t0 = time.time()
    best_success = -1.0
    recent_success = deque(maxlen=256)
    recent_ep_len = deque(maxlen=256)
    recent_ground_hit = deque(maxlen=256)
    history_log = []

    for it in range(1, args.iterations + 1):
        it_t0 = time.time()
        # Anneal teacher-forcing probability from 0.5 -> 0.0 over first 20% of training (DAgger)
        beta = max(0.0, 0.5 * (1.0 - (it - 1) / max(1, int(args.iterations * 0.2))))
        # Pure DAgger BC for first 30% of iters, then enable PPO fine-tuning
        active_ppo_coef = 0.0 if it <= int(args.iterations * 0.3) else args.ppo_coef
        rew_term_sums: dict[str, float] = {}

        with torch.no_grad():
            for t in range(rollout_steps):
                t_obs = obs_dict["teacher"]
                s_prop = obs_dict["proprio"]
                s_seg = obs_dict["seg"]

                t_act = teacher.act_deterministic(t_obs)
                s_dist, s_val = student(s_prop, s_seg)
                s_act = s_dist.sample()
                logp = s_dist.log_prob(s_act).sum(dim=-1)

                use_teacher = (torch.rand(cfg.n_envs, device=device) < beta).unsqueeze(-1)
                exec_act = torch.where(use_teacher, t_act, s_act)

                next_obs_dict, rew, done, info = env.step(exec_act)

                prop_buf[t] = s_prop
                seg_buf[t] = s_seg
                t_act_buf[t] = t_act
                s_act_buf[t] = s_act
                logp_buf[t] = logp
                rew_buf[t] = rew
                done_buf[t] = done.float()
                val_buf[t] = s_val

                for k, v in info["rew_terms"].items():
                    rew_term_sums[k] = rew_term_sums.get(k, 0.0) + float(v.item())

                if done.any():
                    recent_success.extend(info["success"][done].float().cpu().tolist())
                    recent_ep_len.extend(info["ep_len"][done].float().cpu().tolist())
                    recent_ground_hit.extend(info["hit_ground"][done].float().cpu().tolist())

                obs_dict = next_obs_dict

            _, last_val = student(obs_dict["proprio"], obs_dict["seg"])
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(cfg.n_envs, device=device)
            for t in reversed(range(rollout_steps)):
                next_non_terminal = 1.0 - done_buf[t]
                next_val = last_val if t == rollout_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_val * next_non_terminal - val_buf[t]
                last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        b_prop = prop_buf.reshape(-1, env.student_proprio_dim)
        b_seg = seg_buf.reshape(-1, 2, 32, 32)
        b_t_act = t_act_buf.reshape(-1, env.ACTION_DIM)
        b_s_act = s_act_buf.reshape(-1, env.ACTION_DIM)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv_buf.reshape(-1)
        b_ret = ret_buf.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        batch_size = b_prop.shape[0]
        mb_size = batch_size // args.num_minibatches

        bc_losses, pg_losses, vf_losses = [], [], []
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                dist, val = student(b_prop[idx], b_seg[idx])
                new_logp = dist.log_prob(b_s_act[idx]).sum(dim=-1)
                ratio = torch.exp(new_logp - b_logp[idx])
                surr1 = ratio * b_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[idx]
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = ((val - b_ret[idx]) ** 2).mean()
                bc_loss = ((dist.mean - b_t_act[idx]) ** 2).mean()

                loss = args.bc_coef * bc_loss + active_ppo_coef * pg_loss + 0.5 * vf_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()

                bc_losses.append(bc_loss.item())
                pg_losses.append(pg_loss.item())
                vf_losses.append(vf_loss.item())

        it_dt = time.time() - it_t0
        ctrl_fps = (cfg.n_envs * rollout_steps) / max(it_dt, 1e-6)
        mean_rew = rew_buf.mean().item()
        succ_rate = sum(recent_success) / len(recent_success) if recent_success else 0.0
        mean_ep_len = sum(recent_ep_len) / len(recent_ep_len) if recent_ep_len else 0.0
        gnd_hit_rate = sum(recent_ground_hit) / len(recent_ground_hit) if recent_ground_hit else 0.0
        mean_bc = sum(bc_losses) / len(bc_losses)

        for k, v in rew_term_sums.items():
            writer.add_scalar(f"rewards/{k}", v / rollout_steps, it)
        writer.add_scalar("env/fps", ctrl_fps, it)
        writer.add_scalar("env/success_rate", succ_rate, it)
        writer.add_scalar("env/ground_hit_rate", gnd_hit_rate, it)
        writer.add_scalar("env/length", mean_ep_len, it)
        writer.add_scalar("algorithm/bc_mse", mean_bc, it)
        writer.add_scalar("algorithm/pg_loss", sum(pg_losses) / len(pg_losses), it)
        writer.add_scalar("algorithm/vf_loss", sum(vf_losses) / len(vf_losses), it)
        writer.add_scalar("algorithm/beta", beta, it)

        elapsed = time.time() - t0
        if it % args.log_interval == 0 or it == 1 or it == args.iterations:
            print(
                f"[Student] iter {it:3d}/{args.iterations} | beta={beta:.2f} | "
                f"bc_mse={mean_bc:.4f} | rew={mean_rew:6.3f} | "
                f"succ={succ_rate*100:5.1f}% | gnd={gnd_hit_rate*100:4.1f}% | fps={ctrl_fps:5.0f} | t={elapsed:5.1f}s",
                flush=True,
            )
            history_log.append(
                {
                    "iter": it,
                    "beta": beta,
                    "bc_mse": mean_bc,
                    "mean_step_rew": mean_rew,
                    "success_rate": succ_rate,
                    "elapsed_s": elapsed,
                }
            )

        if it % args.log_interval == 0 or it == args.iterations:
            torch.save(
                {"model": student.state_dict(), "proprio_dim": env.student_proprio_dim, "action_dim": env.ACTION_DIM},
                ckpt_dir / "student_latest.pt",
            )
        if beta == 0.0 and succ_rate >= best_success and len(recent_success) >= 32:
            best_success = succ_rate
            torch.save(
                {"model": student.state_dict(), "proprio_dim": env.student_proprio_dim, "action_dim": env.ACTION_DIM},
                ckpt_dir / "student_best.pt",
            )

    # Final deterministic evaluation of student (ONLY wrist segmented image + noisy proprio)
    best_path = ckpt_dir / "student_best.pt"
    if best_path.exists():
        student.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)["model"])
    obs_dict = env.reset(randomize_first_episode=False)
    eval_success = torch.zeros(cfg.n_envs, dtype=torch.bool, device=device)
    eval_max_z = torch.zeros(cfg.n_envs, device=device)
    for _ in range(env.max_steps):
        act = student.act_deterministic(obs_dict["proprio"], obs_dict["seg"])
        obs_dict, _, _, info = env.step(act)
        eval_success |= info["lifted"]
        eval_max_z = torch.maximum(eval_max_z, info["cube_z"])

    final_eval = {
        "eval_success_rate": float(eval_success.float().mean().item()),
        "eval_mean_max_cube_z": float(eval_max_z.mean().item()),
        "best_train_success_rate": float(best_success),
        "elapsed_s": float(time.time() - t0),
        "history": history_log,
    }
    torch.save(
        {"model": student.state_dict(), "proprio_dim": env.student_proprio_dim, "action_dim": env.ACTION_DIM},
        ckpt_dir / "student_final.pt",
    )
    (ckpt_dir / "student_metrics.json").write_text(json.dumps(final_eval, indent=2) + "\n")
    writer.close()
    print(
        f"[Student Eval] success={final_eval['eval_success_rate']*100:.1f}%, "
        f"mean_max_cube_z={final_eval['eval_mean_max_cube_z']:.4f}m",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher-ckpt", type=str, default="checkpoints/grab_cube/teacher_best.pt")
    p.add_argument("--n-envs", type=int, default=512)
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--rollout-steps", type=int, default=24)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--bc-coef", type=float, default=5.0)
    p.add_argument("--ppo-coef", type=float, default=0.5)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-dir", type=str, default="checkpoints/grab_cube")
    p.add_argument("--log-dir", type=str, default="run-logs/grab_cube_teacher/student_n512")
    train_student(p.parse_args())


if __name__ == "__main__":
    main()
