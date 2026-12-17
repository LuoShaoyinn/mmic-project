"""Train privileged teacher PPO policy for Grab-Cube (200Hz physics, 10Hz TCP control)."""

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
from mmic_project.grab_cube.models import TeacherActorCritic


def train_teacher(args: argparse.Namespace) -> None:
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    cfg = GrabCubeConfig(
        n_envs=args.n_envs,
        render_seg=False,
        seed=args.seed,
    )
    env = GrabCubeEnv(cfg)
    device = env.device

    model = TeacherActorCritic(obs_dim=env.teacher_obs_dim, action_dim=env.ACTION_DIM).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"[Teacher] Resumed model weights from {args.resume}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    rollout_steps = args.rollout_steps
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    ent_coef = args.ent_coef
    vf_coef = 0.5
    desired_kl = args.desired_kl
    cur_lr = args.lr

    obs = env.reset(randomize_first_episode=True)["teacher"]
    obs_buf = torch.zeros((rollout_steps, cfg.n_envs, env.teacher_obs_dim), device=device)
    act_buf = torch.zeros((rollout_steps, cfg.n_envs, env.ACTION_DIM), device=device)
    logp_buf = torch.zeros((rollout_steps, cfg.n_envs), device=device)
    rew_buf = torch.zeros((rollout_steps, cfg.n_envs), device=device)
    done_buf = torch.zeros((rollout_steps, cfg.n_envs), device=device)
    val_buf = torch.zeros((rollout_steps, cfg.n_envs), device=device)

    best_success = -1.0
    t0 = time.time()
    recent_success = deque(maxlen=256)
    recent_ep_len = deque(maxlen=256)
    recent_ground_hit = deque(maxlen=256)
    history_log = []

    # Optional brief state-based BC warm-start so PPO starts in the lifting regime
    if args.warmup_iters > 0:
        for _ in range(args.warmup_iters):
            with torch.no_grad():
                for t in range(rollout_steps):
                    tcp_pos, tcp_euler, _, _ = env._get_tcp_state()
                    cube_pos = env.cube.get_pos().to(device)
                    finger_q = env.robot.get_dofs_position(env.finger_dofs).to(device).mean(dim=-1)
                    err = cube_pos - tcp_pos
                    xy_err = err[:, :2].norm(dim=-1)
                    z_err = err[:, 2].abs()

                    guide = torch.zeros((cfg.n_envs, env.ACTION_DIM), device=device)
                    # Gently level TCP orientation toward downward nominal pose
                    guide[:, 3:6] = torch.clamp(-tcp_euler / cfg.rot_scale, -1.0, 1.0)

                    above = cube_pos.clone()
                    above[:, 2] += 0.05
                    act_pre = torch.clamp((above - tcp_pos) / cfg.pos_scale, -1.0, 1.0)
                    act_desc = torch.clamp((cube_pos - tcp_pos) / cfg.pos_scale, -1.0, 1.0)

                    grasped = (xy_err < 0.025) & (z_err < 0.020) & (finger_q < 0.010)
                    ready_close = (xy_err < 0.012) & (z_err < 0.006) & (~grasped)
                    ready_desc = (xy_err < 0.018) & (~ready_close) & (~grasped)
                    pre = ~(grasped | ready_close | ready_desc)

                    guide[pre, :3] = act_pre[pre]
                    guide[pre, 6] = -1.0  # -1 = open
                    guide[ready_desc, :3] = act_desc[ready_desc]
                    guide[ready_desc, 6] = -1.0  # -1 = open
                    guide[ready_close, 6] = 1.0  # +1 = fully closed (PID squeeze)
                    act_target = torch.clamp((env.target_pos.unsqueeze(0) - tcp_pos) / cfg.pos_scale, -1.0, 1.0)
                    guide[grasped, :3] = act_target[grasped]
                    guide[grasped, 6] = 1.0  # +1 = fully closed (PID squeeze)

                    obs_buf[t] = obs
                    act_buf[t] = guide
                    next_obs_dict, _, _, _ = env.step(guide)
                    obs = next_obs_dict["teacher"]

            b_obs = obs_buf.reshape(-1, env.teacher_obs_dim)
            b_act = act_buf.reshape(-1, env.ACTION_DIM)
            for _ in range(4):
                perm = torch.randperm(b_obs.shape[0], device=device)
                mb = b_obs.shape[0] // args.num_minibatches
                for s in range(0, b_obs.shape[0], mb):
                    idx = perm[s : s + mb]
                    dist, _ = model(b_obs[idx])
                    bc_loss = ((dist.mean - b_act[idx]) ** 2).mean()
                    optimizer.zero_grad()
                    bc_loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
        with torch.no_grad():
            model.log_std.fill_(-1.5)
        print(f"[Teacher] Warm-start complete ({args.warmup_iters} iters, {time.time()-t0:.1f}s)", flush=True)
        obs = env.reset(randomize_first_episode=True)["teacher"]

    for it in range(1, args.iterations + 1):
        it_t0 = time.time()
        rew_term_sums: dict[str, float] = {}

        with torch.no_grad():
            for t in range(rollout_steps):
                dist, val = model(obs)
                action = dist.sample()
                logp = dist.log_prob(action).sum(dim=-1)

                next_obs_dict, rew, done, info = env.step(action)
                obs_buf[t] = obs
                act_buf[t] = action
                logp_buf[t] = logp
                rew_buf[t] = rew
                done_buf[t] = done.float()
                val_buf[t] = val

                for k, v in info["rew_terms"].items():
                    rew_term_sums[k] = rew_term_sums.get(k, 0.0) + float(v.item())

                if done.any():
                    done_succ = info["success"][done].float().cpu().tolist()
                    done_lens = info["ep_len"][done].float().cpu().tolist()
                    done_gnd = info["hit_ground"][done].float().cpu().tolist()
                    recent_success.extend(done_succ)
                    recent_ep_len.extend(done_lens)
                    recent_ground_hit.extend(done_gnd)

                obs = next_obs_dict["teacher"]

            _, last_val = model(obs)
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(cfg.n_envs, device=device)
            for t in reversed(range(rollout_steps)):
                next_non_terminal = 1.0 - done_buf[t]
                next_val = last_val if t == rollout_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_val * next_non_terminal - val_buf[t]
                last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        b_obs = obs_buf.reshape(-1, env.teacher_obs_dim)
        b_act = act_buf.reshape(-1, env.ACTION_DIM)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv_buf.reshape(-1)
        b_ret = ret_buf.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        batch_size = b_obs.shape[0]
        mb_size = batch_size // args.num_minibatches

        pg_losses, vf_losses, entropies, kls, clip_fracs = [], [], [], [], []
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                dist, val = model(b_obs[idx])
                new_logp = dist.log_prob(b_act[idx]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()

                log_ratio = new_logp - b_logp[idx]
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean().item()

                surr1 = ratio * b_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[idx]
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = ((val - b_ret[idx]) ** 2).mean()
                loss = pg_loss + vf_coef * vf_loss - ent_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                pg_losses.append(pg_loss.item())
                vf_losses.append(vf_loss.item())
                entropies.append(entropy.item())
                kls.append(approx_kl)
                clip_fracs.append(clip_frac)

        mean_kl = sum(kls) / max(1, len(kls))
        if desired_kl > 0.0:
            if mean_kl > desired_kl * 2.0:
                cur_lr = max(1e-5, cur_lr / 1.5)
            elif mean_kl < desired_kl * 0.5 and mean_kl > 0.0:
                cur_lr = min(1e-3, cur_lr * 1.5)
            for g in optimizer.param_groups:
                g["lr"] = cur_lr

        it_dt = time.time() - it_t0
        ctrl_fps = (cfg.n_envs * rollout_steps) / max(it_dt, 1e-6)
        succ_rate = sum(recent_success) / len(recent_success) if recent_success else 0.0
        mean_ep_len = sum(recent_ep_len) / len(recent_ep_len) if recent_ep_len else 0.0
        gnd_hit_rate = sum(recent_ground_hit) / len(recent_ground_hit) if recent_ground_hit else 0.0
        mean_rew = rew_buf.mean().item()

        # TensorBoard logging
        for k, v in rew_term_sums.items():
            writer.add_scalar(f"rewards/{k}", v / rollout_steps, it)
        writer.add_scalar("env/fps", ctrl_fps, it)
        writer.add_scalar("env/physics_fps", ctrl_fps * cfg.decimation, it)
        writer.add_scalar("env/success_rate", succ_rate, it)
        writer.add_scalar("env/ground_hit_rate", gnd_hit_rate, it)
        writer.add_scalar("env/length", mean_ep_len, it)
        writer.add_scalar("algorithm/pg_loss", sum(pg_losses) / len(pg_losses), it)
        writer.add_scalar("algorithm/vf_loss", sum(vf_losses) / len(vf_losses), it)
        writer.add_scalar("algorithm/entropy", sum(entropies) / len(entropies), it)
        writer.add_scalar("algorithm/approx_kl", mean_kl, it)
        writer.add_scalar("algorithm/clip_frac", sum(clip_fracs) / len(clip_fracs), it)
        writer.add_scalar("algorithm/lr", cur_lr, it)

        elapsed = time.time() - t0
        if it % args.log_interval == 0 or it == 1 or it == args.iterations:
            print(
                f"[Teacher] iter {it:4d}/{args.iterations} | "
                f"rew={mean_rew:6.3f} | succ={succ_rate*100:5.1f}% | gnd={gnd_hit_rate*100:4.1f}% | len={mean_ep_len:5.1f} | "
                f"kl={mean_kl:.4f} | fps={ctrl_fps:6.0f} | lr={cur_lr:.1e} | t={elapsed:5.1f}s",
                flush=True,
            )
            history_log.append(
                {
                    "iter": it,
                    "mean_step_rew": mean_rew,
                    "success_rate": succ_rate,
                    "mean_ep_len": mean_ep_len,
                    "approx_kl": mean_kl,
                    "ctrl_fps": ctrl_fps,
                    "elapsed_s": elapsed,
                }
            )

        if succ_rate >= best_success and len(recent_success) >= 32:
            best_success = succ_rate
            torch.save(
                {"model": model.state_dict(), "obs_dim": env.teacher_obs_dim, "action_dim": env.ACTION_DIM},
                ckpt_dir / "teacher_best.pt",
            )

    # Final deterministic evaluation on best checkpoint (or latest)
    best_path = ckpt_dir / "teacher_best.pt"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)["model"])
    obs = env.reset(randomize_first_episode=False)["teacher"]
    eval_success = torch.zeros(cfg.n_envs, dtype=torch.bool, device=device)
    eval_max_z = torch.zeros(cfg.n_envs, device=device)
    for _ in range(env.max_steps):
        act = model.act_deterministic(obs)
        obs_dict, _, _, info = env.step(act)
        obs = obs_dict["teacher"]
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
        {"model": model.state_dict(), "obs_dim": env.teacher_obs_dim, "action_dim": env.ACTION_DIM},
        ckpt_dir / "teacher_final.pt",
    )
    (ckpt_dir / "teacher_metrics.json").write_text(json.dumps(final_eval, indent=2) + "\n")
    writer.close()
    print(
        f"[Teacher Eval] success={final_eval['eval_success_rate']*100:.1f}%, "
        f"mean_max_cube_z={final_eval['eval_mean_max_cube_z']:.4f}m",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-envs", type=int, default=256)
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--ppo-epochs", type=int, default=5)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--desired-kl", type=float, default=0.01)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup-iters", type=int, default=20)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--ckpt-dir", type=str, default="checkpoints/grab_cube")
    p.add_argument("--log-dir", type=str, default="run-logs/grab_cube_teacher")
    train_teacher(p.parse_args())


if __name__ == "__main__":
    main()
