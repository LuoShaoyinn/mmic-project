"""Teacher and Student Actor-Critic networks for Grab-Cube."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal


class TeacherActorCritic(nn.Module):
    """Privileged teacher policy: 16-frame noisy proprio + noisy relative cube position.

    Uses completely separate actor and critic encoders so critic value updates
    never destabilize the actor representation.
    """

    def __init__(self, obs_dim: int, action_dim: int = 7, hidden: int = 256) -> None:
        super().__init__()
        self.proprio_dim = obs_dim - 3
        self.actor_proprio_enc = nn.Sequential(
            nn.LayerNorm(self.proprio_dim),
            nn.Linear(self.proprio_dim, 128),
            nn.ELU(),
        )
        self.actor_cube_enc = nn.Sequential(
            nn.Linear(3, 64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
        )
        self.actor_net = nn.Sequential(
            nn.Linear(192, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden // 2),
            nn.ELU(),
            nn.Linear(hidden // 2, action_dim),
        )
        self.critic_proprio_enc = nn.Sequential(
            nn.LayerNorm(self.proprio_dim),
            nn.Linear(self.proprio_dim, 128),
            nn.ELU(),
        )
        self.critic_cube_enc = nn.Sequential(
            nn.Linear(3, 64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(192, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden // 2),
            nn.ELU(),
            nn.Linear(hidden // 2, 1),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), -1.2))

    def _encode_actor(self, obs: torch.Tensor) -> torch.Tensor:
        p = self.actor_proprio_enc(obs[:, : self.proprio_dim])
        c = self.actor_cube_enc(obs[:, self.proprio_dim :])
        return torch.cat([p, c], dim=-1)

    def _encode_critic(self, obs: torch.Tensor) -> torch.Tensor:
        p = self.critic_proprio_enc(obs[:, : self.proprio_dim])
        c = self.critic_cube_enc(obs[:, self.proprio_dim :])
        return torch.cat([p, c], dim=-1)

    def forward(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        mean = torch.tanh(self.actor_net(self._encode_actor(obs)))
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.5)).expand_as(mean)
        val = self.critic_net(self._encode_critic(obs)).squeeze(-1)
        return Normal(mean, std), val

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_net(self._encode_actor(obs)))


class StudentActorCritic(nn.Module):
    """Student policy: 16-frame noisy proprio + wrist camera segmented image (cube + gripper).

    Uses separate actor and critic encoders so critic value updates never
    destabilize the actor's CNN or proprioception representation.
    """

    def __init__(self, proprio_dim: int, seg_channels: int = 2, action_dim: int = 7) -> None:
        super().__init__()
        def _make_cnn() -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(seg_channels, 16, kernel_size=3, stride=2, padding=1),  # 16x16
                nn.ELU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 8x8
                nn.ELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 4x4
                nn.ELU(),
                nn.Flatten(),
                nn.Linear(64 * 4 * 4, 128),
                nn.ELU(),
            )

        def _make_proprio() -> nn.Sequential:
            return nn.Sequential(
                nn.LayerNorm(proprio_dim),
                nn.Linear(proprio_dim, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
            )

        self.actor_cnn = _make_cnn()
        self.actor_proprio_enc = _make_proprio()
        self.actor_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, action_dim),
        )

        self.critic_cnn = _make_cnn()
        self.critic_proprio_enc = _make_proprio()
        self.critic_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), -1.4))

    def _encode_actor(self, proprio: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.actor_cnn(seg), self.actor_proprio_enc(proprio)], dim=-1)

    def _encode_critic(self, proprio: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.critic_cnn(seg), self.critic_proprio_enc(proprio)], dim=-1)

    def forward(self, proprio: torch.Tensor, seg: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        mean = torch.tanh(self.actor_head(self._encode_actor(proprio, seg)))
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.5)).expand_as(mean)
        val = self.critic_head(self._encode_critic(proprio, seg)).squeeze(-1)
        return Normal(mean, std), val

    @torch.no_grad()
    def act_deterministic(self, proprio: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_head(self._encode_actor(proprio, seg)))
