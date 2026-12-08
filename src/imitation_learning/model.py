"""Model definitions for Push-T imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn



def build_mlp(in_dim, out_dim, hidden_dims: tuple[int, ...], activation: nn.Module = nn.ReLU) -> nn.Sequential:
    """Build a multi-layer perceptron (MLP) with the given dimensions and activation function."""
    layers = []
    prev_dim = in_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(prev_dim, hidden_dim))
        layers.append(activation())
        prev_dim = hidden_dim
    layers.append(nn.Linear(prev_dim, out_dim))
    return nn.Sequential(*layers)

class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abc.abstractmethod
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # only applicable for flow policy
    ) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""


class MSEPolicy(BasePolicy):
    """Predicts action chunks with an MSE loss."""

    def __init__(
        self,
        state_dim: int,     #5
        action_dim: int,    #2
        chunk_size: int,    #k
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        self.mlp = build_mlp(state_dim, action_dim * chunk_size, hidden_dims)
        
    def _predict(self, state: torch.Tensor) -> torch.Tensor:
        """Predict a chunk of actions given a batch of states."""
        # state: (batch, state_dim)
        # return: (batch, chunk_size, action_dim)
        batch_size = state.shape[0]
        action_chunk_flat = self.mlp(state)  # (batch, chunk_size * action_dim)
        action_chunk = action_chunk_flat.view(batch_size, self.chunk_size, self.action_dim)
        return action_chunk

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        """Compute MSE loss between predicted and true action chunks."""
        predicted_action_chunk = self._predict(state)
        loss = nn.functional.mse_loss(predicted_action_chunk, action_chunk)
        return loss
        
    @torch.no_grad
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        return self._predict(state)


class FlowMatchingPolicy(BasePolicy):
    """Predicts action chunks with a flow matching loss."""

    def __init__(
        self,
        state_dim: int, ## 5
        action_dim: int, ## 2
        chunk_size: int, ##k
        hidden_dims: tuple[int, ...] = (128, 128), ##default hidden dims
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        in_dim = state_dim + action_dim*chunk_size + 1 ## State + flattened noisy action chunk + time
        out_dim = action_dim*chunk_size ## flattened action chunk
        self.mlp = build_mlp(in_dim, out_dim, hidden_dims)
        
    def _velocity(self, state, a_tau, tau):
        """Compute the velocity of the action chunk given state, noisy action chunk, and time."""
        # state: (batch, state_dim)
        # a_tau: (batch, chunk_size, action_dim)
        # tau: (batch, 1)
        # velocity: (batch, chunk_size, action_dim)
        
        B = state.shape[0]
        x = torch.cat([state, a_tau.view(B, -1), tau], dim=1)  # (batch, state_dim + chunk_size*action_dim + 1)
        v = self.mlp(x)  # (batch, chunk_size*action_dim)
        return v.view(B, self.chunk_size, self.action_dim)  # (batch, chunk_size, action_dim)
    
    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        """Compute flow matching loss between predicted and true action chunks."""

        B = state.shape[0]
        
        ## A_0: pure noise with the same shape as the expert chunk A_1
        noise = torch.randn_like(action_chunk)  # (batch, chunk_size, action_dim)
        tau = torch.rand(B, 1, 1, device=state.device)  # (batch, 1, 1)
        ## extra dim to match a_tau shape for broadcasting
        
        a_tau = tau * action_chunk + (1 - tau) * noise  # (batch, chunk_size, action_dim)

        target_velocity = action_chunk - noise  # (batch, chunk_size, action_dim)

        predicted_velocity = self._velocity(state, a_tau, tau.view(B, -1))  # (batch, chunk_size, action_dim)
    
        return nn.functional.mse_loss(predicted_velocity, target_velocity)
    
    
    @torch.no_grad()
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim) using flow matching."""
        B = state.shape[0]
        dt = 1.0 / num_steps
        
        ## Start at pure noise (tau = 0) and integrate the velocity field to tau = 1 with Euler steps
        a_tau = torch.randn(B, self.chunk_size, self.action_dim, device=state.device)
        for i in range(num_steps):
            tau = torch.full((B, 1), i * dt, device=state.device)
            a_tau = a_tau + dt * self._velocity(state, a_tau, tau)

        return a_tau  # (batch, chunk_size, action_dim)


PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int,
    hidden_dims: tuple[int, ...] = (128, 128),
) -> BasePolicy:
    if policy_type == "mse":
        return MSEPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
