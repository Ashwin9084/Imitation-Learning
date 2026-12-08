"""Train and evaluate a Push-T imitation policy."""

from __future__ import annotations

import os

# Log to wandb offline by default (no account, nothing uploaded; videos are
# kept under exp/<run>/wandb/files/media/videos/). Override with WANDB_MODE=online.
os.environ.setdefault("WANDB_MODE", "offline")

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro
import wandb
from torch.utils.data import DataLoader

from imitation_learning.data import (
    Normalizer,
    PushtChunkDataset,
    download_pusht,
    load_pusht_zarr,
)
from imitation_learning.model import build_policy, PolicyType
from imitation_learning.evaluation import Logger, evaluate_policy

LOGDIR_PREFIX = "exp"
 

@dataclass
class TrainConfig:
    # The path to download the Push-T dataset to.
    data_dir: Path = Path("data")

    # The policy type -- either MSE or flow.
    policy_type: PolicyType = "mse"
    # The number of denoising steps to use for the flow policy (has no effect for the MSE policy).
    flow_num_steps: int = 10
    # The action chunk size.
    chunk_size: int = 8

    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 0.0
    hidden_dims: tuple[int, ...] = (256, 256, 256)
    # The number of epochs to train for.
    num_epochs: int = 400
    # How often to run evaluation, measured in training steps.
    eval_interval: int = 10_000
    num_video_episodes: int = 5
    video_size: tuple[int, int] = (256, 256)
    # How often to log training metrics, measured in training steps.
    log_interval: int = 100
    # Random seed.
    seed: int = 42
    # WandB project name.
    wandb_project: str = "imitation-learning"
    # Experiment name suffix for logging and WandB.
    exp_name: str | None = None


def parse_train_config(
    args: list[str] | None = None,
    *,
    defaults: TrainConfig | None = None,
    description: str = "Train a Push-T MLP policy.",
) -> TrainConfig:
    defaults = defaults or TrainConfig()
    return tyro.cli(
        TrainConfig,
        args=args,
        default=defaults,
        description=description,
    )


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def config_to_dict(config: TrainConfig) -> dict[str, Any]:
    data = asdict(config)
    for key, value in data.items():
        if isinstance(value, Path):
            data[key] = str(value)
    return data


def run_training(config: TrainConfig) -> None:
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    zarr_path = download_pusht(config.data_dir)
    states, actions, episode_ends = load_pusht_zarr(zarr_path)
    normalizer = Normalizer.from_data(states, actions)

    dataset = PushtChunkDataset(
        states,
        actions,
        episode_ends,
        chunk_size=config.chunk_size,
        normalizer=normalizer,
    )

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
    )

    model = build_policy(
        config.policy_type,
        state_dim=states.shape[1],
        action_dim=actions.shape[1],
        chunk_size=config.chunk_size,
        hidden_dims=config.hidden_dims,
    ).to(device)

    exp_name = f"seed_{config.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if config.exp_name is not None:
        exp_name += f"_{config.exp_name}"
    log_dir = Path(LOGDIR_PREFIX) / exp_name
    wandb.init(
        project=config.wandb_project, config=config_to_dict(config), name=exp_name
    )
    logger = Logger(log_dir)

    
    def run_eval(step: int):
        evaluate_policy(
            model=model,
            normalizer=normalizer,                 # eval normalises obs + denormalises actions
            device=device,
            chunk_size=config.chunk_size,
            video_size=config.video_size,
            num_video_episodes=config.num_video_episodes,
            flow_num_steps=config.flow_num_steps,  # ignored by MSEPolicy, used by the flow policy
            step=step,
            logger=logger,                         # writes eval/mean_reward to CSV + wandb
        )
        model.train()  
    
    def train_step(state, action_chunk) -> torch.Tensor:
        model.train()
        optimizer.zero_grad()
        loss = model.compute_loss(state, action_chunk)
        loss.backward()
        optimizer.step()
        return loss
    
    train_step = torch.compile(train_step)  # Optional: compile the training step for speedup
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    
    step = 0
    for epoch in range(config.num_epochs):
        for state, action_chunk in loader:
            state = state.to(device)
            action_chunk = action_chunk.to(device)
            loss = train_step(state, action_chunk)
            step += 1
            
            if step % config.log_interval == 0:
                logger.log(
                    {
                        # .item() copies the scalar to Python. It forces a GPU sync,
                        # which is why we only do it every log_interval steps, not every step.
                        "train/loss": loss.item(),
                        "train/epoch": epoch,
                    },
                    step=step,
                )            
            if step % config.eval_interval == 0:
                # Roll the policy out in the environment; logs mean reward, videos and a checkpoint.
                run_eval(step)
                
    # ---- Final evaluation ----
    # Total steps is rarely a multiple of eval_interval, so evaluate the FINAL weights too
    # (otherwise the last ~thousands of steps of training are never measured).
    if step % config.eval_interval != 0:
        run_eval(step)
        
    logger.dump_for_grading()


def main() -> None:
    config = parse_train_config()
    run_training(config)


if __name__ == "__main__":
    main()
