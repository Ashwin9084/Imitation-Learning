# 🌊 Simple Diffusion-Style Flow Matching for Imitation Learning

A flow-matching policy, a simple relative of diffusion policies, trained by behaviour cloning on the Push-T task and compared with a plain MSE baseline. Both learn to push a T-shaped block into a goal pose from 206 human demonstrations, and both predict **chunks** of 8 actions at a time.

The flow-matching policy reaches a mean reward of **0.85** against **0.66** for MSE. The GIF below shows why: when the demonstrations disagree about which way to go, MSE averages them and stalls, while flow matching commits to one.

## Results

![MSE policy vs flow-matching policy from the same start (evaluation seed 3)](results/media/mse_vs_flow_seed3.gif)

![Eval reward, training loss and the chunk-size sweep](results/results.png)

Left to right: evaluation reward during training, training loss, and a chunk-size sweep for the MSE policy (reward and loss at about 40k steps). For comparison, `results/media/random_policy.gif` shows an episode with random actions.

| Policy | Final eval reward (75.6k steps) | Best eval reward |
|---|---|---|
| MSE, K = 8 | 0.66 | 0.67 (50k) |
| **Flow matching, K = 8** | **0.85** | **0.85** (75.6k) |

| Chunk size K (MSE) | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| Eval reward at ~40k steps | 0.35 | 0.55 | **0.64** | 0.54 |
| Training loss at ~40k steps | **0.010** | 0.020 | 0.027 | 0.047 |

### What the picture shows
- **Flow matching wins clearly.** The gap of about 0.19 is several times the evaluation noise (with 100 episodes, the standard error of the mean is roughly 0.03–0.04).
- **MSE stops improving halfway, flow keeps going.** MSE's reward is flat after about 50k steps, while flow is still rising at the end. Flow learns a whole distribution rather than one answer, so it needs more training.
- **Lower loss does not mean a better policy.** MSE's loss keeps falling after 50k steps while its reward stays flat. In the sweep, K = 1 has the lowest loss and the worst reward. The loss is measured on the demonstrators' states; at test time small errors take the policy to states the demonstrations never visited, and the errors compound.
- **Chunk size is a trade-off.** K = 1 re-decides every step and can switch between "go left" and "go right" each time, so it dithers. K = 16 runs blind for 1.6 s and can't correct mistakes in time. K = 8 is the best of the four here.
- **The two losses can't be compared with each other.** The flow loss stays near 0.2 because its target contains random noise; even a perfect network can't reach zero.

---

## The problem

A circular agent pushes a T-shaped block on a table. The goal is a fixed T pose (green). The environment is a 2-D physics simulation (pymunk).

| | Values |
|---|---|
| **State** (5 numbers) | agent x, agent y, block x, block y, block angle |
| **Action** (2 numbers) | target (x, y) for the agent; a PD controller pulls it there |
| **Data** | 206 human demonstrations, 25,650 steps |
| **Reward per step** | `min(coverage / 0.95, 1)`, where coverage is the fraction of the goal T covered by the block. The episode ends as a success at 95% coverage, or after 300 steps. |
| **Score** | Best reward reached in an episode, averaged over 100 episodes (seeds 0–99) |

The policy never sees the reward during training. It only imitates the demonstrations; the reward is the exam.

**Action chunking.** Each policy call predicts the next 8 actions. They are executed open-loop, and only then does the policy look at the state again:

```mermaid
flowchart LR
    A["Observe state"] --> B["Policy predicts<br/>8 actions"]
    B --> C["Execute all 8<br/>without looking"]
    C --> A
```

## The two policies

Both are 3-layer MLPs (256 units, ReLU) on normalised states and actions.

| | MSE policy | Flow-matching policy |
|---|---|---|
| Network input | state (5) | state (5) + draft chunk (16) + flow time τ (1) |
| Network output | the action chunk (8 × 2) | a velocity for the draft chunk (8 × 2) |
| Training target | the expert chunk `A` | `A − ε`, the direction from noise `ε` to the expert chunk |
| Producing a chunk | one forward pass | start from noise, take 10 Euler steps from τ = 0 to τ = 1 |
| Same state twice gives | the same chunk | different chunks, so it can pick one way of solving the task |

**Flow matching in three lines.** For an expert chunk `A` and Gaussian noise `ε`, the draft at flow time τ is the straight-line blend `a_τ = τ·A + (1 − τ)·ε`. Its velocity along the line is `A − ε`, the same for every τ. The network `v(state, a_τ, τ)` is trained with an MSE loss to predict that velocity, and sampling integrates `a ← a + Δτ · v(state, a, τ)` from pure noise.

τ is *not* environment time. The whole noise-to-chunk refinement happens inside one policy call while the state stays fixed.

**Why MSE struggles.** When the demonstrations contain two ways around the block (left and right), MSE learns their average, which goes straight into the middle. Flow matching learns the distribution of chunks, so a sample lands on one of the modes.

## Code layout

| File | What's in it |
|---|---|
| `src/imitation_learning/data.py` | Downloads Push-T, the `Normalizer`, and `PushtChunkDataset` (state, next-8-action windows that don't cross episode boundaries) |
| `src/imitation_learning/model.py` | `MSEPolicy` and `FlowMatchingPolicy`, both behind `compute_loss` and `sample_actions` |
| `src/imitation_learning/train.py` | Config (via `tyro`), the training loop, periodic evaluation |
| `src/imitation_learning/evaluation.py` | 100-episode rollouts, video recording, CSV/wandb logging, checkpoints |
| `plot_results.py` | Makes `results/results.png` from the logs |
| `results/` | Logs of every run in the figure, final checkpoints of both policies, GIFs |

## Run it

The project uses [uv](https://docs.astral.sh/uv/).

```bash
uv run src/imitation_learning/train.py --policy-type mse  --exp-name mse
uv run src/imitation_learning/train.py --policy-type flow --exp-name flow
uv run plot_results.py
```

The dataset (about 30 MB) downloads into `data/` on the first run. Each run writes `exp/<run>/log.csv`, plus evaluation videos and checkpoints under `exp/<run>/wandb/files/`. wandb runs in offline mode by default, so no account is needed; set `WANDB_MODE=online` to upload. `--help` lists every option (chunk size, learning rate, network size, …).

Training is 400 epochs (≈75,600 steps at batch size 128, Adam, learning rate 3e-4) with an evaluation every 10,000 steps. One run took about 8–9 minutes on a laptop RTX 4060. Tested with Python 3.11 and PyTorch 2.9.

To load a trained policy:

```python
import torch
policy = torch.load("results/models/flow_K8_step75600.pkl", weights_only=False)
chunk = policy.sample_actions(normalized_state.unsqueeze(0), num_steps=10)  # (1, 8, 2), normalised
```

## References
- C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel, S. Song, *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023. [arXiv:2303.04137](https://arxiv.org/abs/2303.04137)
- Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le, *Flow Matching for Generative Modeling*, ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
- T. Z. Zhao, V. Kumar, S. Levine, C. Finn, *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, RSS 2023. [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)
- S. Ross, G. Gordon, D. Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger), AISTATS 2011. [arXiv:1011.0686](https://arxiv.org/abs/1011.0686)

## Credits

This project is inspired by **CS 285: Deep Reinforcement Learning** at UC Berkeley ([course website](https://rail.eecs.berkeley.edu/deeprlcourse/)).
