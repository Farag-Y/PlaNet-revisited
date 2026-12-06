# PlaNet-revisited

A re-implementation of PlaNet (Deep Planning Network) written in 2026 for learning purposes, using a modern Python project structure (uv, Hydra config, modular model layout).

Inspired by [@Kaixhin's PyTorch implementation](https://github.com/Kaixhin/PlaNet).

![Trained PlaNet agents on Cartpole Swing Up, Cheetah Run and Finger Spin](docs/planet_rollouts.gif)

---

## What is PlaNet?

PlaNet ([Learning Latent Dynamics for Planning from Pixels](https://arxiv.org/abs/1811.04551), Hafner et al. 2019) is a model-based reinforcement learning agent that learns a world model purely from pixel observations and plans within it — without ever learning an explicit policy.

The core ideas:
- **Recurrent State Space Model (RSSM):** a latent dynamics model with both a deterministic (GRU) path and a stochastic (Gaussian) path, giving the agent a compact, predictive representation of the environment.
- **Planning with CEM:** at each step the agent uses the Cross-Entropy Method (CEM) to optimise action sequences inside the learned world model, picking the sequence with the highest predicted cumulative reward.
- **Learning from images only:** observations are encoded into latent states through a CNN encoder; a decoder and reward model are trained to reconstruct them, supervised only by raw pixels and scalar rewards.

The result is an agent that can solve continuous control tasks (cartpole, cheetah, walker, MuJoCo locomotion) directly from pixel input, purely through planning — no policy gradient, no value function.

---

## This Re-implementation

This repo re-implements PlaNet from scratch in 2026 as a learning exercise. Goals:

- Clean, readable code that maps closely to the paper.
- Modern Python tooling: [uv](https://docs.astral.sh/uv/) for environment management, [Hydra](https://hydra.cc) for configuration, [ruff](https://docs.astral.sh/ruff/) for formatting and linting.
- Modular layout: each model component lives in its own file under `models/`.
- Uses `gymnasium` (the maintained fork of OpenAI Gym) instead of the original `gym`.
- Supports `dm_control` environments (the suite used in the original paper) alongside gymnasium.

It does **not** aim to reproduce the exact benchmark numbers from the paper.

---

## Results

Top-5 mean test reward of our re-implementation compared to the official paper results. The higher value in each row is in bold.

| Environment | Our re-impl. | Paper reward |
|---|---:|---:|
| Cartpole Swing Up | 820.5 | **821** |
| Walker Walk | **955.0** | 951 |
| Cup Catch | **965.3** | 930 |
| Finger Spin | **754.0** | 700 |
| Reacher Easy | 823.1 | **832** |
| Cheetah Run | 658.2 | **662** |

Every 25 episodes, the agent runs 10 test episodes without exploration noise. The top-5 mean is the mean of the 5 best of these test evaluations.

### Training curves

Training losses and episode rewards for two of the runs, Walker Walk and Cup Catch. The train reward includes exploration noise. The test reward is the mean of 10 test episodes without noise.

![Training losses and episode rewards for Walker Walk and Cup Catch](docs/training_curves.png)

### Pretrained checkpoints

The checkpoints for all 6 results are on the [Releases page](https://github.com/Farag-Y/PlaNet-revisited/releases/latest). Each zip holds `models.pt`, `metrics.pt` and the `config.yaml` of the run.

| Environment | File | Action repeat |
|---|---|---:|
| Cartpole Swing Up | `planet_cartpole-swingup_ep1000.zip` | 8 |
| Walker Walk | `planet_walker-walk_ep1000.zip` | 2 |
| Cup Catch | `planet_cup-catch_ep1000.zip` | 4 |
| Finger Spin | `planet_finger-spin_ep1000.zip` | 2 |
| Reacher Easy | `planet_reacher-easy_ep1000.zip` | 4 |
| Cheetah Run | `planet_cheetah-run_ep1850.zip` | 4 |

To test a checkpoint, unzip it in the repo root and pass the environment and its action repeat:

```bash
unzip planet_walker-walk_ep1000.zip
make test ARGS="env=walker-walk action_repeat=2 models=planet_walker-walk_ep1000/models.pt"
```

### How we trained

We trained each task for 1,000 episodes with one seed, on a single rented consumer GPU (RTX 3060 on Vast.ai, about $0.05–0.06 per hour). One run took between 17 and 43 hours and cost between $1.25 and $3. All our PlaNet experiments together, including failed and exploratory runs, took about 390 GPU hours and cost about $27. A script for easily spinning instances and training on Vast.ai is also available in our repo (see [Training on Vast.ai](#training-on-vastai)).

---

## Project Structure

```
PlaNet-revisited/
├── conf/
│   └── config.yaml          # All hyperparameters (Hydra)
├── models/
│   ├── encoder.py           # CNN: 64x64 image -> embedding
│   ├── observation_model.py # Decoder: latent state -> 64x64 image
│   ├── reward_model.py      # MLP: latent state -> reward
│   ├── rssm.py              # Recurrent State Space Model
│   └── planner.py           # CEM planner
├── scripts/
│   ├── train_vastai.py      # Rent a Vast.ai GPU and train on it
│   └── r2_cleanup.py        # Delete old checkpoints in the R2 bucket
├── main.py                  # Training and test entry point
├── play.py                  # Play an environment with the keyboard
├── env_wrapper.py           # Gymnasium + dm_control wrappers (image preprocessing)
├── experience_replay.py     # Replay buffer
├── metrics.py               # Losses and rewards per episode
├── cloud_storage.py         # Cloudflare R2 upload helpers
├── utils.py                 # Model setup, checkpoints, plots, videos
├── Makefile
└── .env.example             # Keys for Vast.ai and R2
```

---

## Installation

**Requirements:** Python 3.11+, [uv](https://docs.astral.sh/uv/)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/Farag-Y/PlaNet-revisited.git
cd PlaNet-revisited
uv sync
```

---

## Training

```bash
uv run python main.py
```

Override any config value inline:

```bash
uv run python main.py env=HalfCheetah-v5 seed=42
```

A training run does these steps:

1. Collect `seed_episodes` episodes with random actions.
2. For each episode up to `episodes`:
   1. Train the world model for `collect_interval` steps.
   2. Collect one episode with the CEM planner and exploration noise.
   3. Every `test_interval` episodes, run `test_episodes` test episodes without noise.
   4. Every `checkpoint_interval` episodes, save a checkpoint.
   5. Every `experience_replay_interval` episodes, save the replay buffer.

### Output

Each run writes to `results/<YYYY-MM-DD_HH-MM-SS>/`:

| File | Content |
|---|---|
| `metrics.png` | Loss and reward plots, updated every episode |
| `checkpoint_<N>/models.pt` | Model and optimiser weights |
| `checkpoint_<N>/metrics.pt` | Metrics up to episode N |
| `experience_replay_<N>.pt` | Replay buffer at episode N |
| `test_episode_<K>.mp4` / `.png` | Video and last frame of each test episode |

Hydra writes its own logs to `outputs/`.

### Main settings

All settings are in `conf/config.yaml`. The most important ones:

| Key | Default | Meaning |
|---|---|---|
| `env` | `cheetah-run` | Environment name |
| `action_repeat` | `4` | Repeat each action N times (paper: cartpole 8, reacher 4, cheetah 4, finger 2, cup 4, walker 2) |
| `episodes` | `2000` | Last training episode |
| `experience_size` | `100000` | Replay buffer size in steps (about 1.2 GB RAM) |
| `global_kl_beta` | `0.0` | Weight of an extra KL term to a standard normal prior |
| `overshooting_kl_beta` | `0` | Latent overshooting weight (0 = off) |
| `disable_cuda` | `false` | Force CPU |
| `r2_enabled` | `false` | Upload results to Cloudflare R2 |

### Test a checkpoint

Set `test=true` and point `models` to a checkpoint. Use the same `env` as the training run.

```bash
uv run python main.py test=true env=cartpole-swingup \
  models=results/<run>/checkpoint_<N>/models.pt
```

This runs `test_episodes` episodes and writes the videos and plots to a new folder in `results/`.

### Resume training

Pass the checkpoint and, if you have it, the saved replay buffer:

```bash
uv run python main.py env=cartpole-swingup \
  models=results/<run>/checkpoint_<N>/models.pt \
  experience_replay_path=results/<run>/experience_replay_<N>.pt
```

Without `experience_replay_path`, the run first collects new random seed episodes. The run writes to a new folder in `results/`.

---

## Environments

Two environment families are supported. Set `env` in `conf/config.yaml` or on the command line. Both are installed by `uv sync`.

**Gymnasium:**

| Category | Examples |
|---|---|
| Classic Control | `Pendulum-v1`, `MountainCarContinuous-v0` |
| MuJoCo | `HalfCheetah-v5`, `Hopper-v5`, `Walker2d-v5`, ... |

**dm_control** — the environments used in the original PlaNet paper:

| Environment | dm_control task |
|---|---|
| `cartpole-swingup` | Cartpole swingup from hanging position |
| `finger-spin` | Robotic finger spinning a body |
| `cheetah-run` | Half-cheetah running |
| `reacher-easy` | 2-link arm reaching |
| `cup-catch` | Ball-in-cup |
| `walker-walk` | Bipedal walker |

`env_wrapper.py` has the full list (`GYM_ENVS` and `DMCONTROL_ENVS`).

> **macOS note:** dm_control rendering uses mujoco's native CGL renderer and does not require a system OpenGL installation.

---

## Playing Environments Manually

`play.py` lets you control any supported environment yourself using the keyboard. Useful for getting a feel for an environment before training.

```bash
uv run python play.py env=Pendulum-v1
uv run python play.py env=cartpole-swingup
```

A pygame window opens showing the environment at full resolution. Key bindings are displayed as an overlay at the bottom of the window and printed to the terminal on startup. Up to 4 action dimensions are mapped:

| Keys | Action dim |
|---|---|
| `←` / `→` | action\[0\] |
| `↑` / `↓` | action\[1\] |
| `A` / `D` | action\[2\] |
| `W` / `S` | action\[3\] |

Hold a key to push the action to its maximum; release to return to zero. `R` resets the episode, `Q` quits.

---

## Keys (`.env`)

Copy `.env.example` to `.env` and fill in the keys you need. `main.py`, `scripts/train_vastai.py` and `scripts/r2_cleanup.py` read this file. Variables that are already set in your shell take priority.

| Variable | Needed for |
|---|---|
| `VAST_API_KEY` | Vast.ai training |
| `CF_R2_ACCOUNT_ID` | Cloudflare R2 |
| `CF_R2_ACCESS_KEY` | Cloudflare R2 |
| `CF_R2_SECRET_KEY` | Cloudflare R2 |

---

## Cloud Storage (Cloudflare R2)

R2 upload is off by default. To turn it on for a local run:

```bash
uv run python main.py r2_enabled=true r2_bucket=<your-bucket>
```

Each run uses its timestamp as the prefix in the bucket:

| Object | When |
|---|---|
| `<run>/config.yaml` | At the start of the run |
| `<run>/checkpoint_<N>/models.pt`, `metrics.pt` | Every checkpoint |
| `<run>/metrics.png` | Every checkpoint (overwritten) |
| `<run>/training.log` | Every checkpoint, Vast.ai only (overwritten) |
| `<run>/experience_replay_<N>.pt` | Every `experience_replay_interval` episodes |

### Clean up old checkpoints

`make r2-cleanup` keeps only the newest checkpoint and the newest replay buffer of each run, and deletes the rest. It never deletes `config.yaml`, `metrics.png` or `training.log`. It shows the list and asks before it deletes.

```bash
make r2-cleanup
make r2-cleanup ARGS="--prefix 2026-09-10_14-23-01"
make r2-cleanup ARGS="--bucket my-bucket --yes"
```

The default bucket is `r2_bucket` from `conf/config.yaml`. The `R2_BUCKET` environment variable overrides it.

---

## Training on Vast.ai

`scripts/train_vastai.py` (run via `make train-vast`) is an interactive helper that rents a GPU on [Vast.ai](https://vast.ai), uploads the project, runs training, streams logs, and **automatically destroys the instance** when training finishes.

### Prerequisites

1. Install the Vast.ai CLI (requires the `vastai` dependency group):

   ```bash
   uv sync --group vastai
   ```

2. Authenticate:

   ```bash
   uv run --group vastai vastai set api-key <YOUR_KEY>
   ```

   Get your key at <https://cloud.vast.ai/account/>.

3. Add `VAST_API_KEY` to `.env` (see [Keys](#keys-env)). The key is baked into the remote runner so the instance can destroy itself when training ends.

4. Optional: add the `CF_R2_*` keys to `.env`. The remote run then uploads to R2 (`r2_enabled=true`) and also uploads `training.log`.

### Usage

```bash
make train-vast
```

The script asks these questions:

| Prompt | Options |
|---|---|
| GPU type | RTX 3060, RTX 4090, RTX 3090, A100 SXM4 80GB, H100 NVL, A6000 |
| CUDA version | 12.1 or 12.4 (both use PyTorch 2.4.1 images) |
| Extra Hydra overrides | e.g. `env=HalfCheetah-v5 seed=42` |
| Max price per hour | USD, default `0.1` |
| Never destroy automatically | Keep the instance running in all cases. You destroy it yourself. |

It then lists up to 10 matching offers (sorted by price) and lets you pick one. A confirmation prompt is shown before any money is spent.

Options:

| Option | Effect |
|---|---|
| `--auto` | Skip all prompts. Use RTX 3060, CUDA 12.1, no overrides, no price limit, and the cheapest offer. |
| `--keep-alive` | Never destroy the instance automatically. |

```bash
make train-vast ARGS="--auto"
make train-vast ARGS="--auto --keep-alive"
```

### What it does (step by step)

1. **Preflight** — checks that the `vastai` CLI is installed and authenticated, and that `VAST_API_KEY` is set.
2. **Search offers** — queries Vast.ai for rentable instances matching your GPU, CUDA, and price constraints.
3. **Create instance** — provisions the selected offer with 50 GB disk and SSH access using the chosen PyTorch Docker image.
4. **Wait for boot** — polls until the instance status is `running` (10-minute timeout), then waits for SSH (2-minute timeout).
5. **Upload code** — rsyncs the project to `/workspace/` on the instance, excluding `.git/`, `.venv/`, `.env`, `outputs/`, `results/`, and caches.
6. **Install deps** — installs system OpenGL/EGL libraries needed by MuJoCo/dm-control, then runs `uv sync` on the instance.
7. **Upload runner** — generates `remote_run.sh` with your Hydra overrides baked in.
8. **Launch detached** — starts training via `nohup` so it survives SSH disconnects.
9. **Stream logs** — tails `/workspace/training.log` live. Press `Ctrl-C` to detach — training continues server-side.

When training ends:

| Result | Instance |
|---|---|
| Success | Destroyed after 15 seconds |
| Failure (non-zero exit) | Left running, so you can read `/workspace/training.log` |
| `--keep-alive` or "never destroy" | Left running |

If the script fails before training starts, it destroys the instance, unless "never destroy" is set.

To reconnect to a running instance after detaching:

```bash
ssh -p <PORT> -o StrictHostKeyChecking=no root@<HOST>
tail -f /workspace/training.log
```

The reconnect command is printed when you detach.

---

## Make Targets

Pass Hydra overrides or script options with `ARGS`, for example `make train ARGS="env=cartpole-swingup"`.

| Target | Runs |
|---|---|
| `make train` | `main.py` (training) |
| `make test` | `main.py test=true` (needs `ARGS="models=..."`) |
| `make play` | `play.py` |
| `make lint` | `ruff format` and `ruff check --fix` on the whole repo |
| `make train-vast` | `scripts/train_vastai.py` |
| `make r2-cleanup` | `scripts/r2_cleanup.py` |

---

## References

- [Learning Latent Dynamics for Planning from Pixels](https://arxiv.org/abs/1811.04551) — Hafner et al., 2019
- [Introducing PlaNet](https://ai.googleblog.com/2019/02/introducing-planet-deep-planning.html) — Google AI Blog
- [google-research/planet](https://github.com/google-research/planet) — original TensorFlow implementation
- [Kaixhin/PlaNet](https://github.com/Kaixhin/PlaNet) — PyTorch implementation that inspired this repo
