# RL-cluster-scheduler

A reinforcement learning based cluster scheduler that uses PPO to assign jobs to worker nodes. The purpose of this project is to compare the PPO scheduler against classic scheduling baselines such as FIFO, Round Robin, and Resource-Aware scheduling.

## Features of the project
- Gymnasium environment for cluster scheduling.
- PPO training with Stable-Baselines3.
- Simulated job queue with CPU, memory, runtime, and priority.
- Worker nodes with different resources and infrastructure costs.
- Baseline schedulers: FIFO, Round Robin, Resource-Aware.
- Evaluation metrics: completed jobs, throughput, infrastructure cost, worker utilization, and wait time.

## Project Structure
- `cluster/` - job, queue, worker, and simulator logic
- `scheduler/` - heuristic baseline schedulers such as FIFO, Round Robin, Resource-Aware, etc.
- `rl/` - PPO environment, training, evaluation, and testing
- `metrics/` - metric tracking and plotting
- `tests/` - environment tests

## Installation
This project uses `uv` for dependency management.

### Step by Step installation

Install `uv`:

```powershell
pip install uv
```

Clone the repository:

```powershell
git clone https://github.com/ZanyDruid20/RL-cluster-scheduler.git
cd RL-cluster-scheduler
```

Install dependencies:

```powershell
uv sync
```

Verify setup:

```powershell
uv run python rl\smoke_env.py
```

Run the baseline simulator. This gives an interactive setup where you can choose between the baseline schedulers:

```powershell
uv run python main.py
```

Train PPO with a quick test run:

```powershell
uv run python rl\train.py --timesteps 10000 --model cluster_ppo_test --save_freq 5000
```

Evaluate PPO against the baseline schedulers:

```powershell
uv run python rl\evaluate.py --model-path cluster_ppo_test --episodes 5 --plot-path benchmark_plot.png
```

## Metrics

The evaluation compares:
- Completed jobs
- Average throughput
- Infrastructure cost
- Worker utilization
- Average wait time

## Results
The PPO scheduler completed the same number of jobs as the baseline schedulers in the benchmark runs. In this setup, PPO showed lower infrastructure cost but also lower throughput and worker utilization.

This suggests that the learned policy is more conservative: it can finish the workload, but it does not schedule as aggressively as Round Robin or Resource-Aware.


## Limitations
- PPO depends heavily on reward design
- Current workloads are simulated and relatively small
- PPO may require longer training or reward tuning to improve throughput
- Baseline schedulers perform strongly on simple workloads


## Future Work
- Add dynamic job arrivals
- Tune reward weights for better throughput
- Train on larger and more diverse workloads
- Compare additional RL algorithms such as DQN.
