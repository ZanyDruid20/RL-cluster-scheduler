import random
from typing import Optional
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from cluster.job import job as Job
from cluster.queue import JobQueue
from cluster.runtime import build_default_workers
from rl.environment import ClusterEnv


class DummySimulator:
    def reset(self):
        pass

    def seed(self, value):
        pass


def build_job_queue(seed: Optional[int] = None, num_jobs: int = 30) -> JobQueue:
    # seed may be None when called as a factory without explicit seed
    rng = random.Random(seed)
    queue = JobQueue()
    for job_id in range(num_jobs):
        cpu = rng.randint(1, 4)
        memory = rng.randint(1, 8)
        runtime = rng.randint(1, 5)
        priority = rng.randint(1, 3)
        queue.add_job(Job(job_id, cpu, memory, runtime, priority))

    return queue


def make_env(seed: int = 0) -> ClusterEnv:
    # return a factory that constructs fresh env instances (useful for vecenvs)
    def _init():
        workers = build_default_workers()
        simulator = DummySimulator()
        # pass the queue factory so the env will rebuild the queue on reset
        env = ClusterEnv(workers, build_job_queue, simulator)
        return env

    return _init


def train(
    total_timesteps: int = 100_000,
    model_path: str = "cluster_ppo",
    n_envs: int = 4,
    n_steps: int = 512,
    n_epochs: int = 5,
    ent_coef: float = 0.02,
    learning_rate: float = 1e-4,
    save_freq: int = 10_000,
):
    # build vectorized envs
    env_f = make_env()
    env = DummyVecEnv([env_f for _ in range(max(1, n_envs))])
    # wrap with Monitor for per-episode metrics and optional normalization
    # Note: ClusterEnv already normalizes observations; VecNormalize can normalize rewards if desired
    env = VecNormalize(env, norm_obs=False, norm_reward=False, clip_obs=10.0)

    # evaluation env for callbacks (single env) - make it the same VecEnv/VecNormalize type
    eval_env = DummyVecEnv([make_env()])
    eval_env = VecNormalize(eval_env, norm_obs=False, norm_reward=False, clip_obs=10.0)

    # callbacks: periodic checkpoint and evaluation
    checkpoint_cb = CheckpointCallback(save_freq=save_freq, save_path="./checkpoints/", name_prefix="ppo_ckpt")
    eval_cb = EvalCallback(eval_env, best_model_save_path="./best_model/", log_path="./eval_logs/", eval_freq=save_freq, n_eval_episodes=5, deterministic=True)

    # create model with tuned hyperparameters
    policy_kwargs = dict()
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=n_steps,
        batch_size=64,
        n_epochs=n_epochs,
        ent_coef=ent_coef,
        learning_rate=learning_rate,
        policy_kwargs=policy_kwargs,
    )

    model.learn(total_timesteps=total_timesteps, callback=[checkpoint_cb, eval_cb])
    model.save(model_path)
    return model


def _cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--model", type=str, default="cluster_ppo")
    parser.add_argument("--n_envs", type=int, default=4)
    parser.add_argument("--n_steps", type=int, default=512)
    parser.add_argument("--n_epochs", type=int, default=5)
    parser.add_argument("--ent_coef", type=float, default=0.02)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--save_freq", type=int, default=10_000)
    args = parser.parse_args()

    # ensure n_steps divisible by n_envs for PPO
    if args.n_steps % max(1, args.n_envs) != 0:
        adjusted = args.n_steps - (args.n_steps % max(1, args.n_envs))
        if adjusted <= 0:
            adjusted = args.n_envs
        print(f"Adjusting n_steps {args.n_steps} -> {adjusted} to be divisible by n_envs={args.n_envs}")
        args.n_steps = adjusted

    train(
        total_timesteps=args.timesteps,
        model_path=args.model,
        n_envs=args.n_envs,
        n_steps=args.n_steps,
        n_epochs=args.n_epochs,
        ent_coef=args.ent_coef,
        learning_rate=args.learning_rate,
        save_freq=args.save_freq,
    )


if __name__ == "__main__":
    _cli()