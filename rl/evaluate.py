import argparse
import contextlib
import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO

from cluster.runtime import build_default_workers
from metrics.metrics import MetricsTracker
from metrics.plot import plot_benchmark_results
from rl.environment import ClusterEnv
from rl.train import build_job_queue, make_env
from scheduler.fifo import FIFOScheduler
from scheduler.resource_aware import ResourceAwareScheduler
from scheduler.round_robin import RoundRobinScheduler


def _prepare_queue_for_simulation(queue):
	for job in queue.queue:
		if not hasattr(job, "arrival_time"):
			setattr(job, "arrival_time", 0)


def _mark_new_job_starts(workers, current_time: int):
	for worker in workers:
		for job in worker.running_jobs:
			if not hasattr(job, "start_time"):
				setattr(job, "start_time", current_time)


def _run_scheduler_episode(scheduler, seed: int, max_steps: int = 200):
	workers = build_default_workers()
	queue = build_job_queue(seed)
	_prepare_queue_for_simulation(queue)

	metrics = MetricsTracker()
	completed_jobs = []
	current_time = 0

	while current_time < max_steps:
		with contextlib.redirect_stdout(io.StringIO()):
			if hasattr(scheduler, "schedule"):
				scheduler.schedule(queue, workers)
			elif hasattr(scheduler, "schedule_jobs"):
				scheduler.schedule_jobs(queue, workers)
			else:
				raise AttributeError("Scheduler has no schedule method")

		_mark_new_job_starts(workers, current_time)

		step_completed_jobs = []
		for worker in workers:
			completed = worker.update()
			if completed:
				step_completed_jobs.extend(completed)
				completed_jobs.extend(completed)

		for job in step_completed_jobs:
			metrics.record_job_completion(job, current_time=current_time)

		metrics.record_worker_utilization(workers)
		metrics.accumulate_cluster_cost(workers, elapsed_time=1)
		metrics.snapshot(current_time + 1, workers)

		current_time += 1
		if queue.is_empty() and all(not worker.running_jobs for worker in workers):
			break

	return {
		"reward": 0.0,
		"completed_jobs": len(completed_jobs),
		"metrics": metrics,
		"steps": current_time,
	}


def _run_ppo_episode(model, seed: int, max_steps: int = 200):
	# make_env() returns an env factory; instantiate the actual env before use
	env_factory = make_env(seed=seed)
	env: ClusterEnv = env_factory()
	observation, _ = env.reset(seed=seed)
	terminated = False
	truncated = False
	total_reward = 0.0
	completed_jobs = 0
	steps = 0
	metrics = MetricsTracker()

	while not (terminated or truncated) and steps < max_steps:
		action, _ = model.predict(observation, deterministic=True)
		observation, reward, terminated, truncated, info = env.step(int(action))
		total_reward += float(reward)
		step_completed_jobs = len(info.get("completed_jobs", []))
		completed_jobs += step_completed_jobs
		metrics.total_completed_jobs += step_completed_jobs
		metrics.record_worker_utilization(env.workers)
		metrics.accumulate_cluster_cost(env.workers, elapsed_time=1)
		metrics.snapshot(steps + 1, env.workers)
		steps += 1

	return {
		"reward": total_reward,
		"completed_jobs": completed_jobs,
		"metrics": metrics,
		"steps": steps,
	}


def evaluate(
	model_path: str = "cluster_ppo",
	episodes: int = 5,
	seed: int = 100,
	max_steps: int = 200,
	plot_path: str | None = "benchmark_plot.png",
):
	model = PPO.load(model_path)

	policies = {
		"ppo": lambda episode_seed: _run_ppo_episode(model, episode_seed, max_steps=max_steps),
		"fifo": lambda episode_seed: _run_scheduler_episode(FIFOScheduler(), episode_seed, max_steps=max_steps),
		"round_robin": lambda episode_seed: _run_scheduler_episode(RoundRobinScheduler(), episode_seed, max_steps=max_steps),
		"resource_aware": lambda episode_seed: _run_scheduler_episode(ResourceAwareScheduler(), episode_seed, max_steps=max_steps),
	}

	results = {
		policy_name: {"rewards": [], "completed_jobs": [], "steps": []}
		for policy_name in policies
	}

	for episode in range(episodes):
		episode_seed = seed + episode
		print(f"\n=== Episode {episode + 1} (seed={episode_seed}) ===")
		for policy_name, runner in policies.items():
			result = runner(episode_seed)
			results[policy_name]["rewards"].append(result["reward"])
			results[policy_name]["completed_jobs"].append(result["completed_jobs"])
			results[policy_name]["steps"].append(result["steps"])
			results[policy_name].setdefault("metrics", []).append(result["metrics"])

			metrics = result["metrics"]
			average_utilization = metrics.calculate_average_utilization() if metrics is not None else 0.0
			throughput = metrics.calculate_throughput(result["steps"]) if metrics is not None else 0.0
			infrastructure_cost = metrics.total_infrastructure_cost if metrics is not None else 0.0

			if policy_name == "ppo":
				print(
					f"{policy_name}: "
					f"reward={result['reward']:.2f}, "
					f"completed_jobs={result['completed_jobs']}, "
					f"throughput={throughput:.4f}, "
					f"cost={infrastructure_cost:.2f}"
				)
			else:
				average_wait_time = metrics.calculate_average_wait_time() if metrics is not None else 0.0
				print(
					f"{policy_name}: "
					f"completed_jobs={result['completed_jobs']}, "
					f"throughput={throughput:.4f}, "
					f"cost={infrastructure_cost:.2f}, "
					f"utilization={average_utilization:.4f}, "
					f"avg_wait={average_wait_time:.2f}"
				)

	print("\n=== Evaluation Summary ===")
	print(f"Episodes: {episodes}")
	for policy_name, policy_results in results.items():
		rewards = policy_results["rewards"]
		completed_jobs = policy_results["completed_jobs"]
		steps = policy_results["steps"]
		metrics_list = policy_results.get("metrics", [])
		average_reward = sum(rewards) / len(rewards) if rewards else 0.0
		average_completed_jobs = sum(completed_jobs) / len(completed_jobs) if completed_jobs else 0.0
		average_steps = sum(steps) / len(steps) if steps else 0.0
		average_utilization = (
			sum(metric.calculate_average_utilization() for metric in metrics_list) / len(metrics_list)
			if metrics_list
			else 0.0
		)
		average_cost = (
			sum(metric.total_infrastructure_cost for metric in metrics_list) / len(metrics_list)
			if metrics_list
			else 0.0
		)
		average_throughput = (
			sum(metric.calculate_throughput(step_count) for metric, step_count in zip(metrics_list, steps)) / len(metrics_list)
			if metrics_list
			else 0.0
		)
		if policy_name == "ppo":
			print(
				f"{policy_name}: average_reward={average_reward:.2f}, "
				f"average_completed_jobs={average_completed_jobs:.2f}, "
				f"average_steps={average_steps:.2f}, "
				f"average_throughput={average_throughput:.4f}, "
				f"average_cost={average_cost:.2f}, "
				f"average_utilization={average_utilization:.4f}"
			)
		else:
			average_wait_time = (
				sum(metric.calculate_average_wait_time() for metric in metrics_list) / len(metrics_list)
				if metrics_list
				else 0.0
			)
			print(
				f"{policy_name}: average_completed_jobs={average_completed_jobs:.2f}, "
				f"average_steps={average_steps:.2f}, "
				f"average_throughput={average_throughput:.4f}, "
				f"average_cost={average_cost:.2f}, "
				f"average_utilization={average_utilization:.4f}, "
				f"average_wait={average_wait_time:.2f}"
			)

	if plot_path:
		plot_benchmark_results(results, out_path=plot_path)
		print(f"\nSaved benchmark plot to {plot_path}")

	return results


def parse_args():
	parser = argparse.ArgumentParser(description="Compare PPO against the built-in scheduler implementations")
	parser.add_argument("--model-path", default="cluster_ppo", help="Path to the saved PPO model")
	parser.add_argument("--episodes", type=int, default=5, help="Number of evaluation episodes")
	parser.add_argument("--seed", type=int, default=100, help="Base seed used to build evaluation workloads")
	parser.add_argument("--max-steps", type=int, default=200, help="Maximum steps per episode")
	parser.add_argument("--plot-path", default="benchmark_plot.png", help="Where to save the benchmark plot; use empty string to skip")
	return parser.parse_args()


if __name__ == "__main__":
	args = parse_args()
	plot_path = args.plot_path if args.plot_path else None
	evaluate(
		model_path=args.model_path,
		episodes=args.episodes,
		seed=args.seed,
		max_steps=args.max_steps,
		plot_path=plot_path,
	)
