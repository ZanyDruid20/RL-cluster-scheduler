"""Metrics collection for the cluster scheduling simulator.

This module only tracks statistics. It does not schedule jobs, modify workers,
or mutate job state.
"""

from __future__ import annotations

from typing import Iterable, Sequence


class MetricsTracker:
	def __init__(self):
		# Job metrics
		self.total_completed_jobs = 0
		self.total_wait_time = 0.0

		# Time and utilization metrics
		self._worker_utilization_samples = 0
		self._total_utilization = 0.0

		# Infrastructure cost
		self.total_infrastructure_cost = 0.0

		# Optional time-series history (list of snapshots)
		self.history: list[dict] = []

	def record_job_completion(self, job, current_time: int | None = None):
		"""Record a completed job and accumulate its wait time.

		Expected job attributes:
		- arrival_time
		- start_time
		- status

		The simulator may pass `current_time`, but this method does not require it.
		"""
		self.total_completed_jobs += 1

		arrival_time = getattr(job, "arrival_time", None)
		start_time = getattr(job, "start_time", None)

		# Wait time is the delay between arrival and start.
		if arrival_time is not None and start_time is not None:
			wait_time = max(0, start_time - arrival_time)
			self.total_wait_time += wait_time

	def calculate_average_wait_time(self) -> float:
		if self.total_completed_jobs == 0:
			return 0.0
		return self.total_wait_time / self.total_completed_jobs

	def calculate_throughput(self, current_time: int | float | None) -> float:
		"""Return jobs completed per time unit.

		If `current_time` is 0 or missing, throughput is 0.
		"""
		if not current_time:
			return 0.0
		return self.total_completed_jobs / float(current_time)

	def record_worker_utilization(self, workers: Iterable):
		"""Sample worker utilization values and store their running total."""
		for worker in workers:
			self._total_utilization += float(worker.utilization())
			self._worker_utilization_samples += 1

	def calculate_average_utilization(self, workers: Sequence | None = None) -> float:
		"""Calculate average CPU utilization across workers.

		If `workers` is provided, the value is computed directly from the current
		worker list. If not, it uses the stored utilization samples.
		"""
		if workers is not None:
			worker_list = list(workers)
			if not worker_list:
				return 0.0
			return sum(float(worker.utilization()) for worker in worker_list) / len(worker_list)

		if self._worker_utilization_samples == 0:
			return 0.0
		return self._total_utilization / self._worker_utilization_samples

	def accumulate_worker_cost(self, worker, elapsed_time: int | float = 1.0):
		"""Add one worker's infrastructure cost for an elapsed time slice."""
		# Charge proportional to the worker's current utilization when possible.
		util = 1.0
		if hasattr(worker, 'utilization'):
			try:
				util = float(worker.utilization())
			except Exception:
				util = 1.0
		# clamp util between 0 and 1
		util = max(0.0, min(1.0, util))
		self.total_infrastructure_cost += float(worker.cost) * float(elapsed_time) * util

	def accumulate_cluster_cost(self, workers: Iterable, elapsed_time: int | float = 1.0):
		"""Add the infrastructure cost for all workers over an elapsed time slice."""
		for worker in workers:
			self.accumulate_worker_cost(worker, elapsed_time)

	def print_metrics(self, current_time: int | float | None = None, workers: Sequence | None = None):
		"""Print a formatted metrics summary."""
		print("\n=== METRICS ===")
		print(f"Total Completed Jobs: {self.total_completed_jobs}")
		print(f"Total Wait Time: {self.total_wait_time:.2f}")
		print(f"Average Wait Time: {self.calculate_average_wait_time():.2f}")
		print(f"Throughput: {self.calculate_throughput(current_time):.4f}")
		print(f"Average Worker CPU Utilization: {self.calculate_average_utilization(workers):.4f}")
		print(f"Total Infrastructure Cost: {self.total_infrastructure_cost:.2f}")

	def snapshot(self, current_time: int | float | None = None, workers: Sequence | None = None):
		"""Capture a metrics snapshot for plotting or export.

		Stores a dictionary with: time, completed_jobs, avg_wait_time,
		avg_utilization, total_cost, throughput.
		"""
		entry = {
			"time": current_time,
			"completed_jobs": self.total_completed_jobs,
			"total_wait_time": self.total_wait_time,
			"avg_wait_time": self.calculate_average_wait_time(),
			"avg_utilization": self.calculate_average_utilization(workers),
			"total_cost": self.total_infrastructure_cost,
			"throughput": self.calculate_throughput(current_time),
		}
		self.history.append(entry)
		return entry

	def export_report(self, path: str):
		"""Export collected history to a CSV file at `path`."""
		import csv

		if not self.history:
			# write a single-row summary if no history
			with open(path, "w", newline="") as f:
				writer = csv.writer(f)
				writer.writerow(["metric", "value"])
				writer.writerow(["total_completed_jobs", self.total_completed_jobs])
				writer.writerow(["total_wait_time", f"{self.total_wait_time:.2f}"])
				writer.writerow(["total_infrastructure_cost", f"{self.total_infrastructure_cost:.2f}"])
			return

		fieldnames = list(self.history[0].keys())
		with open(path, "w", newline="") as f:
			writer = csv.DictWriter(f, fieldnames=fieldnames)
			writer.writeheader()
			for row in self.history:
				writer.writerow(row)
