"""Plotting helpers for metrics.

Produces a PNG file with basic time-series for completed jobs, utilization,
throughput and cost. Requires matplotlib.
"""

from __future__ import annotations

from typing import Optional


def plot_benchmark_results(results, out_path: str = "benchmark_plot.png"):
    """Plot aggregate benchmark metrics for PPO and scheduler baselines.

    `results` should be a dict mapping policy name to a dict containing
    `rewards`, `completed_jobs`, `steps`, and optionally `metrics`.
    """
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError("matplotlib is required to plot benchmark results") from e

    if not results:
        raise ValueError("No benchmark results available to plot")

    policy_names = list(results.keys())

    def _avg(values):
        return sum(values) / len(values) if values else 0.0

    avg_completed_jobs = [_avg(results[name].get("completed_jobs", [])) for name in policy_names]
    avg_steps = [_avg(results[name].get("steps", [])) for name in policy_names]

    avg_throughput = []
    avg_cost = []
    avg_utilization = []
    for name in policy_names:
        metrics_list = results[name].get("metrics", [])
        if metrics_list:
            throughput_values = [
                metric.calculate_throughput(step_count)
                for metric, step_count in zip(metrics_list, results[name].get("steps", []))
            ]
            avg_throughput.append(_avg(throughput_values))
            cost_values = [metric.total_infrastructure_cost for metric in metrics_list]
            utilization_values = [metric.calculate_average_utilization() for metric in metrics_list]
            avg_cost.append(_avg(cost_values))
            avg_utilization.append(_avg(utilization_values))
        else:
            avg_throughput.append(0.0)
            avg_cost.append(0.0)
            avg_utilization.append(0.0)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    axes[0, 0].bar(policy_names, avg_completed_jobs, color="tab:blue")
    axes[0, 0].set_title("Average Completed Jobs")
    axes[0, 0].tick_params(axis="x", rotation=20)

    axes[0, 1].bar(policy_names, avg_throughput, color="tab:green")
    axes[0, 1].set_title("Average Throughput")
    axes[0, 1].tick_params(axis="x", rotation=20)

    axes[1, 0].bar(policy_names, avg_cost, color="tab:red")
    axes[1, 0].set_title("Average Infrastructure Cost")
    axes[1, 0].tick_params(axis="x", rotation=20)

    axes[1, 1].bar(policy_names, avg_utilization, color="tab:orange")
    axes[1, 1].set_title("Average Worker Utilization")
    axes[1, 1].tick_params(axis="x", rotation=20)

    fig.suptitle("PPO vs Scheduler Benchmarks", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

def plot_history(tracker, out_path: str = "metrics_plot.png"):
    """Plot metrics from a MetricsTracker.history list.

    `tracker` should have a `history` attribute: list of dicts with keys
    including 'time', 'completed_jobs', 'avg_utilization', 'total_cost', 'throughput'.
    """
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError("matplotlib is required to plot metrics") from e

    if not hasattr(tracker, 'history') or not tracker.history:
        raise ValueError("No history available in tracker to plot")

    times = [h.get('time', i) for i, h in enumerate(tracker.history)]
    completed = [h.get('completed_jobs', 0) for h in tracker.history]
    util = [h.get('avg_utilization', 0.0) for h in tracker.history]
    cost = [h.get('total_cost', 0.0) for h in tracker.history]
    throughput = [h.get('throughput', 0.0) for h in tracker.history]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0,0].plot(times, completed, marker='o')
    axes[0,0].set_title('Completed Jobs')
    axes[0,0].set_xlabel('Time')

    axes[0,1].plot(times, util, marker='o', color='tab:orange')
    axes[0,1].set_title('Average Utilization')
    axes[0,1].set_xlabel('Time')

    axes[1,0].plot(times, throughput, marker='o', color='tab:green')
    axes[1,0].set_title('Throughput (jobs/unit time)')
    axes[1,0].set_xlabel('Time')

    axes[1,1].plot(times, cost, marker='o', color='tab:red')
    axes[1,1].set_title('Total Infrastructure Cost')
    axes[1,1].set_xlabel('Time')

    plt.tight_layout()
    fig.suptitle('Simulation Metrics', y=1.02)
    plt.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    return out_path
