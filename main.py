from cluster.queue import JobQueue
from cluster.simulator import ClusterSimulator
from metrics.metrics import MetricsTracker
from metrics.plot import plot_history
from cluster.runtime import build_default_workers, choose_schedulers_interactive


def main():
    workers = build_default_workers()
    job_queue = JobQueue()
    import sys

    # get schedulers from CLI or interactively
    argv_choice = sys.argv[1] if len(sys.argv) > 1 else None
    chosen = choose_schedulers_interactive(argv_choice)

    selected_names = ", ".join(type(scheduler).__name__ for scheduler in chosen)
    print(f"Selected scheduler(s): {selected_names}")

    # create a metrics tracker and pass it to the simulator
    tracker = MetricsTracker()

    # pass one or two schedulers to the simulator (extra ones ignored)
    if len(chosen) == 1:
        simulator = ClusterSimulator(workers, job_queue, chosen[0], metrics_tracker=tracker)
    else:
        simulator = ClusterSimulator(workers, job_queue, chosen[0], chosen[1], metrics_tracker=tracker)

    simulator.run(8)

    # export and plot
    try:
        tracker.export_report('metrics_report.csv')
    except Exception:
        pass

    try:
        out = plot_history(tracker, out_path='metrics_plot.png')
        print(f"Saved plot to {out}")
    except Exception as e:
        print(f"Could not generate plot: {e}")


if __name__ == "__main__":
    main()