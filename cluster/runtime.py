from cluster.worker import WorkerNode
from scheduler.fifo import FIFOScheduler
from scheduler.resource_aware import ResourceAwareScheduler
from scheduler.round_robin import RoundRobinScheduler


AVAILABLE_SCHEDULERS = {
    "1": ("FIFO", FIFOScheduler),
    "fifo": ("FIFO", FIFOScheduler),
    "2": ("RoundRobin", RoundRobinScheduler),
    "roundrobin": ("RoundRobin", RoundRobinScheduler),
    "round_robin": ("RoundRobin", RoundRobinScheduler),
    "3": ("ResourceAware", ResourceAwareScheduler),
    "resourceaware": ("ResourceAware", ResourceAwareScheduler),
    "resource_aware": ("ResourceAware", ResourceAwareScheduler),
}


def build_default_workers():
    return [
        WorkerNode(node_id=1, cpu_total=8, memory_total=16, cost=1.0),
        WorkerNode(node_id=2, cpu_total=8, memory_total=16, cost=1.2),
        WorkerNode(node_id=3, cpu_total=16, memory_total=32, cost=2.0),
    ]


def build_scheduler(name):
    scheduler_name = (name or "fifo").strip().lower()
    scheduler_class = AVAILABLE_SCHEDULERS.get(scheduler_name, AVAILABLE_SCHEDULERS["fifo"])[1]
    return scheduler_class()


def choose_schedulers_interactive(argv_choice=None):
    """Prompt the user to choose schedulers. Returns a list of scheduler instances."""
    if argv_choice:
        raw = argv_choice
    else:
        print("Choose scheduler(s) to run: ")
        print("  1) FIFO")
        print("  2) RoundRobin")
        print("  3) ResourceAware")
        print(
            "You can enter a single choice (e.g. '1' or 'fifo'), multiple "
            "separated by spaces or commas (e.g. '1 2' or 'fifo,roundrobin'), "
            "or 'both' to alternate."
        )
        raw = input("Enter choice: ").strip()

    if not raw:
        return [FIFOScheduler()]

    raw_l = raw.strip().lower()
    if raw_l in ("both", "all"):
        return [FIFOScheduler(), RoundRobinScheduler()]

    parts = [p.strip().lower() for p in raw.replace(",", " ").split() if p.strip()]
    chosen = []
    for part in parts:
        if part in AVAILABLE_SCHEDULERS:
            scheduler_class = AVAILABLE_SCHEDULERS[part][1]
            instance = scheduler_class()
            if all(type(instance) is not type(existing) for existing in chosen):
                chosen.append(instance)

    if not chosen:
        print("No valid scheduler selected; defaulting to FIFO.")
        return [FIFOScheduler()]

    return chosen