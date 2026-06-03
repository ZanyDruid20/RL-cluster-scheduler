"""Quick smoke run for ClusterEnv.

Run:
    python rl/smoke_env.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cluster.job import job as Job
from cluster.queue import JobQueue
from cluster.worker import WorkerNode
from rl.environment import ClusterEnv


class DummySimulator:
    def reset(self):
        return None

    def seed(self, _):
        return None


def main():
    workers = [
        WorkerNode(node_id=1, cpu_total=4, memory_total=8, cost=1.0),
        WorkerNode(node_id=2, cpu_total=4, memory_total=8, cost=1.2),
        WorkerNode(node_id=3, cpu_total=8, memory_total=16, cost=2.0),
    ]
    queue = JobQueue()
    queue.add_job(Job(1001, cpu_required=1, memory_required=1, runtime=2))
    queue.add_job(Job(1002, cpu_required=2, memory_required=1, runtime=1))

    env = ClusterEnv(workers, queue, DummySimulator())
    obs, _ = env.reset(seed=42)
    print("reset obs shape:", obs.shape)

    actions = [0, 1, env.num_workers, 2]
    for i, action in enumerate(actions, start=1):
        obs, reward, terminated, truncated, info = env.step(action)
        print(
            f"step={i} action={action} reward={reward:.3f} "
            f"queue={info.get('queue_size')} assigned={info.get('assigned_worker')} "
            f"completed={info.get('completed_jobs')} term={terminated} trunc={truncated}"
        )


if __name__ == "__main__":
    main()
