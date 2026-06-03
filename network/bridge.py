import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cluster.job import job as Job
from cluster.queue import JobQueue
from cluster.runtime import build_default_workers, build_scheduler


def create_job(job_json):
    return Job(
        job_json["job_id"],
        job_json["cpu_required"],
        job_json["memory_required"],
        job_json["runtime"],
        job_json.get("priority", 1),
    )


def submit_job(job_json, job_queue, scheduler, workers):
    job = create_job(job_json)
    job_queue.add_job(job)
    scheduler.schedule(job_queue, workers)

    assigned_worker = None
    for worker in workers:
        if job in worker.running_jobs:
            assigned_worker = worker.node_id
            break

    queued = job in job_queue.queue
    return {
        "status": "accepted",
        "job_id": job.job_id,
        "scheduler": scheduler.__class__.__name__,
        "assigned_worker": assigned_worker,
        "queued": queued,
    }