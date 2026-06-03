class FIFOScheduler:
    # =========================
    # FIFO SCHEDULING
    # =========================
    def schedule(self, job_queue, workers):
        for worker in workers:
            if job_queue.is_empty():
                return
            job = job_queue.peek()
            if worker.can_run(job):
                job_queue.pop_job()
                worker.assign_job(job)
                print(
                    f"Assigned Job {job.job_id} "
                    f"to Worker {worker.node_id}"
                )