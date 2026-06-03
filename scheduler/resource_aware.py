class ResourceAwareScheduler:
    def schedule(self, job_queue, workers):
        # Resource-aware idea:
        # pick the worker that can run the job and wastes the least resources.
        if job_queue.is_empty():
            return

        if not workers:
            return

        while not job_queue.is_empty():
            job = job_queue.peek()
            if job is None:
                break

            best_worker = None
            best_score = None

            for worker in workers:
                if worker.can_run(job):
                    cpu_left = worker.cpu_free - job.cpu_required
                    memory_left = worker.memory_free - job.memory_required
                    score = cpu_left + memory_left

                    if best_score is None or score < best_score:
                        best_score = score
                        best_worker = worker

            if best_worker is None:
                # no worker can run the head job right now
                break

            job_queue.pop_job()
            best_worker.assign_job(job)
            print(
                f"Assigned Job {job.job_id} "
                f"to Worker {best_worker.node_id}"
            )