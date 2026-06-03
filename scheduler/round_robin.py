class RoundRobinScheduler:
    def __init__(self):
        self.current_worker_index = 0
    def schedule(self, job_queue, workers):
        # Start from `current_worker_index` and try to place the first job
        # If placed, advance `current_worker_index` to the next worker
        # Repeat for next job while jobs remain and at least one worker can accept
        # nothing to do
        if job_queue.is_empty():
            return
        num_of_workers = len(workers)
        if num_of_workers == 0:
            return

        # Keep assigning jobs until the queue is empty or no worker can accept the
        # current head-of-queue job (prevents infinite loops when jobs require
        # more resources than any worker has available).
        while not job_queue.is_empty():
            job = job_queue.peek()
            if job is None:
                break
            placed = False
            # try each worker once, starting from current index
            for i in range(num_of_workers):
                idx = (self.current_worker_index + i) % num_of_workers
                worker = workers[idx]
                if worker.can_run(job):
                    job_queue.pop_job()
                    worker.assign_job(job)
                    print(
                        f"Assigned Job {job.job_id} "
                        f"to Worker {worker.node_id}"
                    )
                    # next scheduling round will start from the worker after the one we used
                    self.current_worker_index = (idx + 1) % num_of_workers
                    placed = True
                    break

            # if no worker could accept the job, stop trying to avoid busy-loop
            if not placed:
                break