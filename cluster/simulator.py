import random
from cluster.job import job as Job

class ClusterSimulator:

    def __init__(self, workers, job_queue, scheduler, scheduler_two=None, metrics_tracker=None):
        self.workers = workers
        self.job_queue = job_queue
        self.current_time = 0
        self.completed_jobs = []
        self.scheduler = scheduler
        self.scheduler_two = scheduler_two
        # Accept an optional metrics tracker (duck-typed)
        self.metrics = metrics_tracker
    # =========================
    # GENERATE RANDOM JOBS
    # =========================
    def generate_jobs(self):
        number_of_jobs = random.randint(1, 3)
        for _ in range(number_of_jobs):
            job_id = random.randint(1000, 9999)
            cpu_required = random.randint(1, 4)
            memory_required = random.randint(1, 8)
            runtime = random.randint(1, 5)
            priority = random.randint(1, 3)
            generated_job = Job(
                job_id,
                cpu_required,
                memory_required,
                runtime,
                priority
            )
            self.job_queue.add_job(generated_job)
            print(f"Generated {generated_job}")
    # =========================
    # UPDATE ALL WORKERS
    # =========================

    def update_workers(self):
        for worker in self.workers:
            completed_jobs = worker.update()
            for job in completed_jobs:
                self.completed_jobs.append(job)
                print(
                    f"Completed Job {job.job_id} "
                    f"on Worker {worker.node_id}"
                )
                # record completion to metrics if provided
                if self.metrics is not None:
                    try:
                        self.metrics.record_job_completion(job, current_time=self.current_time)
                    except Exception:
                        pass

    def print_cluster_state(self):
        print("\n=== CLUSTER STATE ===")
        print(f"Time Step: {self.current_time}")
        print(f"Queue Size: {self.job_queue.queue_size()}")
        print(f"Completed Jobs: {len(self.completed_jobs)}")
        for worker in self.workers:
            print(worker)

    def _get_scheduler_for_step(self):
        if self.scheduler_two is None:
            return self.scheduler

        if self.current_time % 2 == 0:
            return self.scheduler

        return self.scheduler_two

    def _schedule_name(self, scheduler):
        return scheduler.__class__.__name__
    # =========================
    # SINGLE TIMESTEP
    # =========================
    def step(self):
        print("\n========================")
        self.generate_jobs()
        chosen = self._get_scheduler_for_step()
        print(f"Using scheduler: {self._schedule_name(chosen)}")

        if hasattr(chosen, 'schedule'):
            chosen.schedule(self.job_queue, self.workers)
        elif hasattr(chosen, 'schedule_jobs'):
            chosen.schedule_jobs(self.job_queue, self.workers)
        else:
            raise AttributeError("Chosen scheduler has no 'schedule' method")
        self.update_workers()

        # sample worker utilization and accumulate cost for this timestep
        if self.metrics is not None:
            try:
                self.metrics.record_worker_utilization(self.workers)
                self.metrics.accumulate_cluster_cost(self.workers, elapsed_time=1)
                # snapshot current metrics for plotting/export
                self.metrics.snapshot(self.current_time + 1, self.workers)
            except Exception:
                pass
        self.print_cluster_state()
        self.current_time += 1
    # =========================
    # RUN SIMULATION
    # =========================
    def run(self, timesteps):
        for _ in range(timesteps):
            self.step()

        # at the end, if metrics present, print a report
        if self.metrics is not None:
            try:
                self.metrics.print_metrics(current_time=self.current_time, workers=self.workers)
            except Exception:
                pass