class WorkerNode:
    def __init__(self, node_id, cpu_total, cpu_free=None, memory_total=0, memory_free=None, cost=0.0):
        self.node_id = node_id
        self.cpu_total = cpu_total
        self.cpu_free = cpu_total if cpu_free is None else cpu_free
        self.memory_total = memory_total
        self.memory_free = memory_total if memory_free is None else memory_free
        self.cost = cost
        self.running_jobs = []
    def can_run(self, job):
        return (
            self.cpu_free >= job.cpu_required and
            self.memory_free >= job.memory_required
        )
    def assign_job(self, job):
        # if the job cant run terminate it
        if not self.can_run(job):
            return False
        # reduce cpu_free
        self.cpu_free -= job.cpu_required
        # reduce memory free
        self.memory_free -= job.memory_required
        # append to running jobs and change the status
        self.running_jobs.append(job)
        job.status = "running"
        # return True
        return True
    
    def update(self):
        # detect changes
        completed_job = []
        for job in self.running_jobs:
            job.run_step()
            if job.is_complete():
                completed_job.append(job)
        # remove jobs and restore resources
        for job in completed_job:
            self.cpu_free += job.cpu_required
            self.memory_free += job.memory_required
            self.running_jobs.remove(job)
            job.status = "completed"
        return completed_job
    def utilization(self):
        used_cpu = self.cpu_total - self.cpu_free
        return used_cpu / self.cpu_total
    def available_resources(self):
        return {
            "cpu_free": self.cpu_free,
            "memory_free": self.memory_free
        }
    def __repr__(self):
        return (
            f"WorkerNode("
            f"id={self.node_id}, "
            f"cpu_free={self.cpu_free}, "
            f"memory_free={self.memory_free}, "
            f"running_jobs={len(self.running_jobs)}"
            f")"
        )