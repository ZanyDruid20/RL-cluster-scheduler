class job:
    def __init__(self, job_id, cpu_required, memory_required, runtime, priority=1):
        self.job_id = job_id
        self.cpu_required = cpu_required
        self.memory_required = memory_required
        self.remaining_time = runtime
        self.priority = priority
        self.status = "status"

    # simulate the runtime step
    def run_step(self):
        self.remaining_time -= 1
    
    # check if the time is complete after the job is finished
    def is_complete(self):
        return self.remaining_time <= 0
    # debugging function
    def __repr__(self):
        return f"Job({self.job_id})"
    
