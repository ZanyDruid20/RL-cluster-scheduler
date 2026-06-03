class JobQueue:
    def __init__(self, queue=None):
        self.queue = [] if queue is None else list(queue)

    def add_job(self, job):
        self.queue.append(job)

    def pop_job(self):
        if not self.queue:
            return None
        return self.queue.pop(0)

    def peek(self):
        if not self.queue:
            return None
        return self.queue[0]

    def is_empty(self):
        return len(self.queue) == 0

    def queue_size(self):
        return len(self.queue)
