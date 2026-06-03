import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import List, Optional, Tuple


class ClusterEnv(gym.Env):
    """Gym environment wrapper for the cluster simulator.

    Observations: [queue_size, job_cpu, job_mem, (for each worker: cpu_free, mem_free, cost)]
    Actions: Discrete(num_workers + 1) where the last action is NO-OP.
    """

    def __init__(
        self,
        workers: List[object],
        queue: object,
        simulator: object,
        max_queue_size: int = 100,
        assignment_reward: float = 2.0,
        completion_reward: float = 5.0,
        failed_assignment_penalty: float = 0.1,
        step_penalty: float = 0.001,
        cost_penalty_weight: float = 0.0,
        queue_backlog_penalty_weight: float = 0.02,
        idle_worker_penalty_weight: float = 0.05,
        no_op_penalty: float = 0.05,
        # normalization ranges (used to scale observations to ~[0,1])
        max_job_cpu: float = 4.0,
        max_job_mem: float = 8.0,
        max_worker_cpu: float = 4.0,
        max_worker_mem: float = 8.0,
        max_cost: float = 1.0,
    ) -> None:
        super().__init__()
        self.workers = list(workers)
        self.num_workers = len(self.workers)
        # queue may be an instance or a factory (callable) that returns a JobQueue
        self._queue_factory = queue if callable(queue) else None
        self.queue = None if callable(queue) else queue
        self.simulator = simulator
        self.max_queue_size = max_queue_size
        self.assignment_reward = assignment_reward
        self.completion_reward = completion_reward
        self.failed_assignment_penalty = failed_assignment_penalty
        self.step_penalty = step_penalty
        self.cost_penalty_weight = cost_penalty_weight
        self.queue_backlog_penalty_weight = queue_backlog_penalty_weight
        self.idle_worker_penalty_weight = idle_worker_penalty_weight
        self.no_op_penalty = no_op_penalty

        # Action: choose worker index [0..num_workers-1] or num_workers == NO-OP
        self.action_space = spaces.Discrete(self.num_workers + 1)

        # Observation vector length
        # 1 for queue size, 2 for job fields (cpu, memory), 3 per worker
        obs_len = 1 + 2 + 3 * self.num_workers
        # Use a large high bound; values should be normalized by agent if needed
        high = np.full((obs_len,), 1e6, dtype=np.float32)
        low = np.zeros((obs_len,), dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # runtime state
        self.current_time = 0
        self.completed_jobs = []
        # runtime control
        self.max_steps = 200        # episode horizon (tunable)
        self.step_count = 0
        # deterministic RNG for environment-level randomness
        self._rng = np.random.default_rng()  # will be reseeded in reset(seed=...)

        # normalization params
        self.max_job_cpu = float(max_job_cpu)
        self.max_job_mem = float(max_job_mem)
        self.max_worker_cpu = float(max_worker_cpu)
        self.max_worker_mem = float(max_worker_mem)
        self.max_cost = float(max_cost)

    def _queue_size(self) -> int:
        try:
            return int(self.queue.queue_size())
        except Exception:
            return int(getattr(self.queue, "size", lambda: 0)())

    def _queued_jobs(self) -> List[object]:
        return list(getattr(self.queue, "queue", []))

    def _idle_worker_count(self) -> int:
        return sum(1 for worker in self.workers if len(getattr(worker, "running_jobs", [])) == 0)

    def _ensure_queue_arrival_times(self) -> None:
        for job in self._queued_jobs():
            if not hasattr(job, "arrival_time"):
                setattr(job, "arrival_time", self.current_time)

    def _get_observation(self) -> np.ndarray:
        # queue size (use queue.queue_size() for this project's API)
        q_size = self._queue_size()

        job = None
        try:
            job = self.queue.peek()
        except Exception:
            job = None

        # job fields
        job_cpu = float(job.cpu_required) if job is not None else 0.0
        job_mem = float(job.memory_required) if job is not None else 0.0

        # normalize job fields
        job_cpu_norm = job_cpu / max(1.0, self.max_job_cpu)
        job_mem_norm = job_mem / max(1.0, self.max_job_mem)
        obs: List[float] = [float(q_size) / max(1.0, self.max_queue_size), job_cpu_norm, job_mem_norm]

        # worker fields
        for w in self.workers:
            # prefer accessor method when available
            if hasattr(w, "available_resources"):
                res = w.available_resources()
                cpu_free = float(res.get("cpu_free", 0.0))
                mem_free = float(res.get("memory_free", 0.0))
            else:
                cpu_free = float(getattr(w, "cpu_free", 0.0))
                mem_free = float(getattr(w, "memory_free", 0.0))
            cost = float(getattr(w, "cost", 0.0))
            # normalize worker fields
            cpu_free_norm = cpu_free / max(1.0, self.max_worker_cpu)
            mem_free_norm = mem_free / max(1.0, self.max_worker_mem)
            cost_norm = cost / max(1.0, self.max_cost)
            obs.extend([cpu_free_norm, mem_free_norm, cost_norm])

        arr = np.array(obs, dtype=np.float32)
        # clip to observation space bounds
        arr = np.clip(arr, self.observation_space.low, self.observation_space.high)
        return arr

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.seed(seed)
        # reset simulator if provided
        try:
            if hasattr(self.simulator, "reset"):
                self.simulator.reset()
        except Exception:
            pass

        # (re)build queue each episode if a factory was provided
        if self._queue_factory is not None:
            try:
                # try to call factory with seed when supported
                self.queue = self._queue_factory(seed) if seed is not None else self._queue_factory()
            except TypeError:
                self.queue = self._queue_factory()

        self.current_time = 0
        self.completed_jobs = []
        self.step_count = 0
        self._ensure_queue_arrival_times()
        obs = self._get_observation()
        return obs, {}

    def seed(self, seed: Optional[int] = None):
        if seed is None:
            seed = np.random.SeedSequence().entropy
        self._rng = np.random.default_rng(seed)
        # forward seed to simulator if available
        try:
            if hasattr(self.simulator, "seed"):
                self.simulator.seed(int(seed))
        except Exception:
            pass
        return [int(seed)]

    def step(self, action: int):
        # validate action
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        reward = 0.0
        info = {}
        assigned_worker = None
        assigned_worker_cost = 0.0
        chose_no_op = action == self.num_workers

        # Attempt to assign head-of-queue job (if any) to chosen worker
        if action < self.num_workers:
            worker = self.workers[action]
            job = self.queue.peek()
            if job is not None:
                # if job has no explicit arrival time, set it now
                if not hasattr(job, "arrival_time"):
                    setattr(job, "arrival_time", self.current_time)
                # set job start time for metrics
                setattr(job, "start_time", getattr(job, "start_time", self.current_time))
                success = False
                try:
                    # Pop and try to assign; pop_job() returns the job object
                    candidate = self.queue.pop_job()
                    if candidate is not None and worker.can_run(candidate):
                        worker.assign_job(candidate)
                        success = True
                        assigned_worker = worker.node_id
                        assigned_worker_cost = float(getattr(worker, "cost", 0.0))
                    else:
                        # if assignment fails, put job back at head (simple fallback)
                        # queue.add_job places at tail; re-insert at head not available,
                        # so we append back to head by prepending (if queue API allows).
                        # Simple approach: push back to queue
                        if candidate is not None:
                            self.queue.add_job(candidate)
                except Exception:
                    success = False

                if success:
                    reward += self.assignment_reward
                else:
                    reward -= self.failed_assignment_penalty
        else:
            # NO-OP action chosen
            pass

        # Advance time by one step: update all workers and collect completions
        completed_jobs = []
        for w in self.workers:
            try:
                completed = w.update()  # expects update() returns list of completed jobs
                if completed:
                    completed_jobs.extend(completed)
            except Exception:
                # fallback: if update not available, ignore
                pass

        # reward for completions (encourages throughput)
        completion_reward = self.completion_reward * len(completed_jobs)
        reward += completion_reward

        # penalize expensive worker choices to encourage cost-aware policies
        cost_penalty = self.cost_penalty_weight * assigned_worker_cost
        reward -= cost_penalty

        q_size = self._queue_size()
        idle_workers = self._idle_worker_count()
        queue_backlog_penalty = self.queue_backlog_penalty_weight * q_size
        idle_worker_penalty = self.idle_worker_penalty_weight * idle_workers if q_size > 0 else 0.0
        no_op_queue_penalty = self.no_op_penalty if chose_no_op and q_size > 0 else 0.0

        # Penalize policies that leave work waiting or capacity unused.
        reward -= queue_backlog_penalty
        reward -= idle_worker_penalty
        reward -= no_op_queue_penalty

        # small time penalty to encourage progress
        reward -= self.step_penalty

        # advance internal time counters
        self.current_time += 1
        self.step_count += 1

        # termination / truncation logic
        terminated = False
        truncated = False
        if self.step_count >= self.max_steps:
            truncated = True
        else:
            # early termination: if queue empty and all workers idle, finish episode
            workers_idle = all(len(getattr(w, "running_jobs", [])) == 0 for w in self.workers)
            if q_size == 0 and workers_idle:
                terminated = True

        # build observation and info
        obs = self._get_observation()
        info["assigned_worker"] = assigned_worker
        info["completed_jobs"] = [getattr(j, "job_id", None) for j in completed_jobs]
        info["queue_size"] = q_size
        info["reward_breakdown"] = {
            "assignment_reward": self.assignment_reward if assigned_worker is not None else 0.0,
            "completion_reward": completion_reward,
            "cost_penalty": cost_penalty,
            "queue_backlog_penalty": queue_backlog_penalty,
            "idle_worker_penalty": idle_worker_penalty,
            "no_op_queue_penalty": no_op_queue_penalty,
            "step_penalty": self.step_penalty,
        }

        return obs, float(reward), terminated, truncated, info
