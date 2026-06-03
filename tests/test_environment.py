import unittest

from cluster.job import job as Job
from cluster.queue import JobQueue
from cluster.worker import WorkerNode
from rl.environment import ClusterEnv


class DummySimulator:
    def __init__(self):
        self.seed_value = None
        self.reset_called = False

    def reset(self):
        self.reset_called = True

    def seed(self, value):
        self.seed_value = value


class ClusterEnvTests(unittest.TestCase):
    def make_env(self, runtime=2, **kwargs):
        workers = [
            WorkerNode(node_id=1, cpu_total=4, memory_total=8, cost=1.0),
            WorkerNode(node_id=2, cpu_total=4, memory_total=8, cost=1.2),
            WorkerNode(node_id=3, cpu_total=8, memory_total=16, cost=2.0),
        ]
        queue = JobQueue()
        queue.add_job(Job(1001, cpu_required=1, memory_required=1, runtime=runtime))
        sim = DummySimulator()
        env = ClusterEnv(workers, queue, sim, **kwargs)
        return env, sim

    def test_reset_returns_obs_info_and_resets_step_count(self):
        env, sim = self.make_env()
        env.step_count = 7

        obs, info = env.reset(seed=123)

        self.assertTrue(sim.reset_called)
        self.assertEqual(sim.seed_value, 123)
        self.assertEqual(env.step_count, 0)
        self.assertEqual(info, {})
        self.assertEqual(obs.shape, env.observation_space.shape)

    def test_step_assigns_job_and_returns_reward(self):
        env, _ = self.make_env(runtime=2)
        env.reset(seed=1)

        obs, reward, terminated, truncated, info = env.step(0)

        self.assertEqual(obs.shape, env.observation_space.shape)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["assigned_worker"], 1)
        expected_reward = (
            env.assignment_reward
            - info["reward_breakdown"]["cost_penalty"]
            - info["reward_breakdown"]["queue_backlog_penalty"]
            - info["reward_breakdown"]["idle_worker_penalty"]
            - info["reward_breakdown"]["no_op_queue_penalty"]
            - env.step_penalty
        )
        self.assertAlmostEqual(reward, expected_reward, places=6)

    def test_step_completion_reward_applies(self):
        env, _ = self.make_env(runtime=1)
        env.reset(seed=1)

        _, reward, _, _, info = env.step(0)

        self.assertEqual(info["completed_jobs"], [1001])
        expected_reward = (
            env.assignment_reward
            + env.completion_reward
            - info["reward_breakdown"]["cost_penalty"]
            - info["reward_breakdown"]["queue_backlog_penalty"]
            - info["reward_breakdown"]["idle_worker_penalty"]
            - info["reward_breakdown"]["no_op_queue_penalty"]
            - env.step_penalty
        )
        self.assertAlmostEqual(reward, expected_reward, places=6)

    def test_noop_action_only_step_penalty(self):
        env, _ = self.make_env(runtime=3)
        env.reset(seed=1)

        _, reward, _, _, info = env.step(env.num_workers)

        self.assertIsNone(info["assigned_worker"])
        expected_reward = (
            - info["reward_breakdown"]["queue_backlog_penalty"]
            - info["reward_breakdown"]["idle_worker_penalty"]
            - info["reward_breakdown"]["no_op_queue_penalty"]
            - env.step_penalty
        )
        self.assertAlmostEqual(reward, expected_reward, places=6)

    def test_cost_penalty_reduces_reward(self):
        env, _ = self.make_env(runtime=2, cost_penalty_weight=0.5)
        env.reset(seed=1)

        _, reward, _, _, info = env.step(0)

        self.assertEqual(info["assigned_worker"], 1)
        self.assertAlmostEqual(info["reward_breakdown"]["cost_penalty"], 0.5, places=6)
        expected_reward = (
            env.assignment_reward
            - info["reward_breakdown"]["cost_penalty"]
            - info["reward_breakdown"]["queue_backlog_penalty"]
            - info["reward_breakdown"]["idle_worker_penalty"]
            - info["reward_breakdown"]["no_op_queue_penalty"]
            - env.step_penalty
        )
        self.assertAlmostEqual(reward, expected_reward, places=6)

    def test_noop_with_waiting_job_is_penalized(self):
        env, _ = self.make_env(runtime=3)
        env.reset(seed=1)

        _, _, _, _, info = env.step(env.num_workers)

        self.assertGreater(info["reward_breakdown"]["queue_backlog_penalty"], 0.0)
        self.assertGreater(info["reward_breakdown"]["idle_worker_penalty"], 0.0)
        self.assertGreater(info["reward_breakdown"]["no_op_queue_penalty"], 0.0)


if __name__ == "__main__":
    unittest.main()
