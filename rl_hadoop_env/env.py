
"""
env.py — RL Hadoop/Spark Scheduler Environment
================================================
Key improvements over v1:
  - Slowdown-based reward (industry-standard scheduling metric)
  - Shaped reward: continuous gradient even when no jobs complete
  - Correct priority reward: completed job priority, not running jobs
  - Per-episode EMA normalization reset: stable across episodes
  - Richer 12-dim observation including memory pressure & throughput rate
  - Curriculum-friendly: episode length configurable
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random

from rl_hadoop_env.job import Job
from rl_hadoop_env.scheduler import Scheduler


class HadoopEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(self, max_steps: int = 200, initial_jobs: int = 10):

        super().__init__()

        self.max_steps = max_steps
        self.initial_jobs = initial_jobs

        # ── Internal state ─────────────────────────────────────────────
        self.scheduler = Scheduler()
        self.job_queue = []
        self.job_counter = 0
        self.current_step = 0
        self.jobs_completed = 0

        # Delta tracking
        self._prev_cpu_util = 0.0
        self._prev_queue_len = 0

        # Running reward normalization (EMA)
        self._rew_mean = 0.0
        self._rew_var = 1.0
        self._rew_alpha = 0.005   # slow EMA → stable across episode

        # Episode-level priority completion tracking
        self._completed_priorities = []

        # ── Action space ───────────────────────────────────────────────
        # [priority_weight ∈ [-1,1], duration_weight ∈ [-1,1]]
        # Positive priority_weight → prefer high-priority jobs
        # Negative duration_weight → prefer short jobs (SJF)
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # ── Observation space (12-dim, all normalised [0, 1]) ──────────
        self.observation_space = spaces.Box(
            low=np.zeros(12, dtype=np.float32),
            high=np.ones(12, dtype=np.float32),
            dtype=np.float32,
        )

        self._init_queue()

    # ── Helpers ────────────────────────────────────────────────────────

    def _init_queue(self):
        for _ in range(self.initial_jobs):
            job = Job(self.job_counter)
            job.arrival_step = self.current_step
            self.job_queue.append(job)
            self.job_counter += 1

    def _generate_jobs(self):
        """Variable arrival rate — spike occasionally to stress-test agent."""

        if random.random() < 0.1:  # 10% chance of a burst
            n = random.randint(5, 10)
        else:
            n = random.randint(0, 2)

        for _ in range(n):
            job = Job(self.job_counter)
            job.arrival_step = self.current_step
            self.job_queue.append(job)
            self.job_counter += 1

    # ── State ──────────────────────────────────────────────────────────

    def get_state(self) -> np.ndarray:

        q = self.job_queue
        sc = self.scheduler

        queue_len = len(q)
        running_jobs = len(sc.running_jobs)

        avg_waiting = float(np.mean([j.waiting_time for j in q])) if q else 0.0
        avg_duration = float(np.mean([j.duration for j in q])) if q else 0.0
        avg_priority = float(np.mean([j.priority for j in q])) if q else 0.0

        cpu_util = sc.cpu_utilization
        mem_util = sc.memory_utilization
        free_cpu = sc.available_cpu

        starvation_ratio = (
            sum(1 for j in q if j.waiting_time > 10) / max(queue_len, 1)
        )

        scheduling_pressure = min(queue_len / max(sc.total_cpu, 1), 1.0)

        avg_slowdown = sc.avg_slowdown

        throughput_rate = (
            self.jobs_completed / max(self.current_step, 1)
        )

        state = np.array([
            min(queue_len / 100.0, 1.0),
            min(running_jobs / 64.0, 1.0),
            min(avg_waiting / 100.0, 1.0),
            min(avg_duration / 50.0, 1.0),
            avg_priority / 10.0,
            np.clip(cpu_util, 0.0, 1.0),
            np.clip(mem_util, 0.0, 1.0),
            free_cpu / sc.total_cpu,
            starvation_ratio,
            scheduling_pressure,
            min(avg_slowdown / 10.0, 1.0),
            min(throughput_rate, 1.0),
        ], dtype=np.float32)

        return state

    # ── Reward ─────────────────────────────────────────────────────────

    def _compute_reward(
        self,
        completed_jobs: list,
        scheduled_jobs: int,
        cpu_util: float,
        avg_waiting: float,
    ) -> tuple[float, dict]:

        # ── 1. THROUGHPUT — weighted by priority & penalised by slowdown
        throughput_reward = 0.0

        for job in completed_jobs:
            priority_factor = job.priority / 10.0
            slowdown_factor = 1.0 / max(job.slowdown(), 1.0)

            throughput_reward += (
                15.0 * priority_factor * slowdown_factor
            )

        # ── 2. SCHEDULING BONUS
        scheduling_bonus = scheduled_jobs * 2.0

        # ── 3. CPU UTILIZATION
        if cpu_util > 0.9:
            utilization_reward = 12.0 - (cpu_util - 0.9) * 20.0

        elif cpu_util >= 0.7:
            utilization_reward = 12.0 * cpu_util

        else:
            utilization_reward = (
                12.0 * cpu_util
                - 6.0 * (0.7 - cpu_util)
            )

        # ── 4. DELTA CPU
        delta_cpu = cpu_util - self._prev_cpu_util
        delta_cpu_reward = delta_cpu * 8.0

        # ── 5. QUEUE MANAGEMENT
        current_q = len(self.job_queue)

        queue_penalty = current_q * 0.3

        delta_queue = self._prev_queue_len - current_q

        queue_delta_bonus = delta_queue * 0.8

        # ── 6. WAITING TIME
        if avg_waiting < 5:
            waiting_penalty = avg_waiting * 0.1

        elif avg_waiting < 15:
            waiting_penalty = (
                0.5 + (avg_waiting - 5) * 0.3
            )

        else:
            waiting_penalty = (
                3.5 + (avg_waiting - 15) * 0.6
            )

        # ── 7. STARVATION
        starvation_count = sum(
            1 for j in self.job_queue if j.waiting_time > 20
        )

        starvation_penalty = min(
            starvation_count * 2.5,
            25.0
        )

        # ── 8. IDLE PENALTY
        idle_penalty = (1.0 - cpu_util) * 2.0

        # ── COMBINE
        reward = (
            throughput_reward
            + scheduling_bonus
            + utilization_reward
            + delta_cpu_reward
            + queue_delta_bonus
            - queue_penalty
            - waiting_penalty
            - starvation_penalty
            - idle_penalty
        )

        # ── RUNNING EMA NORMALIZATION
        self._rew_mean = (
            (1 - self._rew_alpha) * self._rew_mean
            + self._rew_alpha * reward
        )

        self._rew_var = (
            (1 - self._rew_alpha) * self._rew_var
            + self._rew_alpha * (reward - self._rew_mean) ** 2
        )

        rew_std = max(float(np.sqrt(self._rew_var)), 1e-6)

        normalized = float(
            np.clip(
                (reward - self._rew_mean) / rew_std,
                -5.0,
                5.0
            )
        )

        breakdown = {
            "raw_reward": reward,
            "throughput_reward": throughput_reward,
            "scheduling_bonus": scheduling_bonus,
            "utilization_reward": utilization_reward,
            "delta_cpu_reward": delta_cpu_reward,
            "queue_delta_bonus": queue_delta_bonus,
            "queue_penalty": queue_penalty,
            "waiting_penalty": waiting_penalty,
            "starvation_penalty": starvation_penalty,
            "idle_penalty": idle_penalty,
        }

        return normalized, breakdown

    # ── Gym interface ──────────────────────────────────────────────────

    def step(self, action):

        self.current_step += 1

        # Snapshot before changes
        self._prev_queue_len = len(self.job_queue)
        self._prev_cpu_util = self.scheduler.cpu_utilization

        # New arrivals
        self._generate_jobs()

        # Agent's scheduling weights
        priority_weight = float(action[0])
        duration_weight = float(action[1])

        # Sort queue
        self.job_queue.sort(
            key=lambda j: (
                priority_weight * j.priority
                - duration_weight * j.duration
                + 0.4 * j.waiting_time
            ),
            reverse=True,
        )

        # Greedy dispatch
        scheduled_jobs = 0

        for job in self.job_queue[:]:

            if self.scheduler.can_schedule(job):

                self.scheduler.schedule_job(job)

                self.job_queue.remove(job)

                scheduled_jobs += 1

        # Advance simulation
        completed_jobs = self.scheduler.step()

        completed_count = len(completed_jobs)

        self.jobs_completed += completed_count

        # Age queued jobs
        for job in self.job_queue:
            job.waiting_time += 1

        # Post-step metrics
        cpu_util = self.scheduler.cpu_utilization

        avg_waiting = (
            float(np.mean([j.waiting_time for j in self.job_queue]))
            if self.job_queue else 0.0
        )

        reward, breakdown = self._compute_reward(
            completed_jobs=completed_jobs,
            scheduled_jobs=scheduled_jobs,
            cpu_util=cpu_util,
            avg_waiting=avg_waiting,
        )

        terminated = self.current_step >= self.max_steps

        truncated = False

        info = {
            "jobs_completed": self.jobs_completed,
            "queue_length": len(self.job_queue),
            "avg_waiting_time": avg_waiting,
            "cpu_utilization": cpu_util,
            "mem_utilization": self.scheduler.memory_utilization,
            "avg_slowdown": self.scheduler.avg_slowdown,
            **breakdown,
        }

        return (
            self.get_state(),
            reward,
            terminated,
            truncated,
            info,
        )

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.scheduler = Scheduler()

        self.job_queue = []

        self.job_counter = 0

        self.current_step = 0

        self.jobs_completed = 0

        self._prev_cpu_util = 0.0

        self._prev_queue_len = 0

        self._completed_priorities = []

        # EMA intentionally NOT reset across episodes
        # so normalization improves over long training

        self._init_queue()

        return self.get_state(), {}
