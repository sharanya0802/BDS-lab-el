import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random

from rl_hadoop_env.job import Job
from rl_hadoop_env.scheduler import Scheduler


class HadoopEnv(gym.Env):

    def __init__(self):

        super(HadoopEnv, self).__init__()

        self.scheduler = Scheduler()

        self.max_steps = 100

        self.current_step = 0

        self.job_counter = 0

        self.jobs_completed = 0

        self.total_waiting_time = 0

        self.total_reward = 0

        self.job_queue = []

        # Exponential moving averages for reward normalization
        self._rew_mean = 0.0
        self._rew_var = 1.0
        self._rew_alpha = 0.01  # EMA smoothing factor

        # Track previous state for delta-based rewards
        self._prev_queue_len = 0
        self._prev_cpu_util = 0.0

        # Action space:
        # [priority_weight, duration_weight]
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # Observation space — normalized to [0, 1] where possible
        self.observation_space = spaces.Box(
            low=np.array([
                0,      # queue length (normalized)
                0,      # running jobs (normalized)
                0,      # avg waiting time (normalized)
                0,      # avg duration (normalized)
                0,      # avg priority (normalized)
                0,      # cpu utilization [0, 1]
                0,      # memory utilization [0, 1]
                0,      # free cpu (normalized)
                0,      # starvation ratio [0, 1]  <-- NEW
                0,      # scheduling pressure [0, 1] <-- NEW
            ], dtype=np.float32),

            high=np.array([
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
            ], dtype=np.float32),

            dtype=np.float32
        )

        # Initial jobs
        for _ in range(10):
            self.job_queue.append(Job(self.job_counter))
            self.job_counter += 1

    def generate_jobs(self):
        # Dynamic workload generation
        jobs_to_generate = random.randint(1, 5)
        for _ in range(jobs_to_generate):
            self.job_queue.append(Job(self.job_counter))
            self.job_counter += 1

    def get_state(self):

        queue_length = len(self.job_queue)
        running_jobs = len(self.scheduler.running_jobs)

        avg_waiting = (
            np.mean([job.waiting_time for job in self.job_queue])
            if self.job_queue else 0
        )

        avg_duration = (
            np.mean([job.duration for job in self.job_queue])
            if self.job_queue else 0
        )

        avg_priority = (
            np.mean([job.priority for job in self.job_queue])
            if self.job_queue else 0
        )

        cpu_utilization = (
            (self.scheduler.total_cpu - self.scheduler.available_cpu)
            / self.scheduler.total_cpu
        )

        memory_utilization = (
            (self.scheduler.total_memory - self.scheduler.available_memory)
            / self.scheduler.total_memory
        )

        free_cpu = self.scheduler.available_cpu

        # Starvation ratio: fraction of jobs waiting > 10 steps
        starvation_ratio = (
            sum(1 for job in self.job_queue if job.waiting_time > 10)
            / max(len(self.job_queue), 1)
        )

        # Scheduling pressure: ratio of queue to cluster capacity
        scheduling_pressure = min(
            queue_length / max(self.scheduler.total_cpu, 1), 1.0
        )

        # --- Normalize observations to [0, 1] for stable learning ---
        state = np.array([
            min(queue_length / 100.0, 1.0),
            min(running_jobs / 50.0, 1.0),
            min(avg_waiting / 50.0, 1.0),
            min(avg_duration / 100.0, 1.0),
            min(avg_priority / 10.0, 1.0),
            np.clip(cpu_utilization, 0, 1),
            np.clip(memory_utilization, 0, 1),
            min(free_cpu / self.scheduler.total_cpu, 1.0),
            starvation_ratio,
            scheduling_pressure,
        ], dtype=np.float32)

        return state

    def _compute_reward(
        self,
        completed_count,
        scheduled_jobs,
        cpu_utilization,
        avg_waiting_time,
    ):
        """
        Redesigned reward function with:
        - Correct signs throughout
        - Delta-based signals to reduce noise
        - Balanced component weights
        - Running normalization instead of hard clipping
        """

        # ── 1. THROUGHPUT ────────────────────────────────────────────
        # Primary objective: complete jobs. Scale per-job reward by
        # priority so the agent learns to schedule high-priority jobs.
        avg_priority_completed = (
            np.mean([job.priority for job in self.scheduler.running_jobs])
            if self.scheduler.running_jobs else 1.0
        )
        throughput_reward = completed_count * 10.0 * avg_priority_completed

        # ── 2. SCHEDULING BONUS ───────────────────────────────────────
        # Reward every job successfully dispatched this step.
        scheduling_bonus = scheduled_jobs * 3.0

        # ── 3. CPU UTILIZATION ────────────────────────────────────────
        # Reward high utilization, but penalize 100% (leaves no headroom).
        # Sweet-spot target: 70–90%.
        if cpu_utilization >= 0.7:
            utilization_reward = 15.0 * cpu_utilization
        else:
            # Steeper penalty for underutilization
            utilization_reward = 15.0 * cpu_utilization - 5.0 * (0.7 - cpu_utilization)

        # ── 4. DELTA CPU (encourage improvement) ─────────────────────
        delta_cpu = cpu_utilization - self._prev_cpu_util
        delta_cpu_reward = delta_cpu * 5.0  # positive when utilization rises

        # ── 5. QUEUE MANAGEMENT ───────────────────────────────────────
        # Penalize long queues (positive penalty value, subtracted below).
        current_queue_len = len(self.job_queue)
        queue_penalty = current_queue_len * 0.5

        # Small bonus when queue is shrinking
        delta_queue = self._prev_queue_len - current_queue_len
        queue_delta_reward = delta_queue * 1.0

        # ── 6. WAITING TIME PENALTY ───────────────────────────────────
        # Penalize average wait — keep it proportional, not explosive.
        waiting_penalty = avg_waiting_time * 0.3

        # ── 7. STARVATION PENALTY ─────────────────────────────────────
        # Hard per-job penalty only for severe starvation (> 20 steps).
        # Cap total to avoid dominating the reward.
        starvation_count = sum(
            1 for job in self.job_queue if job.waiting_time > 20
        )
        starvation_penalty = min(starvation_count * 3.0, 20.0)

        # ── 8. IDLE RESOURCE PENALTY ──────────────────────────────────
        # FIX: previously double-counted with utilization_reward.
        # Keep it light; utilization signal already handles this.
        idle_ratio = self.scheduler.available_cpu / self.scheduler.total_cpu
        idle_penalty = idle_ratio * 3.0

        # ── COMBINE ───────────────────────────────────────────────────
        reward = (
            throughput_reward
            + scheduling_bonus
            + utilization_reward
            + delta_cpu_reward
            + queue_delta_reward
            - queue_penalty
            - waiting_penalty
            - starvation_penalty
            - idle_penalty
        )

        # ── RUNNING NORMALIZATION (replaces hard clip) ────────────────
        # Soft-normalize using a running estimate of mean & std so the
        # signal stays meaningful across different cluster configurations.
        self._rew_mean = (
            (1 - self._rew_alpha) * self._rew_mean
            + self._rew_alpha * reward
        )
        self._rew_var = (
            (1 - self._rew_alpha) * self._rew_var
            + self._rew_alpha * (reward - self._rew_mean) ** 2
        )
        rew_std = max(np.sqrt(self._rew_var), 1e-6)
        normalized_reward = np.clip(
            (reward - self._rew_mean) / rew_std, -5.0, 5.0
        )

        return float(normalized_reward), {
            "raw_reward": reward,
            "throughput_reward": throughput_reward,
            "scheduling_bonus": scheduling_bonus,
            "utilization_reward": utilization_reward,
            "delta_cpu_reward": delta_cpu_reward,
            "queue_delta_reward": queue_delta_reward,
            "queue_penalty": queue_penalty,
            "waiting_penalty": waiting_penalty,
            "starvation_penalty": starvation_penalty,
            "idle_penalty": idle_penalty,
        }

    def step(self, action):

        self.current_step += 1

        # Save previous state for delta rewards
        self._prev_queue_len = len(self.job_queue)
        self._prev_cpu_util = (
            (self.scheduler.total_cpu - self.scheduler.available_cpu)
            / self.scheduler.total_cpu
        )

        self.generate_jobs()

        priority_weight = float(action[0])
        duration_weight = float(action[1])

        # ── SCHEDULING POLICY ─────────────────────────────────────────
        # Score = high-priority first (negative = ascending = highest first)
        #         + short-job-first component (SJF helps throughput)
        #         + urgency from waiting time
        self.job_queue.sort(
            key=lambda job: (
                -(priority_weight * job.priority)    # priority (agent-controlled)
                + (duration_weight * job.duration)   # duration (agent-controlled)
                - (0.5 * job.waiting_time)           # urgency always included
            )
        )

        scheduled_jobs = 0
        for job in self.job_queue[:]:
            if self.scheduler.can_schedule(job):
                self.scheduler.schedule_job(job)
                self.job_queue.remove(job)
                scheduled_jobs += 1

        # Advance cluster simulation
        completed_jobs = self.scheduler.step()
        completed_count = len(completed_jobs)
        self.jobs_completed += completed_count

        # Increment waiting time for queued jobs
        for job in self.job_queue:
            job.waiting_time += 1

        # Compute post-step metrics
        cpu_utilization = (
            (self.scheduler.total_cpu - self.scheduler.available_cpu)
            / self.scheduler.total_cpu
        )
        avg_waiting_time = (
            np.mean([job.waiting_time for job in self.job_queue])
            if self.job_queue else 0
        )

        # Compute reward
        reward, reward_breakdown = self._compute_reward(
            completed_count=completed_count,
            scheduled_jobs=scheduled_jobs,
            cpu_utilization=cpu_utilization,
            avg_waiting_time=avg_waiting_time,
        )

        self.total_reward += reward

        terminated = self.current_step >= self.max_steps
        truncated = False

        info = {
            "jobs_completed": self.jobs_completed,
            "queue_length": len(self.job_queue),
            "avg_waiting_time": avg_waiting_time,
            "cpu_utilization": cpu_utilization,
            "reward": reward,
            **reward_breakdown,
        }

        return self.get_state(), reward, terminated, truncated, info

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.scheduler = Scheduler()

        self.current_step = 0

        self.jobs_completed = 0

        self.total_waiting_time = 0

        self.total_reward = 0

        self.job_counter = 0

        self.job_queue = []

        # Reset running normalization stats
        self._rew_mean = 0.0
        self._rew_var = 1.0
        self._prev_queue_len = 0
        self._prev_cpu_util = 0.0

        # Initial workload
        for _ in range(10):
            self.job_queue.append(Job(self.job_counter))
            self.job_counter += 1

        return self.get_state(), {}