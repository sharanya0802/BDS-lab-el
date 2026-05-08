"""
train.py — PPO Training Script for RL Hadoop Scheduler
========================================================
Run:
    python -m training.train

Tips for monitoring:
    tensorboard --logdir logs/ppo_hadoop
"""

import os
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CallbackList,
    BaseCallback,
)
from stable_baselines3.common.monitor import Monitor

from rl_hadoop_env.env import HadoopEnv


# ── Custom callback: print per-episode business metrics ───────────────

class SchedulerMetricsCallback(BaseCallback):
    """
    Logs domain-specific metrics to TensorBoard so you can see
    more than just ep_rew_mean while training.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._ep_jobs_completed  = []
        self._ep_avg_waiting     = []
        self._ep_cpu_util        = []
        self._ep_avg_slowdown    = []

    def _on_step(self) -> bool:
        # SB3 provides `infos` for every parallel env each step
        for info in self.locals.get("infos", []):
            if "jobs_completed" in info:
                self._ep_jobs_completed.append(info["jobs_completed"])
            if "avg_waiting_time" in info:
                self._ep_avg_waiting.append(info["avg_waiting_time"])
            if "cpu_utilization" in info:
                self._ep_cpu_util.append(info["cpu_utilization"])
            if "avg_slowdown" in info:
                self._ep_avg_slowdown.append(info["avg_slowdown"])

        # Log every 1000 steps
        if self.n_calls % 1000 == 0 and self._ep_jobs_completed:
            self.logger.record(
                "scheduler/avg_jobs_completed",
                np.mean(self._ep_jobs_completed[-100:]),
            )
            self.logger.record(
                "scheduler/avg_waiting_time",
                np.mean(self._ep_avg_waiting[-100:]),
            )
            self.logger.record(
                "scheduler/avg_cpu_utilization",
                np.mean(self._ep_cpu_util[-100:]),
            )
            self.logger.record(
                "scheduler/avg_slowdown",
                np.mean(self._ep_avg_slowdown[-100:]),
            )

        return True


# ── Main ──────────────────────────────────────────────────────────────

def main():

    os.makedirs("models", exist_ok=True)
    os.makedirs("logs",   exist_ok=True)

    print("=" * 60)
    print("  RL Hadoop Scheduler — PPO Training")
    print("=" * 60)

    # ── Sanity check single env ─────────────────────────────────────
    print("\n[1/4] Checking environment...")
    check_env(HadoopEnv(), warn=True)
    print("      Environment OK ✓")

    # ── Vectorised training envs (4 parallel) ───────────────────────
    # More envs = better sample diversity, faster wall-clock training.
    print("\n[2/4] Creating vectorised environments (n=4)...")
    train_env = make_vec_env(HadoopEnv, n_envs=4)

    # ── Evaluation env (separate, not vectorised) ────────────────────
    eval_env = Monitor(HadoopEnv())

    # ── Callbacks ────────────────────────────────────────────────────
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="models/",
        log_path="logs/eval/",
        eval_freq=5_000,          # evaluate every 5k timesteps
        n_eval_episodes=10,
        deterministic=True,
        render=False,
        verbose=1,
    )

    metrics_callback = SchedulerMetricsCallback(verbose=0)

    callbacks = CallbackList([eval_callback, metrics_callback])

    # ── PPO — tuned for this environment ─────────────────────────────
    #
    # Key decisions:
    #   n_steps=1024   — longer rollout captures full episode dynamics
    #                    (episodes are 200 steps, so 1024 ≈ 5 episodes/env)
    #   batch_size=256 — large enough for stable gradient, small enough to fit
    #   n_epochs=10    — more gradient updates per rollout batch
    #   ent_coef=0.01  — encourage exploration of scheduling weights
    #   clip_range=0.2 — standard PPO, conservative updates
    #   gamma=0.995    — high discount: rewards far ahead still matter
    #                    (completing a batch job 50 steps later should matter now)
    #   gae_lambda=0.95 — standard GAE
    #   vf_coef=0.5    — value function loss weight
    #   learning_rate  — linear decay: aggressive start, fine-tune end
    #   policy_kwargs  — two hidden layers, tanh better than relu for bounded actions

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        verbose=1,
        tensorboard_log="logs/ppo_hadoop/",

        # Rollout
        n_steps=1024,
        batch_size=256,
        n_epochs=10,

        # Discount & GAE
        gamma=0.995,
        gae_lambda=0.95,

        # Loss weights
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,

        # Clipping
        clip_range=0.2,
        clip_range_vf=None,

        # Learning rate with linear decay
        learning_rate=lambda progress: 3e-4 * progress + 5e-5 * (1 - progress),

        # Network architecture
        policy_kwargs=dict(
            net_arch=[256, 256],
            activation_fn=__import__("torch").nn.Tanh,
        ),

        seed=42,
    )

    print("\n[3/4] Starting training — 500,000 timesteps...")
    print("      Monitor: tensorboard --logdir logs/ppo_hadoop\n")

    model.learn(
        total_timesteps=500_000,
        callback=callbacks,
        progress_bar=True,
    )

    # ── Save final model ──────────────────────────────────────────────
    final_path = "models/ppo_scheduler_final"
    model.save(final_path)
    print(f"\n[4/4] Training complete! Final model → {final_path}.zip")
    print("      Best eval model   → models/best_model.zip")

    # ── Quick eval report ─────────────────────────────────────────────
    print("\n── Evaluation (10 episodes, deterministic) ──")
    obs, _ = eval_env.reset()
    episode_rewards, ep_jobs, ep_cpu = [], [], []
    ep_reward, ep_info = 0.0, {}

    for _ in range(10 * 200):   # 10 episodes × 200 steps
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        ep_reward += reward
        ep_info    = info

        if terminated or truncated:
            episode_rewards.append(ep_reward)
            ep_jobs.append(ep_info.get("jobs_completed", 0))
            ep_cpu.append(ep_info.get("cpu_utilization", 0))
            ep_reward = 0.0
            obs, _ = eval_env.reset()

    print(f"  Mean episode reward  : {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  Mean jobs completed  : {np.mean(ep_jobs):.1f}")
    print(f"  Mean CPU utilization : {np.mean(ep_cpu)*100:.1f}%")
    print("─" * 44)


if __name__ == "__main__":
    main()
