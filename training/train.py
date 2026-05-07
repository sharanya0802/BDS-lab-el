from stable_baselines3 import PPO

from stable_baselines3.common.env_checker import check_env

from rl_hadoop_env.env import HadoopEnv


def main():

    print("Creating environment...")

    env = HadoopEnv()

    check_env(env)

    print("Environment OK")

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1
    )

    print("Starting training...")

    model.learn(total_timesteps=50000)

    model.save("models/ppo_scheduler_model")

    print("Training complete!")

    print("Model saved!")


if __name__ == "__main__":
    main()