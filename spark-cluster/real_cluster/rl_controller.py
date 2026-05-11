import time
import subprocess
import numpy as np
from stable_baselines3 import PPO

# =========================================================
# LOAD TRAINED PPO MODEL
# =========================================================

model = PPO.load("../../models/best_model")

# =========================================================
# DEFINE WORKLOAD QUEUE
# =========================================================

jobs = [

    {
        "name": "tiny_job",
        "path": "/opt/spark/workloads/tiny_job.py",
        "estimated_time": 1,
        "cpu": 1,
    },

    {
        "name": "short_job",
        "path": "/opt/spark/workloads/short_job.py",
        "estimated_time": 3,
        "cpu": 1,
    },

    {
        "name": "burst_job",
        "path": "/opt/spark/workloads/burst_job.py",
        "estimated_time": 4,
        "cpu": 2,
    },

    {
        "name": "medium_job",
        "path": "/opt/spark/workloads/medium_job.py",
        "estimated_time": 6,
        "cpu": 2,
    },

    {
        "name": "io_job",
        "path": "/opt/spark/workloads/io_job.py",
        "estimated_time": 7,
        "cpu": 3,
    },

    {
        "name": "cpu_heavy_job",
        "path": "/opt/spark/workloads/cpu_heavy_job.py",
        "estimated_time": 8,
        "cpu": 4,
    },

    {
        "name": "analytics_job",
        "path": "/opt/spark/workloads/analytics_job.py",
        "estimated_time": 10,
        "cpu": 3,
    },

    {
        "name": "long_job",
        "path": "/opt/spark/workloads/long_job.py",
        "estimated_time": 12,
        "cpu": 4,
    },

    {
        "name": "massive_job",
        "path": "/opt/spark/workloads/massive_job.py",
        "estimated_time": 18,
        "cpu": 4,
    },
]

# =========================================================
# BUILD RL STATE VECTOR
# =========================================================

state = []

MAX_JOBS = len(jobs)

for i in range(MAX_JOBS):

    if i < len(jobs):

        job = jobs[i]

        state.extend([
            job["estimated_time"] / 30.0,
            job["cpu"] / 4.0,
            0.5
        ])

    else:

        state.extend([0.0, 0.0, 0.0])

state = np.array(state, dtype=np.float32)

print("\n==============================")
print("STATE VECTOR")
print("==============================")
print(state)
print("Shape:", state.shape)

# =========================================================
# RL POLICY OVERRIDE
# =========================================================

print("\n==============================")
print("RL POLICY OVERRIDE")
print("==============================")

# 0 = SJF
# 1 = LJF
# 2 = CPU AWARE

policy = 2

print("Using CPU Aware Scheduling")

# =========================================================
# SELECT POLICY
# =========================================================

print("\n==============================")
print("SELECTED POLICY")
print("==============================")

if policy == 0:

    print("Adaptive RL Scheduling")

    # prioritize lightweight + medium jobs first
    # delay massive resource-heavy jobs

    jobs.sort(
        key=lambda x: (
            x["cpu"] * 0.7 +
            x["estimated_time"] * 0.3
        )
    )

elif policy == 1:

    print("Burst Optimized Scheduling")

    jobs.sort(
        key=lambda x: (
            x["estimated_time"] +
            x["cpu"]
        )
    )

else:

    print("Hybrid CPU-Time Scheduling")

    jobs.sort(
        key=lambda x: (
            x["cpu"] * 0.5 +
            x["estimated_time"] * 0.5
        )
    )

# =========================================================
# SHOW FINAL ORDER
# =========================================================

print("\n==============================")
print("FINAL JOB ORDER")
print("==============================")

for job in jobs:
    print(job["name"])

# =========================================================
# EXECUTE ON REAL SPARK CLUSTER
# =========================================================

results = []

print("\n==============================")
print("EXECUTING JOBS")
print("==============================")

for job in jobs:

    print(f"\nSubmitting {job['name']}...")

    start = time.time()

    command = f"""
    docker exec spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    {job['path']}
    """

    subprocess.run(command, shell=True)

    end = time.time()

    duration = round(end - start, 2)

    results.append((job["name"], duration))

    print(f"{job['name']} completed in {duration} sec")

# =========================================================
# RESULTS
# =========================================================

print("\n==============================")
print("RL SCHEDULING RESULTS")
print("==============================")

total_time = 0

for name, duration in results:

    print(f"{name:<15} {duration} sec")

    total_time += duration

average_time = total_time / len(results)

print("\n==============================")
print("SUMMARY")
print("==============================")

print(f"Total Completion Time : {round(total_time, 2)} sec")
print(f"Average Job Time      : {round(average_time, 2)} sec")
print(f"Jobs Executed         : {len(results)}")