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
        "name": "short_job",
        "path": "/opt/spark/workloads/short_job.py",
        "estimated_time": 5,
        "cpu": 1,
    },
    {
        "name": "medium_job",
        "path": "/opt/spark/workloads/medium_job.py",
        "estimated_time": 15,
        "cpu": 2,
    },
    {
        "name": "long_job",
        "path": "/opt/spark/workloads/long_job.py",
        "estimated_time": 30,
        "cpu": 4,
    },
]

# =========================================================
# BUILD RL STATE VECTOR (12 DIMENSIONS)
# =========================================================

state = []

MAX_JOBS = 4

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
# RL MODEL PREDICTION
# =========================================================

action, _ = model.predict(state, deterministic=True)

print("\n==============================")
print("RAW RL ACTION")
print("==============================")
print(action)

# =========================================================
# CONVERT CONTINUOUS ACTION TO POLICY
# =========================================================

policy = int(action[0] * 3)

print("\n==============================")
print("SELECTED POLICY")
print("==============================")
print("Policy ID:", policy)

if policy == 0:

    print("Shortest Job First")

    jobs.sort(key=lambda x: x["estimated_time"])

elif policy == 1:

    print("Longest Job First")

    jobs.sort(key=lambda x: -x["estimated_time"])

else:

    print("CPU Aware Scheduling")

    jobs.sort(key=lambda x: x["cpu"])

# =========================================================
# SHOW FINAL JOB ORDER
# =========================================================

print("\n==============================")
print("FINAL JOB ORDER")
print("==============================")

for job in jobs:
    print(job["name"])

# =========================================================
# EXECUTE JOBS ON REAL SPARK CLUSTER
# =========================================================

results = []

print("\n==============================")
print("EXECUTING JOBS")
print("==============================")

for job in jobs:

    print(f"\nSubmitting {job['name']}...")

    start = time.time()

    cmd = f"""
    docker exec spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    {job['path']}
    """

    subprocess.run(cmd, shell=True)

    end = time.time()

    duration = round(end - start, 2)

    results.append((job["name"], duration))

    print(f"{job['name']} completed in {duration} sec")

# =========================================================
# FINAL RESULTS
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