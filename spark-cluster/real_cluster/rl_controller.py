import time
import subprocess
import numpy as np
import csv
import os
from stable_baselines3 import PPO

# =========================================================
# LOAD TRAINED PPO MODEL
# =========================================================

model = PPO.load("../../models/best_model")

# =========================================================
# WORKLOAD QUEUE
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
# CREATE METRICS DIRECTORY
# =========================================================

os.makedirs("metrics", exist_ok=True)

CSV_FILE = "metrics/rl_metrics.csv"

with open(CSV_FILE, mode="w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Job Name",
        "CPU",
        "Waiting Time",
        "Execution Time",
        "Turnaround Time"
    ])

# =========================================================
# BUILD RL STATE VECTOR
# =========================================================

state = []

MAX_JOBS = 4

for i in range(MAX_JOBS):

    job = jobs[i]

    state.extend([
        job["estimated_time"] / 30.0,
        job["cpu"] / 4.0,
        0.5
    ])

state = np.array(state, dtype=np.float32)

print("\n==============================")
print("STATE VECTOR")
print("==============================")
print(state)
print("Shape:", state.shape)

# =========================================================
# PPO MODEL PREDICTION
# =========================================================

action, _ = model.predict(state, deterministic=True)

policy = int(action[0] * 3)

print("\n==============================")
print("PPO DECISION")
print("==============================")

print(f"Raw Action Output : {action}")
print(f"Selected Policy   : {policy}")

# =========================================================
# RL POLICY SELECTION
# =========================================================

print("\n==============================")
print("SELECTED RL STRATEGY")
print("==============================")

# ---------------------------------------------------------
# POLICY 0
# Adaptive RL Scheduling
# ---------------------------------------------------------

if policy == 0:

    print("Adaptive RL Scheduling")

    jobs.sort(
        key=lambda x: (
            x["cpu"] * 0.7 +
            x["estimated_time"] * 0.3
        )
    )

# ---------------------------------------------------------
# POLICY 1
# Burst Optimized Scheduling
# ---------------------------------------------------------

elif policy == 1:

    print("Burst Optimized Scheduling")

    jobs.sort(
        key=lambda x: (
            x["estimated_time"] +
            x["cpu"]
        )
    )

# ---------------------------------------------------------
# POLICY 2
# Hybrid CPU-Time Scheduling
# ---------------------------------------------------------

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
# EXECUTE JOBS
# =========================================================

results = []

queue_wait = 0

print("\n==============================")
print("EXECUTING JOBS")
print("==============================")

total_start = time.time()

for job in jobs:

    print(f"\nSubmitting {job['name']}...")

    waiting_time = round(queue_wait, 2)

    start = time.time()

    command = f"""
    docker exec spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    {job['path']}
    """

    subprocess.run(command, shell=True)

    end = time.time()

    execution_time = round(end - start, 2)

    turnaround_time = round(
        waiting_time + execution_time,
        2
    )

    queue_wait += execution_time

    results.append((
        job["name"],
        job["cpu"],
        waiting_time,
        execution_time,
        turnaround_time
    ))

    # -----------------------------------------------------
    # SAVE METRICS
    # -----------------------------------------------------

    with open(CSV_FILE, mode="a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            job["name"],
            job["cpu"],
            waiting_time,
            execution_time,
            turnaround_time
        ])

    print(
        f"{job['name']} completed "
        f"in {execution_time} sec"
    )

# =========================================================
# OVERALL METRICS
# =========================================================

total_end = time.time()

makespan = round(total_end - total_start, 2)

average_execution = round(
    np.mean([r[3] for r in results]),
    2
)

average_waiting = round(
    np.mean([r[2] for r in results]),
    2
)

average_turnaround = round(
    np.mean([r[4] for r in results]),
    2
)

throughput = round(
    len(results) / makespan,
    2
)

# =========================================================
# FAIRNESS INDEX
# =========================================================

execution_array = np.array([r[3] for r in results])

fairness_index = round(
    (
        np.sum(execution_array) ** 2
    ) /
    (
        len(execution_array) *
        np.sum(execution_array ** 2)
    ),
    3
)

# =========================================================
# RESOURCE UTILIZATION
# =========================================================

resource_utilization = round(
    (
        sum([r[1] for r in results]) /
        (4 * len(results))
    ) * 100,
    2
)

# =========================================================
# RESULTS
# =========================================================

print("\n==============================")
print("RL SCHEDULING RESULTS")
print("==============================")

for job, cpu, wait, exe, tat in results:

    print(
        f"{job:<15} "
        f"CPU={cpu:<3} "
        f"Wait={wait:<6} "
        f"Exec={exe:<6} "
        f"TAT={tat}"
    )

# =========================================================
# SUMMARY
# =========================================================

print("\n==============================")
print("SUMMARY")
print("==============================")

print(f"Jobs Executed         : {len(results)}")
print(f"Makespan              : {makespan} sec")
print(f"Average Execution     : {average_execution} sec")
print(f"Average Waiting Time  : {average_waiting} sec")
print(f"Average Turnaround    : {average_turnaround} sec")
print(f"Throughput            : {throughput} jobs/sec")
print(f"Fairness Index        : {fairness_index}")
print(f"Resource Utilization  : {resource_utilization}%")

print("\nMetrics saved to:")
print(CSV_FILE)