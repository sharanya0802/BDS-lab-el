import time
import subprocess
import numpy as np
import csv
import os

from stable_baselines3 import PPO

from adaptive_layer import detect_workload_type
from fairness_optimizer import apply_fairness
from explainability import explain_decision
from workload_generator import generate_dynamic_jobs


# =========================================================

# LOAD PPO MODEL
# =========================================================

model = PPO.load("../../models/best_model")

# =========================================================
# JOBS
# =========================================================

# =========================================================
# GENERATE DYNAMIC WORKLOAD
# =========================================================

jobs = generate_dynamic_jobs()

print("\n==============================")
print("DYNAMIC WORKLOAD GENERATED")
print("==============================")

for job in jobs:

    print(
        f"{job['name']} | "
        f"CPU={job['cpu']} | "
        f"EST={job['estimated_time']}"
    )

# =========================================================
# METRICS FOLDER
# =========================================================

os.makedirs("metrics", exist_ok=True)

CSV_FILE = "metrics/rl_metrics.csv"

with open(CSV_FILE, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Job",
        "CPU",
        "Waiting",
        "Execution",
        "Turnaround"
    ])

# =========================================================
# BUILD PPO STATE
# MUST MATCH TRAINING SHAPE = 12
# =========================================================

state = []

for job in jobs[:4]:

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
# PPO PREDICTION
# =========================================================

action, _ = model.predict(
    state,
    deterministic=True
)

print("\n==============================")
print("RAW PPO OUTPUT")
print("==============================")
print(action)

# PPO returns numpy array

if isinstance(action, np.ndarray):

    raw_action = float(action[0])

else:

    raw_action = float(action)

# Convert continuous output -> policy

if raw_action < 0.33:

    action = 0

elif raw_action < 0.66:

    action = 1

else:

    action = 2

print("\n==============================")
print("PPO OUTPUT")
print("==============================")
print("Raw Action :", raw_action)
print("Policy     :", action)

# =========================================================
# PPO DECISION
# =========================================================

if action == 0:

    print("\nPPO Strategy : SJF Inspired")

    jobs.sort(
        key=lambda x: x["estimated_time"]
    )

elif action == 1:

    print("\nPPO Strategy : CPU Aware")

    jobs.sort(
        key=lambda x: x["cpu"]
    )

else:

    print("\nPPO Strategy : Hybrid")

    jobs.sort(
        key=lambda x:
        (
            x["cpu"] * 0.5
            +
            x["estimated_time"] * 0.5
        )
    )

# =========================================================
# FAIRNESS LAYER
# =========================================================

jobs = apply_fairness(jobs)

# =========================================================
# EXPLAINABILITY
# =========================================================

print("\n==============================")
print("EXPLANATIONS")
print("==============================")

avg_runtime = np.mean(
    [j["estimated_time"] for j in jobs]
)

avg_cpu = np.mean(
    [j["cpu"] for j in jobs]
)

queue_size = len(jobs)

for job in jobs:

    print(
        explain_decision(
            job,
            avg_runtime,
            avg_cpu,
            queue_size
        )
    )

# =========================================================
# EXECUTION
# =========================================================

results = []

queue_wait = 0

total_start = time.time()

print("\n==============================")
print("EXECUTING JOBS")
print("==============================")

for job in jobs:

    print(f"\nSubmitting {job['name']}")

    waiting_time = round(queue_wait, 2)

    start = time.time()

    command = f"""
    docker exec spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    {job['path']}
    """

    subprocess.run(command, shell=True)

    end = time.time()

    execution_time = round(
        end - start,
        2
    )

    turnaround_time = round(
        waiting_time + execution_time,
        2
    )

    queue_wait += execution_time

    results.append(
        (
            job["name"],
            job["cpu"],
            waiting_time,
            execution_time,
            turnaround_time
        )
    )

    with open(CSV_FILE,"a",newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            job["name"],
            job["cpu"],
            waiting_time,
            execution_time,
            turnaround_time
        ])

# =========================================================
# METRICS
# =========================================================

makespan = round(
    time.time() - total_start,
    2
)

avg_wait = round(
    np.mean([r[2] for r in results]),
    2
)

avg_exec = round(
    np.mean([r[3] for r in results]),
    2
)

avg_turnaround = round(
    np.mean([r[4] for r in results]),
    2
)

throughput = round(
    len(results) / makespan,
    3
)

execs = np.array([r[3] for r in results])

fairness = round(
    (
        np.sum(execs) ** 2
    )
    /
    (
        len(execs)
        *
        np.sum(execs ** 2)
    ),
    4
)

resource_util = round(
    (
        sum(r[1] for r in results)
        /
        (4 * len(results))
    ) * 100,
    2
)

# =========================================================
# RESULTS
# =========================================================

print("\n==============================")
print("AEM-PPO RESULTS")
print("==============================")

for r in results:

    print(
        f"{r[0]:<15}"
        f"CPU={r[1]} "
        f"WAIT={r[2]} "
        f"EXEC={r[3]} "
        f"TAT={r[4]}"
    )

print("\n==============================")
print("SUMMARY")
print("==============================")

print("Makespan             :", makespan)
print("Average Waiting      :", avg_wait)
print("Average Execution    :", avg_exec)
print("Average Turnaround   :", avg_turnaround)
print("Throughput           :", throughput)
print("Fairness Index       :", fairness)
print("Resource Utilization :", resource_util, "%")

print("\nMetrics saved to:")
print(CSV_FILE)