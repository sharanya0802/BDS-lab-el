import subprocess
import time
import csv
import os
import numpy as np
from collections import deque

MASTER_URL = "spark://spark-master:7077"

TIME_QUANTUM = 2

jobs = deque([

    {"file":"tiny_job.py","name":"tiny_job","remaining":1,"cpu":1},
    {"file":"short_job.py","name":"short_job","remaining":2,"cpu":1},
    {"file":"burst_job.py","name":"burst_job","remaining":3,"cpu":2},
    {"file":"medium_job.py","name":"medium_job","remaining":5,"cpu":2},
    {"file":"io_job.py","name":"io_job","remaining":6,"cpu":3},
    {"file":"cpu_heavy_job.py","name":"cpu_heavy_job","remaining":7,"cpu":4},
    {"file":"analytics_job.py","name":"analytics_job","remaining":8,"cpu":3},
    {"file":"long_job.py","name":"long_job","remaining":10,"cpu":4},
    {"file":"massive_job.py","name":"massive_job","remaining":15,"cpu":4},
])

os.makedirs("metrics", exist_ok=True)

CSV_FILE = "metrics/round_robin_metrics.csv"

with open(CSV_FILE, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Job",
        "CPU",
        "Waiting",
        "Execution",
        "Turnaround"
    ])

results = []

exec_times = {}
completion = {}

clock = 0

print("\n==============================")
print("ROUND ROBIN STARTED")
print("==============================")

total_start = time.time()

while jobs:

    job = jobs.popleft()

    print(f"\nRunning {job['name']}")

    start = time.time()

    command = f"""
    docker exec spark-master /opt/spark/bin/spark-submit \
    --master {MASTER_URL} \
    /opt/spark/workloads/{job['file']}
    """

    subprocess.run(command, shell=True)

    time.sleep(0.2)

    end = time.time()

    execution = round(end - start, 2)

    if job["name"] not in exec_times:
        exec_times[job["name"]] = 0

    exec_times[job["name"]] += execution

    slice_used = min(TIME_QUANTUM, job["remaining"])

    clock += slice_used

    job["remaining"] -= TIME_QUANTUM

    if job["remaining"] > 0:

        jobs.append(job)

    else:

        completion[job["name"]] = clock

        turnaround = clock

        waiting = round(turnaround - exec_times[job["name"]], 2)

        results.append((
            job["name"],
            job["cpu"],
            waiting,
            round(exec_times[job["name"]], 2),
            turnaround
        ))

for r in results:

    with open(CSV_FILE, "a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(r)

total_end = time.time()

makespan = round(total_end - total_start, 2)

avg_wait = round(np.mean([r[2] for r in results]), 2)
avg_exec = round(np.mean([r[3] for r in results]), 2)
avg_turn = round(np.mean([r[4] for r in results]), 2)

throughput = round(len(results) / makespan, 2)

executions = np.array([r[3] for r in results])

fairness = round(
    (np.sum(executions) ** 2) /
    (len(executions) * np.sum(executions ** 2)),
    3
)

resource_util = round(
    (sum([r[1] for r in results]) / (4 * len(results))) * 100,
    2
)

print("\n==============================")
print("ROUND ROBIN RESULTS")
print("==============================")

for r in results:

    print(
        f"{r[0]:<15} "
        f"Wait={r[2]:<6} "
        f"Exec={r[3]:<6} "
        f"TAT={r[4]}"
    )

print("\n==============================")
print("SUMMARY")
print("==============================")

print(f"Makespan              : {makespan} sec")
print(f"Average Waiting Time  : {avg_wait} sec")
print(f"Average Execution     : {avg_exec} sec")
print(f"Average Turnaround    : {avg_turn} sec")
print(f"Throughput            : {throughput} jobs/sec")
print(f"Fairness Index        : {fairness}")
print(f"Resource Utilization  : {resource_util}%")