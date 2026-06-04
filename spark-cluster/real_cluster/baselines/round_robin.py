import sys
import os

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

import subprocess
import time
import csv
import numpy as np
from collections import deque

MASTER_URL = "spark://spark-master:7077"

TIME_QUANTUM = 2

from workload_generator import generate_dynamic_jobs

# =========================================================
# DYNAMIC WORKLOAD
# =========================================================

raw_jobs = generate_dynamic_jobs(30)

jobs = deque()

for job in raw_jobs:

    jobs.append({
        "name": job["name"],
        "path": job["path"],
        "cpu": job["cpu"],
        "remaining": job["estimated_time"]
    })

# =========================================================
# METRICS FILE
# =========================================================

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

# =========================================================
# ROUND ROBIN
# =========================================================

results = []

exec_times = {}
completion_times = {}

clock = 0

print("\n==============================")
print("ROUND ROBIN STARTED")
print("==============================")

total_start = time.time()

while jobs:

    job = jobs.popleft()

    if job["name"] not in exec_times:

        exec_times[job["name"]] = 0

    slice_used = min(
        TIME_QUANTUM,
        job["remaining"]
    )

    print(
        f"\nRunning {job['name']} "
        f"(slice={slice_used})"
    )

    start = time.time()

    command = f"""
    docker exec spark-master /opt/spark/bin/spark-submit \
    --master {MASTER_URL} \
    {job['path']}
    """

    subprocess.run(command, shell=True)

    end = time.time()

    execution = round(
        end - start,
        2
    )

    exec_times[job["name"]] += execution

    clock += slice_used

    job["remaining"] -= slice_used

    if job["remaining"] > 0:

        jobs.append(job)

    else:

        completion_times[job["name"]] = clock

        turnaround = clock

        waiting = round(
            turnaround
            - exec_times[job["name"]],
            2
        )

        results.append((
            job["name"],
            job["cpu"],
            waiting,
            round(exec_times[job["name"]], 2),
            turnaround
        ))

# =========================================================
# SAVE CSV
# =========================================================

for r in results:

    with open(CSV_FILE, "a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(r)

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

avg_turn = round(
    np.mean([r[4] for r in results]),
    2
)

throughput = round(
    len(results) / makespan,
    3
)

executions = np.array(
    [r[3] for r in results]
)

fairness = round(
    (
        np.sum(executions) ** 2
    )
    /
    (
        len(executions)
        *
        np.sum(executions ** 2)
    ),
    3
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
print("ROUND ROBIN RESULTS")
print("==============================")

for r in results:

    print(
        f"{r[0]:<15} "
        f"Wait={r[2]:<8} "
        f"Exec={r[3]:<8} "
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

print(f"\nMetrics saved to {CSV_FILE}")