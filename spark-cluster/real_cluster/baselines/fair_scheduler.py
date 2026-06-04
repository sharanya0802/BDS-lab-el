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

MASTER_URL = "spark://spark-master:7077"

from workload_generator import generate_dynamic_jobs

# =========================================================
# DYNAMIC WORKLOAD
# =========================================================

jobs = generate_dynamic_jobs(30)

# =========================================================
# FAIR SCHEDULER
#
# Sort by CPU first, then estimated runtime
# Gives more balanced allocation
# =========================================================

jobs.sort(
    key=lambda x: (
        x["cpu"],
        x["estimated_time"]
    )
)

# =========================================================
# METRICS FILE
# =========================================================

os.makedirs("metrics", exist_ok=True)

CSV_FILE = "metrics/fair_metrics.csv"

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
# EXECUTION
# =========================================================

results = []

queue_wait = 0

print("\n==============================")
print("FAIR SCHEDULER STARTED")
print("==============================")

total_start = time.time()

for job in jobs:

    waiting = round(queue_wait, 2)

    print(f"\nRunning {job['name']}")

    start = time.time()

    command = f"""
    docker exec spark-master /opt/spark/bin/spark-submit \
    --master {MASTER_URL} \
    {job['path']}
    """

    subprocess.run(command, shell=True)

    end = time.time()

    execution = round(end - start, 2)

    turnaround = round(
        waiting + execution,
        2
    )

    queue_wait += execution

    results.append((
        job["name"],
        job["cpu"],
        waiting,
        execution,
        turnaround
    ))

    with open(CSV_FILE, "a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            job["name"],
            job["cpu"],
            waiting,
            execution,
            turnaround
        ])

# =========================================================
# METRICS
# =========================================================

total_end = time.time()

makespan = round(
    total_end - total_start,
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
print("FAIR SCHEDULER RESULTS")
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