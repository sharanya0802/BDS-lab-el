import subprocess
import time
import csv
import os
import numpy as np

MASTER_URL = "spark://spark-master:7077"

jobs = [

    ("tiny_job", "tiny_job.py", 1),
    ("short_job", "short_job.py", 1),
    ("cpu_heavy_job", "cpu_heavy_job.py", 4),
    ("medium_job", "medium_job.py", 2),
    ("io_job", "io_job.py", 3),
    ("burst_job", "burst_job.py", 2),
    ("analytics_job", "analytics_job.py", 3),
    ("long_job", "long_job.py", 4),
    ("massive_job", "massive_job.py", 4),
]

os.makedirs("metrics", exist_ok=True)

CSV_FILE = "metrics/fifo_metrics.csv"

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

print("\n==============================")
print("FIFO SCHEDULER STARTED")
print("==============================")

total_start = time.time()

queue_wait = 0

for job_name, file_name, cpu in jobs:

    print(f"\nRunning {job_name}")

    waiting = round(queue_wait, 2)

    start = time.time()

    command = f"""
    docker exec spark-master /opt/spark/bin/spark-submit \
    --master {MASTER_URL} \
    /opt/spark/workloads/{file_name}
    """

    subprocess.run(command, shell=True)

    time.sleep(0.4)

    end = time.time()

    execution = round(end - start, 2)

    turnaround = round(waiting + execution, 2)

    queue_wait += execution

    results.append((
        job_name,
        cpu,
        waiting,
        execution,
        turnaround
    ))

    with open(CSV_FILE, "a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            job_name,
            cpu,
            waiting,
            execution,
            turnaround
        ])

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
print("FIFO RESULTS")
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

print(f"\nMetrics saved to {CSV_FILE}")