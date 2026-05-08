import subprocess
import time
import random

JOBS = [
    ("short", "/opt/spark/workloads/short_job.py"),
    ("medium", "/opt/spark/workloads/medium_job.py"),
    ("long", "/opt/spark/workloads/long_job.py"),
]

MASTER_URL = "spark://spark-master:7077"


def submit_job(job_name, job_path):

    print(f"\nSubmitting {job_name} job...")

    start = time.time()

    command = [
        "docker", "exec", "-it",
        "spark-master",
        "/opt/spark/bin/spark-submit",
        "--master", MASTER_URL,
        job_path
    ]

    subprocess.run(command)

    end = time.time()

    duration = end - start

    print(f"{job_name} completed in {duration:.2f} sec")

    return duration


print("\n=== BASELINE FIFO SCHEDULING ===")

results = []

for job_name, job_path in JOBS:

    duration = submit_job(job_name, job_path)

    results.append((job_name, duration))

print("\n=== RESULTS ===")

for job, dur in results:
    print(job, ":", round(dur, 2), "sec")