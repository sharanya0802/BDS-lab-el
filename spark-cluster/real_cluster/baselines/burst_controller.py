import subprocess
import threading
import time
import random

MASTER_URL = "spark://spark-master:7077"

JOBS = [
    ("short", "/opt/spark/workloads/short_job.py"),
    ("medium", "/opt/spark/workloads/medium_job.py"),
    ("long", "/opt/spark/workloads/long_job.py"),
]


def submit_job(job_name, job_path):

    print(f"Submitting {job_name}")

    start = time.time()

    command = [
        "docker", "exec",
        "spark-master",
        "/opt/spark/bin/spark-submit",
        "--master", MASTER_URL,
        job_path
    ]

    subprocess.run(command)

    end = time.time()

    print(f"{job_name} completed in {end-start:.2f} sec")


threads = []

print("\n=== BURST WORKLOAD TEST ===\n")

for i in range(6):

    job_name, job_path = random.choice(JOBS)

    t = threading.Thread(
        target=submit_job,
        args=(job_name, job_path)
    )

    threads.append(t)

    t.start()

    time.sleep(1)


for t in threads:
    t.join()

print("\nAll jobs completed.")