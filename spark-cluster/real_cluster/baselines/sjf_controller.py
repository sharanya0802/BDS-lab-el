import subprocess
import time

MASTER_URL = "spark://spark-master:7077"

jobs = [
    ("tiny_job.py", "tiny_job", 1),
    ("short_job.py", "short_job", 2),
    ("burst_job.py", "burst_job", 3),
    ("medium_job.py", "medium_job", 5),
    ("io_job.py", "io_job", 6),
    ("cpu_heavy_job.py", "cpu_heavy_job", 7),
    ("analytics_job.py", "analytics_job", 8),
    ("long_job.py", "long_job", 10),
    ("massive_job.py", "massive_job", 15),
]

jobs.sort(key=lambda x: x[2])

results = []

print("\n==============================")
print("SJF SCHEDULER STARTED")
print("==============================\n")

total_start = time.time()

for file_name, job_name, priority in jobs:

    start = time.time()

    print(f"[SJF] Running {job_name}")

    command = f"""
    docker exec spark-master /opt/spark/bin/spark-submit \
    --master {MASTER_URL} \
    /opt/spark/workloads/{file_name}
    """

    subprocess.run(command, shell=True)
    time.sleep(0.4)

    end = time.time()

    runtime = round(end - start, 2)

    results.append((job_name, runtime))

    print(f"[SJF] {job_name} completed in {runtime} sec\n")

total_end = time.time()

total_time = round(total_end - total_start, 2)

avg_time = round(
    sum(r[1] for r in results) / len(results),
    2
)

print("\n==============================")
print("SJF RESULTS")
print("==============================")

for job, runtime in results:
    print(f"{job:<15} {runtime} sec")

print("\n==============================")
print("SUMMARY")
print("==============================")

print(f"Total Completion Time : {total_time} sec")
print(f"Average Job Time      : {avg_time} sec")
print(f"Jobs Executed         : {len(results)}")