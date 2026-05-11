import subprocess
import time

jobs = [

    ("tiny_job",
     "docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/spark/workloads/tiny_job.py"),

    ("short_job",
     "docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/spark/workloads/short_job.py"),

    ("cpu_heavy_job",
     "docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/spark/workloads/cpu_heavy_job.py"),

    ("medium_job",
     "docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/spark/workloads/medium_job.py"),

    ("io_job",
     "docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/spark/workloads/io_job.py"),

    ("burst_job",
     "docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/spark/workloads/burst_job.py"),

    ("analytics_job",
     "docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/spark/workloads/analytics_job.py"),

    ("long_job",
     "docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/spark/workloads/long_job.py"),

    ("massive_job",
     "docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/spark/workloads/massive_job.py")
]

results = []

print("\n==============================")
print("FIFO SCHEDULING STARTED")
print("==============================")

total_start = time.time()

for job_name, command in jobs:

    print(f"\nRunning {job_name}...")

    start = time.time()

    subprocess.run(command, shell=True)
    time.sleep(0.4)

    end = time.time()

    completion_time = round(end - start, 2)

    results.append((job_name, completion_time))

    print(f"{job_name} completed in {completion_time} sec")

total_end = time.time()

total_time = round(total_end - total_start, 2)
average_time = round(total_time / len(results), 2)

print("\n==============================")
print("FIFO RESULTS")
print("==============================")

for job, t in results:
    print(f"{job:<15} {t} sec")

print("\n==============================")
print("SUMMARY")
print("==============================")

print(f"Total Completion Time : {total_time} sec")
print(f"Average Job Time      : {average_time} sec")
print(f"Jobs Executed         : {len(results)}")