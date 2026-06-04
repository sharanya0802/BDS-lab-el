import random

def generate_dynamic_jobs(num_jobs=30):

    workload_pool = [

        "/opt/spark/workloads/tiny_job.py",
        "/opt/spark/workloads/short_job.py",
        "/opt/spark/workloads/burst_job.py",
        "/opt/spark/workloads/medium_job.py",
        "/opt/spark/workloads/io_job.py",
        "/opt/spark/workloads/cpu_heavy_job.py",
        "/opt/spark/workloads/analytics_job.py",
        "/opt/spark/workloads/long_job.py",
        "/opt/spark/workloads/massive_job.py"
    ]

    jobs = []

    for i in range(num_jobs):

        jobs.append({

            "name": f"job_{i}",

            "path": random.choice(workload_pool),

            "estimated_time": random.randint(1, 20),

            "cpu": random.randint(1, 4),

            "arrival_time": random.randint(0, 60)
        })

    return jobs