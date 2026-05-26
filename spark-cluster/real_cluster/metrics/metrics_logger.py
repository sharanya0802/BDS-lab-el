import csv
import os
import time

LOG_FILE = "metrics/results.csv"

def log_metrics(
    scheduler,
    job_name,
    waiting_time,
    turnaround_time,
    execution_time,
):

    file_exists = os.path.isfile(LOG_FILE)

    with open(LOG_FILE, "a", newline="") as f:

        writer = csv.writer(f)

        if not file_exists:

            writer.writerow([
                "scheduler",
                "job",
                "waiting_time",
                "turnaround_time",
                "execution_time"
            ])

        writer.writerow([
            scheduler,
            job_name,
            waiting_time,
            turnaround_time,
            execution_time
        ])