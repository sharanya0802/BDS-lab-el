def detect_workload_type(jobs):

    avg_runtime = (
        sum(
            job["estimated_time"]
            for job in jobs
        )
        /
        len(jobs)
    )

    if avg_runtime < 5:

        return "SHORT"

    elif avg_runtime < 10:

        return "MIXED"

    else:

        return "HEAVY"