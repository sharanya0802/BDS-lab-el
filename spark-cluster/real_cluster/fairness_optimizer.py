def apply_fairness(jobs):

    for job in jobs:

        fairness_score = (
            job["estimated_time"]
            /
            (job["cpu"] + 1)
        )

        job["fairness_score"] = fairness_score

    jobs.sort(
        key=lambda x: x["fairness_score"]
    )

    return jobs