def explain_decision(
    job,
    avg_runtime,
    avg_cpu,
    queue_size
):

    reasons = []

    if job["estimated_time"] < avg_runtime:

        reasons.append(
            "Short runtime job prioritized"
        )

    if job["cpu"] > avg_cpu:

        reasons.append(
            "High CPU demand detected"
        )

    if queue_size > 5:

        reasons.append(
            "Large queue workload"
        )

    if len(reasons) == 0:

        reasons.append(
            "Balanced scheduling decision"
        )

    return (
        f"{job['name']} -> "
        + ", ".join(reasons)
    )