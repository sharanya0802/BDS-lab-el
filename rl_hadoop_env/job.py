import random


# Job type profiles mimicking real Spark workload classes
JOB_PROFILES = {
    "batch":     {"duration": (20, 50), "cpu": (4, 16),  "memory": (8, 32),  "priority": (1, 4)},
    "interactive":{"duration": (2, 10),  "cpu": (1, 4),   "memory": (1, 8),   "priority": (6, 10)},
    "streaming": {"duration": (5, 15),  "cpu": (2, 8),   "memory": (4, 16),  "priority": (7, 10)},
    "etl":       {"duration": (10, 30), "cpu": (4, 12),  "memory": (8, 24),  "priority": (3, 6)},
}


class Job:

    def __init__(self, job_id):

        self.job_id = job_id

        # Pick a realistic job profile
        self.job_type = random.choice(list(JOB_PROFILES.keys()))
        profile = JOB_PROFILES[self.job_type]

        self.duration        = random.randint(*profile["duration"])
        self.priority        = random.randint(*profile["priority"])
        self.cpu_required    = random.randint(*profile["cpu"])
        self.memory_required = random.randint(*profile["memory"])

        self.remaining_time  = self.duration
        self.waiting_time    = 0

        # Track when the job was created (for slowdown metric)
        self.arrival_step    = 0

    def step(self):
        self.remaining_time -= 1

    def is_complete(self):
        return self.remaining_time <= 0

    # Slowdown = (waiting + execution) / execution — classic scheduling metric
    def slowdown(self):
        total_time = self.waiting_time + self.duration
        return total_time / max(self.duration, 1)
