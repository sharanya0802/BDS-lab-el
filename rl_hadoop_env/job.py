import random


class Job:

    def __init__(self, job_id):

        self.job_id = job_id

        # Simulated execution time
        self.duration = random.randint(5, 30)

        # Higher = more important
        self.priority = random.randint(1, 10)

        # Resource requirements
        self.cpu_required = random.randint(1, 8)

        self.memory_required = random.randint(1, 16)

        # Runtime tracking
        self.remaining_time = self.duration

        self.waiting_time = 0

    def step(self):

        self.remaining_time -= 1

    def is_complete(self):

        return self.remaining_time <= 0