class Scheduler:

    def __init__(self):

        # Simulated cluster — modelled after a mid-size YARN cluster
        self.total_cpu    = 64
        self.total_memory = 256  # bumped up: jobs up to 32GB now realistic

        self.available_cpu    = self.total_cpu
        self.available_memory = self.total_memory

        self.running_jobs = []

        # Cumulative stats for info / reward signals
        self.total_completed  = 0
        self.total_slowdown   = 0.0

    def can_schedule(self, job):
        return (
            job.cpu_required    <= self.available_cpu
            and
            job.memory_required <= self.available_memory
        )

    def schedule_job(self, job):
        self.available_cpu    -= job.cpu_required
        self.available_memory -= job.memory_required
        self.running_jobs.append(job)

    def step(self):
        completed_jobs = []

        for job in self.running_jobs[:]:
            job.step()

            if job.is_complete():
                self.available_cpu    += job.cpu_required
                self.available_memory += job.memory_required
                self.total_completed  += 1
                self.total_slowdown   += job.slowdown()
                completed_jobs.append(job)
                self.running_jobs.remove(job)

        return completed_jobs

    @property
    def avg_slowdown(self):
        if self.total_completed == 0:
            return 0.0
        return self.total_slowdown / self.total_completed

    @property
    def cpu_utilization(self):
        return (self.total_cpu - self.available_cpu) / self.total_cpu

    @property
    def memory_utilization(self):
        return (self.total_memory - self.available_memory) / self.total_memory
