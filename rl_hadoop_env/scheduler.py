class Scheduler:

    def __init__(self):

        # Simulated cluster resources
        self.total_cpu = 64
        self.total_memory = 128

        self.available_cpu = self.total_cpu
        self.available_memory = self.total_memory

        self.running_jobs = []

    def can_schedule(self, job):

        return (
            job.cpu_required <= self.available_cpu
            and
            job.memory_required <= self.available_memory
        )

    def schedule_job(self, job):

        self.available_cpu -= job.cpu_required

        self.available_memory -= job.memory_required

        self.running_jobs.append(job)

    def step(self):

        completed_jobs = []

        for job in self.running_jobs[:]:

            job.step()

            if job.is_complete():

                self.available_cpu += job.cpu_required

                self.available_memory += job.memory_required

                completed_jobs.append(job)

                self.running_jobs.remove(job)

        return completed_jobs