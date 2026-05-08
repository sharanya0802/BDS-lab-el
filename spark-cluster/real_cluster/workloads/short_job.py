from pyspark.sql import SparkSession
import time

spark = SparkSession.builder.appName("short_job").getOrCreate()

start = time.time()

data = spark.range(1000000)
count = data.count()

time.sleep(2)

end = time.time()

print("SHORT JOB")
print("Count:", count)
print("Execution Time:", end - start)

spark.stop()