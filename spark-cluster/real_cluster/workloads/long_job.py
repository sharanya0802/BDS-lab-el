from pyspark.sql import SparkSession
import time

spark = SparkSession.builder.appName("long_job").getOrCreate()

start = time.time()

data = spark.range(50000000)

result = (
    data.repartition(16)
    .groupBy()
    .sum()
    .collect()
)

time.sleep(10)

end = time.time()

print("LONG JOB")
print("Execution Time:", end - start)

spark.stop()