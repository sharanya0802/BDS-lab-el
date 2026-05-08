from pyspark.sql import SparkSession
import time

spark = SparkSession.builder.appName("medium_job").getOrCreate()

start = time.time()

data = spark.range(10000000)

result = (
    data.repartition(8)
    .groupBy()
    .sum()
    .collect()
)

time.sleep(5)

end = time.time()

print("MEDIUM JOB")
print("Execution Time:", end - start)

spark.stop()