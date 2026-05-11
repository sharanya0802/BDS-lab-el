from pyspark.sql import SparkSession
import time

spark = SparkSession.builder.appName("CPUHeavyJob").getOrCreate()

data = spark.range(5000000)

result = data.repartition(16).groupBy().sum().collect()

print(result)

time.sleep(4)

spark.stop()