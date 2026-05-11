from pyspark.sql import SparkSession
import time

spark = SparkSession.builder.appName("BurstJob").getOrCreate()

data = spark.range(1000000)

print(data.count())

time.sleep(2)

spark.stop()