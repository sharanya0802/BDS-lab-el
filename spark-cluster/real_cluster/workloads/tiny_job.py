from pyspark.sql import SparkSession
import time

spark = SparkSession.builder.appName("TinyJob").getOrCreate()

data = spark.range(10000)

print(data.count())

time.sleep(1)

spark.stop()