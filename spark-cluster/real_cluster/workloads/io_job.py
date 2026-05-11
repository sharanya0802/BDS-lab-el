from pyspark.sql import SparkSession
import time

spark = SparkSession.builder.appName("IOJob").getOrCreate()

df = spark.range(2000000)

df.write.mode("overwrite").csv("/tmp/io_output")

time.sleep(3)

spark.stop()