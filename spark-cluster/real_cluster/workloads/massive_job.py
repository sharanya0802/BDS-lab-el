from pyspark.sql import SparkSession
import time

spark = SparkSession.builder.appName("MassiveJob").getOrCreate()

df = spark.range(10000000)

print(df.repartition(32).count())

time.sleep(8)

spark.stop()