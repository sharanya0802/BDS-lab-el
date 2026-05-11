from pyspark.sql import SparkSession
from pyspark.sql.functions import rand
import time

spark = SparkSession.builder.appName("AnalyticsJob").getOrCreate()

df = spark.range(3000000).withColumn("value", rand())

df.groupBy().avg("value").show()

time.sleep(5)

spark.stop()