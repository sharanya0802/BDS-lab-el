from pyspark.sql import SparkSession
from pyspark.sql.functions import rand
import time

spark = SparkSession.builder.appName("MediumJob").getOrCreate()

start = time.time()

df = spark.range(1000000)

df = df.withColumn("value", rand())

df = df.repartition(8)

result = (
    df.groupBy((df.id % 100).alias("group"))
      .avg("value")
)

result.show()

end = time.time()

print(f"MEDIUM JOB TIME: {round(end - start, 2)} sec")

spark.stop()