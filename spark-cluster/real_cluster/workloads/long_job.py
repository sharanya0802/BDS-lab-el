from pyspark.sql import SparkSession
from pyspark.sql.functions import rand
import time

spark = SparkSession.builder.appName("LongJob").getOrCreate()

start = time.time()

df = spark.range(5000000)

df = df.withColumn("value", rand())

for _ in range(5):

    df = df.repartition(16)

    df = (
        df.groupBy((df.id % 500).alias("group"))
          .avg("value")
    )

result = df.collect()

end = time.time()

print(f"LONG JOB TIME: {round(end - start, 2)} sec")

spark.stop()