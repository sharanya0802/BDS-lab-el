from pyspark.sql import SparkSession
from pyspark.sql.functions import col
import time

spark = SparkSession.builder.appName("ShortJob").getOrCreate()

start = time.time()

df = spark.range(100000)

result = (
    df.filter(col("id") % 2 == 0)
      .groupBy()
      .sum()
)

result.show()

end = time.time()

print(f"SHORT JOB TIME: {round(end - start, 2)} sec")

spark.stop()