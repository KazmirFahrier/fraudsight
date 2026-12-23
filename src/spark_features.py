"""Phase 8 — light big-data with PySpark.

Re-implements the point-in-time velocity features from src/features.py using a
Spark window function, and trains a Spark MLlib GBT. The teaching point: the
leakage-safe boundary must survive the move to distributed compute.

  rangeBetween(-86400, -1)  == prior 24h, EXCLUDING the current row (seconds).
  Using 0 as the upper bound would include the current row, so "prior" would no
  longer mean prior; rowsBetween would count ROWS instead of seconds.

Run:  python -m src.spark_features     (needs pyspark + Java)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.data import make_synthetic
from src.features import add_point_in_time_features


def spark_point_in_time(sdf, id_col="card_id", ts_col="ts_unix", amount_col="amount"):
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    w = (Window.partitionBy(id_col).orderBy(ts_col)
         .rangeBetween(-86400, -1))          # prior 24h, current row EXCLUDED
    return (sdf
            .withColumn("spend_prior", F.coalesce(F.sum(amount_col).over(w), F.lit(0.0)))
            .withColumn("count_prior", F.coalesce(F.count(amount_col).over(w), F.lit(0))))


def main():
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master("local[2]")
             .appName("FraudSight-Spark").config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", "4")   # tiny data: don't fan out to 200
             .config("spark.default.parallelism", "4")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    pdf = make_synthetic(n=4000, seed=7).reset_index(drop=True)
    pdf["ts_unix"] = (pdf["ts"].astype("int64") // 10**9)
    pdf["txn_id"] = np.arange(len(pdf))

    # ground truth from the tested pandas implementation
    ref = add_point_in_time_features(pdf, window="24h").sort_values("txn_id")

    sdf = spark_point_in_time(spark.createDataFrame(pdf))
    got = sdf.select("txn_id", "spend_prior", "count_prior").toPandas().sort_values("txn_id")

    # verify Spark == pandas transaction by transaction, on both features
    same = (np.isclose(got["count_prior"].to_numpy(), ref["count_prior"].to_numpy())
            & np.isclose(got["spend_prior"].to_numpy(), ref["spend_prior"].to_numpy()))
    agree = bool(same.all())
    print(f"Spark vs pandas, rows with identical count and spend: {int(same.sum())} of {len(same)}")

    # train a Spark MLlib GBT on the Spark features
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.classification import GBTClassifier
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    # sdf already carries is_fraud from the source frame — no join needed (avoids
    # an AMBIGUOUS_REFERENCE on a duplicated label column).
    from pyspark.sql import functions as F
    data = (sdf.withColumn("log_amount", F.log1p("amount"))
            .withColumn("hour", (sdf["ts_unix"] % 86400 / 3600).cast("int")))
    feats = ["amount", "log_amount", "hour", "spend_prior", "count_prior"]
    data = VectorAssembler(inputCols=feats, outputCol="features").transform(data).cache()
    # same temporal split as src/train.py: the first 80% of payments train, the rest test
    cut = int(len(pdf) * 0.8)
    train, test = data.filter(F.col("txn_id") < cut), data.filter(F.col("txn_id") >= cut)
    gbt = GBTClassifier(labelCol="is_fraud", featuresCol="features", maxIter=8, maxDepth=3)
    model = gbt.fit(train)
    ev = BinaryClassificationEvaluator(labelCol="is_fraud", metricName="areaUnderPR")
    pr = ev.evaluate(model.transform(test))
    print(f"Spark MLlib GBT test PR-AUC: {pr:.3f}")
    spark.stop()
    return {"spark_pandas_match": agree, "spark_gbt_pr_auc": float(pr)}


if __name__ == "__main__":
    main()
