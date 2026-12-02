// Run from the folder containing points.csv:
//   spark-shell --master "local[*]" -i kmeans_demo.scala
// (spark-shell already provides the `spark` session)

import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature.VectorAssembler
import org.apache.spark.ml.clustering.KMeans
import org.apache.spark.ml.evaluation.ClusteringEvaluator

val path = "hdfs:///ejemplo-scala/points.csv"       // change to a full path if needed
val numPartitions = 8         // partitions = units of parallel work

// 1) Load the CSV
val data = spark.read
  .option("header", "true")
  .option("inferSchema", "true")
  .csv(path)
  .repartition(numPartitions)
  .cache()

println(s"Rows: ${data.count()}  |  Partitions: ${data.rdd.getNumPartitions}")
data.show(5)

// 2) Feature vector
val features = new VectorAssembler()
  .setInputCols(Array("x", "y"))
  .setOutputCol("features")
  .transform(data)
  .cache()
features.count()

// 3) K-Means
val t0 = System.nanoTime()
val model = new KMeans().setK(4).setSeed(1L).setMaxIter(20).fit(features)
val secs = (System.nanoTime() - t0) / 1e9
println(f"\nK-Means trained in $secs%.2f s")

println("\nCluster centers (true ones: (0,0) (8,8) (0,10) (10,-2)):")
model.clusterCenters.foreach(c => println(f"  (${c(0)}%.2f, ${c(1)}%.2f)"))

// 4) Quality + sizes
val preds = model.transform(features)
val silhouette = new ClusteringEvaluator().evaluate(preds)
println(f"\nSilhouette score: $silhouette%.3f")

println("\nPoints per predicted cluster:")
preds.groupBy("prediction").count().orderBy("prediction").show()

println("True cluster vs predicted cluster:")
preds.groupBy("true_cluster").pivot("prediction").count().orderBy("true_cluster").show()

// 5) Show the distribution: rows handled by each partition
println("Rows per partition:")
preds.groupBy(spark_partition_id().as("partition")).count().orderBy("partition").show()

println("Open http://localhost:4040 (Spark UI) to see the jobs, stages and tasks.")
