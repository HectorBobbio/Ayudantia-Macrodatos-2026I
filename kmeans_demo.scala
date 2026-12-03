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

println(s"Filas: ${data.count()}  |  Particiones: ${data.rdd.getNumPartitions}")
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
println(f"\nK-Means entrenado en $secs%.2f s")

println("\nLos clusters reales estan alrededor del (0,0) (6,6) (0,8) (9,1):")
model.clusterCenters.foreach(c => println(f"  (${c(0)}%.2f, ${c(1)}%.2f)"))

// 4) Quality + sizes
val preds = model.transform(features)
println("\nPuntos por cluster hallado:")
preds.groupBy("prediction").count().orderBy("prediction").show()

println("Grupo original vs cluster encontrado por K-Means:")
preds.groupBy("true_group").pivot("prediction").count().orderBy("true_group").show()

