import org.apache.spark.ml.clustering.KMeans
import org.apache.spark.ml.feature.VectorAssembler
import org.apache.spark.sql.types.DoubleType

println("\n>>> [SPARK SCRIPT] Iniciando proceso de Machine Learning...")

// 1. Cargar datos desde HDFS
val dfRaw = spark.read.option("header", "true").csv("hdfs:///ejemplo-scala/clientes_ecommerce.csv")

// 2. Transformar tipos de datos
val dfNumerico = dfRaw
  .withColumn("gasto_mensual", $"gasto_mensual".cast(DoubleType))
  .withColumn("visitas_mes", $"visitas_mes".cast(DoubleType))

// 3. Ensamblar vectores de características
val assembler = new VectorAssembler()
  .setInputCols(Array("gasto_mensual", "visitas_mes"))
  .setOutputCol("features")

val datasetFinal = assembler.transform(dfNumerico)

// 4. Entrenar modelo KMeans
val kmeans = new KMeans().setK(3).setSeed(42L)
val modelo = kmeans.fit(datasetFinal)

// 5. Generar predicciones
val predicciones = modelo.transform(datasetFinal)

// 6. Mostrar resultados en consola
println("\n=========================================================")
println("   RESULTADO DE SEGMENTACIÓN DE CLIENTES (K-MEANS)       ")
println("=========================================================")
predicciones.select("id_cliente", "gasto_mensual", "visitas_mes", "prediction").show()

println(">>> Centros de cada grupo calculado (Gasto Promedio, Visitas Promedio):")
modelo.clusterCenters.foreach(println)
println("=========================================================\n")