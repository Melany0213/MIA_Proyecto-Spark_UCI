package cu.uci.proyectofinal; // Ajusta 'proyectofinal' a tu carpeta real

import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import static org.apache.spark.sql.functions.*;

import org.apache.spark.ml.feature.StringIndexer;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.classification.DecisionTreeClassifier;
import org.apache.spark.ml.classification.RandomForestClassifier;
import org.apache.spark.ml.classification.LogisticRegression;
import org.apache.spark.ml.classification.DecisionTreeClassificationModel;
import org.apache.spark.ml.classification.RandomForestClassificationModel;
import org.apache.spark.ml.classification.LogisticRegressionModel;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;
import java.io.File;

public class ProyectoFinal {

public static void main(String[] args) {
        // Inicializar Spark
        SparkSession spark = SparkSession.builder()
                .appName("Proyecto Final Big Data - Online Retail")
                .master("local[*]")
                .getOrCreate();

        // Para evitar que la terminal se llene de logs innecesarios
        spark.sparkContext().setLogLevel("ERROR");

        System.out.println("=== INICIANDO PROYECTO FINAL ===");

        // -------------------------------------------------------------------
        // PASO 1a: Crear Dataframe, mostrar esquema y 10 filas
        // -------------------------------------------------------------------
        String[] candidateDirs = new String[]{"datos_retail", "../datos_retail", "."};
        String csvPattern = null;
        for (String dir : candidateDirs) {
                File folder = new File(dir);
                File[] csvFiles = folder.listFiles((currentDir, name) -> name.toLowerCase().endsWith(".csv"));
                if (csvFiles != null && csvFiles.length > 0) {
                        csvPattern = dir.replace("\\", "/") + "/*.csv";
                        break;
                }
        }

        if (csvPattern == null) {
                throw new IllegalStateException("No se encontraron archivos CSV. Se buscaron en: datos_retail, ../datos_retail y carpeta actual.");
        }

        System.out.println("Leyendo datos desde: " + csvPattern);

        Dataset<Row> dfRaw = spark.read()
                .option("header", "true")
                .option("inferSchema", "true")
                .option("sep", ";") // <--- ESTA ES LA LÍNEA MÁGICA PARA TUS ARCHIVOS
                .csv(csvPattern);

        System.out.println("\n--- 1a. Esquema y primeras 10 filas ---");
        dfRaw.printSchema();
        dfRaw.show(10);

        // -------------------------------------------------------------------
        // PASO 1c: Transformaciones y limpieza (Valores ausentes y anómalos)
        // -------------------------------------------------------------------
        // Aseguramos que Precio y Cantidad se traten como números (por si Excel los guardó como texto)
        Dataset<Row> dfCasteado = dfRaw
                .withColumn("Quantity", col("Quantity").cast("double"))
                .withColumn("Price", regexp_replace(col("Price"), ",", ".").cast("double")); // Cambia coma decimal por punto si la hubiera

        Dataset<Row> dfLimpio = dfCasteado.na().drop() // Eliminar nulos
                .filter(col("Quantity").gt(0))    // Eliminar devoluciones (cantidades negativas)
                .filter(col("Price").gt(0));      // Eliminar precios cero o erróneos

        // Crear nuestra Etiqueta de Clasificación: 1 si es UK, 0 si es Extranjero
        Dataset<Row> dfConEtiqueta = dfLimpio.withColumn("Is_UK", 
                when(col("Country").equalTo("United Kingdom"), "Yes").otherwise("No"));

        // -------------------------------------------------------------------
        // PASO 1b: Valores del atributo predictor o etiqueta
        // -------------------------------------------------------------------
        System.out.println("\n--- 1b. Valores posibles de la etiqueta de clasificación (Is_UK) ---");
        dfConEtiqueta.select("Is_UK").distinct().show();

        // -------------------------------------------------------------------
        // PASO 1d: Transformar valores nominales (Extracción de características)
        // -------------------------------------------------------------------
        // Convertimos el "Yes/No" de la etiqueta a números (1.0 / 0.0)
        StringIndexer labelIndexer = new StringIndexer()
                .setInputCol("Is_UK")
                .setOutputCol("label");
        Dataset<Row> dfIndexado1 = labelIndexer.fit(dfConEtiqueta).transform(dfConEtiqueta);

        // Convertimos el StockCode (Texto) a números para que el algoritmo lo entienda
        StringIndexer stockIndexer = new StringIndexer()
                .setInputCol("StockCode")
                .setOutputCol("StockCodeIndex")
                .setHandleInvalid("keep"); // Por si hay códigos raros
        Dataset<Row> dfFinal = stockIndexer.fit(dfIndexado1).transform(dfIndexado1);

        // -------------------------------------------------------------------
        // PASO 2a: VectorAssembler y división 70% / 30%
        // -------------------------------------------------------------------
        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(new String[]{"Quantity", "Price", "StockCodeIndex"})
                .setOutputCol("features")
                .setHandleInvalid("skip"); // Salta valores nulos que hayan quedado

        Dataset<Row> datosEnsamblados = assembler.transform(dfFinal);

        System.out.println("\n--- 2a. Dividiendo datos (70% Entrenamiento, 30% Pruebas) ---");
        Dataset<Row>[] splits = datosEnsamblados.randomSplit(new double[]{0.7, 0.3}, 1234L);
        Dataset<Row> trainingData = splits[0];
        Dataset<Row> testData = splits[1];

        // -------------------------------------------------------------------
        // PASO 2b y 2c: Entrenar 3 algoritmos y evaluarlos
        // -------------------------------------------------------------------
        MulticlassClassificationEvaluator evaluator = new MulticlassClassificationEvaluator()
                .setLabelCol("label")
                .setPredictionCol("prediction")
                .setMetricName("accuracy");

        // --- Algoritmo 1: Árbol de Decisión ---
        System.out.println("\n--- Entrenando Modelo 1: Decision Tree ---");
        DecisionTreeClassifier dt = new DecisionTreeClassifier()
                .setLabelCol("label")
                .setFeaturesCol("features")
                .setMaxDepth(5)
                .setMaxBins(5000); 
        DecisionTreeClassificationModel dtModel = dt.fit(trainingData);
        Dataset<Row> predictionsDt = dtModel.transform(testData);
        double accuracyDt = evaluator.evaluate(predictionsDt);
        System.out.println("Accuracy de Decision Tree: " + accuracyDt);

        // --- Algoritmo 2: Random Forest ---
        System.out.println("\n--- Entrenando Modelo 2: Random Forest ---");
        RandomForestClassifier rf = new RandomForestClassifier()
                .setLabelCol("label")
                .setFeaturesCol("features")
                .setNumTrees(10)
                .setMaxBins(5000); 
        RandomForestClassificationModel rfModel = rf.fit(trainingData);
        Dataset<Row> predictionsRf = rfModel.transform(testData);
        double accuracyRf = evaluator.evaluate(predictionsRf);
        System.out.println("Accuracy de Random Forest: " + accuracyRf);

        // --- Algoritmo 3: Regresión Logística ---
        System.out.println("\n--- Entrenando Modelo 3: Logistic Regression ---");
        LogisticRegression lr = new LogisticRegression()
                .setLabelCol("label")
                .setFeaturesCol("features")
                .setMaxIter(10); 
        LogisticRegressionModel lrModel = lr.fit(trainingData);
        Dataset<Row> predictionsLr = lrModel.transform(testData);
        double accuracyLr = evaluator.evaluate(predictionsLr);
        System.out.println("Accuracy de Logistic Regression: " + accuracyLr);

        System.out.println("\n=== PROYECTO FINAL COMPLETADO ===");
        spark.stop();
}
}