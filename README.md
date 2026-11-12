# TP3 - Visión Computacional con CNNs (EuroSAT)

Tecnología Digital VI - Inteligencia Artificial (2S 2026), Universidad Torcuato Di Tella.

## Qué hicimos

Clasificación de imágenes satelitales del dataset EuroSAT (versión RGB, 27.000 imágenes de 64x64 en 10 clases de uso del suelo) con PyTorch:

1. Una CNN propia entrenada desde cero, con data augmentation, curvas de loss y accuracy, y monitoreo del flujo de gradientes.
2. Evaluación en test: accuracy, F1 macro, matriz de confusión, análisis de errores y visualización del espacio latente (PCA y t-SNE).
3. Transfer learning con una ResNet18 preentrenada en ImageNet, comparada con la CNN propia en velocidad de convergencia, métricas finales y tiempo por época.

## Archivos

| Archivo | Contenido |
| --- | --- |
| `tp3_eurosat.ipynb` | Notebook con todo el código y las salidas ya ejecutadas |
| `TP3_Informe_EuroSAT.pdf` | Informe con el análisis y las figuras |

## Cómo correrlo

El notebook está hecho para Google Colab.

1. Subir `tp3_eurosat.ipynb` a Colab.
2. Entorno de ejecución > Cambiar tipo de entorno > GPU (T4).
3. Ejecutar todas las celdas y aceptar el permiso de Google Drive.

El dataset se descarga de Kaggle (`apollo2506/eurosat-dataset`) con `kagglehub`. Las imágenes procesadas, los pesos y el historial de cada modelo se guardan en `Mi unidad/tp3_eurosat_cache`. Si esa carpeta ya existe, el notebook carga los pesos guardados en vez de reentrenar. Si no existe, descarga el dataset y entrena los dos modelos de cero (unos 10 a 15 minutos en una T4); los resultados pueden variar un poco.

## Datos y configuración

- División estratificada 70% train (18.900), 15% validación (4.050) y 15% test (4.050), con semilla 22.
- Normalización con media y desvío de ImageNet. Los dos modelos usan los mismos DataLoaders.
- Augmentation solo en train: flips horizontales y verticales y rotaciones de 90 grados.
- CNN propia: 4 bloques Conv-BatchNorm-ReLU-MaxPool (32, 64, 128 y 256 filtros), pooling global y dos capas densas. 423.562 parámetros. 20 épocas con Adam (lr 1e-3) y cosine annealing.
- ResNet18: se entrena solo `layer4` y la capa final nueva (8.398.858 parámetros entrenables). 8 épocas con Adam (lr 1e-4 para `layer4` y 1e-3 para la capa nueva).

## Resultados principales

| Métrica | CNN propia | ResNet18 |
| --- | --- | --- |
| Accuracy en test | 95,65% | 95,83% |
| F1 macro en test | 0,955 | 0,956 |
| Tiempo hasta 95% de val | ~160 s (16 épocas) | ~15 s (1 época) |
| Parámetros entrenables | 423.562 | 8.398.858 |

La diferencia entre los dos modelos en test no es significativa (test de McNemar exacto, p = 0,70). Ambos confunden sobre todo Highway con River y PermanentCrop con HerbaceousVegetation. El detalle y las figuras están en el informe.
