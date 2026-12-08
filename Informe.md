# Informe: detección de vida facial con CNN

## Resumen

Se compararon una CNN pequeña entrenada desde cero y dos variantes de MobileNetV2 para distinguir rostros reales de ataques de presentación con fotografías impresas del conjunto NUAA. La mejor variante fue MobileNetV2 con fine-tuning: obtuvo 96,58 % de exactitud y AUC 0,9973 en la prueba con umbral 0,5. Estos resultados corresponden a una partición por persona de una sola semilla y no deben interpretarse como garantía de rendimiento fuera de NUAA.

## Problema y pregunta

Los sistemas de reconocimiento facial pueden ser engañados presentando una fotografía de una persona frente a la cámara. La pregunta experimental es: **¿puede una CNN entrenada desde cero detectar ataques impresos con rendimiento aceptable, y cuánto cambia el resultado al usar transfer learning con MobileNetV2?**

La clase positiva se definió como ataque (`1`); rostro real corresponde a `0`. Por ello, un falso negativo es un ataque aceptado como real.

## Dataset y protocolo

Se utilizó NUAA Photograph Imposter Database, con caras normalizadas de 64×64 píxeles en escala de grises. La versión local contiene 5.105 imágenes reales y 7.509 imágenes de ataque, en 16 grupos de persona. El notebook convierte las imágenes a RGB y las redimensiona a 96×96 para ambos modelos.

NUAA publica listas de entrenamiento y prueba, pero este experimento creó una partición propia por persona con `GroupShuffleSplit`, evitando que una persona aparezca en varios conjuntos. La partición fue aproximadamente 70/15/15, pero el número discreto de personas produjo estos tamaños:

| Conjunto | Imágenes | Personas | Ataques |
|---|---:|---:|---:|
| Entrenamiento | 8.211 | 10 | 59,0 % |
| Validación | 1.686 | 3 | 58,3 % |
| Prueba | 2.717 | 3 | 61,9 % |

La aumentación se aplicó dentro de los modelos y solo durante entrenamiento. Se usaron flip horizontal, rotación, brillo y contraste. Para reducir el efecto del desbalance se aplicaron pesos de clase. El umbral 0,5 se presenta como referencia; también se calculó un umbral de igual error (EER) a partir de validación y se aplicó sin cambios al conjunto de prueba. La elección de mejor modelo se basó en AUC de validación, no en la prueba.

## Modelos

1. **CNN desde cero:** tres capas convolucionales con 32, 64 y 128 filtros, ReLU, max-pooling, Global Average Pooling, una capa densa de 64 unidades, dropout y salida sigmoide. Tiene 101.569 parámetros.
2. **MobileNetV2 congelada:** base preentrenada con ImageNet, congelada; se entrenó una cabeza con Global Average Pooling, dropout y salida sigmoide. Tiene 2.259.265 parámetros.
3. **MobileNetV2 con fine-tuning:** parte de los pesos de la variante congelada y ajusta las últimas 30 capas de la base con tasa de aprendizaje menor. Tiene 2.259.265 parámetros.

Todos recibieron las mismas imágenes, partición y aumentación. La ejecución se hizo con TensorFlow 2.22.0 en Python 3.14.6 sin GPU. La CNN paró en la época 7 por early stopping; MobileNetV2 congelada completó 30 épocas y el fine-tuning paró en la 21.

## Resultados

### Umbral fijo de 0,5

| Modelo | Exactitud | Precisión | Recall | F1 | AUC | APCER | BPCER | HTER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN desde cero | 87,08 % | 85,45 % | 95,36 % | 90,13 % | 0,8959 | 4,64 % | 26,35 % | 15,50 % |
| MobileNetV2 congelada | 95,69 % | 95,62 % | 97,50 % | 96,55 % | 0,9931 | 2,50 % | 7,24 % | 4,87 % |
| MobileNetV2 fine-tuning | **96,58 %** | **95,74 %** | **98,87 %** | **97,28 %** | **0,9973** | **1,13 %** | 7,14 % | **4,14 %** |

APCER es la fracción de ataques clasificados erróneamente como reales; BPCER es la fracción de rostros reales clasificados como ataque; HTER es el promedio de ambas tasas.

### Umbral elegido con EER de validación

Para MobileNetV2 fine-tuned, el umbral EER elegido en validación fue 0,2706. En prueba obtuvo 94,70 % de exactitud, 92,39 % de precisión, 99,64 % de recall de ataques, F1 95,88 %, AUC 0,9973, APCER 0,36 %, BPCER 13,32 % y HTER 6,84 %. El umbral distinto de 0,5 aumenta la detección de ataques, pero también rechaza más rostros reales.

![Curvas ROC en el conjunto de prueba](results/roc.png)

![Matrices de confusión en el conjunto de prueba](results/matrices_confusion.png)

![Curvas de entrenamiento y validación](results/curvas_train_val.png)

## Análisis de errores

Se seleccionó MobileNetV2 fine-tuned por su AUC de validación. Al umbral EER de validación produjo 6 falsos negativos y 138 falsos positivos. 126 de los 144 errores pertenecen a la persona 0006. Esta concentración plantea la hipótesis de que pose, iluminación, alineación u otras condiciones de captura particulares de esa persona afecten al modelo; es una hipótesis para inspección, no una causa establecida. Conviene revisar las muestras localmente y comparar sus condiciones con las de los otros sujetos.

## Conclusiones

- La CNN entrenada desde cero superó el criterio de 85 % de exactitud con umbral 0,5 (87,08 %), pero quedó por debajo de MobileNetV2 en AUC, F1 y HTER.
- MobileNetV2 congelada ya mejoró de forma marcada la CNN desde cero. El fine-tuning añadió una mejora en esta partición: la exactitud subió de 95,69 % a 96,58 % y AUC de 0,9931 a 0,9973.
- El umbral de operación debe depender del costo relativo de aceptar ataques frente a rechazar rostros legítimos; el umbral 0,5 y el umbral EER producen compromisos diferentes.
- La comparación es interna a esta partición. La prueba contiene solo tres personas, se ejecutó una sola semilla y el dataset solo representa ataques impresos; no se puede generalizar a otros sujetos, cámaras, pantallas o ataques de video.

## Reproducibilidad y uso de datos

Ejecutar `proyecto_antispoofing.ipynb` de principio a fin con las carpetas NUAA disponibles localmente. El notebook guarda métricas y gráficas en `results/`. Las imágenes faciales de NUAA se limitan a uso de investigación y no deben redistribuirse. Ver la advertencia de publicación en el [README](README.md): las imágenes aparecen actualmente rastreadas por Git, por lo que el repositorio no debe publicarse con ellas.
