# Detección de vida facial (anti-spoofing)

Proyecto de clasificación binaria que compara una CNN entrenada desde cero con MobileNetV2 para distinguir rostros reales de ataques de presentación con fotografías impresas en NUAA Photograph Imposter Database.

**Pregunta:** ¿puede una CNN pequeña distinguir rostros reales de ataques impresos y cuánto cambia el resultado al usar transfer learning con MobileNetV2?

## Dataset y licencia

Se usó NUAA Photograph Imposter Database, en su versión de rostros normalizados de 64×64 píxeles en escala de grises. El notebook convierte las imágenes a RGB y las redimensiona a **96×96** para ambos modelos.

El conjunto local contiene 5.105 imágenes reales y 7.509 imágenes de ataque, asociadas a 16 personas. Fuente y condiciones de uso: [página oficial de NUAA](http://parnec.nuaa.edu.cn/xtan/NUAAImposterDB_download.html). La base limita su uso a investigación no comercial; no redistribuyas imágenes ni el enlace de descarga sin permiso.

**Aviso antes de publicar:** aunque `.gitignore` excluye las carpetas de imágenes para nuevas incorporaciones, las 12.614 imágenes ya aparecen como archivos rastreados por Git en este repositorio. No publiques ni subas el repositorio mientras contenga esos archivos; `.gitignore` no los retira del historial ni del índice.

## Partición y protocolo

La partición se hizo por persona con `GroupShuffleSplit`, antes de aplicar aumentación. Así ninguna persona aparece en más de un conjunto. La proporción solicitada era aproximada 70/15/15, pero al agrupar por las 16 personas los tamaños reales resultaron:

| Conjunto | Imágenes | Personas | Porcentaje de ataques |
|---|---:|---:|---:|
| Entrenamiento | 8.211 | 10 | 59,0 % |
| Validación | 1.686 | 3 | 58,3 % |
| Prueba | 2.717 | 3 | 61,9 % |

Es una partición propia del proyecto, no el protocolo oficial de NUAA. El conjunto de prueba se reservó para la evaluación final. La aumentación se aplica solo durante el entrenamiento.

## Modelos y entrenamiento

- **CNN desde cero:** tres bloques convolucionales (32, 64 y 128 filtros), max-pooling, Global Average Pooling, dropout y salida sigmoide; 101.569 parámetros.
- **MobileNetV2 congelada:** pesos preentrenados en ImageNet y una cabeza binaria nueva; 2.259.265 parámetros.
- **MobileNetV2 con fine-tuning:** se entrenó la cabeza y se descongelaron las últimas 30 capas; 2.259.265 parámetros.

Los modelos usan la misma partición, aumentación horizontal/rotación/brillo/contraste y pesos de clase. El umbral 0,5 se informa como referencia. También se eligió un umbral EER usando solo validación y se aplicó sin cambios a prueba. La mejor variante se eligió por AUC de validación.

La ejecución registrada usó TensorFlow 2.22.0 en Python 3.14.6, sin GPU. La CNN paró en la época 7 por early stopping; MobileNetV2 congelada completó 30 épocas y el fine-tuning paró en la 21.

## Resultados en prueba

Métricas con umbral fijo 0,5. La clase positiva es **ataque**; por tanto, recall mide la proporción de ataques detectados.

| Modelo | Exactitud | Precisión | Recall | F1 | AUC | APCER | BPCER | HTER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN desde cero | 87,08 % | 85,45 % | 95,36 % | 90,13 % | 0,8959 | 4,64 % | 26,35 % | 15,50 % |
| MobileNetV2 congelada | 95,69 % | 95,62 % | 97,50 % | 96,55 % | 0,9931 | 2,50 % | 7,24 % | 4,87 % |
| MobileNetV2 fine-tuning | **96,58 %** | **95,74 %** | **98,87 %** | **97,28 %** | **0,9973** | **1,13 %** | 7,14 % | **4,14 %** |

Con el umbral EER de validación, MobileNetV2 fine-tuned usó umbral 0,2706 y obtuvo 94,70 % de exactitud, 99,64 % de recall de ataques y 6,84 % de HTER en prueba. El umbral cambia el equilibrio entre tipos de error; por eso se reportan ambos protocolos y no se selecciona el umbral mirando la prueba.

![Curvas ROC en prueba](results/roc.png)

![Matrices de confusión en prueba](results/matrices_confusion.png)

![Curvas de entrenamiento y validación](results/curvas_train_val.png)

## Análisis de errores y límites

El mejor modelo por AUC de validación fue MobileNetV2 fine-tuned. Con su umbral EER de validación, cometió 6 falsos negativos (ataques clasificados como reales) y 138 falsos positivos (reales clasificados como ataques). 126 de los 144 errores pertenecen a la persona 0006. Esto sugiere investigar diferencias específicas de sujeto o captura —por ejemplo, pose, iluminación o alineación—, pero no demuestra cuál es la causa. Las imágenes de error se deben revisar localmente y no redistribuir.

La prueba incluye solo tres personas; el resultado puede depender mucho de la partición. Además, NUAA cubre ataques con fotografías impresas y no permite concluir rendimiento ante pantallas, videos u otros ataques. Se usó una sola semilla y no se hizo validación cruzada.

## Reproducir

1. Obtén NUAA desde la fuente oficial y coloca localmente `ClientNormalized/` e `ImposterNormalized/` bajo `NormalizedFace/`. No subas las imágenes.
2. Abre `proyecto_antispoofing.ipynb` y selecciona un kernel Python con TensorFlow, NumPy, pandas, Matplotlib, Pillow y scikit-learn instalados.
3. Ejecuta las celdas en orden. Si los datos están en otra ruta, define `NUAA_DIR` antes de ejecutar el notebook.
4. El notebook guarda métricas, partición, gráficas y pesos en `results/`. El entrenamiento puede tardar varios minutos o más según el hardware.

Documentos complementarios: [informe](Informe.md) y [guion de presentación](Presentacion.md).
