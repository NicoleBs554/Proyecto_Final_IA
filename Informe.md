# Detección de vida facial (anti-spoofing)

**CNN desde cero frente a transfer learning sobre NUAA Imposter**

Inteligencia Artificial — Proyecto final  
Profesor: Tomas Santana  
Integrantes: Taisir Ibrahim y Nicole Bianculli  
Diciembre de 2026

---

## 1. Introducción y problema

### 1.1 Pregunta

¿Es posible distinguir un rostro real de un ataque de presentación con fotografía impresa usando una red neuronal convolucional simple entrenada desde cero? ¿Cómo se compara con *transfer learning* a partir de un modelo preentrenado?

### 1.2 Criterio de éxito

- Exactitud ≥ 85 % en un conjunto de prueba separado por personas.
- Comparación justa: mismos datos, misma partición, mismo aumento de datos y misma métrica para todos los modelos.
- Métricas reportadas: exactitud, precisión, *recall* (clase ataque), F1, AUC-ROC, y las métricas estándar de anti-spoofing APCER, BPCER y HTER.

### 1.3 Motivación

Los sistemas de reconocimiento facial sin detección de vida (*anti-spoofing*) son vulnerables a ataques de presentación sencillos, como mostrar frente a la cámara una fotografía impresa de un usuario legítimo, lo que compromete la seguridad de controles de acceso y autenticación biométrica. En enfoques clásicos previos —como la línea base de tesis basada en descriptores locales de textura LBP (*Local Binary Patterns*) combinados con regresión logística— la separación entre piel real y papel impreso depende de características diseñadas manualmente que capturan microtexturas locales. Este proyecto evalúa si una CNN entrenada de extremo a extremo desde cero puede aprender representaciones discriminativas equivalentes o superiores sobre imágenes faciales de baja resolución, y en qué medida *transfer learning* con una arquitectura preentrenada (MobileNetV2) mejora la generalización hacia personas no vistas durante el entrenamiento.

---

## 2. Datos

### 2.1 Origen

Se utiliza la **NUAA Photograph Imposter Database** (Universidad de Aeronáutica y Astronáutica de Nanjing), una base clásica de *anti-spoofing* facial con imágenes de rostros reales (*clients*) y ataques de presentación mediante fotografías impresas (*impostors*).

- **Enlace oficial de descarga y condiciones de uso:** [NUAA Photograph Imposter Database](http://parnec.nuaa.edu.cn/xtan/NUAAImposterDB_download.html) (uso exclusivo para investigación no comercial; sin redistribución de imágenes).
- **Cita del dataset:** Tan, X., Li, Y., Liu, J., & Jiang, L. (2010). *Face Liveness Detection from a Single Image with Sparse Low Rank Bilinear Discriminative Model*. European Conference on Computer Vision (ECCV).
- **Formato usado:** subconjunto de caras geométricamente normalizadas a partir de las coordenadas de ambos ojos (`NormalizedFace/ClientNormalized/` e `NormalizedFace/ImposterNormalized/`), almacenadas como archivos `.bmp` de **64×64 píxeles en escala de grises**.

### 2.2 Composición

De acuerdo con la inspección ejecutada en la sección 1 del notebook ([proyecto_antispoofing.ipynb](proyecto_antispoofing.ipynb)) y el conteo de carpetas por sujeto:

| Clase | Imágenes | Personas | % del total |
|---|---:|---:|---:|
| Real (`0`) | 5.105 | 15 | 40,47 % |
| Ataque (`1`) | 7.509 | 15 | 59,53 % |
| **Total** | **12.614** | **16** | **100 %** |

*Nota:* Existen 16 identificadores de persona distintos (`0001` a `0016`). La persona `0013` solo tiene imágenes reales (472) y la persona `0016` solo tiene imágenes de ataque (468), por lo que cada clase contiene 15 sujetos y el conjunto completo suma 16 sujetos únicos.

### 2.3 Preparación

- Lectura de imágenes `.bmp` desde `NormalizedFace/`, conversión a RGB (3 canales) y reescalado a **96×96 píxeles** (tamaño requerido por MobileNetV2; las caras normalizadas originales son 64×64).
- Convención de etiquetas: `0 = real`, `1 = ataque` (clase positiva).
- Normalización integrada dentro de cada arquitectura: reescalado a `[0, 1]` para la CNN desde cero y a `[−1, 1]` (`Rescaling(1/127.5, offset=-1)`) para MobileNetV2.
- Pesos de clase inversamente proporcionales a la frecuencia en entrenamiento para compensar el desbalance (59,0 % ataques en entrenamiento): `{0: 1,2197, 1: 0,8474}`.

### 2.4 Partición sin fuga de información

La partición (≈ 70/15/15) se realizó por persona mediante `GroupShuffleSplit` (`random_state=42`): ninguna persona aparece en más de un conjunto. Un reparto aleatorio por imagen filtraría información, porque las capturas consecutivas de una misma persona y sesión son muy similares y el modelo podría memorizar identidades en lugar de aprender indicios de ataque. El aumento de datos se aplica únicamente durante el entrenamiento.

| Conjunto | Imágenes | Personas | % ataques |
|---|---:|---:|---:|
| Entrenamiento | 8.211 | 10 | 59,0 % |
| Validación | 1.686 | 3 | 58,3 % |
| Prueba | 2.717 | 3 | 61,9 % |

*Tabla 1. Resumen de la partición por persona ([results/split_summary.csv](results/split_summary.csv)). En prueba cayeron los sujetos `0001` (863 imágenes), `0002` (666) y `0006` (1.188).*

![Ejemplos del dataset NUAA: reales arriba y ataques abajo](results/ejemplos_dataset.png)

*Figura 1. Ejemplos de rostros reales (arriba) y ataques con fotografía impresa (abajo) tras el reescalado a 96×96.*

---

## 3. Métodos

### 3.1 Modelos

| Modelo | Descripción | Parámetros |
|---|---|---:|
| **CNN desde cero** | Bloque de aumento de datos, reescalado `[0, 1]`, 3 bloques `Conv2D` (32, 64, 128 filtros, 3×3, `padding="same"`, ReLU) con `MaxPooling2D`, `GlobalAveragePooling2D`, `Dense(64, ReLU)`, `Dropout(0.5)` y salida `Dense(1, sigmoide)`. | 101.569 |
| **MobileNetV2 (congelada)** | Base MobileNetV2 preentrenada en ImageNet (`include_top=False`) con pesos congelados (`training=False` para mantener `BatchNormalization` en inferencia); cabeza entrenable con `GlobalAveragePooling2D`, `Dropout(0.3)` y salida sigmoide. Es el modelo de referencia sin ajustar la base. | 2.259.265 |
| **MobileNetV2 (fine-tuning)** | Parte de los pesos entrenados de MobileNetV2 congelada (`results/mnet_frozen.weights.h5`); se descongelan las últimas 30 capas de la base (`base_ft.layers[-30:]`) y se entrena con tasa de aprendizaje `1e-5`. | 2.259.265 |

*Tabla 2. Modelos comparados y número total de parámetros ([results/parametros.csv](results/parametros.csv)).*

### 3.2 Entrenamiento

- Optimizador `Adam` (`lr = 1e-3` en la CNN desde cero y MobileNetV2 congelada; `lr = 1e-5` en MobileNetV2 con fine-tuning); pérdida `binary_crossentropy`; tamaño de lote (`batch_size`) de 64; máximo 30 épocas.
- `EarlyStopping` sobre `val_loss` con paciencia 5 y `restore_best_weights=True`.
- Aumento de datos implementado como capas internas de Keras (activo solo con `training=True`): volteo horizontal (`RandomFlip("horizontal")`), rotación ±5 % (`RandomRotation(0.05)`), brillo ±20 % (`RandomBrightness(0.2)`) y contraste ±20 % (`RandomContrast(0.2)`).
- Semilla fija (`SEED = 42`) en Python, NumPy y TensorFlow para reproducibilidad.

### 3.3 Evaluación

- El umbral de decisión se fija exclusivamente en el conjunto de validación mediante el punto de igual error (**EER**, umbral que minimiza $|FPR - (1 - TPR)|$) y se aplica sin cambios al conjunto de prueba; también se reportan los resultados con umbral fijo `0,5`.
- Métricas estándar de *anti-spoofing*: **APCER** (*Attack Presentation Classification Error Rate*, proporción de ataques aceptados como reales: $FN / (FN + TP)$), **BPCER** (*Bona Fide Presentation Classification Error Rate*, proporción de rostros reales rechazados como ataque: $FP / (FP + TN)$) y **HTER** $= (\text{APCER} + \text{BPCER}) / 2$.
- El conjunto de prueba se evalúa una sola vez por modelo. El mejor modelo para el análisis de errores y Grad-CAM se selecciona por **AUC en validación**, sin mirar los resultados de prueba.

---

## 4. Resultados

### 4.1 Comparación en el conjunto de prueba

| Modelo | Umbral EER | Exact. | Prec. | Recall | F1 | AUC | APCER | BPCER | HTER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN desde cero | 0,6446 | 82,55 % | 85,65 % | 86,26 % | 85,95 % | 0,8959 | 13,74 % | 23,46 % | 18,60 % |
| MobileNetV2 (congelada) | 0,5288 | **95,69 %** | **95,84 %** | 97,26 % | **96,55 %** | 0,9931 | 2,74 % | **6,85 %** | **4,79 %** |
| MobileNetV2 (fine-tuning) | 0,2706 | 94,70 % | 92,39 % | **99,64 %** | 95,88 % | **0,9973** | **0,36 %** | 13,32 % | 6,84 % |

*Tabla 3. Métricas en prueba con umbral EER fijado en validación ([results/resultados_test.csv](results/resultados_test.csv)).*

| Modelo | Umbral | Exact. | Prec. | Recall | F1 | AUC | APCER | BPCER | HTER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN desde cero | 0,5000 | 87,08 % | 85,45 % | 95,36 % | 90,13 % | 0,8959 | 4,64 % | 26,35 % | 15,50 % |
| MobileNetV2 (congelada) | 0,5000 | 95,69 % | 95,62 % | 97,50 % | 96,55 % | 0,9931 | 2,50 % | 7,24 % | 4,87 % |
| MobileNetV2 (fine-tuning) | 0,5000 | **96,58 %** | **95,74 %** | **98,87 %** | **97,28 %** | **0,9973** | **1,13 %** | **7,14 %** | **4,14 %** |

*Tabla 4. Métricas en prueba con umbral de referencia 0,5 ([results/resultados_test.csv](results/resultados_test.csv)).*

En capacidad discriminativa global (AUC = **0,9973**) y con umbral 0,5 (**96,58 %** de exactitud y **4,14 %** de HTER), **MobileNetV2 (fine-tuning)** obtiene los mejores resultados, superando ampliamente a la CNN desde cero en +9,50 puntos porcentuales de exactitud y +0,1014 de AUC. Sin embargo, al aplicar el umbral EER calibrado en validación (`0,2706`), MobileNetV2 (congelada) logra mejor HTER (4,79 % frente a 6,84 %) y exactitud (95,69 % frente a 94,70 %), porque el umbral bajo del modelo *fine-tuned* prioriza no dejar pasar ataques (APCER = 0,36 %) a costa de elevar los falsos rechazos (BPCER = 13,32 %). La ventaja de *transfer learning* frente a la CNN desde cero es clara y consistente en todas las métricas, mientras que la diferencia entre MobileNetV2 congelada y *fine-tuning* es menor (< 1 punto en exactitud a 0,5 y 0,0042 en AUC), por lo que debe interpretarse con cautela al haber solo 3 personas en prueba.

![Curvas de entrenamiento y validación de cada modelo](results/curvas_train_val.png)

*Figura 2. Curvas de pérdida en entrenamiento y validación de cada modelo.*

En la Figura 2 se observan comportamientos claramente distintos respecto al sobreajuste:
- **CNN desde cero:** se detuvo en la época 7 por `EarlyStopping` (paciencia 5 tras alcanzar su mejor `val_loss = 0,4260` en la época 2, cuyos pesos fueron restaurados). Desde la época 2 la pérdida de entrenamiento sigue cayendo (0,5940 → 0,2228) mientras la de validación empeora y oscila (0,4260 → 0,5483), mostrando sobreajuste temprano pese al *dropout* (0,5) y al aumento de datos.
- **MobileNetV2 (congelada):** completó las 30 épocas sin activar `EarlyStopping`. La pérdida de entrenamiento desciende suavemente hasta 0,0153 y la de validación decrece de forma continua de 0,5468 a 0,1346; aunque persiste una brecha entre ambas curvas (~0,12 en pérdida), el modelo no diverge sobre validación.
- **MobileNetV2 (fine-tuning):** parte de la pérdida baja de la fase congelada y lleva el entrenamiento casi a cero (0,0159 → 0,0003–0,0011). La pérdida de validación alcanza su mínimo en la época 16 (`0,0222`, con `val_auc = 0,9994`) y luego muestra picos y tendencia ascendente hasta `0,0632` en la época 21, donde `EarlyStopping` detiene la ejecución y restaura la época 16. El aumento de datos contiene el sobreajuste durante las primeras 15 épocas, pero al entrenar con solo 10 sujetos y validar con 3 aparecen oscilaciones pronunciadas en validación.

![Matrices de confusión en prueba](results/matrices_confusion.png)

*Figura 3. Matrices de confusión en el conjunto de prueba (usando el umbral EER fijado en validación).*

![Curvas ROC en prueba](results/roc.png)

*Figura 4. Curvas ROC en el conjunto de prueba.*

---

## 5. Análisis de errores

**Modelo analizado:** `MobileNetV2 (fine-tuning)` (mejor modelo según AUC en validación).  
Evaluado con su umbral EER de validación (`0,2706`) sobre las 2.717 imágenes de prueba, produjo **6 falsos negativos** (ataques clasificados como reales) y **138 falsos positivos** (rostros reales clasificados como ataque). Los 144 errores se distribuyen por sujeto de forma muy desigual: **126 errores en la persona `0006`**, 14 en la `0001` y 4 en la `0002`.

![Falsos negativos: ataques clasificados como reales](results/errores_fn.png)

*Figura 5. Falsos negativos (5 errores de mayor confianza entre los 6 totales): ataques clasificados como reales (`P(ataque)` entre 0,04 y 0,26).*

![Falsos positivos: reales clasificados como ataque](results/errores_fp.png)

*Figura 6. Falsos positivos (5 errores de mayor confianza entre los 138 totales): rostros reales clasificados como ataque (`P(ataque)` entre 0,94 y 0,98).*

![Mapas Grad-CAM en errores y aciertos](results/gradcam.png)

*Figura 7. Grad-CAM en errores y aciertos de `MobileNetV2 (fine-tuning)` (arriba: imagen original; abajo: mapa de atención sobre la clase ataque).*

### Hipótesis

1. **Pérdida de textura fina por baja resolución e iluminación extrema (FN y FP):**
   - En los **falsos negativos** (Figura 5), cuatro de los cinco casos corresponden a la persona `0002` con iluminación muy oscura/apagada y contornos suavizados, y un caso corresponde a la persona `0001` con iluminación frontal muy brillante y plana. Al partir de imágenes de 64×64 reescaladas a 96×96, las condiciones de iluminación uniforme o subexposición atenúan los artefactos de impresión (grano del papel, tramado o reflejos), haciendo que la fotografía impresa parezca piel suave.
   - En los **falsos positivos** (Figura 6), cuatro de los cinco errores más seguros pertenecen a la persona `0006`: dos muestran rostros reales fuertemente sobreexpuestos (zonas blancas saturadas en mejillas y frente) y dos muestran sombras marcadas con brillo especular en la nariz y flequillo en el borde superior; el ejemplo de `0001` presenta sombras laterales intensas. Estas condiciones de alto contraste y saturación se asemejan visualmente al brillo especular o al contraste artificial de una fotografía impresa.
2. **Sesgo de sujeto/sesión y atajos espaciales en bordes o esquinas (concentración en `0006`):**
   - El 87,5 % de los errores (126 de 144) se concentra en una única persona (`0006`, que aporta 730 imágenes reales al conjunto de prueba). En **Grad-CAM** (Figura 7), se observa que tanto en los errores (`FN` y `FP`) como en algunos aciertos (`real OK`), las regiones de máxima activación (rojo/amarillo) suelen situarse en las **esquinas superiores, bordes laterales o zonas de cabello/cuello** en lugar de cubrir de forma consistente la textura central del rostro (salvo en dos ejemplos de `ataque OK` donde sí atiende a nariz y mejillas). Esto sugiere que, al entrenar con solo 10 personas, el modelo puede estar apoyándose parcialmente en indicios espurios de encuadre, fondo o iluminación propios de la sesión.

**Cómo comprobar estas hipótesis:**
- Medir el brillo medio, la desviación estándar (contraste) y la nitidez (varianza del Laplaciano) por sujeto y código de sesión/iluminación (`Pos` y `Session` en los nombres de archivo de NUAA) para verificar si los 126 errores de `0006` coinciden con sesiones concretas de sobreexposición o sombras.
- Aplicar enmascaramiento de bordes/esquinas o recortar un *crop* central estricto antes de inferir, y comparar el cambio en AUC y en los mapas Grad-CAM para cuantificar cuánto depende el modelo de la periferia frente a la piel facial.
- Ejecutar validación cruzada agrupada por persona (*GroupKFold*) o varias semillas de `GroupShuffleSplit` para comprobar si la alta tasa de falsos positivos en `0006` se debe al azar de una partición con solo 3 sujetos en prueba.

---

## 6. Conclusiones

- **Resultado frente al criterio de éxito:** se alcanzó y superó el criterio de exactitud ≥ 85 % en prueba con umbral `0,5` en los tres modelos (`87,08 %` CNN desde cero, `95,69 %` MobileNetV2 congelada y `96,58 %` MobileNetV2 con fine-tuning). Con el umbral EER fijado en validación, las dos variantes de MobileNetV2 mantuvieron exactitudes superiores al 85 % (`95,69 %` y `94,70 %`), mientras que la CNN desde cero descendió a `82,55 %`.
- **Qué funcionó:** la partición estricta por persona (`GroupShuffleSplit`) evitó fuga de identidades; el *transfer learning* con MobileNetV2 redujo el HTER a menos de la tercera parte frente a la CNN desde cero (de `15,50 %` a `4,14 %` con umbral 0,5) y elevó el AUC de `0,8959` a `0,9973`; y el fine-tuning de las últimas 30 capas con `lr = 1e-5` permitió alcanzar el menor APCER (`0,36 %` con umbral EER-val).
- **Qué no funcionó:** la CNN simple desde cero mostró sobreajuste temprano (paró en época 7 con mejor `val_loss` en la época 2) y un BPCER elevado (`26,35 %` a umbral 0,5); además, calibrar el umbral EER sobre una validación de solo 3 personas desplazó el umbral del modelo *fine-tuned* a `0,2706`, aumentando los falsos positivos en prueba (`138`, concentrados en la persona `0006`) y empeorando su HTER respecto al umbral `0,5` (`6,84 %` frente a `4,14 %`). Los mapas Grad-CAM también revelan atención frecuente en bordes y esquinas.
- **Limitaciones:** tamaño reducido en número de sujetos (16 personas en total, solo 3 en validación y 3 en prueba), lo que hace las métricas sensibles a qué personas caen en cada conjunto; ejecución con una sola semilla (`42`); un único tipo de ataque (fotografía impresa); e imágenes de baja resolución (64×64).
- **Con más tiempo:** repetir el experimento con validación cruzada por persona (*GroupKFold*) y múltiples semillas, verificar las hipótesis de error sobre iluminación y enmascaramiento de bordes, probar otros datasets con mayor diversidad de sujetos y ataques de pantalla o video (como Replay-Attack o CASIA-FASD), y comparar directamente sobre la misma partición por persona contra el baseline clásico de LBP + regresión logística.

---

## 7. Reproducibilidad

- **Repositorio:** [https://github.com/NicoleBs554/Proyecto_Final_IA.git](https://github.com/NicoleBs554/Proyecto_Final_IA.git)
- **Entorno registrado:** Python `3.14.6`, TensorFlow `2.22.0` en CPU local (Windows, sin GPU disponible), junto con `numpy`, `pandas`, `matplotlib`, `pillow` y `scikit-learn`. *(Nota: el repositorio no incluye actualmente un archivo `requirements.txt`.)*
- **Pasos para reproducir:**
  1. Clonar el repositorio (`git clone https://github.com/NicoleBs554/Proyecto_Final_IA.git`) e instalar las dependencias (`tensorflow`, `numpy`, `pandas`, `matplotlib`, `pillow`, `scikit-learn`).
  2. Obtener NUAA desde el [enlace oficial](http://parnec.nuaa.edu.cn/xtan/NUAAImposterDB_download.html) y ubicar `ClientNormalized/` e `ImposterNormalized/` dentro de `NormalizedFace/` (o definir la variable de entorno `NUAA_DIR` apuntando a esa ruta). *Advertencia de datos:* aunque `.gitignore` excluye las carpetas de imágenes, los archivos de `NormalizedFace/` aparecen actualmente rastreados por Git en el repositorio; no redistribuir ni publicar el repositorio con las imágenes del dataset.
  3. Ejecutar [proyecto_antispoofing.ipynb](proyecto_antispoofing.ipynb) de principio a fin. Todas las figuras, métricas (`results/resultados_test.csv`, `results/split_summary.csv`, `results/parametros.csv`) y pesos (`results/mnet_frozen.weights.h5`) se generan automáticamente en `results/`.

---

## Referencias

- Tan, X., Li, Y., Liu, J., & Jiang, L. (2010). *Face Liveness Detection from a Single Image with Sparse Low Rank Bilinear Discriminative Model*. European Conference on Computer Vision (ECCV).
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. IEEE International Conference on Computer Vision (ICCV).
