# Guion de presentación

## Diapositiva 1 — Detección de vida facial

- Distinguir rostros reales de ataques de presentación con fotografías impresas.
- Pregunta: ¿qué aporta transfer learning con MobileNetV2 frente a una CNN pequeña entrenada desde cero?
- Proyecto de Inteligencia Artificial — completar nombres del equipo.

## Diapositiva 2 — Dataset y protocolo

- NUAA Photograph Imposter Database: 5.105 imágenes reales y 7.509 ataques; 16 personas.
- Imágenes originales normalizadas a 64×64, convertidas a RGB y redimensionadas a 96×96.
- Partición agrupada por persona para evitar fuga: train 8.211 (10 personas), validación 1.686 (3), prueba 2.717 (3).
- Las proporciones efectivas difieren de 70/15/15 debido a que la partición se hace por persona.

## Diapositiva 3 — Modelos comparados

- CNN desde cero: 3 capas convolucionales, 101.569 parámetros.
- MobileNetV2 congelada con cabeza binaria, preentrenada en ImageNet.
- MobileNetV2 con fine-tuning de las últimas 30 capas.
- Misma partición y aumentación; mejor modelo seleccionado por AUC de validación.

## Diapositiva 4 — Resultados en prueba

Métricas con umbral 0,5:

| Modelo | Exactitud | F1 | AUC | HTER |
|---|---:|---:|---:|---:|
| CNN desde cero | 87,08 % | 90,13 % | 0,8959 | 15,50 % |
| MobileNetV2 congelada | 95,69 % | 96,55 % | 0,9931 | 4,87 % |
| MobileNetV2 fine-tuning | **96,58 %** | **97,28 %** | **0,9973** | **4,14 %** |

- Mostrar [curva ROC](results/roc.png) y [matrices de confusión](results/matrices_confusion.png).
- APCER = ataques aceptados como reales; BPCER = rostros reales rechazados.

## Diapositiva 5 — Umbral y errores

- MobileNetV2 fine-tuned fue el mejor por AUC de validación.
- Umbral EER elegido en validación: 0,2706. En prueba: 99,64 % recall de ataques y 6,84 % HTER.
- A ese umbral hubo 6 falsos negativos y 138 falsos positivos.
- 126 errores se concentraron en la persona 0006: posible efecto de condiciones particulares de captura; requiere revisión visual, no es una causa confirmada.

## Diapositiva 6 — Interpretación y límites

- Transfer learning mejoró la comparación en esta partición; el fine-tuning obtuvo el mejor resultado global.
- La prueba cubre solo tres personas y se usó una semilla.
- NUAA contiene ataques con fotografías impresas, no pantallas ni video.
- No afirmar generalización a otros datos o sistemas de reconocimiento facial.

## Diapositiva 7 — Conclusión

- La CNN simple alcanzó 87,08 % de exactitud, por encima del criterio de 85 % definido para el proyecto.
- MobileNetV2 fine-tuned alcanzó 96,58 % de exactitud y AUC 0,9973 con umbral 0,5.
- Próximos pasos: repetir particiones por persona, evaluar otros datasets y ampliar tipos de ataque.
- No incluir ni redistribuir imágenes del dataset; revisar la advertencia del [README](README.md) antes de compartir el repositorio.
