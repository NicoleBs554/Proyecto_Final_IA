# Detección de vida facial (anti-spoofing)

Proyecto final que compara una CNN entrenada desde cero con MobileNetV2 para distinguir rostros reales de ataques con fotografías impresas en NUAA Photograph Imposter Database.

## Dataset

Fuente oficial: [NUAA Photograph Imposter Database](http://parnec.nuaa.edu.cn/xtan/NUAAImposterDB_download.html).

La base incluye caras normalizadas de 64×64 en escala de grises. La versión local inspeccionada contiene 5.105 imágenes reales y 7.509 imágenes de ataque, en 15 carpetas de sujeto por clase. El notebook usa por defecto `NormalizedFace/`; si los datos se guardan en otra ubicación, establece `NUAA_DIR` a esa ruta.

La página de la base limita su uso a investigación (no comercial) y pide no redistribuir las imágenes ni el enlace de descarga sin permiso. **Las imágenes no se incluyen ni deben subirse a este repositorio.** Consulta la página oficial para las condiciones y el acceso.

## Partición

NUAA documenta conjuntos oficiales de entrenamiento y prueba, pero no un conjunto de validación. Este proyecto crea su propia partición aproximada 70/15/15 con `GroupShuffleSplit`, agrupando por persona para evitar que imágenes casi idénticas de una misma persona aparezcan en más de un conjunto. Es una decisión de diseño del proyecto, no el protocolo oficial de NUAA.

## Ejecución

Coloca localmente las carpetas `ClientNormalized/` e `ImposterNormalized/` bajo `NormalizedFace/` y ejecuta `proyecto_antispoofing.ipynb` de principio a fin. Los resultados se guardan en `results/`.
