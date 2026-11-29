# Sistema híbrido para detección y clasificación de arándanos con signos compatibles con *Botrytis cinerea* en canopias highbush en climas secos

**Erick Obradovich Luna · Claudia Patricia Sipión Guillén**  
Universidad de Lima · Facultad de Ingeniería · Carrera de Ingeniería de Sistemas

La detección localiza frutos highbush en imágenes *red, green, and blue* (RGB) de campo. La segunda etapa clasifica cada recorte según la presencia de signos visuales compatibles con *Botrytis cinerea*. El estudio distingue las omisiones de localización, los errores de clasificación y las detecciones positivas sin asociación con un fruto anotado.

## Arquitecturas y resultados

En el *validation set* (VAL), se compararon tres modelos *You Only Look Once* (YOLO), YOLOv8n, YOLOv8l y YOLO26l, y tres clasificadores, ResNet-50, ViT-B/16 y Swin-T. YOLOv8l registró el mayor *mean average precision* (mAP) a umbrales de 0,50 a 0,95, con 88,80 %. Le siguió YOLO26l con 88,62 % y menor costo computacional teórico. ViT-B/16 obtuvo el mayor *average precision* (AP) de la clase "con signos", con 98,17 %. La variante R50-vd del *real-time detection transformer* (RT-DETR) completó la línea base y la optimización de hiperparámetros en la validación cruzada interna.

Los seis sistemas híbridos usaron las mismas 32 imágenes del *test set* (TEST), con 208 frutos y 20 de la clase "con signos". FN y FP corresponden a *false negatives* y *false positives*.

| Sistema | Detector | Clasificador | FN | FP | *Recall* | F₂ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | YOLO26l | ResNet-50 | 2 | 8 | 90,00 % | 84,91 % |
| B | YOLO26l | Swin-T | 2 | 7 | 90,00 % | 85,71 % |
| C | YOLO26l | ViT-B/16 | 1 | 9 | 95,00 % | 87,96 % |
| D | YOLOv8l | ViT-B/16 | 2 | 7 | 90,00 % | 85,71 % |
| E | YOLOv8l | ResNet-50 | 3 | 4 | 85,00 % | 84,16 % |
| F | YOLOv8l | Swin-T | 3 | 5 | 85,00 % | 83,33 % |

C fue la selección descriptiva por su menor número de FN. Su tasa de error global por fruto fue 19,23 %. E obtuvo la menor tasa de error global por fruto, con 7,69 %. El estudio abarca un fundo de Pisco, Ica, y una jornada de captura. Las etiquetas representan signos visuales sin confirmación etiológica de laboratorio.

## Entorno y archivos

La ejecución original usó Windows 11, Python 3.12.10, PyTorch 2.14.1 con CUDA 12.6, torchvision 0.29.1, Ultralytics 8.4.170, timm 1.0.30 y Optuna 5.0.0. Cada estación tenía una NVIDIA RTX 6000 Ada Generation y 256 GB de memoria. El entrenamiento secuencial requiere una GPU NVIDIA compatible, un controlador para CUDA 12.6 y espacio para los datos derivados y checkpoints. Las latencias son propias del entorno medido.

```cmd
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m pip install -r requirements.txt -r protocols\noviembre\requirements-ml.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

| Ruta | Contenido |
| --- | --- |
| `src/` y `configs/` | Preparación de datos, evaluación integrada y configuración de Botrytest |
| `protocols/noviembre/` | Implementación del entrenamiento archivada con la ejecución experimental y adaptador oficial RT-DETR-R50-vd |
| `evidence/` | Particiones con sellos, huellas de los recursos, puntos de operación y conteos originales |
| `tools/` | Instalación de recursos, repetición de TEST y ejecución de Botrytest |

## Dataset y checkpoints

Solicite a los autores `Botrytis_Dataset_v1.zip` y `Botrytis_Checkpoints_v1.zip`. Si los autores autorizan la distribución pública, los activos corresponden a la [release `repro-v1`](https://github.com/claudiasipiong-ctrl/Botrytis_Experiment_Framework/releases/tag/repro-v1). Coloque los archivos en la raíz de la copia local y ejecute:

```cmd
.venv\Scripts\python.exe tools\recursos.py instalar-dataset Botrytis_Dataset_v1.zip
.venv\Scripts\python.exe tools\recursos.py instalar-pesos Botrytis_Checkpoints_v1.zip
```

El instalador comprueba los archivos y deja las imágenes y anotaciones YOLO en `data/raw/`, los manifiestos en `artifacts/v4/` y los checkpoints en `weights/final/`. El *training set* (TRAIN), VAL y TEST contienen 227, 65 y 32 imágenes. El dataset incluye 2 054 frutos anotados, de los cuales 225 tienen signos. El par casi duplicado documentado permanece en dos pliegues de detección dentro de TRAIN.

## Repetición de TEST y Botrytest

```cmd
.venv\Scripts\python.exe tools\reproducir.py test --autorizar-test
.venv\Scripts\python.exe tools\reproducir.py botrytest --autorizar-test
```

Con `tools/reproducir.py auditar` se pueden recalcular las métricas a partir de las matrices archivadas. El primer comando aplica los puntos de operación congelados y compara TP, FP y FN con la ejecución original en `results/repeticion/comparacion_test.csv`. TP corresponde a *true positives*. Para Botrytest, abra la URL de la consola y complete las diez solicitudes de cada sistema en el mismo navegador. Consulte el [protocolo de los híbridos](docs/HIBRIDOS_A_F.md) para acceder desde un teléfono o emulador y ejecutar las pruebas con videos.

## Repetición del entrenamiento

La [guía de entrenamiento](docs/ENTRENAMIENTO.md) contiene los comandos para la preparación, línea base, optimización, robustez, entrenamiento final y evaluación individual. La repetición del entrenamiento utiliza los mismos manifiestos y parte de los pesos preentrenados de cada arquitectura. La repetición de TEST reutiliza los checkpoints finales originales. Los pesos entrenados de nuevo y las latencias pueden variar entre entornos. Consulte las [comprobaciones de la entrega](docs/VERIFICACION.md).

**Referencia.** Obradovich Luna, E., & Sipión Guillén, C. P. (2026). *Sistema híbrido para detección y clasificación de arándanos con signos compatibles con Botrytis cinerea en canopias highbush en climas secos* [Trabajo de investigación para optar el título profesional de Ingeniero de Sistemas, Universidad de Lima]. [Reporte técnico](https://docs.google.com/document/d/1Key2HvfMM1jmj8H-l5GmrIYMBcmCXeov/edit).

**Uso de recursos.** Consulte a los autores sobre la redistribución de las imágenes, las anotaciones y los pesos. La distribución de recursos de terceros se rige por las condiciones de sus titulares.
