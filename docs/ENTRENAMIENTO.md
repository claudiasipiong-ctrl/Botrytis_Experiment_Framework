# Repetición del entrenamiento

Use una copia del repositorio con las dependencias del README y el dataset original instalado. El ejecutor conserva el original y crea rondas nuevas bajo `protocols/noviembre/artifacts/v4/experiments/`. La preparación genera las entradas de detección y los recortes de clasificación desde los manifiestos sellados. La semilla de la partición y de los pliegues es 67. Las semillas de robustez son 17, 42 y 73, y la del entrenamiento final es 42.

## Preparación y pesos iniciales

Ejecute en CMD desde la raíz del repositorio. Revise las condiciones de cada fuente antes de ejecutar la descarga.

```cmd
.venv\Scripts\python.exe protocols\noviembre\tools\entrenar.py preparar
for %M in (yolov8n yolov8l yolo26l resnet50 vit_b16 swin_tiny) do .venv\Scripts\python.exe protocols\noviembre\tools\manage_weights.py acquire --architecture %M --allow-network --accept-license
```

## Línea base, optimización, robustez y entrenamiento final

Cree las rondas una vez.

```cmd
for %M in (yolov8n yolov8l yolo26l resnet50 vit_b16 swin_tiny) do .venv\Scripts\python.exe protocols\noviembre\tools\entrenar.py ronda %M
```

En cada ronda, el ejecutor `avanzar` toma una etapa lista. `estado` muestra los trabajos y `aprobar` solicita una revisión explícita tras la línea base, el estudio de optimización y la agregación de robustez. Ejemplo para YOLOv8l:

```cmd
.venv\Scripts\python.exe protocols\noviembre\tools\entrenar.py avanzar yolov8l
.venv\Scripts\python.exe protocols\noviembre\tools\entrenar.py estado yolov8l
```

Para la aprobación, la consola solicita la evidencia que el operador acaba de revisar.

```cmd
.venv\Scripts\python.exe protocols\noviembre\tools\entrenar.py aprobar yolov8l
```

Repita `avanzar` hasta completar la línea base, la optimización, las réplicas por configuración y semilla, la agregación, el entrenamiento final y la evaluación en VAL. Use los seis identificadores de la orden de creación de rondas. Las salidas de cada modelo quedan en `runs/` y `artifacts/` dentro de su ronda. La configuración y sus hiperparámetros exactos en la ejecución publicada figuran en `evidence/checkpoints.json`.

| Familia | Imágenes o recortes | Lote | Presupuesto de optimización |
| --- | ---: | ---: | ---: |
| YOLO | 640 × 640 | 16 | 15 ensayos por arquitectura |
| Clasificadores | 224 × 224 | 32 | 20 ensayos por arquitectura |
| RT-DETR-R50-vd | 640 × 640 | 16 | 15 ensayos computables |

## RT-DETR-R50-vd

El adaptador fija la revisión oficial de PyTorch y la huella del peso COCO. Ejecute la línea base y luego la optimización con aprobación tras cada etapa.

```cmd
.venv\Scripts\python.exe protocols\noviembre\tools\entrenar.py ronda rtdetr_r50 --permitir-descarga --aceptar-condiciones
.venv\Scripts\python.exe protocols\noviembre\tools\entrenar.py avanzar rtdetr_r50
.venv\Scripts\python.exe protocols\noviembre\tools\entrenar.py estado rtdetr_r50
```

El estudio se detuvo después de la validación cruzada interna. Este ejecutor inicia una ronda limpia. La recuperación de intentos fallidos de la PC-03, su base Optuna original y sus checkpoints por pliegue pertenecen a la evidencia histórica. Consulte `RTDETR_R50_EVIDENCIA_TESIS_20261125_213749.zip` para auditar esa trayectoria. Una ronda limpia puede emitir otra secuencia de ensayos debido al estado del optimizador de búsqueda y al entorno.

Un entrenamiento con inicialización aleatoria total constituye otro experimento. El trabajo reportado reutilizó pesos de COCO o ImageNet según la arquitectura. Para verificar las cifras exactas de TEST, use la repetición con los checkpoints finales originales.
