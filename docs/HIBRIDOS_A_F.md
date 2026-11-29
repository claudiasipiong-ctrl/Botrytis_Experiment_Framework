# Evaluación híbrida y Botrytest

El comando `tools/reproducir.py test` carga los cinco checkpoints del flujo, verifica sus huellas SHA-256 y aplica los umbrales archivados a los 32 miembros del conjunto de prueba. La salida compara los conteos de la repetición con los resultados originales. Cada sistema conserva un resumen, predicciones, omisiones y tiempos por imagen bajo `results/repeticion/tasks`.

| Sistemas | Origen del punto de operación |
| --- | --- |
| A y B | Barridos de F₂ en VAL. El detector utilizó imágenes completas y el clasificador, recortes de cajas anotadas. El manifiesto de estos dos sistemas dejó vacío el umbral de supresión no máxima. El ejecutor aplicó el valor de configuración 0,70. |
| C–F | F₁ de localización para el detector y F₁ sobre recortes predichos asociados para el clasificador. El umbral de supresión fue 0,70 fijo para C y 0,50 para D–F tras el ajuste de YOLOv8l. |

Todos usaron un umbral de 0,50 de *intersection over union* (IoU) para asociar las cajas predichas a la referencia. El punto de operación de cada sistema consta en `evidence/hybrid_method.json`. La repetición aplica esos valores sin reajuste sobre TEST.

`tools/reproducir.py video` genera diez videos sintéticos de las imágenes de TEST. Botrytest abre un servidor local y mide diez solicitudes por sistema desde el navegador. Los tiempos dependen de la GPU, la versión del navegador, la red y el dispositivo. Para un teléfono en la misma red privada, añada `--host 0.0.0.0` y use la URL de la consola. Para el emulador Android, el servidor identifica una instancia disponible por ADB y abre la dirección local si la conexión lo permite.

La suite distribuida mantiene su lanzador en `scripts/Invoke-HybridSuite.ps1`. El parámetro `-PcId` identifica el rol del equipo y el estado se guarda bajo `.botrytis-work`. El flujo de esa suite usa el historial de A y B y reserva la evaluación integrada de imágenes para C–F. La repetición directa ejecuta A–F con los puntos congelados.
