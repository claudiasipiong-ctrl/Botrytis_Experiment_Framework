# Verificación de la entrega

| Comprobación | Resultado |
| --- | --- |
| Anotaciones | 325 archivos recuperados con tamaño y CRC de la copia archivada. Las 324 etiquetas con imagen coinciden con las huellas SHA-256 normalizadas. La etiqueta restante está vacía y forma parte de la huella histórica. |
| Reglas de anotación | El emparejamiento original reprodujo 2 054 frutos, 225 con signos y 275 regiones auxiliares. Las etiquetas de los recortes coincidieron con los conteos de TRAIN, VAL y TEST. |
| Particiones | Los manifiestos y pliegues se verificaron contra sus sellos. Las huellas archivadas por archivo y por píxel descartan duplicados exactos entre las particiones externas. |
| Casi duplicados | Un par a distancia dHash 2 figura en TRAIN, con pliegues de detección 1 y 0. La independencia entre plantas queda fuera de la verificación. |
| Resultados A–F | El cálculo a partir de las matrices archivadas reproduce los seis pares de *recall* y F₂ del reporte. |
| Instalador | Se ensayó con las etiquetas originales, imágenes y checkpoints de prueba. Se verificaron los ZIP anidados, la instalación, la reanudación y el rechazo de una sobrescritura. |
| Publicación | Se ensayó con un repositorio Git local, una rama secundaria y una etiqueta. Se restauró el respaldo en un repositorio vacío y se verificó el árbol publicado por archivo. También se comprobó el rechazo después de un cambio en `main`. |
| Botrytest | La prueba focalizada de su protocolo HTTP usó inferencia simulada y verificó las muestras de los seis sistemas. |

La prueba focalizada en CPU completó 75 casos y omitió el caso que exige las imágenes reales. Algunas pruebas heredadas de empaquetado y autorización de TEST fallan también con el ZIP de origen. La repetición de inferencia con modelos finales, la corrida completa de entrenamiento, la latencia real, el contenido visual y los metadatos de las 324 imágenes requieren los respaldos originales y el equipo compatible. Los autores deben confirmar los permisos de distribución antes de publicar los activos.

## Cambios de portabilidad

Los roles de las estaciones se declaran de forma explícita. El almacenamiento de trabajo se resuelve en la copia local y los recursos conservan sus huellas mediante un instalador. El paquete sustituye el antiguo validador de entrega, que dependía de un archivo externo, por una comparación con su propio manifiesto. El archivo de datos restaura el split y los pliegues sellados, y el comando de repetición usa los puntos de operación archivados de A–F. La rama conserva su historial de commits previo.
