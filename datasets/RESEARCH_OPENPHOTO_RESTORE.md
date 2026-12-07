# OpenPhoto Restore Dataset

- **Fuente:** https://huggingface.co/datasets/joshuachin/openphoto-restore-dataset
- **Licencia declarada del dataset:** CC BY 4.0
- **Formato:** Hugging Face Dataset, 5,000 filas: 4,500 train y 500 test
- **Resolución declarada:** 1024×1024
- **Campos:** `pristine_image`, `damaged_image`
- **Tamaño:** aproximadamente 4.42 GB

## Uso aprobado en el proyecto

El dataset se usará como **benchmark independiente de restauración sintética** y como fuente de imágenes limpias para preparar un experimento específico de desenfoque. El split retenido nunca se usará para seleccionar arquitectura, hiperparámetros ni checkpoints.

El split original del proveedor no será considerado el split final del proyecto. Se recomienda cargar las 5,000 filas y generar una partición reproducible 80/20 por índice de fila fuente con semilla 42, validando hashes antes de entrenar.

## Selección de datos de desenfoque

La preparación utilizará `pristine_image` como referencia nítida y generará la entrada desenfocada mediante desenfoque gaussiano controlado. `damaged_image` no debe usarse como referencia de desenfoque porque contiene múltiples degradaciones compuestas (arañazos, grietas, envejecimiento, color, grano).

## Adecuación y límites

- Ventajas: pares limpios/deteriorados existentes, 5,000 imágenes modernas y licencia CC BY 4.0 declarada.
- Riesgo de distribución: las imágenes proceden de Unsplash Lite y están enfocadas en retratos y personas.
- Riesgo del daño: las imágenes `damaged_image` son sintéticas y no representan necesariamente daños reales históricos.
- Restricciones de terceros: el vídeo de Enchanted Media usado para generar arañazos tiene restricciones de redistribución; no redistribuir esa fuente ni imágenes derivadas que permitan extraerla como colección separada.
- Verificación necesaria: confirmar origen de cada imagen Unsplash y atribución CC cuando se distribuya el experimento derivado.

## Decisión

- **Benchmark independiente:** conjunto retenido generado a partir de las filas source originales, sin usar en entrenamiento ni selección.
- **Datos de desenfoque:** `pristine_image` con degradación gaussiana sintética reproducible.
- **No usar:** `damaged_image` como objetivo de desenfoque aislado.
- **No incluir:** datasets descargados, pesos ni resultados generados en Git.
