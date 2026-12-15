# Datasets

La aplicación no descarga datasets al iniciarse. Los scripts de preparación que descargan
datos solo lo hacen cuando se ejecutan explícitamente.

- `raw/`: archivos originales; se crea al preparar conjuntos que requieren una descarga.
- `processed/`: datos preparados para tareas específicas; cada preparador crea su propia
  estructura de particiones.
- `metadata/dataset_info.csv`: catálogo de candidatos con licencia y condiciones.

La aplicación guarda una ruta configurable mediante `Settings.datasets_dir`. Algunos
scripts de preparación y evaluación reciben la ruta por argumento y no leen esa opción;
para datasets grandes, configura la ruta correspondiente del script hacia almacenamiento
externo.

## DIV2K / Real-ESRGAN

`training.prepare_super_resolution_dataset` usa el repositorio de Hugging Face
`yangtao9009/DIV2K`, fijado a una revisión y SHA-256. El ZIP de 3,530,753,398 bytes contiene
800 imágenes HR PNG sin pares LR. El repositorio original de DIV2K indica uso solo para
investigación académica y conserva los derechos de los autores originales; la etiqueta
Apache-2.0 de un mirror no concede por sí sola derechos adicionales sobre las fotografías.
Este flujo no descarga hasta que se ejecuta explícitamente el comando de preparación.

La división es reproducible, 80 % train / 20 % test, con semilla 42 por defecto. Los duplicados
exactos se agrupan antes de dividir para evitar fuga entre particiones.

## Inpainting experimental

Consulta [`../training/INPAINTING_PIPELINE.md`](../training/INPAINTING_PIPELINE.md) para la
estructura de imágenes limpias y el flujo de entrenamiento con máscaras sintéticas. No se
descarga ningún dataset automáticamente.
