# Datasets

No se descargan datasets automáticamente.

- `raw/`: archivos originales descargados manualmente y fuera de control de Git.
- `processed/`: datos preparados para tareas específicas.
- `metadata/dataset_info.csv`: catálogo de candidatos con licencia y condiciones.

Las rutas pueden configurarse mediante `Settings.datasets_dir`. Para datasets grandes,
apunta esa ruta a almacenamiento externo.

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
