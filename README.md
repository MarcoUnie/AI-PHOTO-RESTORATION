# AI Photo Restoration

Aplicación modular de escritorio para restauración y mejora de fotografías antiguas.
La base utiliza **Python 3.11-3.12** y PySide6. Los modelos de IA se mantienen fuera de
la aplicación hasta que sean integrados y probados individualmente.

## Estado actual

- Interfaz PySide6 con importación, visor original/procesado y exportación.
- Procesamiento en segundo plano mediante `QThread`.
- ModelManager con DeOldify, CodeFormer, Real-ESRGAN y Stable Diffusion Inpainting registrados
  como **no integrados**.
- Herramientas de datasets, detección de duplicados, división configurable 80/20 y degradaciones.
- Flujo preparado para fine-tuning oficial de Real-ESRGAN con DIV2K de Hugging Face.
- Métricas PSNR/SSIM y evaluación del conjunto de test retenido.

No se simulan resultados de IA.

## Instalación

Se recomienda Python 3.12 en un entorno virtual:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

El paquete base no instala PyTorch. Para el modelo de superresolución se verificó un entorno
CPU con PyTorch 2.6.0 y torchvision 0.21.0:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-training.txt
```

## Ejecutar

```bash
python main.py
```

## Preparar datos sin descargar

```bash
python -m training.prepare_datasets /ruta/dataset
python -m training.create_degradations /ruta/limpias datasets/processed/damaged
```

El comando genérico no descarga datasets. Para preparar explícitamente el experimento:

```bash
python -m training.prepare_realesrgan_environment
python -m pip install -e models/pretrained/realesrgan-source --no-deps
python -m training.prepare_super_resolution_dataset --max-download-gb 10
```

El archivo de DIV2K ocupa 3.53 GB. Su ficha original limita el uso a investigación académica
y las fotografías mantienen los derechos de sus autores; la etiqueta Apache-2.0 del mirror
no concede derechos comerciales sobre las imágenes.

## Fine-tuning CPU y evaluación

Este entorno solo expone 2 vCPU y no tiene driver/GPU CUDA. El entrenamiento oficial completo
de 400 000 iteraciones no es razonable en CPU. Para comprobar el flujo se limita el piloto a
100 iteraciones como máximo, patch de 32 px y batch size 1:

```bash
python -m training.train_super_resolution --iterations 100 --gt-size 32
python -m evaluation.evaluate_super_resolution \
  --checkpoint models/finetuned/realesrgan_div2k_cpu_100iter_seed42.pth
```

La evaluación recorre las 160 imágenes de test, compara el modelo inicial y el fine-tuned con
una referencia bicúbica ×4 y guarda PSNR/SSIM en CSV/JSON. Se reduce cada test a un máximo de
128 px para que pueda ejecutarse en CPU: es una comprobación técnica reproducible, no una
validación de calidad a resolución completa ni de restauración real. No se debe presentar el
checkpoint de 100 pasos como un modelo final.

El trainer oficial tiene cuatro llamadas CUDA fijas en `RealESRGANModel`; el setup aplica el
parche local versionado en `training/patches/realesrgan-cpu.patch` para mover esos tensores al
dispositivo configurado. No se cambia la arquitectura ni el proceso de degradación.

## Restauración supervisada con pares sintéticos

DIV2K contiene fotografías limpias, no pares de fotos antiguas antes/después. El flujo de
restauración aprende un modelo CNN compacto con degradaciones sintéticas controladas de ruido,
desenfoque, compresión JPEG, baja resolución y arañazos. Las degradaciones se generan en cada
lote, a partir únicamente de las 640 imágenes train; las 160 imágenes test permanecen limpias y
se degradan de forma reproducible durante la evaluación. Así no se reparten variantes de la misma
foto entre train y test.

```bash
python -m training.train_restoration \
  --dataset-dir datasets/processed/div2k-80-20-seed-42 \
  --steps 1000 --output models/finetuned/restoration_cnn_div2k_seed42.pth
python -m evaluation.evaluate_restoration \
  --dataset-dir datasets/processed/div2k-80-20-seed-42 \
  --checkpoint models/finetuned/restoration_cnn_div2k_seed42.pth
```

Si se quiere enfocar el entrenamiento en tareas concretas, se pueden seleccionar degradaciones
y ajustar el peso espacial de los arañazos. Esta variante especialista no mostró una mejora
práctica sobre el checkpoint general en la evaluación disponible:

```bash
python -m training.train_restoration \
  --dataset-dir datasets/processed/div2k-80-20-seed-42 \
  --focus-degradations gaussian_blur,low_resolution,scratches \
  --scratch-loss-weight 5 \
  --learning-rate 0.0001 \
  --init-checkpoint models/finetuned/restoration_cnn_div2k_seed42.pth \
  --steps 1000 --seed 45 \
  --output models/finetuned/restoration_cnn_finetuned_focus_seed45.pth
```

Las métricas disponibles se han usado para iterar sobre el entrenamiento, por lo que este test
ya no es independiente para una estimación final de generalización. El checkpoint general sigue
siendo la referencia experimental.

La evaluación compara la entrada dañada y la salida con la imagen limpia mediante PSNR y SSIM,
por cada tipo de degradación. `--limit 2` permite probar el flujo rápidamente; el resultado
parcial queda marcado en `summary.json`. Esta prueba mide solo los daños sintéticos indicados:
no demuestra recuperación de arañazos realistas, decoloración ni daños reales. Para eso hacen
falta fotos reales emparejadas con sus originales o una evaluación humana ciega; no se deben
inferir detalles perdidos como si fueran fieles al original.

## Arquitectura

- `ui/`: ventanas y componentes PySide6.
- `core/`: carga, exportación y composición de imágenes.
- `models/`: registro y ciclo de vida de modelos.
- `services/`: flujos y workers.
- `datasets/`: datos locales, organizados sin duplicarlos.
- `training/`: preparación de splits, fine-tuning de Real-ESRGAN y CNN de restauración sintética.
- `evaluation/`: métricas y comparaciones con referencias fiables.

## Modelos candidatos

Todos requieren verificación independiente de repositorio, pesos, licencia, hardware,
compatibilidad PyTorch e inferencia antes de integrarse:

| Modelo | Tarea | Estado |
|---|---|---|
| DeOldify | Colorización | No integrado |
| CodeFormer | Restauración facial | No integrado |
| Real-ESRGAN | Superresolución | No integrado |
| Stable Diffusion Inpainting | Reconstrucción | No integrado |

## Pruebas

```bash
python -m pytest -q
```

## Métricas

- **PSNR** mide diferencia por píxel; es útil con referencias limpias y contenidos alineados.
- **SSIM** mide estructura, luminancia y contraste; el evaluador usa el cálculo gaussiano estándar.
- **LPIPS** mide distancia perceptual mediante una red; requiere pesos y referencias, y no debe
  usarse sin comprobar el entorno y su licencia.