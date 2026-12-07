# Pipeline específico de desenfoque

## Datos

El conjunto limpio procede de OpenPhoto Restore. El split retenido usa 80 % train y 20 % test por semilla. El trainer crea internamente una separación 90/10 dentro de train para validación: 90 % para optimización y 10 % para seleccionar el mejor checkpoint. El test nunca participa en entrenamiento ni selección.

Las entradas borrosas se generan durante el entrenamiento con desenfoque gaussiano configurable. Los parámetros predeterminados son sigma 0.8-1.8 y parches de 64×64.

## Entrenamiento

```bash
python -m training.train_blur \
  --dataset-dir datasets/processed/openphoto-pilot-seed-42 \
  --output models/finetuned/openphoto_blur_seed42.pth \
  --epochs 20 --batch-size 4 --patch-size 64 \
  --learning-rate 0.001 --optimizer adam \
  --sigma-min 0.8 --sigma-max 1.8 --seed 42 --device auto
```

Configuración disponible: épocas, batch size, patch size, learning rate, optimizador (`adam`, `adamw`, `sgd`), sigma mínimo/máximo, semilla, trabajadores y CPU/CUDA.

El archivo guardado contiene pesos, arquitectura, configuración, época y mejor pérdida de validación. Se generan además `_history.json` y `_history.csv`.

Para reanudar un entrenamiento con otro número total de épocas:

```bash
python -m training.train_blur --resume models/finetuned/openphoto_blur_seed42.pth --epochs 40
```

## Evaluación

```bash
python -m evaluation.evaluate_blur \
  --dataset-dir datasets/processed/openphoto-pilot-seed-42 \
  --checkpoint models/finetuned/openphoto_blur_seed42.pth \
  --output-dir evaluation/results/openphoto-blur \
  --sigma-min 0.8 --sigma-max 1.8 --max-edge 128 --seed 42
```

La evaluación reporta PSNR, SSIM, delta respecto a la entrada, desviación estadística y tiempo de inferencia por imagen. Genera CSV, resumen JSON y comparativas limpio/borroso/restaurado.

## Piloto con GoPro_Large

Preparación streaming de 100 filas:

```bash
python -m training.prepare_gopro_blur_dataset --limit 100 --seed 42
python -m training.train_blur \
  --dataset-dir datasets/processed/gopro-blur-pilot-seed-42 \
  --output models/finetuned/gopro_blur_pilot_seed42.pth \
  --epochs 5 --batch-size 4 --patch-size 32 \
  --learning-rate 0.001 --optimizer adam --seed 42 --device cpu
python -m evaluation.evaluate_blur \
  --dataset-dir datasets/processed/gopro-blur-pilot-seed-42 \
  --checkpoint models/finetuned/gopro_blur_pilot_seed42.pth \
  --output-dir evaluation/results/gopro-blur-pilot --seed 42
```

El piloto obtuvo una mejora media pequeña: PSNR `24.1322 → 24.1420` (+0.0098 dB) y SSIM `0.765418 → 0.765891` (+0.000473). El modelo usa un número limitado de épocas e imágenes y no constituye una formación final. Las entradas GoPro se degradaron sintéticamente; no se afirma que se hayan usado pares reales de movimiento.

## Resultado piloto previo

Un piloto anterior de 20 pasos produjo PSNR 25.814/25.806 y SSIM 0.8103/0.8094, entrada/restauración respectivamente. No consiguió mejora práctica y debe conservarse como referencia negativa; no demuestra suficiencia para producción.
