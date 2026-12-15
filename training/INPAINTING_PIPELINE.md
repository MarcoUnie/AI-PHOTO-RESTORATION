# Entrenamiento experimental de inpainting

**Reparar zonas** detecta daños con heurísticas y aplica esta cascada:

1. Si hay huecos brillantes y está disponible `big-lama.pt`, usa LaMa con la máscara de
   huecos brillantes.
2. Si no se usa LaMa y existe el checkpoint `inpainting_unet.pth`, usa el U-Net con la
   máscara de daños.
3. Si no hay checkpoint propio disponible, usa `cv2.inpaint` con Navier-Stokes.

La ruta de LaMa no recibe la máscara completa de grietas y zonas oscuras. El checkpoint del
U-Net no se incluye en el repositorio; sin él, la ruta propia no se activa.

## Datos de entrada

El entrenamiento no descarga datos. Prepara imágenes limpias en esta estructura:

```text
datasets/processed/inpainting-scenes/
  train/
    clase-opcional/
      foto-001.jpg
  test/
    clase-opcional/
      foto-002.jpg
```

Se admiten subcarpetas, como las usadas por Places365. El script genera máscaras sintéticas
de trazos y rectángulos sobre recortes de las imágenes limpias; no necesita imágenes dañadas
ni máscaras anotadas. Separa las imágenes originales antes de entrenar y no pongas una misma
foto en `train` y `test`; el script también comprueba duplicados exactos.

Places365 es un dataset de clasificación de escenas, no un dataset de inpainting. Su código
está en el repositorio indicado, pero eso no determina los derechos de uso de cada fotografía:
verifica las condiciones de las imágenes antes de descargarlas o usarlas.

OpenPhoto Restore está documentado en el proyecto, pero no está descargado localmente. Para
este experimento solo se podrían usar las imágenes limpias como base para máscaras sintéticas;
no uses `damaged_image` como si incluyera máscaras exactas de los daños. Revisa antes las
condiciones de sus fuentes de terceros.

## Entrenar explícitamente

Se puede reutilizar el split DIV2K del proyecto (`training.prepare_super_resolution_dataset`),
que ya separa `train`/`test` 80/20 sin duplicados:

```bash
python -m training.prepare_super_resolution_dataset
python -m training.train_inpainting \
  --dataset-dir datasets/processed/div2k-80-20-seed-42 \
  --output models/finetuned/inpainting_unet.pth
python -m evaluation.evaluate_inpainting \
  --dataset-dir datasets/processed/div2k-80-20-seed-42
```

En macOS con el Python de python.org, si la descarga falla con `CERTIFICATE_VERIFY_FAILED`,
ejecuta la preparación con `SSL_CERT_FILE="$(python -m certifi)"`.

`--device auto` elige CUDA, después MPS (Apple Silicon) y por último CPU. Valores por defecto:
recortes de 256 px, 8 recortes por imagen y época, escala aleatoria 0,35–1,0 sobre una caché
reducida a 1024 px (`datasets/processed/inpainting-cache`), un 30 % de muestras en escala de
grises y máscaras con arañazos finos, manchas, trazos y rectángulos. La pérdida combina L1
dentro de la máscara con un término de gradientes sobre la imagen compuesta, que reduce el
relleno borroso y las costuras. En un M3 cada paso (lote 16) tarda unos 0,75 s, unas
2,5 h para 40 épocas sobre DIV2K.

El checkpoint se selecciona por pérdida L1 en las máscaras sintéticas de validación; `test`
queda reservado para `evaluation.evaluate_inpainting`, que compara el U-Net con OpenCV Telea
dentro de la máscara y guarda ejemplos en `evaluation/results/inpainting/`. La aplicación
usa Navier-Stokes como último recurso, por lo que Telea no representa exactamente el fallback
de la aplicación. El resultado se guarda en `models/finetuned/inpainting_unet.pth`; la
aplicación lo carga por bloques de 384 px con 64 px de contexto, solo donde hay daño. Evalúa
el modelo frente a daños reales antes de considerarlo una mejora.
