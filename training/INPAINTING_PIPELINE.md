# Entrenamiento experimental de inpainting

**Reparar zonas** detecta daños con heurísticas. Si existe un checkpoint de inpainting,
rellena la máscara detectada con el U-Net; si no, usa `cv2.inpaint`. El modelo espera una
máscara de las zonas que debe rellenar.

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

Una vez preparada y autorizada la fuente de imágenes:

```powershell
.\.venv\Scripts\python.exe -m training.train_inpainting `
  --dataset-dir datasets/processed/inpainting-scenes `
  --output models/finetuned/inpainting_unet.pth `
  --device cpu
```

El checkpoint se selecciona por pérdida L1 en las máscaras sintéticas de validación; `test`
queda reservado y el entrenador no descarga datos por sí solo. El resultado se guarda en
`models/finetuned/inpainting_unet.pth`; la aplicación lo carga para rellenar las máscaras de
daño que detecta. Si todavía no hay checkpoint, **Reparar zonas** conserva el comportamiento
actual de OpenCV. Evalúa el modelo frente a daños reales antes de considerarlo una mejora.
