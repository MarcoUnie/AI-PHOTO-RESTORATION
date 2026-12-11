# AI Photo Restoration

Aplicación de escritorio para restaurar fotografías antiguas mediante un flujo ordenado:

1. Real-ESRGAN para desenfoque y recuperación de detalle.
2. OpenCV Inpainting para suturas, arañazos y zonas dañadas.
3. GFPGAN para restaurar todas las caras detectadas.
4. Modelo neuronal de Zhang et al. para colorización.

Cuando se aplica reparación o restauración facial, Real-ESRGAN ejecuta una segunda pasada
final antes de la colorización para recuperar detalle borrado por los cambios locales.

El analizador automático detecta una fotografía dentro de un escaneo con fondo uniforme y recorta la zona antes del procesamiento.

## Requisitos

- Windows 10/11.
- Python 3.12.
- Dependencias indicadas en `requirements.txt`.

## Preparación

Desde la carpeta del proyecto:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt
```

## Ejecutar

```powershell
.\.venv\Scripts\python.exe main.py
```

## Modelos

Los pesos oficiales se guardan fuera de Git en `models/pretrained/`:

- `realesrgan/RealESRGAN_x4plus.pth`
- `gfpgan/GFPGANv1.4.pth`
- `colorization/colorization_deploy_v1.prototxt`
- `colorization/colorization_release_v2.caffemodel`
- `colorization/pts_in_hull.npy`

La aplicación falla explícitamente si falta un peso requerido. No sustituye los modelos por
simulaciones. GFPGAN necesita además sus pesos de detección facial; se descargan automáticamente
la primera vez desde el repositorio oficial de facexlib.

## Uso

1. Pulsa **Importar** y selecciona una imagen.
2. El analizador recorta automáticamente la fotografía si encuentra un escaneo con borde uniforme.
3. Marca las etapas que quieras aplicar.
4. Pulsa **Iniciar procesamiento**.
5. Guarda el resultado con **Guardar**.

Los botones laterales ejecutan una sola etapa. **Restaurar todo** selecciona las cuatro
etapas y las ejecuta en el orden fijo, aunque las opciones se marquen en otro orden.

## Pruebas

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Limitaciones

- La reparación detecta daños visibles mediante análisis de contraste y líneas; no puede reconstruir detalles que no existen en la imagen.
- GFPGAN puede alterar la identidad de una cara y no garantiza reconstrucción histórica exacta.
- La colorización requiere pesos externos compatibles y no debe considerarse una reconstrucción histórica exacta.