# AI Photo Restoration

Aplicación de escritorio para restaurar fotografías antiguas mediante un flujo ordenado:

1. Real-ESRGAN para desenfoque y recuperación de detalle.
2. Un U-Net entrenable para rellenar zonas detectadas; OpenCV Inpainting se mantiene como
   alternativa hasta que exista un checkpoint entrenado.
3. DeOldify Stable para colorización.

Cuando se aplica reparación, Real-ESRGAN ejecuta una segunda pasada final antes de la
colorización para recuperar detalle borrado por los cambios locales. El recorte de la
fotografía es manual: pulsa **Recortar imagen** y selecciona la zona con el ratón.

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
.\scripts\setup_deoldify.ps1
```

## Ejecutar

```powershell
.\.venv\Scripts\python.exe main.py
```

## Modelos

Los pesos se guardan fuera de Git en `models/pretrained/`:

- `realesrgan/RealESRGAN_x4plus.pth`
- `deoldify/models/ColorizeStable_gen.pth`

DeOldify se ejecuta en `.venv-deoldify`, un entorno separado con Python 3.8 para no
alterar las dependencias de los demás modelos. El script de preparación descarga
el código y sus pesos Stable. DeOldify está archivado y Windows no es oficialmente
compatible; esta integración aislada puede requerir ajustes en otros equipos. La primera
ejecución también descarga la base ResNet101 de PyTorch (aprox. 171 MB).

La aplicación falla explícitamente si falta un peso requerido. No sustituye los modelos por
simulaciones.

## Uso

1. Pulsa **Importar** y selecciona una imagen.
2. Opcionalmente, pulsa **Recortar imagen**, arrastra para seleccionar la zona y aplica el recorte.
3. Marca las etapas que quieras aplicar.
4. Pulsa **Iniciar procesamiento**.
5. Guarda el resultado con **Guardar**.

Los botones laterales ejecutan una sola etapa. **Restaurar todo** selecciona las tres
etapas y las ejecuta en el orden fijo, aunque las opciones se marquen en otro orden.

## Pruebas

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Limitaciones

- La reparación busca áreas blancas con contraste local y grietas en varias orientaciones; la detección automática puede omitir daños de bajo contraste y no reconstruye detalles que no existen en la imagen.
- La colorización requiere pesos externos compatibles y no debe considerarse una reconstrucción histórica exacta.