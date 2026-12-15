$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runtimeRoot = Join-Path $projectRoot ".venv-deoldify"
$runtimePython = Join-Path $runtimeRoot "Scripts\python.exe"
$sourceRoot = Join-Path $runtimeRoot "DeOldify-5f86c28923799036ad4b1bf7af8c629ac65efd75"
$sourceArchive = Join-Path $runtimeRoot "DeOldify-source.zip"
$modelRoot = Join-Path $projectRoot "models\pretrained\deoldify"
$modelDirectory = Join-Path $modelRoot "models"
$modelWeights = Join-Path $modelDirectory "ColorizeStable_gen.pth"
$modelSize = 874066230

if (-not (Test-Path $runtimePython)) {
    New-Item -ItemType Directory -Force -Path $runtimeRoot | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $runtimeRoot "Include") | Out-Null
    & py -3.8 -m venv $runtimeRoot
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo crear el entorno aislado de DeOldify con Python 3.8."
    }
}

& $runtimePython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "No se pudo actualizar pip en el entorno de DeOldify."
}
& $runtimePython -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r (Join-Path $projectRoot "requirements-deoldify.txt")
if ($LASTEXITCODE -ne 0) {
    throw "No se pudieron instalar las dependencias aisladas de DeOldify."
}

if (-not (Test-Path $sourceRoot)) {
    & curl.exe -L --fail --retry 3 --output $sourceArchive "https://github.com/jantic/DeOldify/archive/5f86c28923799036ad4b1bf7af8c629ac65efd75.zip"
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo descargar el código de DeOldify."
    }
    Expand-Archive -LiteralPath $sourceArchive -DestinationPath $runtimeRoot -Force
    if (-not (Test-Path $sourceRoot)) {
        throw "El archivo descargado no contiene el código esperado de DeOldify."
    }
}

New-Item -ItemType Directory -Force -Path $modelDirectory | Out-Null
if (-not (Test-Path $modelWeights) -or (Get-Item $modelWeights).Length -ne $modelSize) {
    & curl.exe -L --fail --retry 3 --continue-at - --output $modelWeights "https://www.dropbox.com/s/axsd2g85uyixaho/ColorizeStable_gen.pth?dl=1"
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudieron descargar los pesos DeOldify Stable."
    }
}
if ((Get-Item $modelWeights).Length -ne $modelSize) {
    throw "El tamaño de los pesos descargados no coincide con el checkpoint DeOldify Stable esperado."
}

Write-Host "DeOldify Stable está instalado en un entorno separado. El entorno principal no se ha modificado."
