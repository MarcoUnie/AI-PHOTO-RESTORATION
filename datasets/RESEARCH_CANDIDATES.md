# Selecciones pendientes para las extensiones

Este documento registra decisiones preliminares sin afirmar integración ni disponibilidad de pesos.

## Superresolución

- **Seleccionado:** DIV2K mediante el mirror Hugging Face ya usado por el proyecto.
- **Factor:** x4 con pares LR/HR sintéticos.
- **Licencia:** el README de upstream limita el uso académico y no concede derechos comerciales sobre las fotografías.
- **Estado:** preparado en el proyecto, pero el piloto oficial no debe presentarse como modelo final.

## Arañazos

- **Candidato a rechazar:** OpenPhoto Restore, aunque tiene pares limpios/deteriorados, no expone mascaras de arañazos por fila.
- **Requisito para selección final:** pares alineados, máscara binaria o de opacidad por pixel, licencia verificable y split por foto fuente.
- **Próximo candidato de investigación:** elegir un dataset con mascaras reales o semi-reales; no usar la generación sintética actual como sustituto de daño real.

## Colorización

- **Modelo recomendado para evaluar:** DeOldify.
- **Razón:** modelo maduro, compatible con la lista existente del proyecto y amplio ecosistema de documentación.
- **Verificación pendiente:** licencia exacta del repositorio y pesos publicados, resolución de dependencias FastAI/PyTorch y métricas humanas frente a imágenes modernas a color.
- **Restricción:** no integrar ni descargar pesos hasta aprobar licencia y licencia de uso.

## Restauración facial

- **Modelo recomendado para evaluar:** CodeFormer.
- **Razón:** especializado en caras, restauración robusta y ya registrado en el ModelManager.
- **Verificación pendiente:** pesos, licencia comercial, compatibilidad GPU/CPU, dependencia facexlib/gfpgan y límites de tamaño de entrada.
- **Restricción:** no integrar ni descargar pesos hasta aprobar licencia y hardware objetivo.
