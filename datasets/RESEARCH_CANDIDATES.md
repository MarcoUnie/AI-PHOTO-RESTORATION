# Estado de selecciones para las extensiones

Este documento registra decisiones de investigación, integraciones realizadas y verificaciones
pendientes. La integración de un modelo no implica que sus pesos estén disponibles localmente.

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

- **Integrado:** DeOldify Stable se ejecuta en un entorno Python 3.8 separado del entorno
  principal; consulta la preparación y las limitaciones en el `README.md` del proyecto.
- **Pendiente:** revisar y documentar las condiciones de licencia del repositorio y los
  pesos, y evaluar la calidad con un conjunto independiente.
- **Estado:** no hay un pipeline de entrenamiento propio de colorización.
