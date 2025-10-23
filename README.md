# Técnicas de Agrupamiento - K-Means con Coseno de Similaridad

Proyecto de clustering utilizando K-Means con coseno de similaridad aplicado a diferentes tamaños de datasets.

## Descripción

Este proyecto implementa técnicas de agrupamiento (clustering) usando el algoritmo K-Means con métricas de similaridad de coseno para analizar grandes conjuntos de datos.

## Estructura del Proyecto

- `clustering_dataset_completo.py`: Script principal de clustering
- `muestraFinal.csv`: Dataset de muestra
- `4 centroides/`: Resultados de clustering con 4 centroides para diferentes tamaños de datasets

## Conjuntos de Datos Procesados

Se han procesado datasets con los siguientes tamaños:
- 500 registros
- 1,000 registros
- 2,000 registros
- 5,000 registros
- 10,000 registros
- 20,000 registros
- 30,000 registros
- 50,000 registros
- 60,000 registros
- 68,000 registros

Cada procesamiento incluye:
- Dataset con clusters asignados (CSV)
- Resumen del clustering (TXT)

## Uso

```bash
python clustering_dataset_completo.py
```

## Tecnologías

- Python
- K-Means Clustering
- Coseno de Similaridad
