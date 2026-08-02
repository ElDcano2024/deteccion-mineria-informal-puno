# Detección de Minería Informal en La Rinconada, Puno

Proyecto del curso **Introducción a la Inteligencia Artificial** — Universidad Nacional del Altiplano.
Autor: Cano Choquecota, Alexander Piero.

## Descripción
Pipeline de Inteligencia Artificial que detecta el patrón espectral de la minería informal
en La Rinconada (Puno, Perú) a partir de imágenes satelitales de 2017 y 2025, combinando
aprendizaje no supervisado (K-Means) y supervisado (Árbol de Decisión y KNN).

## Estructura del repositorio
```
├── codigo_fuente_mineria_puno.py   # Script principal (pipeline completo)
├── requirements.txt                # Dependencias
├── data/
│   ├── 2017.jpg                    # Imagen satelital 2017 (Sentinel Hub EO Browser)
│   └── 2025.jpg                    # Imagen satelital 2025 (Sentinel Hub EO Browser)
└── resultados/                     # Se genera automáticamente al ejecutar el script
    ├── confusion_matrices.png
    ├── arbol_decision.png
    └── aoi_data.pkl
```

## Cómo ejecutar

```bash
pip install -r requirements.txt
python codigo_fuente_mineria_puno.py
```

Los resultados (matrices de confusión, árbol de decisión, métricas impresas en consola)
se guardan automáticamente en la carpeta `resultados/`.

## También puedes ejecutarlo en Google Colab
1. Sube este repositorio a GitHub.
2. Abre Google Colab → `Archivo > Abrir notebook > GitHub` → pega la URL del repositorio.
3. O simplemente sube `codigo_fuente_mineria_puno.py` y la carpeta `data/` directamente a Colab
   y ejecuta `!python codigo_fuente_mineria_puno.py`.

## Resultados principales
| Modelo | Precisión | Recall | F1-Score |
|---|---|---|---|
| Árbol de Decisión (Entropía) | 0.92 | 0.92 | 0.92 |
| KNN (k=7) | 0.93 | 0.93 | 0.93 |

## Fuente de datos
Imágenes satelitales de tipo color verdadero obtenidas de Sentinel Hub EO Browser
(Copernicus), correspondientes a La Rinconada / Ananea, Puno, Perú.

## Monitoreo en vivo (actualizable 24/7)
Para consultar el estado actual de la zona minera de La Rinconada en cualquier momento
(la imagen se actualiza automáticamente con cada nuevo paso del satélite Sentinel-2,
aproximadamente cada 5 días), se puede acceder al Copernicus Browser oficial de la ESA,
ya centrado en las coordenadas exactas de estudio (14°37'54"S, 69°26'47"O):

🔗 **https://browser.dataspace.copernicus.eu/?zoom=13&lat=-14.6317&lng=-69.4464&dateMode=SINGLE**

Esta fuente en vivo complementa —no reemplaza— las imágenes estáticas (`data/2017.jpg`,
`data/2025.jpg`) usadas para entrenar y evaluar los modelos de este proyecto, y permite
dar seguimiento continuo a la evolución de la zona en trabajos futuros.
