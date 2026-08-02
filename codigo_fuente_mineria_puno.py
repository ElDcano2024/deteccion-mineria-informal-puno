"""
============================================================================
 DETECCIÓN DE MINERÍA INFORMAL EN LA RINCONADA, PUNO
 mediante Aprendizaje Automático sobre Imágenes Satelitales
============================================================================
Curso      : Introducción a la Inteligencia Artificial
Autor      : Cano Choquecota, Alexander Piero
Universidad: Universidad Nacional del Altiplano

DESCRIPCIÓN GENERAL
--------------------
Este script implementa el flujo de trabajo completo del proyecto:
  1) Preprocesamiento de imágenes satelitales (RGB -> HSV, delimitación
     de área de interés / AOI).
  2) Fase exploratoria no supervisada con K-Means para segmentar
     coberturas de suelo (minería, agua, roca natural, zona urbana).
  3) Generación de etiquetas proxy (minería / no minería) a partir del
     clúster de mayor brillo y menor saturación.
  4) Entrenamiento y comparación de dos modelos supervisados:
     Árbol de Decisión (criterio Entropía) y K-Vecinos más Cercanos (KNN).
  5) Evaluación con métricas de Precisión, Recall, F1-Score, matriz de
     confusión y validación cruzada de 5 pliegues.

CÓMO EJECUTARLO
----------------
1) Instalar dependencias:
       pip install numpy pillow scikit-learn matplotlib joblib
2) Colocar las imágenes satelitales "2017.jpg" y "2025.jpg" en la
   carpeta ./data/ (o ajustar las rutas en la sección CONFIGURACIÓN).
3) Ejecutar:
       python codigo_fuente_mineria_puno.py
4) Los resultados (mapas, matrices de confusión, árbol de decisión y
   métricas impresas en consola) se guardan en ./resultados/.

Fuente de las imágenes: Sentinel Hub EO Browser (Copernicus),
composición de color verdadero, La Rinconada / Ananea, Puno, Perú.
============================================================================
"""

import os
import pickle
import numpy as np
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib

# ============================================================
# CONFIGURACIÓN
# ============================================================
DATA_DIR = "./data"
OUT_DIR = "./resultados"
os.makedirs(OUT_DIR, exist_ok=True)

IMG_2017 = os.path.join(DATA_DIR, "2017.jpg")
IMG_2025 = os.path.join(DATA_DIR, "2025.jpg")

# Área de interés (AOI): mismo recuadro en píxeles para ambos años,
# delimitando el núcleo de actividad minera de La Rinconada.
AOI_BOX = (300, 550, 750, 900)   # (x0, y0, x1, y1)

K_CLUSTERS = 4        # número de clústeres para K-Means exploratorio
RANDOM_STATE = 42
N_SAMPLES_PER_YEAR = 20000   # píxeles muestreados por año para el dataset supervisado


# ============================================================
# 1) PREPROCESAMIENTO: RGB -> HSV (vectorizado)
# ============================================================
def rgb_to_hsv_array(rgb_uint8):
    """Convierte un array HxWx3 (uint8, 0-255) a HxWx3 en espacio HSV (0-1)."""
    arrf = rgb_uint8.astype(np.float32) / 255.0
    r, g, b = arrf[..., 0], arrf[..., 1], arrf[..., 2]
    maxc = np.max(arrf, axis=-1)
    minc = np.min(arrf, axis=-1)
    v = maxc
    delta = maxc - minc
    s = np.where(maxc == 0, 0, delta / np.where(maxc == 0, 1, maxc))

    rc = np.zeros_like(maxc); gc = np.zeros_like(maxc); bc = np.zeros_like(maxc)
    mask = delta != 0
    rc[mask] = (maxc[mask] - r[mask]) / delta[mask]
    gc[mask] = (maxc[mask] - g[mask]) / delta[mask]
    bc[mask] = (maxc[mask] - b[mask]) / delta[mask]

    h = np.select(
        [(maxc == r) & mask, (maxc == g) & mask, (maxc == b) & mask],
        [(bc - gc) % 6.0, 2.0 + rc - bc, 4.0 + gc - rc],
        default=0.0
    )
    h = (h / 6.0) % 1.0
    return np.stack([h, s, v], axis=-1)


def load_aoi(path, box=AOI_BOX):
    """Carga una imagen y recorta el área de interés (AOI)."""
    img = np.array(Image.open(path).convert("RGB"))
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


# ============================================================
# 2) FASE EXPLORATORIA NO SUPERVISADA (K-MEANS)
# ============================================================
def run_kmeans(crop, k=K_CLUSTERS):
    """Aplica K-Means sobre el espacio de características [R,G,B,H,S,V]
    y devuelve las etiquetas por píxel más un resumen de centroides."""
    hsv = rgb_to_hsv_array(crop)
    H, W, _ = crop.shape
    feats = np.concatenate([crop.astype(np.float32) / 255.0, hsv], axis=-1).reshape(-1, 6)

    km = MiniBatchKMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10, batch_size=2048)
    labels = km.fit_predict(feats).reshape(H, W)

    centroids = []
    for c in range(k):
        m = labels == c
        mean_rgb = crop[m].mean(axis=0)
        mean_hsv = hsv[m].mean(axis=0)
        centroids.append((c, mean_rgb, mean_hsv, m.mean() * 100))

    return dict(crop=crop, hsv=hsv, labels=labels, centroids=centroids)


# ============================================================
# 3) ETIQUETAS PROXY (minería = clúster más brillante y desaturado)
# ============================================================
def mining_cluster_id(centroids):
    """Selecciona el clúster con mayor (V - S), es decir, brillante y
    poco saturado -> firma espectral característica del suelo minero."""
    brightest = max(centroids, key=lambda c: c[2][2] - c[2][1])
    return brightest[0]


def build_supervised_dataset(aoi_2017, aoi_2025, n_per_year=N_SAMPLES_PER_YEAR):
    """Construye el dataset combinado (2017 + 2025) de píxeles etiquetados."""
    X_list, y_list = [], []
    rng = np.random.default_rng(RANDOM_STATE)

    for data in (aoi_2017, aoi_2025):
        crop, hsv, labels, centroids = data["crop"], data["hsv"], data["labels"], data["centroids"]
        mining_id = mining_cluster_id(centroids)

        H, W, _ = crop.shape
        feats = np.concatenate([crop.astype(np.float32) / 255.0, hsv], axis=-1).reshape(-1, 6)
        y = (labels.reshape(-1) == mining_id).astype(int)

        idx = rng.choice(len(y), size=min(n_per_year, len(y)), replace=False)
        X_list.append(feats[idx])
        y_list.append(y[idx])

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    return X, y


# ============================================================
# 4) ENTRENAMIENTO Y EVALUACIÓN: ÁRBOL DE DECISIÓN vs KNN
# ============================================================
def train_and_evaluate(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    # --- Árbol de Decisión ---
    tree = DecisionTreeClassifier(
        criterion="entropy", max_depth=4, min_samples_leaf=50, random_state=RANDOM_STATE
    )
    tree.fit(X_train, y_train)
    pred_tree = tree.predict(X_test)
    print("\n=== ÁRBOL DE DECISIÓN ===")
    print(classification_report(y_test, pred_tree, target_names=["No mineria", "Mineria (proxy)"]))
    cv_tree = cross_val_score(tree, X_train, y_train, cv=5, scoring="f1")
    print(f"F1 cross-val (5-fold): {cv_tree.mean():.3f} +/- {cv_tree.std():.3f}")

    # --- KNN ---
    knn = KNeighborsClassifier(n_neighbors=7)
    knn.fit(X_train, y_train)
    pred_knn = knn.predict(X_test)
    print("\n=== KNN (k=7) ===")
    print(classification_report(y_test, pred_knn, target_names=["No mineria", "Mineria (proxy)"]))
    cv_knn = cross_val_score(knn, X_train, y_train, cv=5, scoring="f1")
    print(f"F1 cross-val (5-fold): {cv_knn.mean():.3f} +/- {cv_knn.std():.3f}")

    # --- Importancia de variables (Árbol) ---
    feat_names = ["R", "G", "B", "H", "S", "V"]
    print("\nImportancia de variables (Árbol de Decisión):")
    for n, imp in sorted(zip(feat_names, tree.feature_importances_), key=lambda x: -x[1]):
        print(f"  {n}: {imp:.3f}")

    # --- Matrices de confusión ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, pred, title in [(axes[0], pred_tree, "Árbol de Decisión"), (axes[1], pred_knn, "KNN")]:
        cm = confusion_matrix(y_test, pred)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["No min.", "Min."]); ax.set_yticklabels(["No min.", "Min."])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_title(title); ax.set_xlabel("Predicho"); ax.set_ylabel("Real")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "confusion_matrices.png"), dpi=120)

    # --- Visualización del árbol (profundidad 3) ---
    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(tree, feature_names=feat_names, class_names=["No mineria", "Mineria"],
              filled=True, rounded=True, fontsize=8, ax=ax, max_depth=3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "arbol_decision.png"), dpi=130)

    joblib.dump(tree, os.path.join(OUT_DIR, "arbol_mineria.joblib"))
    joblib.dump(knn, os.path.join(OUT_DIR, "knn_mineria.joblib"))

    return tree, knn


# ============================================================
# MAIN
# ============================================================
def main():
    print("Cargando y procesando imagen 2017...")
    crop_2017 = load_aoi(IMG_2017)
    aoi_2017 = run_kmeans(crop_2017)

    print("Cargando y procesando imagen 2025...")
    crop_2025 = load_aoi(IMG_2025)
    aoi_2025 = run_kmeans(crop_2025)

    with open(os.path.join(OUT_DIR, "aoi_data.pkl"), "wb") as f:
        pickle.dump({"2017": aoi_2017, "2025": aoi_2025}, f)

    print("\nConstruyendo dataset supervisado combinado (2017 + 2025)...")
    X, y = build_supervised_dataset(aoi_2017, aoi_2025)
    print(f"Dataset total: {X.shape[0]} píxeles, {y.sum()} positivos ({y.mean()*100:.1f}%)")

    print("\nEntrenando y evaluando modelos...")
    train_and_evaluate(X, y)

    print(f"\nListo. Resultados guardados en: {OUT_DIR}/")


if __name__ == "__main__":
    main()
