# Práctica 3 — Generación de Pokémon con DDPM y ResNet-U-Net (Veekun Pokédex)

**Asignatura:** Visión por Computador (curso 2026–2027)  
**Tema:** Trabajo de investigación — Modelos Generativos (Enfoque A: 1 red ≤ 7 años, **DDPM**, Ho et al., NeurIPS 2020)  
**Dataset oficial:** [Veekun Pokédex Downloads](https://veekun.com/dex/downloads) (`generation-3/4/5.tar.gz`, `pokemon-sugimori.tar.gz` y CSVs de [`veekun/pokedex`](https://github.com/veekun/pokedex))

Implementación limpia, modular y 100% fiel a la teoría de clase de un **Denoising Diffusion Probabilistic Model (DDPM)** con **ResNet-U-Net** (`64→128→256→512`, `~8,26M` parámetros) y condicionamiento **`one-hot`** estilo cGAN (por Color Corporal o Top-10 Tipos Primarios), evaluado mediante **KID**, **FID** (`Inception-v3`), **auditoría de novedad perceptual** (`VGG-16` + RMSE píxel) y **CAS** (`ResNet-18` Transfer Learning).

---

## Estructura del Proyecto (`practica3/`)

```text
practica3/
├── README.md                         # Esta guía de reproducción rápida
├── PLAN.md                           # Plan de investigación, ablaciones, reparto oral y Q&A
├── PROCESO_Y_RESULTADOS.md           # Bitácora experimental, métricas reales y análisis para Memoria
├── EXPLICACION_CODIGO.md             # Documentación técnica paso a paso de los 7 módulos y 3 notebooks
├── THIRD_PARTY_LICENSES.md           # Atribución de código de terceros (0% Pokémon) y BibTeX
├── practica3_pokemon_ddpm.ipynb      # Cuaderno maestro reproducible estilo docente
├── data/
│   ├── manifest.csv                  # Manifiesto oficial (3.579 imgs, split por species_id)
│   ├── raw/                          # (.gitignored) tarballs y CSVs descargados de Veekun
│   └── processed/                    # (.gitignored) PNGs 64×64 RGB limpios sobre blanco
├── src/
│   ├── __init__.py                   # Exportaciones del paquete
│   ├── config.py                     # SEED=42, PATHS y diccionario de los 9 EXPERIMENTS
│   ├── dataset.py                    # Descarga Veekun, recorte alfa RGBA, dedup y TensorDataset
│   ├── unet.py                       # UNetDDPM (Plain vs ResNet-U-Net + one-hot cGAN)
│   ├── diffusion.py                  # Proceso forward/reverse DDPM lineal y muestreo con semilla
│   ├── train.py                      # Entrenamiento Adam, validación determinista y checkpoints
│   ├── sample.py                     # Generación de cuadrículas, trayectorias y bancos .pt
│   └── eval_metrics.py               # KID, FID, auditoría NN (VGG-16) y CAS (ResNet-18)
├── notebooks/
│   ├── 01_eda_veekun.ipynb           # Análisis exploratorio de Veekun y verificación de splits
│   └── 02_results_viz.ipynb          # Visualización consolidada de métricas y figuras
├── checkpoints/                      # (.gitignored) pesos .pt de cada ablación y CAS
└── results/
    ├── metrics/                      # Historiales CSV y resúmenes JSON de ablaciones
    └── figures/                      # Figuras PNG de alta resolución para Memoria y slides
```

---

## Entorno y Notas de Hardware (WSL + RTX 5080 + Python 3.15)

- **Intérprete del workspace:** ejecutar siempre con el entorno virtual gestionado por `uv`:
  `/home/lusanmanso/projects/lusanmanso.vision.io/.venv/bin/python` (desde la raíz del repositorio: `.venv/bin/python`).
- **Hardware verificado:** `NVIDIA GeForce RTX 5080 Laptop GPU (16 GB VRAM)`, `PyTorch 2.15.0+cu132`, `torchvision 0.29.2+cu132`, `Python 3.15.0`.
- **Seguridad en WSL (`7.8 GiB` RAM / `3.9 GiB` `/dev/shm`):**
  - Todos los `DataLoader` usan estrictamente `num_workers=0` y precarga secuencial en bloques de 256 imágenes hacia GPU (`TensorDataset`).
  - No requiere instalar paquetes externos incompatibles con Python 3.15 (`clean-fid`, `lpips`, `torchmetrics`): todas las métricas se calculan de forma nativa con `torchvision.models`, `scipy` y `scikit-learn`.

---

## Comandos de Reproducción (desde la raíz del repositorio)

### 1. Descargar y preparar el dataset oficial de Veekun Pokédex
```bash
.venv/bin/python -m practica3.src.dataset
```
Genera `practica3/data/processed/` y `practica3/data/manifest.csv` (`2.780` sprites `multigen`, `673` `genv`, `799` `sugimori`, `0` especies compartidas entre `train` y `val`).

### 2. Listar y entrenar experimentos (prueba de cordura y ablaciones A–D)
```bash
# Ver las 9 configuraciones disponibles
.venv/bin/python -m practica3.src.train --list

# Prueba de cordura sobre 64 sprites
.venv/bin/python -m practica3.src.train --exp sanity_64

# Ejemplo: entrenar modelo base (ResNet-U-Net) y modelo condicional por Color
.venv/bin/python -m practica3.src.train --exp abl_a_resnet_unet
.venv/bin/python -m practica3.src.train --exp abl_b_cond_color

# Ejecutar secuencialmente todas las ablaciones
.venv/bin/python -m practica3.src.train --all
```

### 3. Muestreo visual y generación de bancos de evaluación (`.pt`)
```bash
# Cuadrícula incondicional 8x8
.venv/bin/python -m practica3.src.sample \
  --ckpt practica3/checkpoints/abl_a_resnet_unet/best.pt \
  --mode grid --n-samples 64 --nrow 8 \
  --out practica3/results/figures/samples_resnet_unet.png

# Cuadrícula condicional (10 colores × 8 muestras)
.venv/bin/python -m practica3.src.sample \
  --ckpt practica3/checkpoints/abl_b_cond_color/best.pt \
  --mode cond_grid --samples-per-class 8 \
  --out practica3/results/figures/cond_grid_color.png

# Trayectoria de eliminación de ruido (t = T-1 -> 0)
.venv/bin/python -m practica3.src.sample \
  --ckpt practica3/checkpoints/abl_a_resnet_unet/best.pt \
  --mode trajectory --n-samples 6 \
  --out practica3/results/figures/trajectory_resnet_unet.png

# Banco reproducible de muestras (.pt) para evaluación cuantitativa
.venv/bin/python -m practica3.src.sample \
  --ckpt practica3/checkpoints/abl_a_resnet_unet/best.pt \
  --mode eval_bank --n-samples 512 \
  --out practica3/checkpoints/abl_a_resnet_unet/eval_bank.pt
```

### 4. Evaluación cuantitativa (KID, FID, Novedad Perceptual VGG-16 y CAS ResNet-18)
```bash
.venv/bin/python -m practica3.src.eval_metrics \
  --bank practica3/checkpoints/abl_a_resnet_unet/eval_bank.pt \
  --out-json practica3/results/metrics/abl_a_resnet_unet_eval.json \
  --nn-fig practica3/results/figures/nn_audit_resnet_unet.png
```
*(En modelos condicionales como `abl_b_cond_color` y `abl_b_cond_type`, añadir `--cas-cm practica3/results/figures/cas_cm_<exp>.png` para guardar la matriz de confusión del clasificador `ResNet-18`).*

---

## Resultados Clave Verificados (`results/metrics/ablation_summary.csv`)

- **Mejor calidad distribucional (`abl_a_plain_unet`):** `KID (val) = 88,31 ± 5,04 × 10⁻³`, `FID (val) = 131,92`, `FID (all) = 118,97`.
- **Mejor modelo condicional (`abl_b_cond_color`, 10 colores `one-hot`):** `KID (val) = 99,32 ± 6,22 × 10⁻³`, `FID (val) = 143,98`, **`CAS Top-1 = 65,6%`** (techo real `69,2%`), **`CAS Top-3 = 89,8%`** (techo real `94,3%`).
- **Condicionamiento por Tipo Primario (`abl_b_cond_type`, Top-10 tipos):** **`CAS Top-1 = 41,8%`** (techo real `53,9%`), **`CAS Top-3 = 70,6%`** (techo real `71,7%`; `fire = 98%`, `grass = 76%`).
- **Multi-Gen + Augmentation vs. Gen V sin Aug (`abl_c_genv_noaug`):** reducción de FID de `204,76 → 150,94` (`-26,3%`) y KID de `161,00 → 111,88` (`-30,5%`).
- **Auditoría de novedad perceptual (`VGG-16`):** **`0,0%`** de memorización (< percentil 5 de `val → train`) en las 8 ablaciones, con calibración poblacional exacta `recalibrate_batchnorm()` en `sample.py`.

---

## Documentación y Cuadernos

- **Bitácora experimental, resultados y guion oral (base de la Memoria):** [PROCESO_Y_RESULTADOS.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/PROCESO_Y_RESULTADOS.md)
- **Plan de investigación, ablaciones y guía de defensa oral:** [PLAN.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/PLAN.md)
- **Explicación detallada del código y correspondencia con el temario:** [EXPLICACION_CODIGO.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/EXPLICACION_CODIGO.md)
- **Licencias de código de terceros y BibTeX:** [THIRD_PARTY_LICENSES.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/THIRD_PARTY_LICENSES.md)
- **EDA de Veekun:** [notebooks/01_eda_veekun.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/notebooks/01_eda_veekun.ipynb)
- **Visualización de resultados:** [notebooks/02_results_viz.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/notebooks/02_results_viz.ipynb)
- **Notebook maestro reproducible:** [practica3_pokemon_ddpm.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/practica3_pokemon_ddpm.ipynb)
