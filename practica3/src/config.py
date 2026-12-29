"""Configuración centralizada de rutas, hiperparámetros y ablaciones para Práctica 3.

Visión por Computador (curso 2026-2027) — Práctica 3: Trabajo de investigación.
Generación de Pokémon mediante DDPM (Ho et al., 2020) con ResNet-U-Net y
condicionamiento one-hot sobre el dataset Veekun Pokédex.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Constantes globales y reproducibilidad
# ---------------------------------------------------------------------------
SEED: int = 42
IMG_SIZE: int = 64
CHANNELS: int = 3

# Rutas del proyecto dentro de practica3/
PRACTICA3_DIR: Path = Path(__file__).resolve().parent.parent
PATHS: dict[str, Path] = {
    "root": PRACTICA3_DIR,
    "data": PRACTICA3_DIR / "data",
    "raw": PRACTICA3_DIR / "data" / "raw",
    "processed": PRACTICA3_DIR / "data" / "processed",
    "manifest": PRACTICA3_DIR / "data" / "manifest.csv",
    "checkpoints": PRACTICA3_DIR / "checkpoints",
    "results": PRACTICA3_DIR / "results",
    "metrics": PRACTICA3_DIR / "results" / "metrics",
    "figures": PRACTICA3_DIR / "results" / "figures",
    "docs": PRACTICA3_DIR / "docs",
}


def set_seed(seed: int = SEED) -> None:
    """Fija las semillas aleatorias de Python, NumPy y PyTorch para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Devuelve GPU CUDA si está disponible; en caso contrario, CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Definición de experimentos y ablaciones controladas
# ---------------------------------------------------------------------------
# Todos los experimentos emplean exclusivamente teoría de clase:
#   - Optimizador: optim.Adam(lr=2e-4) (tema4/04_04-GAN.ipynb)
#   - Pérdida: MSE sobre el ruido predicho (DDPM, Ho et al., 2020)
#   - Schedule de ruido: lineal beta_t en [1e-4, 0.02]
#   - Red: U-Net (Ronneberger et al., 2015) con/sin bloques ResNet (He et al., 2016)
#   - Condicionamiento: vector one-hot estilo cGAN (Mirza & Osindero, 2014)
EXPERIMENTS: dict[str, dict[str, Any]] = {
    # Prueba de cordura: sobreajuste controlado sobre 64 sprites para validar el flujo
    "sanity_64": {
        "description": "Sanity check de sobreajuste sobre 64 sprites (ResNet-U-Net, T=500)",
        "arch": "resnet_unet",
        "use_resnet": True,
        "cond_mode": None,
        "num_classes": None,
        "dataset_pool": "multigen",
        "subset_size": 64,
        "max_samples": 64,
        "use_aug": False,
        "timesteps": 500,
        "beta_start": 1e-4,
        "beta_end": 0.02,
        "epochs": 250,
        "batch_size": 32,
        "lr": 2e-4,
        "base_channels": 64,
        "time_dim": 128,
        "dropout": 0.0,
        "snapshot_every": 50,
    },
    # Ablación A1: U-Net convolucional simple (sin conexiones residuales ResNet)
    "abl_a_plain_unet": {
        "description": "Ablación A — U-Net convolucional simple (incondicional, multigen + aug)",
        "arch": "plain_unet",
        "use_resnet": False,
        "cond_mode": None,
        "num_classes": None,
        "dataset_pool": "multigen",
        "subset_size": None,
        "use_aug": True,
        "timesteps": 500,
        "beta_start": 1e-4,
        "beta_end": 0.02,
        "epochs": 350,
        "batch_size": 64,
        "lr": 2e-4,
        "base_channels": 64,
        "time_dim": 128,
        "dropout": 0.1,
        "snapshot_every": 50,
    },
    # Ablación A2 (Modelo base principal): U-Net con bloques residuales ResNet
    "abl_a_resnet_unet": {
        "description": "Ablación A — ResNet-U-Net (incondicional, multigen + aug, T=500)",
        "arch": "resnet_unet",
        "use_resnet": True,
        "cond_mode": None,
        "num_classes": None,
        "dataset_pool": "multigen",
        "subset_size": None,
        "use_aug": True,
        "timesteps": 500,
        "beta_start": 1e-4,
        "beta_end": 0.02,
        "epochs": 350,
        "batch_size": 64,
        "lr": 2e-4,
        "base_channels": 64,
        "time_dim": 128,
        "dropout": 0.1,
        "snapshot_every": 50,
    },
    # Ablación B1: Condicionamiento one-hot por Color Corporal (10 clases equilibradas)
    "abl_b_cond_color": {
        "description": "Ablación B — ResNet-U-Net condicional por Color (10 clases one-hot)",
        "arch": "resnet_unet",
        "use_resnet": True,
        "cond_mode": "color",
        "num_classes": 10,
        "dataset_pool": "multigen",
        "subset_size": None,
        "use_aug": True,
        "timesteps": 500,
        "beta_start": 1e-4,
        "beta_end": 0.02,
        "epochs": 400,
        "batch_size": 64,
        "lr": 2e-4,
        "base_channels": 64,
        "time_dim": 128,
        "dropout": 0.1,
        "snapshot_every": 50,
    },
    # Ablación B2: Condicionamiento one-hot por Tipo Primario (Top-10 tipos con >=25 especies)
    "abl_b_cond_type": {
        "description": "Ablación B — ResNet-U-Net condicional por Tipo Primario (Top-10 one-hot)",
        "arch": "resnet_unet",
        "use_resnet": True,
        "cond_mode": "type",
        "num_classes": 10,
        "dataset_pool": "multigen",
        "subset_size": None,
        "use_aug": True,
        "timesteps": 500,
        "beta_start": 1e-4,
        "beta_end": 0.02,
        "epochs": 400,
        "batch_size": 64,
        "lr": 2e-4,
        "base_channels": 64,
        "time_dim": 128,
        "dropout": 0.1,
        "snapshot_every": 50,
    },
    # Ablación C: Impacto de escasez de datos (solo Gen V, sin Data Augmentation)
    "abl_c_genv_noaug": {
        "description": "Ablación C — ResNet-U-Net solo Gen V sin Data Augmentation",
        "arch": "resnet_unet",
        "use_resnet": True,
        "cond_mode": None,
        "num_classes": None,
        "dataset_pool": "genv",
        "subset_size": None,
        "use_aug": False,
        "timesteps": 500,
        "beta_start": 1e-4,
        "beta_end": 0.02,
        "epochs": 350,
        "batch_size": 64,
        "lr": 2e-4,
        "base_channels": 64,
        "time_dim": 128,
        "dropout": 0.1,
        "snapshot_every": 50,
    },
    # Ablación D1: Número de pasos de difusión T=200 (muestreo más rápido)
    # beta_end escalado a 0.05 para alcanzar el mismo nivel de ruido terminal (alpha_bar ~ 0.006) que T=500
    "abl_d_t200": {
        "description": "Ablación D — ResNet-U-Net con T=200 pasos de difusión",
        "arch": "resnet_unet",
        "use_resnet": True,
        "cond_mode": None,
        "num_classes": None,
        "dataset_pool": "multigen",
        "subset_size": None,
        "use_aug": True,
        "timesteps": 200,
        "beta_start": 1e-4,
        "beta_end": 0.05,
        "epochs": 350,
        "batch_size": 64,
        "lr": 2e-4,
        "base_channels": 64,
        "time_dim": 128,
        "dropout": 0.1,
        "snapshot_every": 50,
    },
    # Ablación D2: Número de pasos de difusión T=1000 (configuración original Ho et al.)
    "abl_d_t1000": {
        "description": "Ablación D — ResNet-U-Net con T=1000 pasos de difusión",
        "arch": "resnet_unet",
        "use_resnet": True,
        "cond_mode": None,
        "num_classes": None,
        "dataset_pool": "multigen",
        "subset_size": None,
        "use_aug": True,
        "timesteps": 1000,
        "beta_start": 1e-4,
        "beta_end": 0.02,
        "epochs": 350,
        "batch_size": 64,
        "lr": 2e-4,
        "base_channels": 64,
        "time_dim": 128,
        "dropout": 0.1,
        "snapshot_every": 50,
    },
    # Ablación D3: Dominio visual alternativo — Ilustraciones oficiales Sugimori (64x64)
    "abl_d_sugimori": {
        "description": "Ablación D — ResNet-U-Net sobre ilustraciones Sugimori (64x64)",
        "arch": "resnet_unet",
        "use_resnet": True,
        "cond_mode": None,
        "num_classes": None,
        "dataset_pool": "sugimori",
        "subset_size": None,
        "use_aug": True,
        "timesteps": 500,
        "beta_start": 1e-4,
        "beta_end": 0.02,
        "epochs": 400,
        "batch_size": 64,
        "lr": 2e-4,
        "base_channels": 64,
        "time_dim": 128,
        "dropout": 0.1,
        "snapshot_every": 50,
    },
}
