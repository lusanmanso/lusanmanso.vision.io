"""Métricas de evaluación cuantitativa para generación de sprites Pokémon con DDPM.

Implementa tres bloques de evaluación sin librerías externas incompatibles con
Python 3.15 (únicamente PyTorch, torchvision.models, SciPy y scikit-learn):
    1. Calidad y diversidad distribucional:
       - KID (Kernel Inception Distance, ×10^3, media ± desv. estándar) usando
         MMD insesgada con núcleo polinómico de grado 3 (Bińkowski et al., 2018).
       - FID (Fréchet Inception Distance, Heusel et al., 2017) con
         `scipy.linalg.sqrtm` sobre características pool3 (2048-D) de
         `torchvision.models.inception_v3(weights=Inception_V3_Weights.DEFAULT)`.
    2. Auditoría de novedad perceptual y no memorización:
       - Distancia al vecino más cercano (coseno y L2 en características
         intermedias multi-escala de `vgg16(weights=VGG16_Weights.DEFAULT)` +
         L2 en espacio de píxeles) desde sprites generados hasta TODOS los
         sprites reales de entrenamiento, comparada contra el conjunto de
         validación separado estrictamente por `species_id`.
    3. Conditional Alignment Score (CAS):
       - Transfer Learning con `resnet18(weights=ResNet18_Weights.DEFAULT)`
         siguiendo exactamente `tema4/04_05-Transfer Learning.ipynb`
         (congelar backbone -> entrenar cabeza -> ajuste fino suave) sobre
         sprites reales de entrenamiento, validado en `val` y evaluado en
         Top-1, Top-3 y F1-macro sobre sprites generados condicionalmente.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import (
    Inception_V3_Weights,
    ResNet18_Weights,
    VGG16_Weights,
)

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

try:
    from .config import PATHS, SEED
    from .dataset import get_train_augment, load_veekun_tensors
    from .sample import tensors_to_rgb_numpy
except ImportError:
    from config import PATHS, SEED
    from dataset import get_train_augment, load_veekun_tensors
    from sample import tensors_to_rgb_numpy


PRACTICA3_ROOT = Path(__file__).resolve().parent.parent

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _resolve_path(
    paths_dict: dict[str, Any],
    candidate_keys: tuple[str, ...],
    default: Path,
) -> Path:
    """Obtiene una ruta desde `PATHS` probando nombres alternativos de clave."""
    for key in candidate_keys:
        if key in paths_dict and paths_dict[key] is not None:
            return Path(paths_dict[key])
    return default


def _preprocess_for_imagenet(
    images: torch.Tensor,
    target_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Convierte tensores en [-1, 1] a [0, 1], redimensiona y normaliza para ImageNet."""
    x = images.to(device, non_blocking=True).float()
    x = (x.clamp(-1.0, 1.0) + 1.0) * 0.5
    if x.shape[-2:] != (target_size, target_size):
        x = F.interpolate(
            x,
            size=(target_size, target_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


# =============================================================================
# 1. EXTRACTOR INCEPTION-V3, FID Y KID
# =============================================================================


class InceptionFeatureExtractor(nn.Module):
    """Extractor de vectores de características de 2048 dimensiones con Inception-v3."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        weights = Inception_V3_Weights.DEFAULT
        # transform_input=True (por defecto) convierte entradas normalizadas de ImageNet a [-1, 1]
        net = models.inception_v3(weights=weights)
        net.fc = nn.Identity()
        net.eval()
        for param in net.parameters():
            param.requires_grad = False
        self.net = net.to(device)
        self.device = device

    @torch.no_grad()
    def extract(self, images: torch.Tensor, batch_size: int = 64) -> np.ndarray:
        """Extrae características Inception-v3 (N, 2048) desde tensores en [-1, 1]."""
        self.net.eval()
        feats_list: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch = _preprocess_for_imagenet(
                images[start : start + batch_size], target_size=299, device=self.device
            )
            out = self.net(batch)
            if isinstance(out, tuple):
                out = out[0]
            feats_list.append(out.detach().cpu().numpy().astype(np.float64))
        return np.concatenate(feats_list, axis=0)


def compute_fid_from_features(real_feats: np.ndarray, gen_feats: np.ndarray) -> float:
    """Calcula el Fréchet Inception Distance (FID) entre dos matrices de características."""
    mu_r = np.mean(real_feats, axis=0)
    mu_g = np.mean(gen_feats, axis=0)
    sigma_r = np.cov(real_feats, rowvar=False)
    sigma_g = np.cov(gen_feats, rowvar=False)

    diff = mu_r - mu_g
    covmean = scipy.linalg.sqrtm(sigma_r @ sigma_g)
    if isinstance(covmean, tuple):
        covmean = covmean[0]

    needs_reg = (not np.isfinite(covmean).all()) or (
        np.iscomplexobj(covmean) and float(np.max(np.abs(covmean.imag))) > 1e-3
    )
    if needs_reg:
        eps = 1e-6
        offset = np.eye(sigma_r.shape[0], dtype=np.float64) * eps
        covmean = scipy.linalg.sqrtm((sigma_r + offset) @ (sigma_g + offset))
        if isinstance(covmean, tuple):
            covmean = covmean[0]

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = float(diff @ diff + np.trace(sigma_r + sigma_g - 2.0 * covmean))
    return max(fid, 0.0)


def compute_kid_from_features(
    real_feats: np.ndarray,
    gen_feats: np.ndarray,
    subset_size: int = 100,
    n_subsets: int = 100,
    seed: int = SEED,
) -> dict[str, float]:
    """Calcula KID insesgado (núcleo polinómico de grado 3) y lo escala por 10^3.

    Fórmula (Bińkowski et al., 2018):
        k(x, y) = (x^T y / d + 1)^3
    """
    rng = np.random.default_rng(seed)
    n_real = real_feats.shape[0]
    n_gen = gen_feats.shape[0]
    m = min(subset_size, n_real, n_gen)
    if m < 2:
        raise ValueError("Se necesitan al menos 2 muestras reales y 2 generadas para calcular KID.")

    d = float(real_feats.shape[1])
    mmd2_values: list[float] = []

    for _ in range(n_subsets):
        idx_r = rng.choice(n_real, size=m, replace=False)
        idx_g = rng.choice(n_gen, size=m, replace=False)
        x = real_feats[idx_r]
        y = gen_feats[idx_g]

        k_xx = ((x @ x.T) / d + 1.0) ** 3
        k_yy = ((y @ y.T) / d + 1.0) ** 3
        k_xy = ((x @ y.T) / d + 1.0) ** 3

        sum_xx = (np.sum(k_xx) - np.trace(k_xx)) / (m * (m - 1))
        sum_yy = (np.sum(k_yy) - np.trace(k_yy)) / (m * (m - 1))
        sum_xy = np.mean(k_xy)
        mmd2_values.append(float(sum_xx + sum_yy - 2.0 * sum_xy))

    arr = np.array(mmd2_values, dtype=np.float64)
    return {
        "kid_mean_x1e3": float(np.mean(arr) * 1e3),
        "kid_std_x1e3": float(np.std(arr, ddof=1) * 1e3),
        "kid_subset_size": int(m),
        "kid_n_subsets": int(n_subsets),
    }


def evaluate_fid_kid(
    real_images: torch.Tensor,
    gen_images: torch.Tensor,
    device: torch.device,
    extractor: InceptionFeatureExtractor | None = None,
    subset_size: int = 100,
    n_subsets: int = 100,
    seed: int = SEED,
) -> dict[str, float]:
    """Calcula FID y KID entre tensores reales y generados en [-1, 1]."""
    if extractor is None:
        extractor = InceptionFeatureExtractor(device=device)
    real_feats = extractor.extract(real_images)
    gen_feats = extractor.extract(gen_images)
    fid = compute_fid_from_features(real_feats, gen_feats)
    kid = compute_kid_from_features(
        real_feats, gen_feats, subset_size=subset_size, n_subsets=n_subsets, seed=seed
    )
    return {"fid": fid, **kid}


# =============================================================================
# 2. AUDITORÍA DE NOVEDAD PERCEPTUAL Y MEMORIZACIÓN (VGG16 + PÍXEL L2)
# =============================================================================


class VGG16PerceptualExtractor(nn.Module):
    """Extractor perceptual multi-capa basado en VGG16 preentrenada en ImageNet.

    Concatena características normalizadas con Global Average Pooling de las
    capas intermedias `relu2_2` (8), `relu3_3` (15) y `relu4_3` (22).
    """

    LAYER_INDICES = (8, 15, 22)

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        vgg = models.vgg16(weights=VGG16_Weights.DEFAULT).features[:23]
        vgg.eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.features = vgg.to(device)
        self.device = device

    @torch.no_grad()
    def extract(self, images: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        """Devuelve embeddings perceptuales L2-normalizados (N, D) en CPU."""
        self.features.eval()
        chunks: list[torch.Tensor] = []
        for start in range(0, len(images), batch_size):
            x = _preprocess_for_imagenet(
                images[start : start + batch_size], target_size=224, device=self.device
            )
            layer_vecs: list[torch.Tensor] = []
            for idx, layer in enumerate(self.features):
                x = layer(x)
                if idx in self.LAYER_INDICES:
                    pooled = x.mean(dim=(2, 3))
                    layer_vecs.append(F.normalize(pooled, p=2, dim=1))
            combined = F.normalize(torch.cat(layer_vecs, dim=1), p=2, dim=1)
            chunks.append(combined.detach().cpu())
        return torch.cat(chunks, dim=0)


def _nearest_neighbor_distances(
    query_feats: torch.Tensor,
    ref_feats: torch.Tensor,
    query_imgs: torch.Tensor,
    ref_imgs: torch.Tensor,
    topk: int = 2,
) -> dict[str, Any]:
    """Calcula distancias NN (coseno VGG16, L2 VGG16 y RMSE píxel) hacia el conjunto de referencia."""
    # Distancia coseno sobre embeddings normalizados: d_cos = 1 - sim_cos
    sim_matrix = query_feats @ ref_feats.T
    cos_dist_matrix = (1.0 - sim_matrix).clamp(min=0.0)
    topk_cos, topk_idx = torch.topk(cos_dist_matrix, k=min(topk, ref_feats.size(0)), dim=1, largest=False)

    # Distancia L2 en el mismo espacio perceptual VGG16 (para vectores unitarios: sqrt(2 * d_cos))
    nn_vgg_l2 = torch.sqrt((2.0 * topk_cos[:, 0]).clamp(min=0.0))

    # Distancia RMSE en espacio de píxeles [0, 1] al vecino más cercano perceptual y al más cercano en píxel
    q_pix = ((query_imgs.detach().cpu().float().clamp(-1.0, 1.0) + 1.0) * 0.5).flatten(1)
    r_pix = ((ref_imgs.detach().cpu().float().clamp(-1.0, 1.0) + 1.0) * 0.5).flatten(1)
    pix_dists = torch.cdist(q_pix, r_pix, p=2) / np.sqrt(q_pix.size(1))
    nn_pix_l2, nn_pix_idx = torch.min(pix_dists, dim=1)

    return {
        "nn_cos": topk_cos[:, 0].numpy(),
        "topk_cos": topk_cos.numpy(),
        "topk_idx": topk_idx.numpy(),
        "nn_vgg_l2": nn_vgg_l2.numpy(),
        "nn_pix_rmse": nn_pix_l2.numpy(),
        "nn_pix_idx": nn_pix_idx.numpy(),
    }


def evaluate_novelty_audit(
    gen_images: torch.Tensor,
    train_images: torch.Tensor,
    val_images: torch.Tensor,
    device: torch.device,
    vgg_extractor: VGG16PerceptualExtractor | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Audita novedad perceptual y posible memorización comparando gen->train frente a val->train."""
    if vgg_extractor is None:
        vgg_extractor = VGG16PerceptualExtractor(device=device)

    train_feats = vgg_extractor.extract(train_images)
    val_feats = vgg_extractor.extract(val_images)
    gen_feats = vgg_extractor.extract(gen_images)

    gen_nn = _nearest_neighbor_distances(gen_feats, train_feats, gen_images, train_images, topk=2)
    val_nn = _nearest_neighbor_distances(val_feats, train_feats, val_images, train_images, topk=2)

    # Diversidad intra-generación (distancia coseno media entre pares de sprites generados)
    sim_gg = gen_feats @ gen_feats.T
    n_g = gen_feats.size(0)
    if n_g > 1:
        mask = ~torch.eye(n_g, dtype=torch.bool)
        intra_div_cos = float((1.0 - sim_gg[mask]).clamp(min=0.0).mean().item())
    else:
        intra_div_cos = 0.0

    val_p05 = float(np.percentile(val_nn["nn_cos"], 5))
    below_val_p05_rate = float(np.mean(gen_nn["nn_cos"] < val_p05))
    novelty_ratio_cos = float(np.mean(gen_nn["nn_cos"]) / max(np.mean(val_nn["nn_cos"]), 1e-8))
    novelty_ratio_pix = float(np.mean(gen_nn["nn_pix_rmse"]) / max(np.mean(val_nn["nn_pix_rmse"]), 1e-8))

    metrics = {
        "gen_to_train_vgg_cos_mean": float(np.mean(gen_nn["nn_cos"])),
        "gen_to_train_vgg_cos_std": float(np.std(gen_nn["nn_cos"])),
        "gen_to_train_vgg_cos_median": float(np.median(gen_nn["nn_cos"])),
        "val_to_train_vgg_cos_mean": float(np.mean(val_nn["nn_cos"])),
        "val_to_train_vgg_cos_std": float(np.std(val_nn["nn_cos"])),
        "val_to_train_vgg_cos_median": float(np.median(val_nn["nn_cos"])),
        "novelty_ratio_vgg_cos": novelty_ratio_cos,
        "gen_to_train_vgg_l2_mean": float(np.mean(gen_nn["nn_vgg_l2"])),
        "val_to_train_vgg_l2_mean": float(np.mean(val_nn["nn_vgg_l2"])),
        "gen_to_train_pix_rmse_mean": float(np.mean(gen_nn["nn_pix_rmse"])),
        "val_to_train_pix_rmse_mean": float(np.mean(val_nn["nn_pix_rmse"])),
        "novelty_ratio_pix_rmse": novelty_ratio_pix,
        "val_vgg_cos_p05": val_p05,
        "gen_below_val_p05_rate": below_val_p05_rate,
        "intra_gen_vgg_cos_diversity": intra_div_cos,
    }
    details = {"gen_nn": gen_nn, "val_nn": val_nn}
    return metrics, details


def save_nearest_neighbor_audit_figure(
    gen_images: torch.Tensor,
    train_images: torch.Tensor,
    gen_nn: dict[str, Any],
    out_path: Path | str,
    n_show: int = 8,
    title: str = "Auditoría de novedad perceptual (Generado vs. vecinos más cercanos en Train)",
) -> Path:
    """Visualiza sprites generados junto a sus 2 vecinos más cercanos en train (VGG16).

    Selecciona un abanico representativo desde el más cercano (posible memorización)
    hasta percentiles altos de novedad para una auditoría honesta.
    """
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    nn_cos = gen_nn["nn_cos"]
    order = np.argsort(nn_cos)
    pick_positions = np.linspace(0, len(order) - 1, num=min(n_show, len(order)), dtype=int)
    selected = order[pick_positions]

    gen_np = tensors_to_rgb_numpy(gen_images)
    train_np = tensors_to_rgb_numpy(train_images)

    fig, axes = plt.subplots(
        3, len(selected), figsize=(len(selected) * 1.65 + 1.2, 5.6), facecolor="white"
    )
    axes_2d = np.atleast_2d(axes)
    row_titles = ["Generado", "NN-1 (Train)", "NN-2 (Train)"]

    for col_idx, g_idx in enumerate(selected):
        nn1_idx = int(gen_nn["topk_idx"][g_idx, 0])
        nn2_idx = int(gen_nn["topk_idx"][g_idx, 1])
        d1 = float(gen_nn["topk_cos"][g_idx, 0])
        d2 = float(gen_nn["topk_cos"][g_idx, 1])
        dpix = float(gen_nn["nn_pix_rmse"][g_idx])

        triplets = [
            (gen_np[g_idx], f"#{g_idx}\npix={dpix:.3f}"),
            (train_np[nn1_idx], f"d_cos={d1:.3f}"),
            (train_np[nn2_idx], f"d_cos={d2:.3f}"),
        ]
        for row_idx, (img, sub) in enumerate(triplets):
            ax = axes_2d[row_idx, col_idx]
            ax.imshow(np.clip(img, 0.0, 1.0))
            ax.set_title(sub, fontsize=8, pad=2)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col_idx == 0:
                ax.set_ylabel(
                    row_titles[row_idx],
                    fontsize=9,
                    fontweight="bold",
                    rotation=0,
                    labelpad=42,
                    va="center",
                    ha="right",
                )

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(out_file, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_file


# =============================================================================
# 3. CONDITIONAL ALIGNMENT SCORE (CAS) CON RESNET-18 (TRANSFER LEARNING)
# =============================================================================


def _evaluate_classifier(
    clf: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Evalúa un clasificador ResNet-18 devolviendo Top-1, Top-3, F1-macro y matriz de confusión."""
    clf.eval()
    all_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch_x = _preprocess_for_imagenet(
                images[start : start + batch_size], target_size=224, device=device
            )
            logits = clf(batch_x)
            all_logits.append(logits.detach().cpu())

    logits_all = torch.cat(all_logits, dim=0)
    y_true = labels.detach().cpu().numpy()
    y_pred = torch.argmax(logits_all, dim=1).numpy()

    k = min(3, logits_all.size(1))
    top3_idx = torch.topk(logits_all, k=k, dim=1).indices
    top3_hits = (top3_idx == labels.detach().cpu().view(-1, 1)).any(dim=1).float().mean().item()

    top1_acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(logits_all.size(1))))

    per_class_acc: list[float] = []
    for c in range(logits_all.size(1)):
        mask = y_true == c
        per_class_acc.append(float((y_pred[mask] == y_true[mask]).mean()) if mask.any() else 0.0)

    return {
        "top1_acc": top1_acc,
        "top3_acc": float(top3_hits),
        "macro_f1": macro_f1,
        "per_class_acc": per_class_acc,
        "confusion_matrix": cm.tolist(),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def train_or_load_cas_classifier(
    cond_mode: str,
    manifest_path: Path,
    ckpt_path: Path,
    device: torch.device,
    pool: str = "multigen",
    head_epochs: int = 8,
    finetune_epochs: int = 14,
    batch_size: int = 64,
    seed: int = SEED,
    force_retrain: bool = False,
) -> tuple[nn.Module, list[str], dict[str, Any]]:
    """Entrena o carga un clasificador ResNet-18 por Transfer Learning para CAS.

    Sigue el protocolo de `tema4/04_05-Transfer Learning.ipynb`:
        Fase 1: Congelar backbone y entrenar únicamente la cabeza lineal (`fc`).
        Fase 2: Descongelar `layer4` y `fc` y realizar ajuste fino suave con Adam.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_ds, class_names = load_veekun_tensors(
        manifest_path=manifest_path,
        pool=pool,
        cond_mode=cond_mode,
        split="train",
        device=device,
    )
    val_ds, _ = load_veekun_tensors(
        manifest_path=manifest_path,
        pool=pool,
        cond_mode=cond_mode,
        split="val",
        device=device,
    )
    num_classes = len(class_names)

    clf = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    clf.fc = nn.Linear(clf.fc.in_features, num_classes)
    clf = clf.to(device)

    if ckpt_path.exists() and not force_retrain:
        saved = torch.load(ckpt_path, map_location=device, weights_only=False)
        clf.load_state_dict(saved["model_state_dict"])
        clf.eval()
        return clf, list(saved.get("class_names", class_names)), dict(saved.get("val_metrics", {}))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    augment = get_train_augment().to(device)
    criterion = nn.CrossEntropyLoss()

    print(
        f"\n[CAS ResNet-18 | {cond_mode}] Entrenando clasificador ({num_classes} clases, "
        f"train={len(train_ds)}, val={len(val_ds)})..."
    )

    # Fase 1: Congelar backbone y entrenar solo la última capa (fc)
    for param in clf.parameters():
        param.requires_grad = False
    for param in clf.fc.parameters():
        param.requires_grad = True

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, clf.parameters()), lr=1e-3)
    best_val_acc = -1.0
    best_state: dict[str, Any] | None = None

    for epoch in range(1, head_epochs + 1):
        clf.train()
        running_loss = 0.0
        for batch_X, batch_Y in train_loader:
            batch_X = augment(batch_X.to(device))
            batch_Y = batch_Y.to(device).long()
            inputs = _preprocess_for_imagenet(batch_X, target_size=224, device=device)

            optimizer.zero_grad()
            outputs = clf(inputs)
            loss = criterion(outputs, batch_Y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        val_res = _evaluate_classifier(clf, val_ds.tensors[0], val_ds.tensors[1], device=device)
        if val_res["top1_acc"] > best_val_acc:
            best_val_acc = val_res["top1_acc"]
            best_state = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
        if epoch == 1 or epoch == head_epochs:
            print(
                f"  [Fase 1 Head] Epoch {epoch}/{head_epochs} | "
                f"Loss: {running_loss / len(train_loader):.4f} | "
                f"Val Top-1: {val_res['top1_acc']:.4f} | Val Top-3: {val_res['top3_acc']:.4f}"
            )

    # Fase 2: Ajuste fino suave de layer3, layer4 y fc
    for name, param in clf.named_parameters():
        if name.startswith("layer3") or name.startswith("layer4") or name.startswith("fc"):
            param.requires_grad = True

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, clf.parameters()), lr=1e-4)
    for epoch in range(1, finetune_epochs + 1):
        clf.train()
        running_loss = 0.0
        for batch_X, batch_Y in train_loader:
            batch_X = augment(batch_X.to(device))
            batch_Y = batch_Y.to(device).long()
            inputs = _preprocess_for_imagenet(batch_X, target_size=224, device=device)

            optimizer.zero_grad()
            outputs = clf(inputs)
            loss = criterion(outputs, batch_Y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        val_res = _evaluate_classifier(clf, val_ds.tensors[0], val_ds.tensors[1], device=device)
        if val_res["top1_acc"] > best_val_acc:
            best_val_acc = val_res["top1_acc"]
            best_state = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == finetune_epochs:
            print(
                f"  [Fase 2 Fine-Tune] Epoch {epoch}/{finetune_epochs} | "
                f"Loss: {running_loss / len(train_loader):.4f} | "
                f"Val Top-1: {val_res['top1_acc']:.4f} | Val Top-3: {val_res['top3_acc']:.4f}"
            )

    if best_state is not None:
        clf.load_state_dict(best_state)
    clf.eval()

    final_val = _evaluate_classifier(clf, val_ds.tensors[0], val_ds.tensors[1], device=device)
    val_summary = {
        "real_val_top1_acc": final_val["top1_acc"],
        "real_val_top3_acc": final_val["top3_acc"],
        "real_val_macro_f1": final_val["macro_f1"],
        "real_val_per_class_acc": final_val["per_class_acc"],
        "real_val_confusion_matrix": final_val["confusion_matrix"],
    }

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "cond_mode": cond_mode,
            "class_names": class_names,
            "model_state_dict": clf.state_dict(),
            "val_metrics": val_summary,
        },
        ckpt_path,
    )
    print(
        f"[CAS ResNet-18 | {cond_mode}] Guardado en {ckpt_path} | "
        f"Real Val Top-1={val_summary['real_val_top1_acc']:.4f}, "
        f"Top-3={val_summary['real_val_top3_acc']:.4f}, "
        f"F1={val_summary['real_val_macro_f1']:.4f}"
    )
    return clf, class_names, val_summary


def evaluate_cas(
    clf: nn.Module,
    gen_images: torch.Tensor,
    gen_labels: torch.Tensor,
    class_names: list[str],
    device: torch.device,
    cm_out_path: Path | str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Evalúa el Conditional Alignment Score (CAS) sobre sprites generados condicionalmente."""
    res = _evaluate_classifier(clf, gen_images, gen_labels, device=device)

    if cm_out_path is not None:
        out_file = Path(cm_out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        cm = np.array(res["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(8.5, 7.0), facecolor="white")
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=[c.capitalize() for c in class_names],
            yticklabels=[c.capitalize() for c in class_names],
            ax=ax,
        )
        ax.set_xlabel("Predicción del clasificador ResNet-18", fontsize=10)
        ax.set_ylabel("Condición solicitada al DDPM", fontsize=10)
        ax.set_title(
            title
            or f"Matriz de confusión CAS (Top-1={res['top1_acc']:.3f}, Top-3={res['top3_acc']:.3f})",
            fontsize=11,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.savefig(out_file, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    return {
        "cas_top1_acc": res["top1_acc"],
        "cas_top3_acc": res["top3_acc"],
        "cas_macro_f1": res["macro_f1"],
        "cas_per_class_acc": {
            class_names[i]: res["per_class_acc"][i] for i in range(len(class_names))
        },
        "cas_confusion_matrix": res["confusion_matrix"],
    }


# =============================================================================
# 4. EVALUACIÓN COMPLETA DE UN EXPERIMENTO DESDE BANCO DE MUESTRAS (.pt)
# =============================================================================


def evaluate_sample_bank(
    bank_path: Path | str,
    manifest_path: Path | None = None,
    out_json_path: Path | str | None = None,
    nn_fig_path: Path | str | None = None,
    cas_cm_path: Path | str | None = None,
    inception: InceptionFeatureExtractor | None = None,
    vgg: VGG16PerceptualExtractor | None = None,
    device: torch.device | None = None,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evalúa FID, KID, Novedad Perceptual (VGG16+L2) y CAS (si aplica) para un banco .pt."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if manifest_path is None:
        manifest_path = _resolve_path(
            PATHS,
            ("manifest", "manifest_path", "manifest_csv"),
            PRACTICA3_ROOT / "data" / "manifest.csv",
        )
    checkpoints_root = _resolve_path(
        PATHS,
        ("checkpoints", "checkpoints_dir"),
        PRACTICA3_ROOT / "checkpoints",
    )

    bank = torch.load(Path(bank_path), map_location="cpu", weights_only=False)
    exp_name = str(bank.get("exp_name", Path(bank_path).stem))
    exp_cfg = dict(bank.get("exp_cfg", {}))
    gen_images: torch.Tensor = bank["images"]
    gen_labels: torch.Tensor | None = bank.get("labels", None)
    pool = str(exp_cfg.get("dataset_pool", "multigen"))
    cond_mode = exp_cfg.get("cond_mode", None)

    train_ds, class_names = load_veekun_tensors(
        manifest_path=manifest_path,
        pool=pool,
        cond_mode=cond_mode,
        split="train",
        device=torch.device("cpu"),
    )
    val_ds, _ = load_veekun_tensors(
        manifest_path=manifest_path,
        pool=pool,
        cond_mode=cond_mode,
        split="val",
        device=torch.device("cpu"),
    )
    train_images = train_ds.tensors[0]
    val_images = val_ds.tensors[0]
    all_real_images = torch.cat([train_images, val_images], dim=0)

    if inception is None:
        inception = InceptionFeatureExtractor(device=device)
    if vgg is None:
        vgg = VGG16PerceptualExtractor(device=device)

    # FID/KID contra split de validación (especies no vistas) y contra todo el pool real
    fid_kid_val = evaluate_fid_kid(
        real_images=val_images,
        gen_images=gen_images,
        device=device,
        extractor=inception,
        subset_size=min(100, len(val_images), len(gen_images)),
        n_subsets=100,
        seed=seed,
    )
    fid_kid_all = evaluate_fid_kid(
        real_images=all_real_images,
        gen_images=gen_images,
        device=device,
        extractor=inception,
        subset_size=min(100, len(all_real_images), len(gen_images)),
        n_subsets=100,
        seed=seed,
    )

    # Auditoría de novedad perceptual (VGG16 + píxel L2)
    novelty_metrics, novelty_details = evaluate_novelty_audit(
        gen_images=gen_images,
        train_images=train_images,
        val_images=val_images,
        device=device,
        vgg_extractor=vgg,
    )

    if nn_fig_path is not None:
        save_nearest_neighbor_audit_figure(
            gen_images=gen_images,
            train_images=train_images,
            gen_nn=novelty_details["gen_nn"],
            out_path=nn_fig_path,
            n_show=8,
            title=f"Auditoría de novedad perceptual (VGG16) — {exp_name}",
        )

    result: dict[str, Any] = {
        "exp_name": exp_name,
        "dataset_pool": pool,
        "cond_mode": cond_mode,
        "n_generated": int(len(gen_images)),
        "n_real_train": int(len(train_images)),
        "n_real_val": int(len(val_images)),
        "fid_val": fid_kid_val["fid"],
        "kid_val_mean_x1e3": fid_kid_val["kid_mean_x1e3"],
        "kid_val_std_x1e3": fid_kid_val["kid_std_x1e3"],
        "fid_all": fid_kid_all["fid"],
        "kid_all_mean_x1e3": fid_kid_all["kid_mean_x1e3"],
        "kid_all_std_x1e3": fid_kid_all["kid_std_x1e3"],
        **novelty_metrics,
    }

    # Si es un experimento condicional, evaluar CAS con ResNet-18
    if cond_mode is not None and gen_labels is not None:
        cas_ckpt = checkpoints_root / f"cas_resnet18_{cond_mode}.pt"
        clf, cas_classes, real_val_clf = train_or_load_cas_classifier(
            cond_mode=cond_mode,
            manifest_path=manifest_path,
            ckpt_path=cas_ckpt,
            device=device,
            pool=pool,
            seed=seed,
        )
        cas_metrics = evaluate_cas(
            clf=clf,
            gen_images=gen_images,
            gen_labels=gen_labels,
            class_names=cas_classes,
            device=device,
            cm_out_path=cas_cm_path,
            title=f"CAS ResNet-18 ({cond_mode}) — {exp_name}",
        )
        result["cas_real_val_top1_acc"] = real_val_clf.get("real_val_top1_acc")
        result["cas_real_val_top3_acc"] = real_val_clf.get("real_val_top3_acc")
        result["cas_real_val_macro_f1"] = real_val_clf.get("real_val_macro_f1")
        result.update(cas_metrics)

    if out_json_path is not None:
        out_file = Path(out_json_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)

    print(
        f"[EVAL {exp_name}] FID(val)={result['fid_val']:.2f} | "
        f"KID(val)×1e3={result['kid_val_mean_x1e3']:.2f}±{result['kid_val_std_x1e3']:.2f} | "
        f"FID(all)={result['fid_all']:.2f} | "
        f"KID(all)×1e3={result['kid_all_mean_x1e3']:.2f}±{result['kid_all_std_x1e3']:.2f} | "
        f"NoveltyRatio(VGG)={result['novelty_ratio_vgg_cos']:.3f}"
        + (
            f" | CAS Top-1={result['cas_top1_acc']:.3f} (Top-3={result['cas_top3_acc']:.3f})"
            if "cas_top1_acc" in result
            else ""
        )
    )
    return result


def parse_args() -> argparse.Namespace:
    """Analiza los argumentos CLI para evaluación cuantitativa."""
    parser = argparse.ArgumentParser(
        description="Evaluación FID, KID, Novedad Perceptual (VGG16) y CAS (ResNet-18)."
    )
    parser.add_argument(
        "--bank",
        type=Path,
        required=True,
        help="Ruta al banco de muestras .pt generado por sample.py.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Ruta donde guardar el JSON de métricas.",
    )
    parser.add_argument(
        "--nn-fig",
        type=Path,
        default=None,
        help="Ruta opcional para guardar la figura de auditoría de vecinos más cercanos.",
    )
    parser.add_argument(
        "--cas-cm",
        type=Path,
        default=None,
        help="Ruta opcional para guardar la matriz de confusión de CAS.",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Semilla aleatoria.")
    return parser.parse_args()


def main() -> None:
    """Punto de entrada CLI de evaluación."""
    args = parse_args()
    evaluate_sample_bank(
        bank_path=args.bank,
        out_json_path=args.out_json,
        nn_fig_path=args.nn_fig,
        cas_cm_path=args.cas_cm,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
