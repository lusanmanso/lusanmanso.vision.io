"""Entrenamiento de modelos DDPM con ResNet-U-Net para generación de sprites Pokémon.

Implementa el bucle de entrenamiento siguiendo estrictamente la teoría vista en
clase (Tema 4: Autoencoders, ResNet, U-Net y modelos generativos) y la
formulación base de DDPM (Ho et al., 2020):
    - Optimizador: torch.optim.Adam (lr=2e-4 por defecto).
    - Función de pérdida: MSE sobre el ruido gaussiano predicho (p_losses).
    - Sin técnicas fuera de temario (sin EMA, AdamW, DDIM ni CFG).
    - Precarga de tensores en GPU con DataLoader(..., num_workers=0) para
      estabilidad en entornos WSL con memoria RAM limitada.

Patrones de entrenamiento adaptados de los cuadernos docentes de la asignatura
(tema4/04_03-Autoencoder.ipynb, tema4/04_04-GAN.ipynb) y de la documentación
oficial de PyTorch.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Configurar backend no interactivo y directorio de caché seguro antes de pyplot
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from .config import CHANNELS, EXPERIMENTS, IMG_SIZE, PATHS, SEED
    from .dataset import get_train_augment, load_veekun_tensors
    from .diffusion import DDPM
    from .unet import UNetDDPM
except ImportError:
    from config import CHANNELS, EXPERIMENTS, IMG_SIZE, PATHS, SEED
    from dataset import get_train_augment, load_veekun_tensors
    from diffusion import DDPM
    from unet import UNetDDPM


PRACTICA3_ROOT = Path(__file__).resolve().parent.parent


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


def set_seed(seed: int = SEED) -> None:
    """Fija las semillas de aleatoriedad para reproducibilidad en CPU y GPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _unpack_batch(
    batch: tuple[torch.Tensor, ...] | list[torch.Tensor],
    device: torch.device,
    cond_mode: str | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Desempaqueta de forma segura un lote de TensorDataset (condicional o no)."""
    if len(batch) == 1:
        x = batch[0].to(device, non_blocking=True)
        return x, None
    x = batch[0].to(device, non_blocking=True)
    y = batch[1].to(device, non_blocking=True).long() if cond_mode is not None else None
    return x, y


def _resolve_use_resnet(exp_cfg: dict[str, Any]) -> bool:
    """Determina si el experimento usa bloques residuales ResNet en la U-Net."""
    if "use_resnet" in exp_cfg:
        return bool(exp_cfg["use_resnet"])
    arch = str(exp_cfg.get("arch", "resnet_unet")).lower()
    return "plain" not in arch


def build_model_and_ddpm(
    exp_cfg: dict[str, Any],
    device: torch.device,
    num_classes_override: int | None = None,
) -> tuple[UNetDDPM, DDPM]:
    """Construye la arquitectura UNetDDPM y el proceso DDPM a partir del config."""
    cond_mode = exp_cfg.get("cond_mode", None)
    num_classes = (
        num_classes_override
        if num_classes_override is not None
        else exp_cfg.get("num_classes", None)
    )
    if cond_mode is None:
        num_classes = None

    use_resnet = _resolve_use_resnet(exp_cfg)
    base_channels = int(exp_cfg.get("base_channels", 64))
    time_dim = int(exp_cfg.get("time_dim", 128))
    dropout = float(exp_cfg.get("dropout", 0.1))
    timesteps = int(exp_cfg.get("timesteps", 500))
    beta_start = float(exp_cfg.get("beta_start", 1e-4))
    beta_end = float(exp_cfg.get("beta_end", 0.02))

    model = UNetDDPM(
        in_channels=CHANNELS,
        base_channels=base_channels,
        time_dim=time_dim,
        use_resnet=use_resnet,
        num_classes=num_classes,
        dropout=dropout,
    ).to(device)

    ddpm = DDPM(
        model=model,
        timesteps=timesteps,
        beta_start=beta_start,
        beta_end=beta_end,
        device=device,
    )
    return model, ddpm


@torch.no_grad()
def evaluate_val_loss(
    ddpm: DDPM,
    val_loader: DataLoader,
    timesteps: int,
    device: torch.device,
    cond_mode: str | None,
    seed: int = SEED,
) -> float:
    """Evalúa la pérdida MSE de predicción de ruido sobre el conjunto de validación.

    Se emplea una semilla fija de evaluación para que las curvas de validación
    entre épocas sean comparables y no dependan del azar del muestreo de t.
    """
    ddpm.model.eval()
    total_loss = 0.0
    total_samples = 0

    # Guardar y restaurar el estado del generador RNG para no alterar el train
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)

    try:
        for batch in val_loader:
            x_0, y = _unpack_batch(batch, device, cond_mode)
            batch_size = x_0.size(0)
            t = torch.randint(0, timesteps, (batch_size,), device=device, dtype=torch.long)
            loss = ddpm.p_losses(x_0, t, y=y)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)

    return total_loss / max(total_samples, 1)


def _save_quick_grid(
    images: torch.Tensor,
    out_path: Path,
    title: str,
    nrow: int = 4,
    labels: list[str] | None = None,
) -> None:
    """Guarda una cuadrícula rápida de sprites generados en PNG durante el entrenamiento."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs = ((images.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(0, 2, 3, 1).numpy()
    n = len(imgs)
    ncol = min(nrow, n)
    nrows = int(np.ceil(n / ncol))

    fig, axes = plt.subplots(nrows, ncol, figsize=(ncol * 1.6, nrows * 1.75), facecolor="white")
    axes_arr = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes_arr):
        if idx < n:
            ax.imshow(np.clip(imgs[idx], 0.0, 1.0))
            if labels is not None and idx < len(labels):
                ax.set_title(labels[idx], fontsize=8)
        ax.axis("off")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _slice_tensor_dataset(dataset: TensorDataset, max_samples: int) -> TensorDataset:
    """Recorta un TensorDataset a los primeros `max_samples` elementos."""
    n = min(max_samples, len(dataset))
    sliced_tensors = tuple(t[:n].clone() for t in dataset.tensors)
    return TensorDataset(*sliced_tensors)


def _progress_milestones(total_epochs: int, snapshot_every: int = 50) -> set[int]:
    """Calcula épocas clave para guardar muestras de progreso visual."""
    step = max(int(snapshot_every), 1)
    milestones = {1, total_epochs}
    milestones.update(range(step, total_epochs + 1, step))
    return {ep for ep in milestones if 1 <= ep <= total_epochs}


def train_experiment(
    exp_name: str,
    exp_cfg: dict[str, Any] | None = None,
    epochs_override: int | None = None,
    save_intermediate_grids: bool = True,
    seed: int = SEED,
) -> dict[str, Any]:
    """Entrena un experimento completo de DDPM y guarda checkpoints e historial.

    Args:
        exp_name: Nombre de la clave del experimento en `EXPERIMENTS`.
        exp_cfg: Diccionario de configuración (si es None se carga de `EXPERIMENTS`).
        epochs_override: Permite sobrescribir el número de épocas desde CLI.
        save_intermediate_grids: Si True, guarda cuadrículas de progreso visual.
        seed: Semilla de reproducibilidad.

    Returns:
        Diccionario resumen con métricas de entrenamiento y rutas guardadas.
    """
    if exp_cfg is None:
        if exp_name not in EXPERIMENTS:
            raise KeyError(
                f"Experimento desconocido '{exp_name}'. Disponibles: {list(EXPERIMENTS.keys())}"
            )
        exp_cfg = dict(EXPERIMENTS[exp_name])
    else:
        exp_cfg = dict(exp_cfg)

    if epochs_override is not None:
        exp_cfg["epochs"] = int(epochs_override)

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Resolver rutas del proyecto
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
    metrics_root = _resolve_path(
        PATHS,
        ("metrics", "metrics_dir"),
        PRACTICA3_ROOT / "results" / "metrics",
    )
    figures_root = _resolve_path(
        PATHS,
        ("figures", "figures_dir"),
        PRACTICA3_ROOT / "results" / "figures",
    )

    exp_ckpt_dir = checkpoints_root / exp_name
    exp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_root.mkdir(parents=True, exist_ok=True)
    figures_root.mkdir(parents=True, exist_ok=True)

    # Cargar datasets precargados en GPU (num_workers=0 para seguridad WSL)
    dataset_pool = str(exp_cfg.get("dataset_pool", "multigen"))
    cond_mode = exp_cfg.get("cond_mode", None)
    batch_size = int(exp_cfg.get("batch_size", 64))
    epochs = int(exp_cfg.get("epochs", 200))
    lr = float(exp_cfg.get("lr", 2e-4))
    timesteps = int(exp_cfg.get("timesteps", 500))
    use_aug = bool(exp_cfg.get("use_aug", True))

    train_dataset, class_names = load_veekun_tensors(
        manifest_path=manifest_path,
        pool=dataset_pool,
        cond_mode=cond_mode,
        split="train",
        device=device,
    )
    val_dataset, _ = load_veekun_tensors(
        manifest_path=manifest_path,
        pool=dataset_pool,
        cond_mode=cond_mode,
        split="val",
        device=device,
    )

    # Caso especial: prueba de sobreajuste con 64 imágenes (sanity_64)
    max_samples = exp_cfg.get("max_samples", exp_cfg.get("subset_size"))
    if max_samples is None and exp_name == "sanity_64":
        max_samples = 64
    is_sanity_overfit = max_samples is not None
    if max_samples is not None:
        train_dataset = _slice_tensor_dataset(train_dataset, int(max_samples))
        val_dataset = train_dataset
        _save_quick_grid(
            train_dataset.tensors[0][:16],
            figures_root / f"ref_{exp_name}_real.png",
            title=f"Referencia real ({exp_name}, N={len(train_dataset)})",
            nrow=4,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=min(batch_size, len(train_dataset)),
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=min(batch_size, len(val_dataset)),
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    num_classes = len(class_names) if cond_mode is not None and len(class_names) > 0 else exp_cfg.get("num_classes")
    if cond_mode is not None:
        exp_cfg["num_classes"] = num_classes

    # Construir modelo, DDPM y aumento de datos en GPU
    model, ddpm = build_model_and_ddpm(exp_cfg, device=device, num_classes_override=num_classes)
    augment = get_train_augment().to(device) if use_aug and not is_sanity_overfit else None

    # Optimizador estrictamente visto en clase: Adam
    optimizer = optim.Adam(model.parameters(), lr=lr)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"\n{'=' * 72}\n"
        f"Experimento: {exp_name} | Dispositivo: {device}\n"
        f"Arquitectura: {'ResNet-U-Net' if _resolve_use_resnet(exp_cfg) else 'Plain U-Net'} | "
        f"Parámetros: {n_params:,} | T={timesteps}\n"
        f"Pool: {dataset_pool} | Cond: {cond_mode} (C={num_classes}) | Aug: {augment is not None}\n"
        f"Train: {len(train_dataset)} imgs | Val: {len(val_dataset)} imgs | "
        f"Batch: {batch_size} | Epochs: {epochs} | LR: {lr}\n"
        f"{'=' * 72}"
    )

    history: list[dict[str, float | int]] = []
    best_metric = float("inf")
    best_epoch = 0
    snapshot_every = int(exp_cfg.get("snapshot_every", 50))
    milestones = (
        _progress_milestones(epochs, snapshot_every=snapshot_every)
        if save_intermediate_grids
        else set()
    )
    t_start_total = time.perf_counter()

    # Entrenamiento
    for epoch in range(1, epochs + 1):
        t_ep_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen_samples = 0

        for batch in train_loader:
            batch_X, batch_Y = _unpack_batch(batch, device, cond_mode)
            if augment is not None:
                batch_X = augment(batch_X)

            bs = batch_X.size(0)
            t = torch.randint(0, timesteps, (bs,), device=device, dtype=torch.long)

            optimizer.zero_grad()
            loss = ddpm.p_losses(batch_X, t, y=batch_Y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += float(loss.item()) * bs
            seen_samples += bs

        train_loss = running_loss / max(seen_samples, 1)
        val_loss = evaluate_val_loss(
            ddpm=ddpm,
            val_loader=val_loader,
            timesteps=timesteps,
            device=device,
            cond_mode=cond_mode,
            seed=seed,
        )
        epoch_time = time.perf_counter() - t_ep_start

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "epoch_time_s": epoch_time,
            }
        )

        # Criterio de mejor checkpoint (train_loss en sanity_64, val_loss en ablaciones)
        tracked_loss = train_loss if is_sanity_overfit else val_loss
        if tracked_loss < best_metric:
            best_metric = tracked_loss
            best_epoch = epoch
            torch.save(
                {
                    "exp_name": exp_name,
                    "exp_cfg": exp_cfg,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "class_names": class_names,
                    "seed": seed,
                    "timesteps": timesteps,
                    "img_size": IMG_SIZE,
                },
                exp_ckpt_dir / "best.pt",
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"Epoch [{epoch:3d}/{epochs}] | "
                f"Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | "
                f"Best: {best_metric:.5f} (ep {best_epoch}) | {epoch_time:.2f}s"
            )

        # Guardar muestras intermedias de progreso visual
        if epoch in milestones:
            model.eval()
            if cond_mode is not None and num_classes is not None:
                n_show = min(16, num_classes * 2)
                sample_y = torch.arange(n_show, device=device) % num_classes
                sample_labels = [
                    class_names[int(c)] if int(c) < len(class_names) else str(int(c))
                    for c in sample_y.cpu().tolist()
                ]
            else:
                n_show = 16
                sample_y = None
                sample_labels = None

            samples = ddpm.sample(
                n_samples=n_show,
                img_size=IMG_SIZE,
                y=sample_y,
                seed=seed,
                return_trajectory=False,
            )
            _save_quick_grid(
                samples,
                figures_root / f"progress_{exp_name}_ep{epoch:03d}.png",
                title=f"{exp_name} — Época {epoch}/{epochs} (val_loss={val_loss:.4f})",
                nrow=4,
                labels=sample_labels,
            )

    total_time = time.perf_counter() - t_start_total

    # Guardar último checkpoint
    last_ckpt_path = exp_ckpt_dir / "last.pt"
    torch.save(
        {
            "exp_name": exp_name,
            "exp_cfg": exp_cfg,
            "epoch": epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": history[-1]["train_loss"],
            "val_loss": history[-1]["val_loss"],
            "class_names": class_names,
            "seed": seed,
            "timesteps": timesteps,
            "img_size": IMG_SIZE,
        },
        last_ckpt_path,
    )

    # Guardar historial CSV
    history_csv = metrics_root / f"{exp_name}_history.csv"
    with history_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["epoch", "train_loss", "val_loss", "epoch_time_s"])
        writer.writeheader()
        writer.writerows(history)

    summary = {
        "exp_name": exp_name,
        "exp_cfg": exp_cfg,
        "n_params": n_params,
        "n_train": len(train_dataset),
        "n_val": len(val_dataset),
        "class_names": class_names,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_loss": float(best_metric),
        "final_train_loss": float(history[-1]["train_loss"]),
        "final_val_loss": float(history[-1]["val_loss"]),
        "total_time_s": float(total_time),
        "best_ckpt": str(exp_ckpt_dir / "best.pt"),
        "last_ckpt": str(last_ckpt_path),
        "history_csv": str(history_csv),
    }

    summary_json = metrics_root / f"{exp_name}_train_summary.json"
    with summary_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(
        f"Entrenamiento '{exp_name}' finalizado en {total_time:.1f}s "
        f"({total_time / 60:.2f} min). Mejor época: {best_epoch} (loss={best_metric:.5f}).\n"
    )
    return summary


def parse_args() -> argparse.Namespace:
    """Analiza los argumentos de línea de comandos para entrenar experimentos."""
    parser = argparse.ArgumentParser(
        description="Entrenamiento DDPM + ResNet-U-Net para sprites Pokémon (Veekun)."
    )
    parser.add_argument(
        "--exp",
        type=str,
        default=None,
        help="Nombre del experimento definido en config.EXPERIMENTS.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Ejecuta secuencialmente todos los experimentos definidos en config.EXPERIMENTS.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Muestra la lista de experimentos disponibles y sale.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Sobrescribe el número de épocas del experimento.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Semilla aleatoria para reproducibilidad.",
    )
    parser.add_argument(
        "--no-progress-grids",
        action="store_true",
        help="Desactiva el guardado de cuadrículas de progreso intermedias.",
    )
    return parser.parse_args()


def main() -> None:
    """Punto de entrada CLI para el entrenamiento."""
    args = parse_args()

    if args.list:
        print("Experimentos disponibles en config.EXPERIMENTS:")
        for name, cfg in EXPERIMENTS.items():
            print(f"  - {name}: {cfg}")
        return

    if args.all:
        for name in EXPERIMENTS:
            train_experiment(
                exp_name=name,
                epochs_override=args.epochs,
                save_intermediate_grids=not args.no_progress_grids,
                seed=args.seed,
            )
        return

    if args.exp is None:
        raise SystemExit("Debe indicar --exp <nombre>, --all o --list.")

    train_experiment(
        exp_name=args.exp,
        epochs_override=args.epochs,
        save_intermediate_grids=not args.no_progress_grids,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
