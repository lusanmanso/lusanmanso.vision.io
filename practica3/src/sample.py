"""Muestreo, visualización de trayectorias y generación de cuadrículas DDPM.

Permite cargar checkpoints entrenados con `train.py` para:
    1. Generar bancos reproducibles de sprites sintéticos (incondicionales o
       condicionados a Body Color / Primary Type) para evaluación cuantitativa.
    2. Renderizar cuadrículas limpias de muestras sintéticas con estilo docente.
    3. Visualizar la trayectoria inversa de difusión (x_T -> ... -> x_0).

Utiliza únicamente el muestreo ancestral estándar de DDPM (Ho et al., 2020),
sin DDIM ni Classifier-Free Guidance.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from .config import CHANNELS, IMG_SIZE, SEED
    from .diffusion import DDPM
    from .unet import UNetDDPM
except ImportError:
    from config import CHANNELS, IMG_SIZE, SEED
    from diffusion import DDPM
    from unet import UNetDDPM


def _resolve_use_resnet(exp_cfg: dict[str, Any]) -> bool:
    """Determina si el checkpoint corresponde a ResNet-U-Net o Plain U-Net."""
    if "use_resnet" in exp_cfg:
        return bool(exp_cfg["use_resnet"])
    arch = str(exp_cfg.get("arch", "resnet_unet")).lower()
    return "plain" not in arch


def load_checkpoint(
    ckpt_path: Path | str,
    device: torch.device | None = None,
) -> tuple[UNetDDPM, DDPM, dict[str, Any]]:
    """Carga un checkpoint entrenado y devuelve (modelo, ddpm, metadatos).

    El modelo se coloca en modo `.eval()` para congelar BatchNorm2d y Dropout2d
    durante el muestreo inverso.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(ckpt_path)
    ckpt: dict[str, Any] = torch.load(ckpt_path, map_location=device, weights_only=False)
    exp_cfg: dict[str, Any] = dict(ckpt.get("exp_cfg", {}))

    cond_mode = exp_cfg.get("cond_mode", None)
    num_classes = exp_cfg.get("num_classes", None) if cond_mode is not None else None
    if cond_mode is not None and num_classes is None:
        class_names = ckpt.get("class_names", [])
        num_classes = len(class_names) if class_names else None

    model = UNetDDPM(
        in_channels=CHANNELS,
        base_channels=int(exp_cfg.get("base_channels", 64)),
        time_dim=int(exp_cfg.get("time_dim", 128)),
        use_resnet=_resolve_use_resnet(exp_cfg),
        num_classes=num_classes,
        dropout=float(exp_cfg.get("dropout", 0.1)),
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    timesteps = int(ckpt.get("timesteps", exp_cfg.get("timesteps", 500)))
    ddpm = DDPM(
        model=model,
        timesteps=timesteps,
        beta_start=float(exp_cfg.get("beta_start", 1e-4)),
        beta_end=float(exp_cfg.get("beta_end", 0.02)),
        device=device,
    )
    return model, ddpm, ckpt


@torch.no_grad()
def recalibrate_batchnorm(
    model: nn.Module,
    ddpm: DDPM,
    train_dataset: torch.utils.data.TensorDataset,
    device: torch.device,
    cond_mode: str | None = None,
    batch_size: int = 64,
    n_passes: int = 3,
    seed: int = SEED,
) -> None:
    """Recalibra las estadísticas acumuladas (media y varianza) de `BatchNorm2d`.

    Al entrenar DDPM con `BatchNorm2d` y último lote parcial, las medias móviles
    pueden sesgarse hacia los colores del último lote y amplificarse durante los
    T pasos inversos. Esta función calcula la media/varianza poblacional exacta
    (`momentum=None`) sobre el conjunto de entrenamiento sin modificar ningún
    peso entrenable.
    """
    bn_layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    if not bn_layers:
        return

    from torch.utils.data import DataLoader

    orig_momenta = [m.momentum for m in bn_layers]
    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None

    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    model.train()
    try:
        for _ in range(n_passes):
            for batch in loader:
                x = batch[0].to(device, non_blocking=True)
                y = (
                    batch[1].to(device, non_blocking=True).long()
                    if (cond_mode is not None and len(batch) > 1)
                    else None
                )
                t = torch.randint(0, ddpm.timesteps, (x.size(0),), device=device, generator=gen)
                noise = torch.randn(x.shape, dtype=x.dtype, device=device, generator=gen)
                x_noisy = ddpm.q_sample(x, t, noise=noise)
                _ = model(x_noisy, t, y)
    finally:
        for m, mom in zip(bn_layers, orig_momenta):
            m.momentum = mom
        model.eval()


def tensors_to_rgb_numpy(images: torch.Tensor) -> np.ndarray:
    """Convierte tensores (N, 3, H, W) en [-1, 1] a numpy (N, H, W, 3) en [0, 1]."""
    imgs = (images.detach().cpu().float().clamp(-1.0, 1.0) + 1.0) * 0.5
    return imgs.permute(0, 2, 3, 1).numpy()


def save_image_grid(
    images: torch.Tensor,
    out_path: Path | str,
    nrow: int = 8,
    title: str | None = None,
    labels: list[str] | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: int = 180,
) -> Path:
    """Renderiza y guarda una cuadrícula limpia de sprites en PNG."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    imgs_np = tensors_to_rgb_numpy(images)
    n = len(imgs_np)
    ncol = min(nrow, max(n, 1))
    nrows = int(np.ceil(n / ncol))

    if figsize is None:
        height_factor = 1.55 if labels is not None else 1.35
        figsize = (ncol * 1.35, nrows * height_factor + (0.45 if title else 0.0))

    fig, axes = plt.subplots(nrows, ncol, figsize=figsize, facecolor="white")
    axes_arr = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_arr):
        if idx < n:
            ax.imshow(np.clip(imgs_np[idx], 0.0, 1.0))
            if labels is not None and idx < len(labels):
                ax.set_title(labels[idx], fontsize=8, pad=2)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)

    plt.tight_layout()
    plt.savefig(out_file, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_file


@torch.no_grad()
def generate_unconditional_samples(
    ddpm: DDPM,
    n_samples: int = 512,
    batch_size: int = 64,
    img_size: int = IMG_SIZE,
    seed: int = SEED,
) -> torch.Tensor:
    """Genera `n_samples` sprites incondicionales por lotes y los devuelve en CPU."""
    ddpm.model.eval()
    chunks: list[torch.Tensor] = []
    remaining = n_samples
    batch_idx = 0

    while remaining > 0:
        cur = min(batch_size, remaining)
        batch_imgs = ddpm.sample(
            n_samples=cur,
            img_size=img_size,
            y=None,
            seed=seed + batch_idx,
            return_trajectory=False,
        )
        chunks.append(batch_imgs.detach().cpu())
        remaining -= cur
        batch_idx += 1

    return torch.cat(chunks, dim=0)


@torch.no_grad()
def generate_conditional_samples(
    ddpm: DDPM,
    num_classes: int,
    samples_per_class: int = 50,
    batch_size: int = 64,
    img_size: int = IMG_SIZE,
    seed: int = SEED,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Genera muestras condicionadas balanceadas para todas las clases [0..C-1].

    Returns:
        Tupla `(imagenes_cpu, etiquetas_cpu)` con forma `(C * samples_per_class, 3, H, W)`
        y `(C * samples_per_class,)`.
    """
    ddpm.model.eval()
    all_labels = torch.repeat_interleave(
        torch.arange(num_classes, dtype=torch.long), repeats=samples_per_class
    )
    img_chunks: list[torch.Tensor] = []
    device = ddpm.device

    for start in range(0, len(all_labels), batch_size):
        y_batch = all_labels[start : start + batch_size].to(device)
        batch_imgs = ddpm.sample(
            n_samples=len(y_batch),
            img_size=img_size,
            y=y_batch,
            seed=seed + start,
            return_trajectory=False,
        )
        img_chunks.append(batch_imgs.detach().cpu())

    return torch.cat(img_chunks, dim=0), all_labels


@torch.no_grad()
def generate_conditional_grid(
    ddpm: DDPM,
    class_names: list[str],
    samples_per_class: int = 8,
    img_size: int = IMG_SIZE,
    seed: int = SEED,
    out_path: Path | str | None = None,
    title: str | None = None,
) -> torch.Tensor:
    """Genera una cuadrícula C × samples_per_class etiquetada por fila."""
    num_classes = len(class_names)
    images, _ = generate_conditional_samples(
        ddpm=ddpm,
        num_classes=num_classes,
        samples_per_class=samples_per_class,
        batch_size=min(64, num_classes * samples_per_class),
        img_size=img_size,
        seed=seed,
    )

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        imgs_np = tensors_to_rgb_numpy(images)

        fig, axes = plt.subplots(
            num_classes,
            samples_per_class,
            figsize=(samples_per_class * 1.25 + 1.4, num_classes * 1.2 + 0.6),
            facecolor="white",
        )
        axes_2d = np.atleast_2d(axes)

        for r in range(num_classes):
            for c in range(samples_per_class):
                idx = r * samples_per_class + c
                ax = axes_2d[r, c]
                ax.imshow(np.clip(imgs_np[idx], 0.0, 1.0))
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if c == 0:
                    ax.set_ylabel(
                        class_names[r].capitalize(),
                        fontsize=10,
                        fontweight="bold",
                        rotation=0,
                        labelpad=38,
                        va="center",
                        ha="right",
                    )

        if title:
            fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
        plt.tight_layout()
        plt.savefig(out_file, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    return images


def _normalize_trajectory_output(
    raw_output: Any,
    requested_steps: list[int],
) -> list[tuple[int, torch.Tensor]]:
    """Normaliza distintos formatos posibles de retorno de `ddpm.sample(..., return_trajectory=True)`."""
    traj_obj = raw_output
    if isinstance(raw_output, tuple) and len(raw_output) == 2:
        # Formato (x_0, trajectory)
        traj_obj = raw_output[1]

    if isinstance(traj_obj, dict):
        items = sorted(traj_obj.items(), key=lambda kv: kv[0], reverse=True)
        return [(int(step), tensor.detach().cpu()) for step, tensor in items]

    if isinstance(traj_obj, list):
        if len(traj_obj) > 0 and isinstance(traj_obj[0], tuple) and len(traj_obj[0]) == 2:
            items = sorted(traj_obj, key=lambda kv: kv[0], reverse=True)
            return [(int(step), tensor.detach().cpu()) for step, tensor in items]
        steps_desc = sorted(requested_steps, reverse=True)
        if len(steps_desc) == len(traj_obj):
            return [(int(s), t.detach().cpu()) for s, t in zip(steps_desc, traj_obj)]
        # Si la lista tiene otra longitud, asignar índices decrecientes
        return [(len(traj_obj) - 1 - i, t.detach().cpu()) for i, t in enumerate(traj_obj)]

    raise ValueError(f"Formato no reconocido de trayectoria devuelto por DDPM.sample: {type(raw_output)}")


@torch.no_grad()
def generate_denoising_trajectory(
    ddpm: DDPM,
    n_samples: int = 6,
    steps: list[int] | None = None,
    y: torch.Tensor | None = None,
    row_labels: list[str] | None = None,
    img_size: int = IMG_SIZE,
    seed: int = SEED,
    out_path: Path | str | None = None,
    title: str | None = None,
) -> list[tuple[int, torch.Tensor]]:
    """Genera y opcionalmente guarda la trayectoria inversa de eliminación de ruido."""
    ddpm.model.eval()
    T = int(ddpm.timesteps)
    if steps is None:
        raw_steps = np.linspace(T - 1, 0, num=8, dtype=int).tolist()
        steps = sorted(set(raw_steps), reverse=True)

    y_dev = y.to(ddpm.device) if y is not None else None
    raw_out = ddpm.sample(
        n_samples=n_samples,
        img_size=img_size,
        y=y_dev,
        seed=seed,
        return_trajectory=True,
        trajectory_steps=steps,
    )
    trajectory = _normalize_trajectory_output(raw_out, steps)

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        n_cols = len(trajectory)

        fig, axes = plt.subplots(
            n_samples,
            n_cols,
            figsize=(n_cols * 1.45 + (1.0 if row_labels else 0.0), n_samples * 1.4 + 0.6),
            facecolor="white",
        )
        axes_2d = np.atleast_2d(axes)

        for col_idx, (step_t, imgs_t) in enumerate(trajectory):
            imgs_np = tensors_to_rgb_numpy(imgs_t)
            for row_idx in range(n_samples):
                ax = axes_2d[row_idx, col_idx]
                ax.imshow(np.clip(imgs_np[row_idx], 0.0, 1.0))
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if row_idx == 0:
                    ax.set_title(f"t = {step_t}", fontsize=10, fontweight="bold")
                if col_idx == 0 and row_labels is not None and row_idx < len(row_labels):
                    ax.set_ylabel(
                        row_labels[row_idx],
                        fontsize=9,
                        fontweight="bold",
                        rotation=0,
                        labelpad=34,
                        va="center",
                        ha="right",
                    )

        fig_title = title or f"Trayectoria inversa de difusión DDPM (T={T})"
        fig.suptitle(fig_title, fontsize=13, fontweight="bold", y=0.995)
        plt.tight_layout()
        plt.savefig(out_file, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    return trajectory


def save_sample_bank(
    ckpt_path: Path | str,
    out_pt_path: Path | str,
    n_samples: int = 512,
    samples_per_class: int = 50,
    batch_size: int = 64,
    seed: int = SEED,
    device: torch.device | None = None,
    bn_calib_dataset: torch.utils.data.TensorDataset | None = None,
) -> Path:
    """Genera y guarda en disco (.pt) un banco de sprites sintéticos para evaluación."""
    model, ddpm, ckpt = load_checkpoint(ckpt_path, device=device)
    exp_cfg = ckpt.get("exp_cfg", {})
    cond_mode = exp_cfg.get("cond_mode", None)
    class_names: list[str] = list(ckpt.get("class_names", []))

    if bn_calib_dataset is not None:
        recalibrate_batchnorm(
            model=model,
            ddpm=ddpm,
            train_dataset=bn_calib_dataset,
            device=ddpm.device,
            cond_mode=cond_mode,
            batch_size=batch_size,
            n_passes=3,
            seed=seed,
        )

    if cond_mode is not None and len(class_names) > 0:
        images, labels = generate_conditional_samples(
            ddpm=ddpm,
            num_classes=len(class_names),
            samples_per_class=samples_per_class,
            batch_size=batch_size,
            img_size=int(ckpt.get("img_size", IMG_SIZE)),
            seed=seed,
        )
    else:
        images = generate_unconditional_samples(
            ddpm=ddpm,
            n_samples=n_samples,
            batch_size=batch_size,
            img_size=int(ckpt.get("img_size", IMG_SIZE)),
            seed=seed,
        )
        labels = None

    out_file = Path(out_pt_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "exp_name": ckpt.get("exp_name"),
            "exp_cfg": exp_cfg,
            "class_names": class_names,
            "images": images,
            "labels": labels,
            "seed": seed,
        },
        out_file,
    )
    return out_file


def parse_args() -> argparse.Namespace:
    """Analiza los argumentos CLI de muestreo."""
    parser = argparse.ArgumentParser(
        description="Muestreo y visualización para modelos DDPM entrenados."
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Ruta al checkpoint .pt.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["grid", "cond_grid", "trajectory", "eval_bank"],
        default="grid",
        help="Tipo de salida a generar.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Ruta de salida (.png o .pt).")
    parser.add_argument("--n-samples", type=int, default=64, help="Número de muestras.")
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=8,
        help="Muestras por clase en modo condicional.",
    )
    parser.add_argument("--nrow", type=int, default=8, help="Columnas por fila en cuadrícula.")
    parser.add_argument("--seed", type=int, default=SEED, help="Semilla aleatoria.")
    parser.add_argument("--title", type=str, default=None, help="Título opcional de la figura.")
    return parser.parse_args()


def main() -> None:
    """Punto de entrada CLI para generar muestras, trayectorias o bancos .pt."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "eval_bank":
        out = save_sample_bank(
            ckpt_path=args.ckpt,
            out_pt_path=args.out,
            n_samples=args.n_samples,
            samples_per_class=args.samples_per_class,
            seed=args.seed,
            device=device,
        )
        print(f"Banco de muestras guardado en: {out}")
        return

    _, ddpm, ckpt = load_checkpoint(args.ckpt, device=device)
    exp_name = ckpt.get("exp_name", args.ckpt.stem)
    class_names = list(ckpt.get("class_names", []))
    cond_mode = ckpt.get("exp_cfg", {}).get("cond_mode", None)

    if args.mode == "grid":
        if cond_mode is not None and class_names:
            all_y = torch.arange(args.n_samples, dtype=torch.long) % len(class_names)
            img_chunks: list[torch.Tensor] = []
            for start in range(0, len(all_y), 64):
                y_batch = all_y[start : start + 64].to(device)
                batch_imgs = ddpm.sample(
                    n_samples=len(y_batch),
                    img_size=IMG_SIZE,
                    y=y_batch,
                    seed=args.seed + start,
                    return_trajectory=False,
                )
                img_chunks.append(batch_imgs.detach().cpu())
            imgs = torch.cat(img_chunks, dim=0)
            lbls = [class_names[int(c)] for c in all_y.tolist()]
        else:
            imgs = generate_unconditional_samples(ddpm, n_samples=args.n_samples, seed=args.seed)
            lbls = None
        out = save_image_grid(
            imgs,
            args.out,
            nrow=args.nrow,
            title=args.title or f"Muestras generadas — {exp_name}",
            labels=lbls,
        )
        print(f"Cuadrícula guardada en: {out}")
    elif args.mode == "cond_grid":
        if not class_names:
            raise ValueError("El checkpoint no es condicional o no contiene class_names.")
        generate_conditional_grid(
            ddpm=ddpm,
            class_names=class_names,
            samples_per_class=args.samples_per_class,
            seed=args.seed,
            out_path=args.out,
            title=args.title or f"Generación condicional — {exp_name}",
        )
        print(f"Cuadrícula condicional guardada en: {args.out}")
    elif args.mode == "trajectory":
        y_traj = None
        row_labels = None
        if cond_mode is not None and class_names:
            y_traj = torch.arange(args.n_samples, device=device) % len(class_names)
            row_labels = [class_names[int(c)].capitalize() for c in y_traj.cpu().tolist()]
        generate_denoising_trajectory(
            ddpm=ddpm,
            n_samples=args.n_samples,
            y=y_traj,
            row_labels=row_labels,
            seed=args.seed,
            out_path=args.out,
            title=args.title or f"Trayectoria de eliminación de ruido — {exp_name}",
        )
        print(f"Trayectoria guardada en: {args.out}")


if __name__ == "__main__":
    main()
