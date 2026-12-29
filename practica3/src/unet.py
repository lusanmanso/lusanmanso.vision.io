"""Arquitectura U-Net / ResNet-U-Net para DDPM estrictamente fiel a la teoría de clase.

Atribución de código de terceros (SIN repositorios ni datasets de Pokémon):
- Codificación sinusoidal de paso temporal (SinusoidalTimeEmbedding) y estructura
  general de inyección temporal en U-Net adaptadas de:
  * "The Annotated Diffusion Model" (Rogge & Rasul, Hugging Face, 2022, Apache-2.0 / MIT,
    dataset original: Fashion-MNIST):
    https://huggingface.co/blog/annotated-diffusion
    https://github.com/huggingface/notebooks/blob/main/examples/annotated_diffusion.ipynb
  * labmlai/annotated_deep_learning_paper_implementations (Jayasiri & Wijerathne, MIT,
    dataset original: MNIST / CelebA):
    https://github.com/labmlai/annotated_deep_learning_paper_implementations/tree/master/labml_nn/diffusion/ddpm
  * lucidrains/denoising-diffusion-pytorch (Phil Wang, MIT, agnóstico de dataset):
    https://github.com/lucidrains/denoising-diffusion-pytorch
- Modificaciones propias para cumplimiento estricto del temario de Visión por Computador:
  Se eliminan GroupNorm, SiLU, ConvNeXt, WeightStandardizedConv2d, LinearAttention,
  FlashAttention y Classifier-Free Guidance. Se emplean únicamente Conv2d (3x3),
  BatchNorm2d, ReLU, Dropout2d, MaxPool2d, ConvTranspose2d, conexiones residuales
  ResNet H(x)=F(x)+x (activables/desactivables para la Ablación A), skip connections
  de U-Net y condicionamiento one-hot estilo cGAN.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Codificación sinusoidal del paso temporal t (andamiaje mínimo de Ho et al., 2020).

    Permite que una única red U-Net comparta pesos a lo largo de todos los pasos
    de difusión t en [0, T-1], indicando al modelo cuánto ruido contiene la entrada.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Transforma un tensor 1D de pasos temporales [B] en embeddings [B, dim]."""
        device = t.device
        half_dim = self.dim // 2
        freq_scale = math.log(10000.0) / max(half_dim - 1, 1)
        freqs = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -freq_scale)
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat((args.sin(), args.cos()), dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class UNetBlock(nn.Module):
    """Bloque convolucional 3x3 doble para U-Net con opción de conexión residual ResNet.

    - Cuando ``use_resnet=False``: bloque U-Net clásico (Ronneberger et al., 2015) con
      dos convoluciones 3x3, BatchNorm2d, ReLU y Dropout2d.
    - Cuando ``use_resnet=True``: añade la conexión residual H(x) = F(x) + x
      (He et al., 2016), usando proyección Conv2d 1x1 si cambian los canales.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        use_resnet: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.use_resnet = use_resnet

        # Primera convolución 3x3 + BatchNorm2d + ReLU (CNNs Avanzadas I y II)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # Proyección lineal del embedding temporal (y de clase si es condicional)
        self.time_proj = nn.Linear(time_dim, out_channels)

        # Regularización espacial (Dropout2d) + segunda convolución 3x3 + BatchNorm2d
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Proyección residual 1x1 para ResNet cuando in_channels != out_channels
        if self.use_resnet:
            if in_channels != out_channels:
                self.residual_proj: nn.Module = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                )
            else:
                self.residual_proj = nn.Identity()
        else:
            self.residual_proj = nn.Identity()

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        """Aplica el bloque convolucional inyectando el embedding condicional."""
        h = self.relu(self.bn1(self.conv1(x)))
        # Suma por canal del embedding [B, out_channels] -> [B, out_channels, 1, 1]
        h = h + self.time_proj(cond_emb)[:, :, None, None]
        h = self.dropout(h)
        h = self.bn2(self.conv2(h))

        if self.use_resnet:
            h = h + self.residual_proj(x)

        return self.relu(h)


class UNetDDPM(nn.Module):
    """Red U-Net compacta (64->128->256->512) para predicción de ruido en DDPM.

    Jerarquía espacial para entrada [B, 3, 64, 64]:
        - Encoder nivel 1: [B, 3, 64, 64]   -> [B, 64, 64, 64]   (skip s1)
        - Encoder nivel 2: [B, 64, 32, 32]  -> [B, 128, 32, 32]  (skip s2)
        - Encoder nivel 3: [B, 128, 16, 16] -> [B, 256, 16, 16]  (skip s3)
        - Bottleneck:      [B, 256, 8, 8]   -> [B, 512, 8, 8]
        - Decoder nivel 3: [B, 512, 16, 16] -> [B, 256, 16, 16]  (concat s3)
        - Decoder nivel 2: [B, 256, 32, 32] -> [B, 128, 32, 32]  (concat s2)
        - Decoder nivel 1: [B, 128, 64, 64] -> [B, 64, 64, 64]   (concat s1)
        - Salida Conv 1x1: [B, 64, 64, 64]  -> [B, 3, 64, 64]    (ruido predicho)
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        time_dim: int = 128,
        use_resnet: bool = True,
        num_classes: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.time_dim = time_dim
        self.use_resnet = use_resnet
        self.num_classes = num_classes

        c1 = base_channels          # 64
        c2 = base_channels * 2      # 128
        c3 = base_channels * 4      # 256
        c4 = base_channels * 8      # 512

        # Embedding temporal mínimo: sinusoidal + MLP (Linear -> ReLU -> Linear)
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.ReLU(inplace=True),
            nn.Linear(time_dim, time_dim),
        )

        # Condicionamiento por clase estilo cGAN mediante vector one-hot
        if num_classes is not None:
            self.class_proj: nn.Linear | None = nn.Linear(num_classes, time_dim)
        else:
            self.class_proj = None

        # ---------------- Encoder (camino de contracción) ----------------
        self.enc1 = UNetBlock(in_channels, c1, time_dim, use_resnet=use_resnet, dropout=0.0)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 64x64 -> 32x32

        self.enc2 = UNetBlock(c1, c2, time_dim, use_resnet=use_resnet, dropout=dropout)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 32x32 -> 16x16

        self.enc3 = UNetBlock(c2, c3, time_dim, use_resnet=use_resnet, dropout=dropout)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 16x16 -> 8x8

        # ---------------- Bottleneck (representación latente 8x8) ----------------
        self.bottleneck = UNetBlock(c3, c4, time_dim, use_resnet=use_resnet, dropout=dropout)

        # ---------------- Decoder (camino de expansión con skip connections) ----------------
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)  # 8x8 -> 16x16
        self.dec3 = UNetBlock(c3 + c3, c3, time_dim, use_resnet=use_resnet, dropout=dropout)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)  # 16x16 -> 32x32
        self.dec2 = UNetBlock(c2 + c2, c2, time_dim, use_resnet=use_resnet, dropout=dropout)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)  # 32x32 -> 64x64
        self.dec1 = UNetBlock(c1 + c1, c1, time_dim, use_resnet=use_resnet, dropout=0.0)

        # Proyección final al espacio de ruido gaussiano (sin activación final)
        self.out_conv = nn.Conv2d(c1, in_channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predice el ruido gaussiano añadido a la imagen x en el paso temporal t.

        Args:
            x: Imágenes ruidosas de forma [B, in_channels, H, W] en escala aproximada [-1, 1].
            t: Pasos temporales enteros de forma [B] en [0, T-1].
            y: Etiquetas de clase opcionales de forma [B] (índices) o [B, num_classes] (one-hot).

        Returns:
            Tensor de ruido predicho epsilon_theta(x, t, y) con forma [B, in_channels, H, W].
        """
        cond_emb = self.time_mlp(t)

        if self.class_proj is not None:
            if y is None:
                raise ValueError(
                    "El modelo condicional requiere etiquetas 'y' (índices o one-hot)."
                )
            if y.ndim == 1:
                y_onehot = F.one_hot(y.long(), num_classes=self.num_classes).float()
            else:
                y_onehot = y.float()
            cond_emb = cond_emb + self.class_proj(y_onehot)

        # Encoder
        s1 = self.enc1(x, cond_emb)                # [B, 64, 64, 64]
        s2 = self.enc2(self.pool1(s1), cond_emb)   # [B, 128, 32, 32]
        s3 = self.enc3(self.pool2(s2), cond_emb)   # [B, 256, 16, 16]

        # Bottleneck
        b = self.bottleneck(self.pool3(s3), cond_emb)  # [B, 512, 8, 8]

        # Decoder + concatenación por canales (skip connections de U-Net)
        d3 = self.up3(b)                           # [B, 256, 16, 16]
        d3 = self.dec3(torch.cat([d3, s3], dim=1), cond_emb)

        d2 = self.up2(d3)                          # [B, 128, 32, 32]
        d2 = self.dec2(torch.cat([d2, s2], dim=1), cond_emb)

        d1 = self.up1(d2)                          # [B, 64, 64, 64]
        d1 = self.dec1(torch.cat([d1, s1], dim=1), cond_emb)

        return self.out_conv(d1)                   # [B, 3, 64, 64]
