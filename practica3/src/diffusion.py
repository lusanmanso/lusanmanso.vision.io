"""Proceso directo (forward) e inverso (reverse) de DDPM (Ho et al., NeurIPS 2020).

Atribución de código de terceros (SIN repositorios ni datasets de Pokémon):
- Ecuaciones del proceso forward q(x_t|x_0), pérdida simplificada MSE y muestreo
  inverso p_theta(x_{t-1}|x_t) adaptados de:
  * "The Annotated Diffusion Model" (Rogge & Rasul, Hugging Face, 2022, Apache-2.0 / MIT,
    dataset original: Fashion-MNIST):
    https://huggingface.co/blog/annotated-diffusion
    https://github.com/huggingface/notebooks/blob/main/examples/annotated_diffusion.ipynb
  * labmlai/annotated_deep_learning_paper_implementations (Jayasiri & Wijerathne, MIT,
    dataset original: MNIST / CelebA):
    https://github.com/labmlai/annotated_deep_learning_paper_implementations/tree/master/labml_nn/diffusion/ddpm
  * lucidrains/denoising-diffusion-pytorch (Phil Wang, MIT, agnóstico de dataset):
    https://github.com/lucidrains/denoising-diffusion-pytorch
- Modificaciones propias para cumplimiento estricto del temario:
  Implementación pura de DDPM con schedule lineal beta_t y pérdida MSE sobre el ruido.
  Se excluyen explícitamente DDIM, schedule coseno, EMA y Classifier-Free Guidance.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DDPM(nn.Module):
    """Denoising Diffusion Probabilistic Model con schedule lineal de varianza beta_t."""

    def __init__(
        self,
        model: nn.Module,
        timesteps: int = 500,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end

        # Schedule lineal de ruido beta_t (Ho et al., 2020)
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # Buffers registrados para moverse automáticamente con .to(device)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))

        # Varianza posterior beta_tilde_t = beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.register_buffer("posterior_variance", posterior_variance)

        if device is not None:
            self.to(device)

    @property
    def device(self) -> torch.device:
        """Devuelve el dispositivo actual en el que residen los buffers del DDPM."""
        return self.betas.device

    @staticmethod
    def _extract(a: torch.Tensor, t: torch.Tensor, x_shape: tuple[int, ...]) -> torch.Tensor:
        """Extrae coeficientes en el paso t y los redimensiona a [B, 1, 1, 1]."""
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Proceso directo (forward): muestrea x_t a partir de x_0 en un solo paso cerrado.

        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha_bar_t = self._extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alpha_bar_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_0.shape
        )
        return sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise

    def p_losses(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Calcula la pérdida simplificada L_simple (MSE entre ruido real y predicho)."""
        if noise is None:
            noise = torch.randn_like(x_0)

        x_noisy = self.q_sample(x_0=x_0, t=t, noise=noise)
        predicted_noise = self.model(x_noisy, t, y)
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def p_sample(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        t_index: int,
        y: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Un paso del proceso inverso (denoising) p_theta(x_{t-1} | x_t)."""
        betas_t = self._extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = self._extract(self.sqrt_recip_alphas, t, x.shape)

        # Media predicha del paso inverso (Ec. 11 de Ho et al., 2020)
        predicted_noise = self.model(x, t, y)
        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )

        if t_index == 0:
            return model_mean

        posterior_var_t = self._extract(self.posterior_variance, t, x.shape)
        noise = torch.randn(
            x.shape,
            dtype=x.dtype,
            device=x.device,
            generator=generator,
        )
        return model_mean + torch.sqrt(posterior_var_t) * noise

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        img_size: int = 64,
        y: torch.Tensor | None = None,
        seed: int | None = None,
        return_trajectory: bool = False,
        trajectory_steps: list[int] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[int, torch.Tensor]]]:
        """Genera imágenes nuevas desde ruido gaussiano puro x_T ~ N(0, I).

        Args:
            n_samples: Número de imágenes a generar.
            img_size: Resolución espacial cuadrada (por defecto 64).
            y: Etiquetas condicionales opcionales de longitud ``n_samples``.
            seed: Semilla opcional para generación determinista sin alterar RNG global.
            return_trajectory: Si es True, devuelve además instantáneas del proceso inverso.
            trajectory_steps: Lista opcional de índices t en [0, T-1] a capturar.

        Returns:
            - Si ``return_trajectory=False``: tensor [n_samples, C, img_size, img_size] en [-1, 1].
            - Si ``return_trajectory=True``: tupla ``(x_0, trajectory)`` donde ``trajectory``
              es una lista ordenada de ``(t_index, tensor_cpu_en_-1_1)``.
        """
        device = self.betas.device
        in_channels = getattr(self.model, "in_channels", 3)

        if y is not None:
            y = y.to(device)
            if y.shape[0] != n_samples:
                raise ValueError(
                    f"La longitud de 'y' ({y.shape[0]}) debe coincidir con n_samples ({n_samples})."
                )

        generator: torch.Generator | None = None
        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)

        # Selección de pasos a registrar si se solicita la trayectoria de denoising
        capture_set: set[int] = set()
        if return_trajectory:
            if trajectory_steps is None:
                capture_set = {
                    int(round(v))
                    for v in torch.linspace(self.timesteps - 1, 0, steps=8).tolist()
                }
            else:
                capture_set = {int(s) for s in trajectory_steps}

        was_training = self.model.training
        self.model.eval()
        trajectory: list[tuple[int, torch.Tensor]] = []

        try:
            # Ruido inicial x_T ~ N(0, I)
            x = torch.randn(
                (n_samples, in_channels, img_size, img_size),
                device=device,
                generator=generator,
            )

            for i in reversed(range(self.timesteps)):
                t_batch = torch.full((n_samples,), i, device=device, dtype=torch.long)
                x = self.p_sample(x, t_batch, t_index=i, y=y, generator=generator)

                if return_trajectory and i in capture_set:
                    trajectory.append((i, x.clamp(-1.0, 1.0).detach().cpu()))

            x = x.clamp(-1.0, 1.0)
        finally:
            if was_training:
                self.model.train()

        if return_trajectory:
            return x, trajectory
        return x
