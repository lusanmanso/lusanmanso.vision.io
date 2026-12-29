# Práctica 3 — Explicación Técnica Paso a Paso del Código y Correspondencia con el Temario

> Documento técnico completo de los 7 módulos en `practica3/src/` para la generación de Pokémon con **DDPM + ResNet-U-Net + condicionamiento `one-hot`** sobre el dataset oficial **Veekun Pokédex**. En cada módulo se explican las clases, funciones, decisiones de diseño, dimensiones tensoriales exactas y su correspondencia directa con las **4 presentaciones de la profesora Silvia Martín Suazo** y los cuadernos de `tema4/`.

---

## Mapa de Procedencia: Código Propio, Cuadernos de Clase y Referencias Citadas

| Módulo (`practica3/src/`) | Responsabilidad | Correspondencia con Teoría de Clase (`tema4/` y Diapositivas) | Referencias Externas Citadas (0% Pokémon) |
| :--- | :--- | :--- | :--- |
| [config.py](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/src/config.py) | Constantes globales, rutas y definición de los 9 experimentos (`EXPERIMENTS`) | Hiperparámetros coherentes con `tema4/04_04-GAN.ipynb` (`lr=2e-4`, `Adam`) | — (100% propio) |
| [dataset.py](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/src/dataset.py) | Descarga Veekun, limpieza RGBA, deduplicación, split por `species_id`, `TensorDataset` GPU y Data Augmentation | *Transfer Learning* y *CNNs I* (Data Augmentation), `tema3/03_07`, precarga GPU segura de `practica2` | Fuentes oficiales `veekun.com` y `veekun/pokedex` |
| [unet.py](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/src/unet.py) | `UNetDDPM`, `UNetBlock` (`Plain` vs `ResNet`), `SinusoidalTimeEmbedding` y condicionamiento `one-hot` | *Detección de objetos* (U-Net + skip connections), *CNNs Avanzadas I/II* (VGG 3×3, `BatchNorm2d`, `ReLU`, `Dropout2d`, ResNet $F(x)+x$), *Redes Generadoras* (cGAN `one-hot`), `tema4/04_03-Autoencoder.ipynb` | Patrón `SinusoidalTimeEmbedding` adaptado de *Annotated Diffusion* (Fashion-MNIST) y `lucidrains` |
| [diffusion.py](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/src/diffusion.py) | Proceso *forward* (`q_sample`), pérdida MSE (`p_losses`) y proceso *reverse* (`p_sample`, `sample`) | *Redes Generadoras* (diapositivas de Modelos de Difusión: ruido progresivo y denoising iterativo) | Ecuaciones base adaptadas de *Annotated Diffusion* y `labml_nn/diffusion/ddpm` (MNIST/CelebA) |
| [train.py](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/src/train.py) | Entrenamiento reproducible, validación determinista, checkpoints e instantáneas visuales | Bucles PyTorch de `tema4/04_03-Autoencoder.ipynb` y `tema4/04_04-GAN.ipynb` (`optim.Adam`) | — (100% propio + estilo docente) |
| [sample.py](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/src/sample.py) | Carga de checkpoints, cuadrículas, trayectorias $t=T\to 0$ y bancos `.pt` | Visualización con `matplotlib` de `tema3`/`tema4` | — (100% propio) |
| [eval_metrics.py](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/src/eval_metrics.py) | FID y KID (`inception_v3`), novedad perceptual NN (`vgg16` + RMSE píxel) y CAS (`resnet18`) | *CNNs Avanzadas I/II* (VGG, Inception, ResNet) y *Transfer Learning* en 2 fases (`tema4/04_05-Transfer Learning.ipynb`) | `torchvision.models` + fórmulas de Heusel (2017) y Bińkowski (2018) |

---

## 1. `practica3/src/config.py` — Configuración Centralizada y Ablaciones

Define las constantes reproducibles (`SEED = 42`, `IMG_SIZE = 64`, `CHANNELS = 3`), el diccionario `PATHS` relativo a `practica3/`, las funciones utilitarias `set_seed(seed)` y `get_device()`, y el diccionario `EXPERIMENTS` con las 9 configuraciones controladas.

### Decisiones técnicas destacables
- **Consistencia de interfaz:** cada experimento incluye simultáneamente `arch` (`"plain_unet"` / `"resnet_unet"`) y `use_resnet` (`False` / `True`), además de `cond_mode`, `num_classes`, `dataset_pool`, `use_aug`, `timesteps`, `beta_start`, `beta_end`, `epochs`, `batch_size`, `lr=2e-4`, `base_channels=64`, `time_dim=128`, `dropout=0.1` y `snapshot_every=50`.
- **Calibración del schedule lineal en `abl_d_t200`:** mantener `beta_end = 0.02` con solo $T = 200$ pasos dejaría un ruido terminal incompleto ($\bar{\alpha}_{199} = 0.1322$, conservando un $36\%$ de señal original en $x_{199}$ y generando desajuste respecto a $x_T \sim \mathcal{N}(0, I)$). Escalar `beta_end = 0.05` iguala exactamente el nivel de ruido terminal de $T = 500$ ($\bar{\alpha}_{199} = 0.006122$ frente a $\bar{\alpha}_{499} = 0.006353$), garantizando una Ablación D matemáticamente justa.

---

## 2. `practica3/src/dataset.py` — Pipeline Oficial de Veekun y Seguridad WSL

Implementa la descarga, preprocesamiento, etiquetado relacional, deduplicación, división sin fuga de especies y carga eficiente a GPU.

### Funciones principales y decisiones críticas
1. **`_download_file(url, dst)` y `VEEKUN_ARCHIVE_URLS` / `VEEKUN_CSV_FILES`:**
   Descarga de manera idempotente (reutilizando caché local) los 4 archivos oficiales `generation-3.tar.gz`, `generation-4.tar.gz`, `generation-5.tar.gz` y `pokemon-sugimori.tar.gz` desde `veekun.com/static/pokedex/downloads/` junto con los 5 CSVs oficiales (`pokemon.csv`, `pokemon_types.csv`, `types.csv`, `pokemon_species.csv`, `pokemon_colors.csv`) desde `github.com/veekun/pokedex`.
2. **`preprocess_rgba_image(img_bytes, img_size=64, margin_ratio=0.09)`:**
   Resuelve dos problemas críticos de los PNGs de Veekun (paletas indexadas modo `'P'` y márgenes transparentes irregulares):
   - Convierte a `"RGBA"` para descodificar correctamente la transparencia indexada.
   - **Orden crítico:** calcula `alpha_bbox = rgba.getchannel("A").getbbox()` y aplica `rgba = rgba.crop(alpha_bbox)` **ANTES** de componer sobre fondo blanco. *(Si se compusiera primero sobre `(255, 255, 255)`, ningún píxel sería cero y `getbbox()` devolvería el lienzo entero sin recortar).*
   - Compone con `Image.alpha_composite` sobre fondo blanco puro `(255, 255, 255, 255)` para preservar contornos oscuros, añade un margen simétrico del `9%` por lado en lienzo cuadrado y redimensiona a `64×64` con `Image.LANCZOS`.
3. **`_load_veekun_metadata(csv_dir)` y `_extract_source_members(...)`:**
   - Une `pokemon_types.csv` por **`pokemon_id`** (respetando formas con distinto tipo como `rotom-wash` o `castform-sunny`) y `pokemon_colors.csv` por **`species_id`**.
   - Lee cada `.tar.gz` en una sola pasada secuencial $O(N)$ (`tarfile.open(..., "r|gz")`), descarta sprites traseros, *shiny*, animados, marcadores `EXCLUDED_STEMS` (`0`, `egg`, `egg-manaphy`, `substitute`, `*-beta`) y variantes cosméticas repetitivas (28 Unown, 18 Arceus, 20 Vivillon), conservando el representante canónico (`CANONICAL_COSMETIC_SUFFIXES`) cuando falta `<species_id>.png`.
   - **Deduplicación exacta SHA-256:** procesando `MULTIGEN_SOURCES` con `black-white` en primer lugar, elimina sprites idénticos reutilizados entre juegos dentro del mismo `(pool, pokemon_id)` (**370 duplicados eliminados**), manteniendo intactos los 673 sprites de Gen V.
4. **`download_and_prepare_veekun(...)`:**
   - Genera `practica3/data/manifest.csv` (`3.579` filas: `2.780` `multigen`, `799` `sugimori`, con `673` `genv` contenidos en `multigen`).
   - Realiza la partición `train`/`val` (`85%`/`15%`, `SEED=42`) agrupada estrictamente por **`species_id`** y estratificada por `color` corporal, verificando `train_sp_set.isdisjoint(val_sp_set)` (**0 especies compartidas**).
   - Registra las anomalías de tipos primarios en Gen I–V (`flying` = 1 especie `#641 Tornadus`; `fairy` = 8 especies retro-tipadas), justificando las 10 clases de `TOP10_PRIMARY_TYPES` y las 10 clases de `BODY_COLORS`.
5. **`load_veekun_tensors(manifest_path, pool, cond_mode, split, device, batch_chunk=256)`:**
   - Filtra limpiamente por `pool` (`"multigen"`, `"genv"` o `"sugimori"`, sin mezclar nunca pixel art y Sugimori), por `split` y por `cond_mode` (`None`, `"color"`, `"type"`).
   - Normaliza a `[-1, 1]` con `transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))` y carga por bloques secuenciales de 256 imágenes (`num_workers=0`) hacia GPU, evitando los fallos de memoria RAM/WSL (`7.8 GiB`) documentados en `practica2`.
6. **`get_train_augment()`:**
   Devuelve un `nn.Sequential` ejecutable directamente en GPU sobre tensores en `[-1, 1]`: `RandomHorizontalFlip(p=0.5)` + `RandomAffine(degrees=5.0, translate=(0.04, 0.04), scale=(0.94, 1.04), fill=1.0)` (relleno blanco `1.0` equivalente a `255`), excluyendo `ColorJitter` para no corromper las etiquetas de color y tipo.

---

## 3. `practica3/src/unet.py` — Arquitectura `UNetDDPM` (100% Teoría de Clase)

Implementa la red predictora de ruido $\epsilon_\theta(x_t, t, y)$ con pureza absoluta respecto a las 4 presentaciones de clase (verificada automáticamente sin `GroupNorm`, `SiLU`, `ConvNeXt` ni atención).

### Clases y flujo tensorial
1. **`SinusoidalTimeEmbedding(dim=128)`:**
   Andamiaje mínimo de Ho et al. (2020) que transforma el paso entero $t \in [0, T-1]$ en un vector sinusoidal $[B, 128]$, procesado por `self.time_mlp = Sequential(SinusoidalTimeEmbedding(128), Linear(128, 128), ReLU(True), Linear(128, 128))`.
2. **`UNetBlock(in_channels, out_channels, time_dim, use_resnet=True, dropout=0.1)`:**
   Bloque convolucional doble `3×3` con `padding=1`:
   - `Conv2d(3×3, bias=False) -> BatchNorm2d -> ReLU`
   - Suma por canal de la proyección temporal/condicional: `h = h + self.time_proj(cond_emb)[:, :, None, None]`
   - `Dropout2d(p=dropout) -> Conv2d(3×3, bias=False) -> BatchNorm2d`
   - **Interruptor de Ablación A (`use_resnet`):** cuando es `True`, aplica la conexión residual ResNet `h = h + self.residual_proj(x)` (identidad si `in_channels == out_channels`, o `Conv2d(1×1) + BatchNorm2d` si cambia el número de canales) seguida de `ReLU`. Cuando es `False`, se comporta como un bloque U-Net clásico (Ronneberger et al., 2015).
3. **`UNetDDPM(in_channels=3, base_channels=64, time_dim=128, use_resnet=True, num_classes=None, dropout=0.1)`:**
   - **Condicionamiento `one-hot` estilo cGAN:** si `num_classes is not None`, acepta índices enteros `[B]` (convertidos con `F.one_hot(y.long(), num_classes).float()`) o vectores `one-hot` `[B, C]`, los proyecta con `self.class_proj = nn.Linear(num_classes, time_dim)` y los suma a `cond_emb`.

### Dimensiones exactas y conteo de parámetros verificado en CUDA

| Etapa de `UNetDDPM` | Operación / Skip Connection | Forma de Salida (`64×64`) |
| :--- | :--- | :---: |
| Entrada `x` | Imagen ruidosa $x_t$ | `[B, 3, 64, 64]` |
| `enc1` (`s1`) + `pool1` | `UNetBlock(3→64, drop=0)` + `MaxPool2d(2)` | `[B, 64, 64, 64]` → `[B, 64, 32, 32]` |
| `enc2` (`s2`) + `pool2` | `UNetBlock(64→128)` + `MaxPool2d(2)` | `[B, 128, 32, 32]` → `[B, 128, 16, 16]` |
| `enc3` (`s3`) + `pool3` | `UNetBlock(128→256)` + `MaxPool2d(2)` | `[B, 256, 16, 16]` → `[B, 256, 8, 8]` |
| `bottleneck` (`b`) | `UNetBlock(256→512)` | `[B, 512, 8, 8]` |
| `up3` + `cat([d3, s3])` + `dec3` | `ConvTranspose2d(512→256, k=2, s=2)` + `UNetBlock(512→256)` | `[B, 256, 16, 16]` |
| `up2` + `cat([d2, s2])` + `dec2` | `ConvTranspose2d(256→128, k=2, s=2)` + `UNetBlock(256→128)` | `[B, 128, 32, 32]` |
| `up1` + `cat([d1, s1])` + `dec1` | `ConvTranspose2d(128→64, k=2, s=2)` + `UNetBlock(128→64, drop=0)` | `[B, 64, 64, 64]` |
| `out_conv` | `Conv2d(64→3, kernel_size=1)` (sin activación final) | `[B, 3, 64, 64]` |

- **Parámetros entrenables exactos (verificados en RTX 5080):**
  - **Plain U-Net (incondicional):** `7.914.947` (`7,91 M`)
  - **ResNet-U-Net (incondicional):** `8.262.019` (`8,26 M`)
  - **ResNet-U-Net (condicional `C=10`):** `8.263.427` (`8,26 M`, solo `+1.408` parámetros por la capa `class_proj`)

---

## 4. `practica3/src/diffusion.py` — Núcleo Matemático `DDPM`

Implementa el proceso probabilístico de Ho et al. (2020) como subclase de `nn.Module` (registrando todas las constantes del schedule lineal mediante `register_buffer` para que `.to(device)` las mueva automáticamente).

### Métodos y ecuaciones implementadas
- **`__init__(model, timesteps=500, beta_start=1e-4, beta_end=0.02, device=None)`:**
  Precalcula `betas`, `alphas` ($\alpha_t = 1 - \beta_t$), `alphas_cumprod` ($\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$), `sqrt_alphas_cumprod`, `sqrt_one_minus_alphas_cumprod`, `sqrt_recip_alphas` y la varianza posterior $\tilde{\beta}_t = \beta_t \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}$. Expone además la propiedad `@property def device`.
- **`q_sample(x_0, t, noise=None)` (proceso *forward*):**
  $$x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$
- **`p_losses(x_0, t, y=None, noise=None)` (pérdida simplificada $L_{\text{simple}}$):**
  Muestrea $x_t$ con `q_sample`, predice $\hat{\epsilon} = \epsilon_\theta(x_t, t, y)$ con `self.model` y calcula `F.mse_loss(predicted_noise, noise)`.
- **`p_sample(x, t, t_index, y=None, generator=None)` (un paso *reverse*):**
  Calcula la media inversa $\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon_\theta(x_t, t, y)\right)$ y añade ruido $\sqrt{\tilde{\beta}_t}\,z$ salvo en el último paso `t_index == 0`.
- **`sample(n_samples, img_size=64, y=None, seed=None, return_trajectory=False, trajectory_steps=None)`:**
  - Coloca `self.model.eval()` durante el muestreo y restaura el estado previo `was_training` en un bloque `finally` (evitando errores de `BatchNorm2d` al generar instantáneas en mitad del entrenamiento).
  - Usa un `torch.Generator(device=device)` local cuando se proporciona `seed`, garantizando reproducibilidad determinista sin alterar el generador global.
  - Recorta la salida final al rango `[-1.0, 1.0]` y, si `return_trajectory=True`, devuelve `(x_0, trajectory)` con instantáneas ordenadas desde $t=T-1$ hasta $t=0$.

---

## 5. `practica3/src/train.py` — Bucle de Entrenamiento Reproducible

Sigue directamente el estilo claro de `tema4/04_03-Autoencoder.ipynb` y `tema4/04_04-GAN.ipynb`:
- **`build_model_and_ddpm(exp_cfg, device, num_classes_override=None)`:** instancia `UNetDDPM` y `DDPM` a partir de cualquier diccionario de `config.EXPERIMENTS`.
- **`evaluate_val_loss(ddpm, val_loader, timesteps, device, cond_mode, seed)`:** calcula la pérdida MSE en validación guardando y restaurando el estado RNG de CPU y CUDA (`torch.get_rng_state` / `torch.cuda.get_rng_state`), de modo que la curva de `val_loss` use los mismos pasos $t$ y ruidos entre épocas sin afectar al entrenamiento.
- **`train_experiment(exp_name, ...)`:**
  - Carga `train` y `val` precargados en VRAM (`num_workers=0`). Para `sanity_64`, recorta a 64 imágenes (`max_samples=64`), desactiva augmentation y guarda la cuadrícula de referencia real `ref_sanity_64_real.png`.
  - Entrena con `optim.Adam(model.parameters(), lr=lr)` (sin `AdamW`, sin `EMA`), aplicando `clip_grad_norm_(model.parameters(), max_norm=1.0)` para estabilidad numérica.
  - Guarda `checkpoints/<exp>/best.pt` (mejor `val_loss`, o mejor `train_loss` en `sanity_64`) y `last.pt`, instantáneas visuales cada `snapshot_every` épocas (`progress_<exp>_epXXX.png`), historial CSV (`<exp>_history.csv`) y resumen JSON (`<exp>_train_summary.json`).
- **Interfaz CLI:** `--exp <nombre>`, `--all`, `--list`, `--epochs <N>`, `--seed <S>`, `--no-progress-grids`.

---

## 6. `practica3/src/sample.py` — Generación, Recalibración `BatchNorm2d`, Rejillas y Trayectorias

- **`load_checkpoint(ckpt_path, device=None)`:** reconstruye automáticamente `UNetDDPM` y `DDPM` a partir de `exp_cfg` guardado en el `.pt`, carga `model_state_dict` y fija `.eval()`.
- **`recalibrate_batchnorm(model, ddpm, train_dataset, device, cond_mode=None, batch_size=64, n_passes=3, seed=42)`:**
  Resuelve un hallazgo clave en DDPM con `BatchNorm2d`: cuando el tamaño del dataset no es múltiplo de `batch_size` (p. ej., `2.374 % 64 = 6`), las medias móviles (`running_mean`/`running_var`) pueden sesgarse hacia el último lote parcial y amplificarse durante los $T$ pasos de muestreo inverso provocando derivas cromáticas. Esta función reinicia los buffers de `BatchNorm2d` (`reset_running_stats()`), fija `momentum=None` (media y varianza poblacional exacta) y realiza `n_passes=3` pasadas en `@torch.no_grad()` con ruido muestreado de `q_sample`, restaurando después los valores originales de `momentum` y `.eval()`. **No modifica ningún peso entrenable y permanece 100% dentro de la teoría de clase** (sin `GroupNorm` ni `EMA`).
- **`generate_unconditional_samples(...)` y `generate_conditional_samples(...)`:** generan bancos por lotes (`batch_size=64`) con semillas deterministas incrementales para evitar saturación de VRAM.
- **`generate_conditional_grid(...)`:** genera una matriz etiquetada `C × samples_per_class` con el nombre de cada color o tipo en el eje vertical.
- **`generate_denoising_trajectory(...)`:** renderiza la evolución temporal $x_{T-1} \to \dots \to x_0$ para ilustrar visualmente el proceso inverso de difusión.
- **`save_sample_bank(...)`:** guarda bancos reproducibles `.pt` (`images`, `labels`, `class_names`, `exp_cfg`) consumidos por `eval_metrics.py`.
- **Interfaz CLI:** `--ckpt <ruta> --mode {grid,cond_grid,trajectory,eval_bank} --out <ruta> [--n-samples N] [--samples-per-class K] [--nrow R] [--seed S]`.

---

## 7. `practica3/src/eval_metrics.py` — Evaluación Cuantitativa (Sin Paquetes Externos)

Diseñado para ejecutarse sobre los paquetes ya instalados en `.venv` (Python 3.15: `torchvision`, `scipy`, `scikit-learn`) empleando exclusivamente backbones vistos en *CNNs Avanzadas* y *Transfer Learning*:

1. **Bloque 1 — Calidad y diversidad distribucional (`InceptionFeatureExtractor`, `compute_fid_from_features`, `compute_kid_from_features`, `evaluate_fid_kid`):**
   - Usa `models.inception_v3(weights=Inception_V3_Weights.DEFAULT)` manteniendo `transform_input=True` (valor por defecto que transforma tensores normalizados de ImageNet al rango interno `[-1, 1]` esperado por Inception-v3) con `net.fc = nn.Identity()` para extraer características `pool3` (2048-D).
   - **FID:** emplea `scipy.linalg.sqrtm(sigma_r @ sigma_g)` (compatible con **SciPy 1.17+/1.18**, sin parámetro obsoleto `disp=False`, extrayendo el primer elemento si devuelve tupla) con salvaguarda numérica `eps = 1e-6` sobre la diagonal cuando la matriz es mal condicionada o presenta parte imaginaria `> 1e-3` (frecuente cuando $N_{\text{val}} < 2048$).
   - **KID ($\times 10^3$):** estima la MMD cuadrática insesgada con núcleo polinómico $k(x, y) = (\frac{x^\top y}{d} + 1)^3$ sobre `100` subconjuntos de tamaño `min(100, N_real, N_gen)` y reporta media y desviación estándar. Se calcula tanto frente a `val` (especies no vistas) como frente a `all`.
2. **Bloque 2 — Auditoría de novedad perceptual (`VGG16PerceptualExtractor`, `evaluate_novelty_audit`, `save_nearest_neighbor_audit_figure`):**
   - Extrae características intermedias multi-escala de `models.vgg16(weights=VGG16_Weights.DEFAULT)` en `relu2_2` (índice `8`), `relu3_3` (`15`) y `relu4_3` (`22`), aplica *Global Average Pooling* y normalización L2 por capa y concatenada.
   - Calcula distancia coseno, L2 perceptual y RMSE en espacio de píxeles desde cada sprite generado a **todo `train`**, comparándolo con el mismo estadístico sobre especies reales nunca vistas (`val -> train`): `novelty_ratio_vgg_cos`, `novelty_ratio_pix_rmse`, `gen_below_val_p05_rate` y diversidad intra-generación `intra_gen_vgg_cos_diversity`.
   - Renderiza una figura de 3 filas (`Generado`, `NN-1 Train`, `NN-2 Train`) muestreando desde los casos más cercanos hasta los más novedosos para una auditoría honesta.
3. **Bloque 3 — Conditional Alignment Score (`train_or_load_cas_classifier`, `evaluate_cas`):**
   - Replica exactamente el protocolo de `tema4/04_05-Transfer Learning.ipynb` con `models.resnet18(weights=ResNet18_Weights.DEFAULT)`:
     - **Fase 1 (8 épocas, `Adam lr=1e-3`):** congela todo el backbone y entrena solo la cabeza lineal `fc`.
     - **Fase 2 (14 épocas, `Adam lr=1e-4`):** descongela `layer3`, `layer4` y `fc` para un ajuste fino suave sobre `train` real con `get_train_augment()`.
   - Evalúa primero sobre `val` real (techo de referencia del clasificador) y después sobre los sprites condicionados generados por el DDPM, reportando **CAS Top-1, CAS Top-3, F1-macro, exactitud por clase y matriz de confusión** (`seaborn.heatmap`).
- **Interfaz CLI:** `--bank <ruta.pt> [--out-json <ruta.json>] [--nn-fig <ruta.png>] [--cas-cm <ruta.png>] [--seed 42]`.

---

## 8. Cuadernos Ejecutados de Extremo a Extremo

Además de los 7 módulos reutilizables en `practica3/src/`, el proyecto entrega **3 cuadernos Jupyter ejecutados completamente sin errores (código de salida 0)**:

1. **[notebooks/01_eda_veekun.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/notebooks/01_eda_veekun.ipynb):** auditoría completa del manifiesto `manifest.csv`, verificación del recorte alfa previo a composición (`eda_01`), conteos por juego (`eda_02`), distribución de tipos primarios con la anomalía Tornadus (`eda_03`), colores corporales (`eda_04`) y comprobación de cero fuga de especies (`eda_05`).
2. **[notebooks/02_results_viz.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/notebooks/02_results_viz.ipynb):** carga `ablation_summary.json` / `.csv` y los historiales de entrenamiento para renderizar y presentar todas las figuras comparativas (`fig_00`–`fig_15`) y tablas de métricas.
3. **[practica3_pokemon_ddpm.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/practica3_pokemon_ddpm.ipynb):** cuaderno maestro autocontenido con estructura docente (estilo `tema4/04_04-GAN.ipynb` y `practica2/practica2_cnn_cards.ipynb`: `# Imports`, `# Cargar datos`, `# Modelo`, `# Entrenamiento`, `# Evaluación y Visualización`) que demuestra el flujo reproducible completo desde Veekun hasta muestreo, recalibración `BatchNorm2d` y métricas finales.
