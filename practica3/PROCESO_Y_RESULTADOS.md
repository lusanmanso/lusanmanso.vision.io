# Proceso Experimental, Hallazgos y Resultados — Práctica 3 (Generación de Pokémon con DDPM)

> Bitácora técnica completa y base directa de la **Memoria (.pdf)** para **Visión por Computador (curso 2026–2027), Práctica 3: Trabajo de investigación**. Todas las métricas de este documento provienen directamente de los ficheros generados en [ablation_summary.json](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/results/metrics/ablation_summary.json), [ablation_summary.csv](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/results/metrics/ablation_summary.csv) y [sanity_64_train_summary.json](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/results/metrics/sanity_64_train_summary.json) tras ejecutar el pipeline completo en nuestra GPU local (`NVIDIA GeForce RTX 5080 Laptop GPU`, `16 GB VRAM`).

---

## 1. Resumen Ejecutivo

- **Enfoque seleccionado:** Enfoque A (1 arquitectura generativa implementada desde cero ≤ 7 años): **DDPM** (*Denoising Diffusion Probabilistic Models*, Ho et al., NeurIPS 2020) con **U-Net / ResNet-U-Net** (`64→128→256→512`, `7,91M`–`8,26M` parámetros) y condicionamiento **`one-hot`** estilo cGAN sobre el dataset oficial **Veekun Pokédex**.
- **Pureza estricta del temario:** 100% basado en las 4 presentaciones de la profesora Silvia Martín Suazo (`Conv2d 3×3`, `BatchNorm2d`, `ReLU`, `Dropout2d`, `MaxPool2d`, `ConvTranspose2d`, conexiones residuales ResNet, skip connections de U-Net, condicionamiento `one-hot`, `optim.Adam(lr=2e-4)`, pérdida MSE, Data Augmentation seguro y Transfer Learning en 2 fases con `ResNet-18` para evaluación). **Cero** técnicas fuera de temario (`GroupNorm`, `SiLU`, `ConvNeXt`, atención, `EMA`, `DDIM`, `CFG`, `AdamW`, `StyleGAN2-ADA`).
- **Dataset oficial curado (`practica3/data/manifest.csv`):** `3.579` imágenes `64×64` RGB sobre fondo blanco (`2.780` sprites `multigen` Gen III–V deduplicados, `673` `genv` `black-white`, `799` ilustraciones `sugimori`), divididas estrictamente por **`species_id`** (**0 especies compartidas** entre `train` y `val`).
- **Ejecución total verificada:** prueba de cordura `sanity_64` (`1.000` épocas, `3,35 min`, `best_loss = 0.01246`) + **8 ablaciones controladas** (`112,6 min` totales de entrenamiento GPU), evaluadas con `N = 500` muestras sintéticas por modelo mediante **KID**, **FID** (`Inception-v3`), **auditoría de novedad perceptual** (`VGG-16` + RMSE píxel) y **CAS** (`ResNet-18`).
- **Resultados destacados:**
  - **Mejor calidad distribucional global (`Ablación A1`, Plain U-Net `multigen + aug`):** `KID (val) = 88,31 ± 5,04 × 10⁻³`, `FID (val) = 131,92`, `FID (all) = 118,97`.
  - **Mejor modelo condicional (`Ablación B1`, ResNet-U-Net + Color Corporal `1-hot`):** `KID (val) = 99,32 ± 6,22 × 10⁻³`, `FID (val) = 143,98`, **`CAS Top-1 = 65,6%`** (alcanzando el **94,8%** del techo real en validación `69,2%`, frente al `10%` del azar) y **`CAS Top-3 = 89,8%`** (techo real `94,3%`).
  - **Condicionamiento por Tipo Primario (`Ablación B2`, Top-10 tipos):** **`CAS Top-1 = 41,8%`** (techo real `53,9%`), **`CAS Top-3 = 70,6%`** (**98,5%** del techo real `71,7%`), con `fire = 98%` y `grass = 76%`.
  - **Impacto masivo de curación multi-generación + Data Augmentation (`Ablación C`):** frente a entrenar solo con Gen V sin aumento (`FID = 204,76`, `KID = 161,00`), el conjunto `multigen + aug` reduce el FID en **−26,3%** (`150,94`) y el KID en **−30,5%** (`111,88`).
  - **Prueba de NO memorización:** **`0,0%`** de los sprites generados en los 8 modelos caen por debajo del percentil 5 de distancia perceptual `VGG-16` de especies reales no vistas (`val → train`).
- **Cuadernos ejecutados de extremo a extremo (código de salida 0):** [01_eda_veekun.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/notebooks/01_eda_veekun.ipynb), [02_results_viz.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/notebooks/02_results_viz.ipynb) y el cuaderno maestro [practica3_pokemon_ddpm.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica3/practica3_pokemon_ddpm.ipynb).

---

## 2. Cronología de Ingeniería, Análisis EDA e Incidentes Resueltos

Documentamos aquí los cinco hitos e incidentes técnicos reales encontrados durante el desarrollo, de especial valor para la **Memoria** y la defensa oral:

### Hito 1 — Curación de Veekun y Corrección del Orden RGBA (`getbbox()` antes de componer)
- Se descargaron directamente las fuentes oficiales primarias de Veekun (`generation-3.tar.gz` `9,46 MB`, `generation-4.tar.gz` `13,18 MB`, `generation-5.tar.gz` `2,50 MB`, `pokemon-sugimori.tar.gz` `423,76 MB` y los 5 CSVs de `veekun/pokedex`).
- **Problema detectado:** al cargar PNGs indexados (modo `'P'`) directamente con `.convert("RGB")`, los píxeles transparentes se vuelven negros o muestran basura RGB; además, aplicar `Image.getbbox()` *después* de componer sobre fondo blanco `(255, 255, 255)` provoca que ningún píxel sea cero y el recorte de márgenes vacíos falle silenciosamente.
- **Solución verificada (`dataset.py`):** convertir a `"RGBA"`, calcular `bbox = rgba.getchannel("A").getbbox()` y recortar **antes** de aplicar `Image.alpha_composite` sobre blanco puro `(255, 255, 255, 255)`, añadir un margen simétrico del `9%` en lienzo cuadrado y redimensionar a `64×64` con `Image.LANCZOS`.

![Comparativa de preprocesamiento RGBA en Veekun](results/figures/eda_01_alpha_preprocessing.png)

### Hito 2 — Deduplicación SHA-256, Anomalías de Tipos y Split Estricto por Especie
- La deduplicación exacta por huella SHA-256 dentro de cada `(pool, pokemon_id)` (priorizando `black-white`) eliminó **370 sprites duplicados** reutilizados entre ediciones, dejando `2.780` sprites `multigen` (`649` especies), `673` `genv` (`649` especies) y `799` ilustraciones `sugimori` (`721` especies).
- **Anomalía real descubierta en EDA (`eda_03`):** en Gen I–V el tipo primario `flying` cuenta con **una única especie** (`#641 Tornadus`, 2 sprites) y `fairy` solo **8 especies** retro-tipadas (`47` sprites). Por ello, `cond_mode="type"` selecciona los **Top-10 tipos primarios** con ≥25 especies (`1.932` train / `332` val), complementado por `cond_mode="color"` (**10 colores corporales oficiales**, `2.374` train / `406` val) como objetivo visualmente equilibrado.
- **Cero fuga entre particiones (`eda_05`):** todas las poses multi-generación de una misma especie pertenecen al mismo split (`species_id` estratificado por `color`, `SEED=42`): `554` especies en `train` y `95` en `val` en `multigen`/`genv` (`612`/`109` en `sugimori`), con **solapamiento = 0**.

| Figura EDA | Contenido verificado |
| :--- | :--- |
| ![Conteo de sprites por generación](results/figures/eda_02_sprite_counts_by_gen.png) | `eda_02_sprite_counts_by_gen.png` — Distribución por juego tras deduplicar (`black-white` 673, `platinum` 508, `hgss` 481, `emerald` 390, `dp` 354, `rs` 228, `frlg` 146; `sugimori` 799). |
| ![Distribución de tipos primarios](results/figures/eda_03_primary_type_distribution.png) | `eda_03_primary_type_distribution.png` — Desbalanceo de tipos primarios en Gen I–V, destacando `flying (n=1, Tornadus)` y el umbral `≥25` del Top-10. |
| ![Distribución de color corporal](results/figures/eda_04_body_color_distribution.png) | `eda_04_body_color_distribution.png` — Equilibrio superior de los 10 colores corporales oficiales. |
| ![Verificación split por especie](results/figures/eda_05_species_split_check.png) | `eda_05_species_split_check.png` — Auditoría visual de 0 especies compartidas entre `train` y `val`. |

### Hito 3 — Restricciones WSL (`7,8 GiB` RAM / Python 3.15) y Correcciones de Evaluación
- **WSL OOM & Python 3.15:** se evitó `num_workers > 0` (límite `/dev/shm = 3,9 GiB`) mediante precarga secuencial en bloques de `256` hacia VRAM (`TensorDataset`, `<150 MB` en RTX 5080). Para evitar fallos de compilación en Python 3.15 (`clean-fid`, `lpips`, `torchmetrics`), toda la evaluación se implementó de forma nativa con `torchvision.models` (`inception_v3`, `vgg16`, `resnet18`), `scipy` y `scikit-learn`.
- **Dos bugs de evaluación corregidos antes del barrido final:**
  1. En `InceptionFeatureExtractor` (`eval_metrics.py`), se eliminó `transform_input=False` para conservar el comportamiento por defecto de `Inception_V3_Weights.DEFAULT` (`transform_input=True`), que convierte tensores normalizados de ImageNet al rango `[-1, 1]` esperado por Inception-v3.
  2. En `compute_fid_from_features`, se adaptó la llamada a `scipy.linalg.sqrtm` a la firma de **SciPy 1.17+/1.18** (sin argumento obsoleto `disp=False`) añadiendo regularización diagonal `eps=1e-6` ante covarianzas mal condicionadas en `val`.

### Hito 4 — Prueba de Cordura `sanity_64` (Reconstrucción Verificada)
Antes de lanzar las 8 ablaciones, entrenamos `ResNet-U-Net` (`8,26M` params, `T=500`, `dropout=0.0`, sin augmentation) durante `1.000` épocas sobre los primeros `64` sprites (`201,1 s` / `3,35 min` en RTX 5080). La pérdida MSE descendió hasta **`best_loss = 0.01246`** (época `891`), reconstruyendo de forma nítida sprites reconocibles de Bulbasaur, Venusaur, Blastoise y Charmander sobre fondo blanco puro (`fig_00_sanity64_progression.png`), validando el flujo `q_sample → UNetDDPM → p_losses → sample`.

![Progresión del sanity check sobre 64 sprites](results/figures/fig_00_sanity64_progression.png)

### Hito 5 — Hallazgo Científico Clave: Deriva de `BatchNorm2d` en DDPM y `recalibrate_batchnorm()`
- **Observación experimental:** Al muestrear los primeros checkpoints completos (`multigen`, `N_train = 2.374`, `batch_size = 64`), las imágenes generadas presentaban un tinte cromático monocromático/lavado pese a que `val_loss` había convergido correctamente (`~0.047`).
- **Causa raíz identificada:** Como `2.374 % 64 = 6`, el último lote de cada época contenía solo **6 imágenes**, sesgando ligeramente la media y varianza móviles (`running_mean`, `running_var`, `momentum=0.1`) de las capas `BatchNorm2d` hacia la paleta de esos 6 Pokémon. En una CNN clasificadora este pequeño sesgo es imperceptible, pero en un DDPM **se aplica recursivamente 500 veces consecutivas** durante el muestreo inverso, amplificándose en una deriva global de color.
- **Solución 100% dentro de la teoría de clase (`recalibrate_batchnorm()` en `sample.py`):** Sin cambiar ningún peso entrenado ni abandonar `BatchNorm2d` (sin introducir `GroupNorm` ni `EMA`), reiniciamos los buffers de estadísticas (`reset_running_stats()`) y calculamos la **media y varianza poblacional exacta** (`momentum=None`) en 3 pasadas sin gradientes (`@torch.no_grad()`) sobre `train_dataset` con ruido $x_t$ muestreado aleatoriamente. Esto eliminó por completo el sesgo cromático y restauró sprites multicolores y nítidos en todos los checkpoints.

---

## 3. Resultados Cuantitativos Completos (Las 8 Ablaciones Controladas)

Todos los modelos se evaluaron con el mismo protocolo reproducible (`N = 500` muestras sintéticas por modelo tras `recalibrate_batchnorm`, `SEED = 42`, `subset_size = 100` / `100` subconjuntos para KID). Tiempo total de entrenamiento en RTX 5080: **`6.756,6 s` (`112,6 min`)**.

### Tabla Maestra de Ablaciones (Valores Exactos de `ablation_summary.json`)

| Experimento | Arquitectura (`params`) | Cond. | Pool / Aug | $T$ | Ép. | Tiempo (min) | Mejor Val MSE | **KID (val) ×10³** ↓ | **FID (val)** ↓ | FID (all) ↓ | VGG-16 Novelty Ratio | Pixel RMSE Ratio | Gen < Val p5% | Diversidad Intra-Gen | CAS Top-1 (Techo Val) | CAS Top-3 (Techo Val) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`abl_a_plain_unet`** | Plain U-Net (`7,91M`) | — | `multigen` / Sí | 500 | 350 | 14,50 | 0,04733 | **88,31 ± 5,04** | **131,92** | **118,97** | 1,680 | 1,059 | **0,0%** | 0,0488 | — | — |
| **`abl_a_resnet_unet`** | ResNet-U-Net (`8,26M`) | — | `multigen` / Sí | 500 | 350 | 16,47 | 0,04719 | 111,88 ± 5,71 | 150,94 | 138,16 | 1,556 | 1,081 | **0,0%** | 0,0514 | — | — |
| **`abl_b_cond_color`** | ResNet-U-Net (`8,26M`) | Color (10) | `multigen` / Sí | 500 | 400 | 23,22 | **0,04633** | **99,32 ± 6,22** | **143,98** | **129,26** | 1,582 | 1,091 | **0,0%** | **0,0553** | **65,6%** (69,2%) | **89,8%** (94,3%) |
| **`abl_b_cond_type`** | ResNet-U-Net (`8,26M`) | Tipo (10) | `multigen` / Sí | 500 | 400 | 15,21 | 0,04829 | 125,38 ± 6,54 | 165,36 | 147,69 | 1,519 | 1,092 | **0,0%** | **0,0553** | **41,8%** (53,9%) | **70,6%** (71,7%) |
| **`abl_c_genv_noaug`** | ResNet-U-Net (`8,26M`) | — | `genv` / No | 500 | 350 | 4,25 | 0,05488 | 161,00 ± 4,69 | 204,76 | 176,07 | 2,612 | 1,050 | **0,0%** | 0,0399 | — | — |
| **`abl_d_t200`** | ResNet-U-Net (`8,26M`) | — | `multigen` / Sí | 200 | 350 | 16,08 | 0,04991 | 132,43 ± 5,62 | 167,31 | 153,29 | 1,597 | 1,101 | **0,0%** | 0,0468 | — | — |
| **`abl_d_t1000`** | ResNet-U-Net (`8,26M`) | — | `multigen` / Sí | 1000 | 350 | 16,82 | 0,03658* | 155,15 ± 6,84 | 179,19 | 166,15 | 1,525 | 0,992 | **0,0%** | 0,0405 | — | — |
| **`abl_d_sugimori`** | ResNet-U-Net (`8,26M`) | — | `sugimori` / Sí | 500 | 400 | 6,05 | 0,03534* | 190,21 ± 5,06 | 244,24 | 217,57 | 3,219 | 1,306 | **0,0%** | 0,0351 | — | — |

*\*Nota metodológica:* `Best Val MSE` no es comparable directamente entre distintos valores de $T$ (`abl_d_t1000` muestrea más pasos muy ruidosos donde predecir $\epsilon$ tiene menor error) ni entre dominios visuales distintos (`sugimori` tiene zonas más suaves). La comparación justa entre ablaciones se apoya en **KID**, **FID**, **VGG-16 Novelty** y **CAS**.

![Curvas de pérdida de entrenamiento y validación](results/figures/fig_01_loss_curves.png)
![Comparativa de métricas cuantitativas por ablación](results/figures/fig_15_ablation_metrics_bars.png)

---

## 4. Análisis Crítico por Ablación y Discusión Científica

### Ablación A — Plain U-Net vs. ResNet-U-Net (`fig_04`)
- **Hallazgo real y matizado:** `ResNet-U-Net` (`8,26M`) alcanza una pérdida MSE de validación ligeramente mejor (`0,04719` frente a `0,04733`), mayor diversidad perceptual intra-generación (`0,0514` vs `0,0488`) y un ratio de novedad más cercano a los datos reales (`1,556` vs `1,680`). Sin embargo, **`Plain U-Net` (`7,91M`) supera a `ResNet-U-Net` en FID (`131,92` vs `150,94`) y KID (`88,31` vs `111,88`)**.
- **Interpretación académica (gran valor para la Memoria):** En una U-Net relativamente poco profunda (4 escalas) que ya posee *skip connections* entre encoder y decoder, las proyecciones residuales `1×1 + BatchNorm2d` de cada `UNetBlock` añaden estadísticas de normalización adicionales que interactúan con el muestreo iterativo de 500 pasos, mientras que `Plain U-Net` produce texturas ligeramente más cohesionadas en `Inception-v3`. Reportar este compromiso honestamente demuestra rigor experimental frente a asumir sin medir que "más complejidad siempre gana".

![Comparativa visual Ablación A: Plain U-Net vs ResNet-U-Net](results/figures/fig_04_ablation_a_plain_vs_resnet.png)

### Ablación B — Condicionamiento `one-hot` por Color Corporal vs. Tipo Primario (`fig_05`–`fig_08`)
- **Efecto sobre calidad distribucional:** Inyectar la etiqueta `one-hot` de **Color Corporal** reduce tanto el `val_loss` (`0,04719 → 0,04633`) como el **FID** (`150,94 → 143,98`) y el **KID** (`111,88 → 99,32`), elevando además la diversidad intra-generación al máximo del estudio (`0,0553`). Conocer el color reduce la incertidumbre multimodal en el proceso inverso.
- **Desglose exacto de CAS por clase (`ResNet-18`, 50 muestras generadas/clase):**

| `abl_b_cond_color` (`CAS Top-1 = 65,6%`, `Top-3 = 89,8%`, `F1 = 0,639`) | Exactitud CAS | `abl_b_cond_type` (`CAS Top-1 = 41,8%`, `Top-3 = 70,6%`, `F1 = 0,389`) | Exactitud CAS |
| :--- | :---: | :--- | :---: |
| **`brown`** | **100,0%** | **`fire`** | **98,0%** |
| **`pink`** | **96,0%** | **`grass`** | **76,0%** |
| **`blue`** / **`green`** | **82,0%** / **82,0%** | **`poison`** / **`rock`** | **62,0%** / **62,0%** |
| **`red`** | **72,0%** | **`normal`** | **38,0%** |
| **`purple`** / **`gray`** | **64,0%** / **62,0%** | **`bug`** / **`water`** | **30,0%** / **24,0%** |
| **`white`** | **58,0%** | **`ground`** / **`electric`** | **14,0%** / **12,0%** |
| **`yellow`** / **`black`** | **30,0%** / **10,0%** | **`psychic`** | **2,0%** |

- **Lectura visual y matrices de confusión (`fig_05`–`fig_08`):**
  - En **`cond_color` (`fig_05`, `fig_07`)**, cada fila muestra siluetas limpias sobre blanco claramente teñidas de su color objetivo; los dos errores principales son semánticamente esperables: `black` (clase más escasa en `train`, solo `93` sprites) se confunde con tonos oscuros `blue` (`21/50`) y `gray` (`19/50`), y `yellow` se confunde con ocres/dorados de `brown` (`34/50`).
  - En **`cond_type` (`fig_06`, `fig_08`)**, el modelo domina los tipos con firma cromática y morfológica marcada (`fire 98%`, `grass 76%`, `poison 62%`, `rock 62%`), pero falla en tipos definidos por reglas de juego y gran heterogeneidad visual (`psychic 2%`, `electric 12%`, `ground 14%`). Aun así, alcanza el **98,5% del techo real de `ResNet-18` en Top-3** (`70,6%` vs `71,7%` sobre sprites reales de validación).

![Cuadrícula condicional por Color Corporal](results/figures/fig_05_cond_color_grid.png)
![Cuadrícula condicional por Tipo Primario](results/figures/fig_06_cond_type_grid.png)
![Matriz de confusión CAS Color](results/figures/fig_07_cas_confusion_color.png)
![Matriz de confusión CAS Tipo](results/figures/fig_08_cas_confusion_type.png)

### Ablación C — Escasez de Datos (`genv_noaug` vs. `multigen + aug`, `fig_13`)
- Reducir el entrenamiento a `575` sprites de Gen V sin augmentation dispara el `val_loss` (`0,04719 → 0,05488`), empeora el **FID** en `+53,82` puntos (`150,94 → 204,76`), empeora el **KID** en `+49,12` (`111,88 → 161,00`) y reduce la diversidad intra-generación (`0,0514 → 0,0399`). Visualmente (`fig_13`, `fig_14`), `genv_noaug` produce siluetas fragmentadas e incompletas, confirmando cuantitativamente el valor del pooling multigeración + Data Augmentation seguro visto en clase.

### Ablación D — Pasos de Difusión ($T = 200, 500, 1000$) y Dominio Sugimori (`fig_12`, `fig_13`)
- **Trade-off de $T$ bajo igual presupuesto de 350 épocas:**
  - **$T = 500$ (`FID 150,94`, `KID 111,88`)** obtiene el mejor equilibrio calidad/convergencia.
  - **$T = 200$ (`FID 167,31`, `KID 132,43`)** muestrea **2,5× más rápido** y alcanza el mismo ruido terminal gracias a `beta_end=0.05`, pero saltos de denoising más gruesos dejan ligero ruido residual.
  - **$T = 1000$ (`FID 179,19`, `KID 155,15`)** exige más pasos de gradiente por época para cubrir los 1.000 niveles de ruido, quedando ligeramente subentrenado a 350 épocas.
- **Sugimori (`64×64`, `678` imgs train, `fig_12`):** `FID = 244,24`, `KID = 190,21`, `Novelty Ratio = 3,219`. Las ilustraciones de Ken Sugimori presentan sombreado en acuarela sin contorno negro fuerte y gran variabilidad de postura con menos de 700 ejemplos, produciendo manchas borrosas a `64×64`. Esto justifica empíricamente por qué el pool de sprites *pixel art* multigeración es el dominio óptimo para entrenar un DDPM compacto desde cero.

---

## 5. Auditoría de No Memorización, Evolución Temporal y Análisis Honesto de Fallos

### Prueba Cuantitativa y Visual de Novedad (`fig_09`, `fig_10`)
- En **los 8 experimentos**, el porcentaje de sprites generados con distancia coseno `VGG-16` menor que el percentil 5 de especies reales no vistas (`val → train`, `p05 = 0,0182` en `multigen`) es exactamente **`0,0%`**.
- Para `abl_a_resnet_unet`, la distancia coseno media `gen → train` es `0,0402 ± 0,0076` (frente a `0,0258 ± 0,0055` para `val → train`, ratio `1,556`), y el RMSE píxel medio es `0,2737` (frente a `0,2531` en `val → train`, ratio `1,081`).
- En `fig_09_novelty_top3_nn_strip.png`, incluso la muestra más cercana de todo el banco (`#365`, `d_cos = 0,024`, `RMSE = 0,283`) muestra una criatura claramente distinta a su vecino más próximo (`Entei`), y lo mismo ocurre en todo el rango hasta `#148` (`d_cos = 0,074`).

![Auditoría de novedad perceptual Top-3 vecinos reales VGG-16](results/figures/fig_09_novelty_top3_nn_strip.png)
![Histograma de distancias perceptuales gen vs val](results/figures/fig_10_novelty_distance_hist.png)

### Dinámica del Entrenamiento, Trayectoria Inversa y Muestras No Curadas
- **Progresión por épocas (`fig_02`):** de manchas amorfas en época `1` a siluetas centradas con coloración definida a partir de época `150` y contornos nítidos en época `350`.
- **Trayectoria inversa (`fig_03`):** ilustra fielmente $x_{499} \sim \mathcal{N}(0, I) \to x_0$: en pasos altos ($t \in [499, 250]$) emerge la silueta y paleta global; en pasos bajos ($t \in [100, 0]$) las *skip connections* de la U-Net perfilan los contornos negros y detalles finos.
- **Honestidad visual (`fig_11`, `fig_12`, `fig_13`, `fig_14`):** la hoja aleatoria no curada `8×8` (`fig_11`) muestra gran diversidad de paletas y siluetas con aspecto coherente de sprite sobre fondo blanco, junto con limitaciones reales documentadas en `fig_14`: fusión anatómica ocasional y asimetría de extremidades/ojos (consecuencia directa de usar una U-Net 100% convolucional sin *self-attention* global ni *Classifier-Free Guidance*, priorizando fidelidad estricta al temario).

| Progreso y Proceso Inverso | Muestras No Curadas y Fallos |
| :--- | :--- |
| ![Progreso por épocas](results/figures/fig_02_epoch_progression.png) | ![Hoja aleatoria no curada 8x8 ResNet](results/figures/fig_11_uncurated_8x8_resnet.png) |
| ![Trayectoria inversa denoising](results/figures/fig_03_denoising_trajectory.png) | ![Hoja aleatoria Sugimori 8x8](results/figures/fig_12_uncurated_8x8_sugimori.png) |
| ![Muestras Ablaciones C y D](results/figures/fig_13_ablation_c_d_samples.png) | ![Galería honesta de modos de fallo](results/figures/fig_14_failure_modes.png) |

---

## 6. Guion de Presentación Oral Listo para Defensa (Con Cifras y Figuras Reales)

*(Tiempo estricto: **4:00 por persona** — ensayar a `3:45` — más **5:00 de Q&A**).*

### Opción A — Equipo de 3 Integrantes (12 min, 13 diapositivas)
- **Integrante 1 (0:00–4:00, D1–D4) — Problema, Marco Teórico y Dataset:**
  - **D1:** Título, objetivo y cumplimiento (DDPM 2020 ≤ 7 años, Veekun oficial, 0 código Pokémon).
  - **D2:** Comparativa de modelos de clase: por qué DDPM vence a DCGAN (fuera de fecha), StyleGAN2 (colapsa sin ADA fuera de temario) y Transfer Learning de 3 modelos (fuga LAION-5B + LoRA fuera de temario).
  - **D3:** EDA Veekun (`eda_02`, `eda_03`, `eda_04`): `2.780` sprites `multigen`, `370` duplicados eliminados, anomalía real `flying n=1 (Tornadus)` y `fairy n=8`.
  - **D4:** Preprocesamiento (`eda_01`, `eda_05`): recorte alfa previo a composición sobre blanco, split `species_id` (`0` solapamiento) y augmentation sin `ColorJitter`.
- **Integrante 2 (4:00–8:00, D5–D8) — Arquitectura DDPM, Código y Hallazgo `BatchNorm2d`:**
  - **D5:** Ecuaciones *forward* $q(x_t|x_0)$ y *reverse* $p_\theta(x_{t-1}|x_t)$ + trayectoria real `fig_03_denoising_trajectory.png`.
  - **D6:** `UNetDDPM` (`64→128→256→512`, `7,91M` / `8,26M`): 100% teoría de clase (`Conv2d`, `BatchNorm2d`, `ReLU`, `Dropout2d`, skip connections U-Net + ResNet, `one-hot` cGAN).
  - **D7:** Validación `sanity_64` (`fig_00`, `loss=0,01246`, Bulbasaur/Charmander) + **hallazgo `BatchNorm2d`** (`2.374 % 64 = 6` → `recalibrate_batchnorm()` sin salir del temario).
  - **D8:** Entrenamiento RTX 5080 (`112,6 min` / 8 ablaciones, `num_workers=0`) + curvas `fig_01_loss_curves.png` y progresión `fig_02_epoch_progression.png`.
- **Integrante 3 (8:00–12:00, D9–D13) — Evaluación, Ablaciones, Novedad y Conclusiones:**
  - **D9:** Protocolo sin librerías externas: `KID` (insesgado) + `FID` (`Inception-v3`), `VGG-16` NN y `CAS` (`ResNet-18` Transfer Learning).
  - **D10:** Tabla y barras de Ablaciones A–D (`fig_15`, `fig_04`, `fig_13`): Plain vs ResNet (`FID 131,92` vs `150,94`), Multigen+Aug (`-26,3% FID`), `T=500` óptimo, Pixel Art vs Sugimori (`244,24`).
  - **D11:** Control condicional `one-hot` (`fig_05`–`fig_08`): Color **`65,6% Top-1 / 89,8% Top-3`** (94,8% del techo real) y Tipo **`41,8% Top-1 / 70,6% Top-3`** (`fire 98%`, `grass 76%`).
  - **D12:** Auditoría de novedad (`fig_09`, `fig_10`: **`0,0%` memorización**) + hoja no curada `fig_11` y modos de fallo honestos `fig_14`.
  - **D13:** Conclusiones, limitaciones y trabajo futuro (atención tipo ViT en bottleneck, mayor presupuesto de épocas).

### Opción B — Equipo de 4 Integrantes (16 min, 16 diapositivas)
- **Integrante 1 (0:00–4:00, D1–D4):** Problema, cumplimiento, comparativa de modelos generativos de clase y justificación de DDPM.
- **Integrante 2 (4:00–8:00, D5–D8):** Veekun EDA (`eda_01`–`eda_05`), corrección RGBA `getbbox()`, deduplicación, Tornadus y split por `species_id`.
- **Integrante 3 (8:00–12:00, D9–D12):** Matemáticas DDPM (`fig_03`), `UNetDDPM` + `one-hot`, `sanity_64` (`fig_00`), hallazgo `recalibrate_batchnorm()` y curvas (`fig_01`, `fig_02`).
- **Integrante 4 (12:00–16:00, D13–D16):** Evaluación (`KID`/`FID`/`VGG-NN`/`CAS`), resultados Ablaciones A–D (`fig_04`–`fig_08`, `fig_13`, `fig_15`), prueba de 0% memorización (`fig_09`–`fig_11`), fallos (`fig_14`) y conclusiones.
