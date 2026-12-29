# Licencias de Código de Terceros y Referencias Bibliográficas — Práctica 3

> **Declaración de cumplimiento (Visión por Computador, curso 2026–2027):**
> 1. **Cero código procedente de proyectos de Pokémon/Pokédex:** Ningún módulo, función ni cuaderno de esta práctica toma código de repositorios, notebooks o tutoriales entrenados sobre datasets de Pokémon o Pokédex.
> 2. **Transparencia sobre código de terceros:** Todo el código de terceros consultado y adaptado corresponde exclusivamente a implementaciones abiertas y académicas de DDPM en PyTorch entrenadas sobre datasets estándar ajenos a Pokémon (Fashion-MNIST, MNIST, CelebA, CIFAR-10) y a los cuadernos docentes de la asignatura (`tema4/`), convenientemente citados con sus URLs oficiales y licencias.
> 3. **Fidelidad estricta al temario de clase:** Se han eliminado todos los componentes ajenos a las 4 presentaciones del temario (`GroupNorm`, `SiLU`, `ConvNeXt`, `WeightStandardizedConv2d`, `LinearAttention`, `FlashAttention`, `DDIM`, `EMA`, schedule coseno, `AdamW` y `Classifier-Free Guidance`). La arquitectura final emplea únicamente `Conv2d` (3×3), `BatchNorm2d`, `ReLU`, `Dropout2d`, `MaxPool2d`, `ConvTranspose2d`, conexiones residuales ResNet, skip connections de U-Net, condicionamiento `one-hot` estilo cGAN y `optim.Adam`.

---

## 1. Repositorios de Terceros Consultados y Adaptados (DDPM en PyTorch)

| Referencia | URL Oficial | Licencia | Dataset Original | Archivos Propios Influenciados | Qué se adaptó y qué se construyó para Práctica 3 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **The Annotated Diffusion Model** (Niels Rogge & Kashif Rasul, Hugging Face, 2022) | `https://huggingface.co/blog/annotated-diffusion`<br>`https://github.com/huggingface/notebooks/blob/main/examples/annotated_diffusion.ipynb` | Apache-2.0 / MIT | **Fashion-MNIST** | `practica3/src/unet.py`<br>`practica3/src/diffusion.py` | **Adaptado:** patrón de `SinusoidalTimeEmbedding`, extracción indexada `_extract` y bucle `q_sample`/`p_sample`.<br>**Modificado/Propio:** U-Net pura con `BatchNorm2d` + `ReLU` + `Dropout2d`, interruptor `use_resnet` (Ablación A), condicionamiento `one-hot` cGAN, eliminación total de `GroupNorm`/`SiLU`/`ConvNeXt`/`LinearAttention`. |
| **`labmlai/annotated_deep_learning_paper_implementations`** (`labml_nn/diffusion/ddpm`, Varuna Jayasiri & Nipun Wijerathne) | `https://github.com/labmlai/annotated_deep_learning_paper_implementations/tree/master/labml_nn/diffusion/ddpm` | **MIT** | **MNIST / CelebA** | `practica3/src/diffusion.py` | **Adaptado:** formulación de varianza posterior $\tilde{\beta}_t$ y estructuración modular de la clase `DDPM`.<br>**Propio:** muestreo determinista por `torch.Generator`, preservación de `model.training`, propiedad `device`, captura de trayectorias de denoising y soporte condicional `y`. |
| **`lucidrains/denoising-diffusion-pytorch`** (Phil Wang) | `https://github.com/lucidrains/denoising-diffusion-pytorch` | **MIT** | Agnóstico de dataset (CIFAR-10 / CelebA / carpetas genéricas) | `practica3/src/unet.py`<br>`practica3/src/diffusion.py` | **Consultado:** referencia de registro de buffers de varianza lineal (`register_buffer`) y proyección de embeddings temporales.<br>**Propio:** diseño compacto de ~8,26M parámetros ajustado a 64×64 sin `EMA`, `DDIM` ni atención. |
| **Cuadernos docentes de Visión por Computador** (Prof. Silvia Martín Suazo) | `tema4/04_01`–`04_05` y `tema3/03_05` (repositorio de la asignatura) | Uso docente interno | MNIST, Oxford-IIIT Pet | `practica3/src/train.py`<br>`practica3/src/eval_metrics.py`<br>`practica3/practica3_pokemon_ddpm.ipynb` | **Adaptado:** estilo de bucles PyTorch con `optim.Adam(lr=2e-4)`, Transfer Learning en dos fases con `resnet18` (`04_05`), gráficas `matplotlib`/`seaborn`. |

---

## 2. Bibliotecas Científicas Estándar Utilizadas (Entorno `.venv`)

| Biblioteca | Licencia | Uso en Práctica 3 |
| :--- | :--- | :--- |
| **PyTorch & TorchVision** (`torch`, `torchvision`) | BSD-3-Clause | Entrenamiento DDPM/U-Net, Data Augmentation en GPU y backbones preentrenados `inception_v3` (FID/KID), `vgg16` (novedad perceptual NN) y `resnet18` (CAS). |
| **NumPy / SciPy / Pandas / Scikit-learn** | BSD-3-Clause | Procesamiento tabular de CSVs de Veekun, `scipy.linalg.sqrtm` para FID, split estratificado por especie (`species_id`) y métricas de clasificación. |
| **Pillow (PIL)** | MIT-CMU | Carga RGBA, recorte por canal alfa (`getchannel("A").getbbox()`), composición sobre fondo blanco y redimensionado `LANCZOS`. |
| **Matplotlib / Seaborn** | PSF / BSD-3-Clause | Gráficas de EDA, curvas de entrenamiento, cuadrículas generadas, auditoría NN y matrices de confusión. |

---

## 3. Dataset Oficial

| Recurso | URL Oficial | Licencia / Términos | Uso |
| :--- | :--- | :--- | :--- |
| **Veekun Pokédex Downloads** (`generation-3.tar.gz`, `generation-4.tar.gz`, `generation-5.tar.gz`, `pokemon-sugimori.tar.gz`) | `https://veekun.com/dex/downloads`<br>`https://veekun.com/static/pokedex/downloads/` | Uso académico/investigación (activos originales © Nintendo / Creatures Inc. / GAME FREAK inc.) | Conjunto oficial de imágenes exigido por el enunciado de Práctica 3. |
| **Veekun Pokédex CSVs** (`pokemon.csv`, `pokemon_types.csv`, `types.csv`, `pokemon_species.csv`, `pokemon_colors.csv`) | `https://github.com/veekun/pokedex` (`pokedex/data/csv/`) | MIT (código y esquema de datos) | Etiquetas relacionales oficiales por `pokemon_id` y `species_id`. |

---

## 4. Referencias Bibliográficas (BibTeX)

```bibtex
@inproceedings{ho2020denoising,
  title     = {Denoising Diffusion Probabilistic Models},
  author    = {Ho, Jonathan and Jain, Ajay and Abbeel, Pieter},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {33},
  pages     = {6840--6851},
  year      = {2020}
}

@inproceedings{ronneberger2015unet,
  title     = {U-Net: Convolutional Networks for Biomedical Image Segmentation},
  author    = {Ronneberger, Olaf and Fischer, Philipp and Brox, Thomas},
  booktitle = {Medical Image Computing and Computer-Assisted Intervention (MICCAI)},
  pages     = {234--241},
  year      = {2015}
}

@inproceedings{he2016resnet,
  title     = {Deep Residual Learning for Image Recognition},
  author    = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {770--778},
  year      = {2016}
}

@inproceedings{simonyan2015vgg,
  title     = {Very Deep Convolutional Networks for Large-Scale Image Recognition},
  author    = {Simonyan, Karen and Zisserman, Andrew},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2015}
}

@inproceedings{szegedy2016inceptionv3,
  title     = {Rethinking the Inception Architecture for Computer Vision},
  author    = {Szegedy, Christian and Vanhoucke, Vincent and Ioffe, Sergey and Shlens, Jon and Wojna, Zbigniew},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {2818--2826},
  year      = {2016}
}

@article{mirza2014cgan,
  title   = {Conditional Generative Adversarial Nets},
  author  = {Mirza, Mehdi and Osindero, Simon},
  journal = {arXiv preprint arXiv:1411.1784},
  year    = {2014}
}

@inproceedings{karras2020stylegan2,
  title     = {Analyzing and Improving the Image Quality of StyleGAN},
  author    = {Karras, Tero and Laine, Samuli and Aittala, Miika and Hellsten, Janne and Lehtinen, Jaakko and Aila, Timo},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {8110--8119},
  year      = {2020}
}

@inproceedings{heusel2017fid,
  title     = {GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium},
  author    = {Heusel, Martin and Ramsauer, Hubert and Unterthiner, Thomas and Nessler, Bernhard and Hochreiter, Sepp},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {30},
  year      = {2017}
}

@inproceedings{binkowski2018kid,
  title     = {Demystifying MMD GANs},
  author    = {Bi{\'n}kowski, Miko{\l}aj and Sutherland, Danica J. and Arbel, Michael and Gretton, Arthur},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2018}
}

@misc{rogge2022annotated,
  title        = {The Annotated Diffusion Model},
  author       = {Rogge, Niels and Rasul, Kashif},
  howpublished = {Hugging Face Blog, \url{https://huggingface.co/blog/annotated-diffusion}},
  year         = {2022}
}

@misc{labml2020ddpm,
  title        = {labml.ai Annotated Paper Implementations: Denoising Diffusion Probabilistic Models (DDPM)},
  author       = {Jayasiri, Varuna and Wijerathne, Nipun},
  howpublished = {\url{https://github.com/labmlai/annotated_deep_learning_paper_implementations}},
  year         = {2020}
}

@misc{wang2020ddpm,
  title        = {denoising-diffusion-pytorch},
  author       = {Wang, Phil},
  howpublished = {\url{https://github.com/lucidrains/denoising-diffusion-pytorch}},
  year         = {2020}
}
```
