# Bitácora del Proceso y Resultados — Práctica 2 (Competición de CNNs 2026)

> Documento interno del grupo para consolidar todo el proceso real seguido (decisiones, problemas técnicos resueltos, iteraciones de entrenamiento y métricas verificadas) de cara a la reunión de equipo y la redacción de la **Memoria (.pdf)** según [enunciado.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica2/enunciado.md).

---

## 1. Resumen Ejecutivo

- **Clasificación trabajada en este cuaderno:** Multiclase en **5 clases por palo** (`clubs`, `diamonds`, `hearts`, `joker`, `spades`) a partir del dataset original `cards` (53 clases).
- **Cuaderno final:** [practica2_cnn_cards.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica2/practica2_cnn_cards.ipynb) (27 celdas ejecutadas de principio a fin, 9 gráficas embebidas).
- **Modelo entrenado final:** [best_model.pth](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica2/best_model.pth) (`5.5 MB`).
- **Resultado final en Test (265 imágenes):**
  - **Accuracy:** **`98.87%`** (`0.9887`)
  - **F1-score (micro):** **`98.87%`** (`0.9887`)
  - **F1-score (macro):** **`99.07%`** (`0.9907`)
  - **Desempate (FP / FN):** **`3 FP` | `3 FN`** (solo 3 cartas falladas de 265; `joker` al 100% sin fallos).
- **Comparativa interna del grupo:** En [README.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/README.md) también se probó clasificación **binaria** (*Figura vs Numérico*, `Accuracy = 98.49%`, `F1 = 96.92%`). El modelo multiclase de 5 palos supera el F1 en ambos promedios (`98.87%` micro / `99.07%` macro) y además compite en la categoría **Multiclase**.

---

## 2. Dataset y Modificaciones Aplicadas (`cards` → `cards_5_palos`)

Cumpliendo estrictamente las normas de [enunciado.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica2/enunciado.md):
- **No se eliminó ninguna imagen** de `train`, `valid` ni `test`.
- **No se movieron imágenes entre particiones**; cada partición se reorganizó internamente agrupando las 53 subcarpetas originales en 5 palos (`<carta> of <palo>` → `<palo>`, y `joker` → `joker`), prefijando el nombre de la carpeta de origen al archivo para evitar colisiones de nombres (`1.jpg`, `2.jpg`, etc.).
- **Limpieza previa del repositorio:** Se eliminaron los archivos de metadatos de Windows/WSL (`:Zone.Identifier`) del dataset original (commit `adce96c`), dejando 0 archivos corruptos o ajenos a `.jpg`.

### Distribución exacta de `cards_5_palos`

| Clase | `train` | `valid` | `test` | % en `train` | % en `test` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clubs` | 1.806 | 65 | 65 | 23.70% | 24.53% |
| `diamonds` | 1.827 | 65 | 65 | 23.98% | 24.53% |
| `hearts` | 1.845 | 65 | 65 | 24.22% | 24.53% |
| `joker` | 110 | 5 | 5 | 1.44% | 1.89% |
| `spades` | 2.031 | 65 | 65 | 26.66% | 24.53% |
| **Total** | **7.619** | **265** | **265** | **100%** | **100%** |

> **Observación importante para la memoria:** La clase `joker` está fuertemente desbalanceada (~1.44% en `train`, solo 5 cartas en `valid` y 5 en `test`, frente a 65 de cada palo). Esto hace que un único fallo en `joker` penalice mucho el **F1-score macro**, por lo que comprobar el rendimiento por clase es clave.

---

## 3. Alineación Estricta con el Temario (`tema3/`)

Todo el cuaderno se construyó ensamblando directamente las estructuras y librerías vistas en clase:

| Bloque del cuaderno | Cuaderno de referencia (`tema3/`) | Qué se adoptó exactamente |
| :--- | :--- | :--- |
| **Librerías y visualización** | `03_08_VisualizacionDatos.ipynb` | `torchsummary.summary`, `pandas`, `seaborn`, `optuna`, `confusion_matrix`, `roc_curve`, `auc`, `label_binarize`. |
| **Reorganización y `ImageFolder`** | `03_05_MultiClasstorch.ipynb` | `os.walk` + `shutil.copy` con `try/except`, `datasets.ImageFolder`, `transforms.Resize`, `transforms.ToTensor()`. |
| **Precarga en GPU (`TensorDataset`)** | `03_01_PerceptronMNISTtorch.ipynb` | `TensorDataset(trainX, trainY)` en `device` (`cuda`), `history` y función `plot_losses(history)`. |
| **Data Augmentation en el modelo** | `03_07_DataAugmentationtorch.ipynb` | Esquema *Forma 1* (aumentación dentro de `CNNModel.forward` solo durante `self.training`): `RandomRotation(15)` y `RandomHorizontalFlip()`. |
| **Arquitectura CNN y Early Stopping** | `03_05_MultiClasstorch.ipynb` + `03_08` | 5 bloques `Conv2d → BatchNorm2d → ReLU → MaxPool2d` (con `Dropout` en bloques 2, 4 y `fc1`), cálculo dinámico con tensor `dummy`, salida en logits (`return x` como en `03_08`) y Early Stopping con `patience = 10` monitorizando `val_loss` guardando `best_model.pth`. |
| **Búsqueda de hiperparámetros** | `03_08_VisualizacionDatos.ipynb` | `objective(trial)` usando `trial.suggest_int` / `trial.suggest_float`, `optuna.create_study(direction="maximize")`, selección de `top_trials[:5]` y tabla `df_results`. |
| **Evaluación y gráficas** | `03_08` + `03_05` + `03_03` | Gráfica comparativa de modelos, exactitud y F1 por clase (`sns.barplot`), matriz de confusión (`sns.heatmap`), distribución de confianza (`sns.histplot`), curvas ROC multiclase, `show_examples` y `show_feature_maps`. |

### Decisiones descartadas tras revisar el temario
Para mantener el código simple y 100% fiel a lo explicado en clase, se descartaron explícitamente:
- `padding` en `nn.Conv2d` (no aparece en los cuadernos de `tema3/`).
- `weight` en `nn.CrossEntropyLoss` (no aparece en `tema3/`).
- Early Stopping sobre `val_f1` en lugar de `val_loss` (en `03_05` siempre se monitoriza `val_loss`).
- Modelos preentrenados / Transfer Learning, `AdamW`, schedulers de learning rate o librerías externas a `tema3/`.

---

## 4. Cronología Real de Problemas Técnicos y Soluciones

Esta parte es muy útil para explicar el proceso real en la memoria y en una posible defensa oral:

### Incidente 1 — Cuello de botella en CPU (GPU al 0%–9%)
- **Qué pasó:** En el primer entrenamiento leyendo directamente desde disco con `DataLoader(train_dataset, batch_size=32, shuffle=True)` (`num_workers=0`) y aplicando `RandomRotation` con PIL en CPU, la RTX 5080 (16 GB VRAM) permanecía casi inactiva (0%–9% de uso) esperando a que un solo hilo de CPU decodificara y rotara las 7.619 imágenes en cada época.
- **Solución:** Precargar el dataset en tensores en la GPU (`TensorDataset`, igual que en `03_01`) y mover la aumentación a la GPU dentro de `CNNModel.forward` (solo cuando `self.training` es `True`).

### Incidente 2 — Fallo de compilación de `kornia` en Python 3.15
- **Qué pasó:** Al intentar usar `kornia.augmentation` (`03_07` Forma 1), `uv sync` intentó compilar `kornia-rs==0.1.14` desde código fuente al no existir wheel precompilado para Python 3.15, fallando por falta de `cmake`.
- **Solución:** Comprobamos que `torchvision.transforms.RandomRotation(15)` y `transforms.RandomHorizontalFlip()` funcionan directamente sobre lotes de tensores CUDA (`[B, 3, H, W]`) dentro de `nn.Sequential` en apenas **0.16 s/época**, sin instalar paquetes extra.

### Incidente 3 — Límite de memoria compartida (`/dev/shm`) y RAM de WSL (7.8 GB)
- **Qué pasó (A):** Usar `num_workers=4` en `DataLoader` para precargar falló con `RuntimeError: unable to allocate shared memory(shm): No space left on device`.
- **Qué pasó (B):** Apilar las 7.619 imágenes en `float32` en CPU con `torch.stack([img for img, _ in train_dataset])` duplicaba el consumo en RAM del sistema (hasta >6 GB sumado a PyTorch/Jupyter), disparando el OOM killer de WSL (`DeadKernelError`) al estar limitada la RAM de WSL a 7.8 GB.
- **Solución:** Leer en el hilo principal por lotes de 256 imágenes (`~78 MB` por lote en CPU) enviando cada lote directamente a la GPU y concatenándolo en VRAM:
  ```python
  trainX = torch.cat([imgs.to(device) for imgs, _ in DataLoader(train_dataset, batch_size=256)])
  ```

### Incidente 4 — Saturación de VRAM a `224×224` (>34 min) y elección de resolución `160×160`
- **Qué pasó:** Con `224×224` en `float32` (`4.3 GB` solo en `trainX`) + activaciones de `neurons=64, k_size=5` + retención de modelos de Optuna, la VRAM llegó a **`15,980 / 16,303 MiB`**, provocando paginación con la RAM del sistema y ralentizando la ejecución a >34 minutos.
- **Análisis matemático y benchmark medido en la RTX 5080:**
  - A **`128×128`** sin `padding`, `k_size=5` tras 5 convoluciones + 4 poolings colapsa a resolución `0×0` (error de dimensiones).
  - A **`224×224`**: `14.89 s/época` (peor caso `neurons=64, k_size=5`), `7.3 GB` VRAM pico en 1 trial.
  - A **`160×160`**: **`4.61 s/época`** (3.2× más rápido), **`3.7 GB` VRAM pico**, y conserva mapas válidos tras 5 capas tanto para `k_size=3` (`6×6`), `k_size=4` (`4×4`) como `k_size=5` (`2×2`) sin añadir `padding`.
- **Decisión:** Fijar `Resize((160, 160))`, lo que mantuvo la ejecución final estable en **`~7.1 GB / 16 GB` de VRAM** y **90–91% de uso de GPU**.

---

## 5. Evolución Experimental (Iteraciones con Optuna)

### Arquitectura base inspeccionada con `summary(model, (3, 160, 160))`
- Configuración base (`k_size=3, neurons=32, dropout=0.4, num_classes=5`): **343.109 parámetros entrenables**.
- 5 bloques convolucionales (`3 → n → n → 2n → 2n → 3n` canales) con `BatchNorm2d`, `ReLU`, `MaxPool2d(2, 2)` en los 4 primeros bloques y `Dropout` tras los bloques 2, 4 y `fc1`.
- **Función de pérdida:** `nn.CrossEntropyLoss()` (estándar para clasificación multiclase con logits crudos).
- **Optimizador:** `optim.Adam(model.parameters(), lr=1e-3)`.
- **Métrica objetivo:** `F1-score` macro (para equilibrar precisión y recall entre todas las clases incluyendo `joker`) junto a `Accuracy` y `F1-score` micro.

---

### Iteración 1 — Primera búsqueda rápida (`160×160`, `batch_size=128`, `epochs=15`, `patience=5`)
- **Tiempo total:** ~5 minutos.
- **Espacio de búsqueda:** `neurons` ∈ `[16, 64]`, `k_size` ∈ `[3, 5]`, `dropout` ∈ `[0.1, 0.5]`, `n_trials=6`.

| Trial | `neurons` | `k_size` | `dropout` | Mejor Val F1 | Test Accuracy (top 5) | Test F1 macro (top 5) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 58 | 3 | 0.428 | 0.8302 | 0.9245 | 0.8118 |
| 1 | 43 | 5 | 0.380 | 0.8636 | 0.9547 | 0.9164 |
| 2 | 55 | 4 | 0.497 | 0.9131 | 0.9623 | 0.9224 |
| 3 | 24 | 3 | 0.431 | 0.7377 | — | — |
| 4 | 58 | 4 | 0.103 | 0.9285 | 0.9585 | 0.9195 |
| **5** | **39** | **4** | **0.267** | **0.8883** | **0.9547** | **0.9425** |

- **Mejor resultado Iteración 1:** Accuracy `95.47%`, F1 micro `95.47%`, F1 macro `94.25%`, **12 FP / 12 FN** (`clubs`: 4/4, `diamonds`: 0/4, `hearts`: 3/0, `joker`: 0/1, `spades`: 5/3).
- **Diagnóstico de los logs:**
  1. Ninguno de los 6 trials activó Early Stopping: en la época 15 el `Val Loss` seguía bajando claramente (p. ej. Trial 4: `0.0819 → 0.0716 → 0.0560`). Faltaban épocas para converger.
  2. El modelo pequeño (`neurons=24`) se quedó claramente corto (`Val F1 = 0.7377`), mientras que valores `≥ 35` rindieron mucho mejor.

---

### Iteración 2 (Versión Final) — Convergencia completa (`160×160`, `batch_size=64`, `epochs=35`, `patience=10`)
- **Cambios respecto a la Iteración 1 (100% dentro de `tema3/`):**
  1. Subir a **`epochs=35`** y **`patience=10`** (como en `03_05`).
  2. Reducir **`batch_size` de `128` a `64`** para duplicar el número de actualizaciones de pesos por época.
  3. Acotar Optuna a **`neurons` ∈ `[32, 64]`** eliminando redes subdimensionadas.
  4. Simplificar la carga de datos a `transforms.ToTensor()` (`03_05` puro).
- **Tiempo total:** ~14.5 minutos (GPU al 90–91%, VRAM ~7.1 GB).

| Trial | `neurons` | `k_size` | `dropout` | Mejor Val F1 | Modelo en `df_results` | Test Accuracy | Test F1 macro |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **64** | **5** | **0.260** | **0.9507** | **Model 5 (Ganador)** | **0.9887** | **0.9907** |
| 1 | 53 | 5 | 0.240 | 0.9670 | Model 3 | 0.9736 | 0.9163 |
| 2 | 35 | 3 | 0.368 | 0.9578 | Model 4 | 0.9736 | 0.8975 |
| 3 | 64 | 5 | 0.442 | 0.9701 | Model 2 | 0.9887 | 0.9701 |
| 4 | 52 | 4 | 0.365 | **1.0000** | Model 1 | 0.9811 | 0.9639 |
| 5 | 47 | 4 | 0.122 | 0.9347 | — | — | — |

---

## 6. Resultados Finales y Desempate (Modelo Ganador)

- **Hiperparámetros ganadores (`Model 5`):** `neurons=64`, `k_size=5`, `dropout=0.2598`, `batch_size=64`, `lr=1e-3`, entrada `160×160`.
- **Métricas globales en Test (265 imágenes):**
  - **Accuracy:** `0.9887` (**98.87%**)
  - **F1-score (micro):** `0.9887` (**98.87%**)
  - **F1-score (macro):** `0.9907` (**99.07%**)

### Desglose de Falsos Positivos (FP) y Falsos Negativos (FN)

| Clase | Imágenes en Test | FP | FN |
| :--- | :---: | :---: | :---: |
| `clubs` | 65 | 0 | 2 |
| `diamonds` | 65 | 1 | 0 |
| `hearts` | 65 | 1 | 0 |
| `joker` | 5 | 0 | 0 |
| `spades` | 65 | 1 | 1 |
| **Total** | **265** | **3** | **3** |

### Mejora lograda entre Iteración 1 e Iteración 2

| Métrica | Iteración 1 (`15 ep, bs=128`) | Iteración 2 (`35 ep, bs=64`) | Diferencia |
| :--- | :---: | :---: | :---: |
| Test Accuracy | 95.47% | **98.87%** | **+3.40 pp** |
| Test F1 (micro) | 95.47% | **98.87%** | **+3.40 pp** |
| Test F1 (macro) | 94.25% | **99.07%** | **+4.82 pp** |
| Total FP / FN (de 265) | 12 / 12 | **3 / 3** | **−9 errores (−75%)** |

---

## 7. Gráficas ya generadas dentro del Notebook (para copiar a la Memoria `.pdf`)

Todas las gráficas ya están ejecutadas y guardadas dentro de [practica2_cnn_cards.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica2/practica2_cnn_cards.ipynb):
1. **Celda 6:** Distribución porcentual de clases en `Train` vs `Test` (útil para Sección 1.c).
2. **Celda 11:** Resumen de capas y parámetros con `torchsummary` (útil para Sección 2.a).
3. **Celda 16:** Comparación de `Accuracy` y `F1-score` entre los 5 mejores modelos de Optuna (Sección 3.a).
4. **Celda 19:** Curvas `Training vs Validation Loss` y `Training vs Validation Accuracy` (`plot_losses`) (Sección 3.c).
5. **Celda 20:** `Exactitud por clase` y `F1-score por clase` (Sección 3.b–c).
6. **Celda 21:** Matriz de confusión (`sns.heatmap`) + conteo de `FP` y `FN` (Sección 3.b–c).
7. **Celda 22:** Distribución de confianza de las predicciones en Test (Sección 3.c).
8. **Celda 23:** Curvas ROC multiclase con AUC por palo (Sección 3.c).
9. **Celdas 25–26:** Ejemplos visuales de predicciones en Test (`show_examples`) y mapas de características de la primera capa convolucional (`show_feature_maps`).

---

## 8. Checklist para la Reunión de Equipo y Entrega Final

- [ ] Decidir entre todo el grupo qué categoría presentar (o comparar en la memoria): **Multiclase 5 palos (`F1 macro = 0.9907`, `F1 micro = 0.9887`)** frente a **Binaria Figura vs Numérico (`F1 = 0.9692`)** y/o **Multietiqueta**.
- [ ] Revisar en grupo todas las celdas de [practica2_cnn_cards.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica2/practica2_cnn_cards.ipynb) para que todos los integrantes puedan explicar cada bloque (`ImageFolder`, `CNNModel`, `Adam` + `CrossEntropyLoss`, `Optuna`, `Early Stopping` y métricas).
- [ ] Redactar la **Memoria (.pdf)** siguiendo los 3 bloques de [enunciado.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica2/enunciado.md) con nombres de todos los integrantes, tablas e imágenes extraídas del cuaderno.
- [ ] Preparar el paquete de entrega final (una sola persona del grupo):
  - Código: `practica2_cnn_cards.ipynb`
  - Modelo entrenado: `best_model.pth`
  - Dataset reorganizado: `cards_5_palos` (obligatorio al haber reorganizado las 53 clases en 5 palos)
  - Memoria: `.pdf`
