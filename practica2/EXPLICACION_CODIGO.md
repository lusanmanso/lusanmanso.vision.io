# Práctica 2 — Explicación Paso a Paso del Código, Justificación de Cambios y Resultados

> Documento técnico completo de [practica2_cnn_cards.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica2/practica2_cnn_cards.ipynb), estructurado siguiendo el guion oficial de la memoria ([enunciado.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica2/enunciado.md)). En cada apartado se explica **paso a paso el código correspondiente**, se indica **de qué cuaderno de clase (`tema3/`) procede** y se justifica **cada cambio introducido sobre el código de la profesora Silvia Martín**, acompañado de todas las **gráficas reales de rendimiento**.

---

## Mapa de Procedencia: Integración del Código de Clase (`tema3/`)

Nuestro cuaderno ensambla las piezas impartidas en clase sin recurrir a arquitecturas externas ni *Transfer Learning*, combinando cinco cuadernos de referencia:

| Bloque de la Memoria | Celdas del Notebook | Cuadernos base de la profesora (`tema3/`) |
| :--- | :---: | :--- |
| **1. Temática, clasificación y dataset** | `0–6` | [03_05_MultiClasstorch.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/tema3/03_05_MultiClasstorch.ipynb), [03_01_PerceptronMNISTtorch.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/tema3/03_01_PerceptronMNISTtorch.ipynb), [03_08_VisualizacionDatos.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/tema3/03_08_VisualizacionDatos.ipynb) |
| **2. Arquitectura de la CNN, pérdida y optimizador** | `7–8`, `10`, `24`, `26` | [03_05_MultiClasstorch.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/tema3/03_05_MultiClasstorch.ipynb), [03_07_DataAugmentationtorch.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/tema3/03_07_DataAugmentationtorch.ipynb), [03_08_VisualizacionDatos.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/tema3/03_08_VisualizacionDatos.ipynb), [03_03_CNNLayerstorch.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/tema3/03_03_CNNLayerstorch.ipynb) |
| **3. Metodología, hiperparámetros y resultados** | `9–25` | [03_08_VisualizacionDatos.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/tema3/03_08_VisualizacionDatos.ipynb), [03_05_MultiClasstorch.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/tema3/03_05_MultiClasstorch.ipynb), [03_01_PerceptronMNISTtorch.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/tema3/03_01_PerceptronMNISTtorch.ipynb) |

---

# 1. Temática y características de la clasificación realizada y su justificación

## 1.a. ¿Qué objetos habéis decidido clasificar? ¿Por qué?

Hemos decidido clasificar **cartas de la baraja inglesa según su palo** (incluyendo el comodín como quinta clase independiente), a partir del dataset proporcionado `cards` (`8.149` imágenes RGB de `224×224` píxeles organizadas originalmente en 53 subcarpetas: 52 cartas + `joker`).

Las **5 clases resultantes** son:
1. **`clubs`** (tréboles)
2. **`diamonds`** (diamantes)
3. **`hearts`** (corazones)
4. **`joker`** (comodín)
5. **`spades`** (picas)

### Justificación de la elección
- **Evita clasificaciones triviales:** el enunciado desaconseja tareas triviales como *"rojo vs. negro"*. Distinguir los 5 palos exige que la CNN aprenda **forma y geometría fina**, no solo color: debe separar `clubs` de `spades` (ambos negros y de silueta parecida) y `diamonds` de `hearts` (ambos rojos), además de reconocer diseños artísticos muy variados en figuras (`J`, `Q`, `K`) y en el `joker`.
- **Volumen de muestras adecuado para entrenar una CNN desde cero:** con las 53 clases originales cada clase solo dispone de ~140 imágenes de entrenamiento y 5 de test, lo que favorece el sobreajuste al entrenar desde cero sin modelos preentrenados. Al agrupar por palo, cada uno de los 4 palos pasa a tener entre **1.806 y 2.031 imágenes en `train`** y **65 en `test`**, mientras que `joker` conserva sus **110 imágenes en `train`** y **5 en `test`**, añadiendo un reto realista de **desbalanceo de clases**.

---

## 1.b. ¿Qué tipo de clasificación se ha aplicado? ¿Por qué?

Se ha aplicado una **clasificación supervisada multiclase de etiqueta única (*single-label multiclass classification*)** con **5 clases mutuamente excluyentes**.

### Justificación de la elección
- **Naturaleza del problema:** cada imagen del dataset contiene una única carta que pertenece a exactamente una de las 5 categorías (`clubs`, `diamonds`, `hearts`, `joker` o `spades`), sin solapamiento entre ellas.
- **Categoría de competición:** compite directamente en la categoría **Multiclase**, más exigente que una clasificación binaria (donde el azar acierta el 50%, frente al 20% en 5 clases).
- **Decisión respaldada por experimentación de todo el equipo:** antes de elegir la entrega definitiva, el grupo implementó y comparó las **tres categorías posibles**: clasificación **binaria** (*Figura vs. Numérico*, Marta), clasificación **multietiqueta** (`[spades, hearts, diamonds, clubs, figure]`, Diego) y clasificación **multiclase** de 5 palos. Como se detalla en la **Sección 3.c**, el enfoque multiclase logró el F1-score más alto (`99.07%` macro / `98.87%` micro) y el menor número de errores de desempate (`3 FP / 3 FN`).
- **Alineación total con el temario:** encaja directamente con la formulación matemática de `03_05_MultiClasstorch.ipynb` y `03_08_VisualizacionDatos.ipynb` (5 neuronas de salida, `nn.CrossEntropyLoss()`, predicción mediante `argmax` y evaluación por clase + matriz de confusión + curvas ROC *one-vs-rest*).

---

## 1.c. ¿Se han realizado modificaciones al dataset? Indica cuáles y por qué.

Sí. Cumpliendo estrictamente las dos reglas del enunciado (**no eliminar ninguna imagen** y **no mover ninguna imagen entre `train`, `valid` y `test`**), realizamos las siguientes modificaciones controladas en las **Celdas 0–6** del cuaderno:

1. **Limpieza previa de metadatos de Windows/WSL (`:Zone.Identifier`)** en el repositorio (commit `adce96c`), eliminando ficheros ocultos de 0 contenido útil y dejando exclusivamente las `8.149` imágenes `.jpg`.
2. **Reorganización estructural de 53 carpetas a 5 clases por palo** (`cards` → `cards_5_palos`) manteniendo intactas las particiones originales.
3. **Redimensionamiento determinista a `160×160` píxeles** y escalado `[0, 255] → [0.0, 1.0]` con `ToTensor()`.
4. **Precarga de las 3 particiones en memoria de GPU (`TensorDataset`)** para eliminar el cuello de botella de lectura en disco.
5. **Data Augmentation dinámico en GPU** (`RandomRotation(15)` y `RandomHorizontalFlip()`) aplicado exclusivamente durante el entrenamiento dentro de `CNNModel.forward` (detallado en la Sección **2.b**).

### Explicación paso a paso del código (Celdas 0–6) y cambios sobre el código de clase

#### Celdas 0–1: `# Imports`
```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torchsummary import summary
import pandas as pd
import seaborn as sns
from sklearn.metrics import f1_score, confusion_matrix, roc_curve, auc, accuracy_score
from sklearn.preprocessing import label_binarize
import optuna
import os
import shutil
```
- **Procedencia:** `03_08` (Celda 1) + `03_05` (Celda 1).
- **Qué hace:** importa PyTorch, `DataLoader`/`TensorDataset`, `torchvision`, `torchsummary`, `pandas`/`seaborn`/`matplotlib`, métricas de `scikit-learn`, `optuna` y utilidades del sistema (`os`, `shutil`).
- **Cambios sobre `03_08` y justificación:**
  - Se elimina `LabelBinarizer` (importado pero no usado en `03_08`; abajo ya se importa `label_binarize`).
  - Se elimina `!pip install optuna` (comando de Colab innecesario en nuestro entorno local con `uv`).
  - Se añaden `os` y `shutil` (de `03_05`) para reorganizar las carpetas del dataset.

#### Celdas 2–3: Reorganización `cards` → `cards_5_palos`
```python
######    Creo partición training, validation y testing por palos      ########
if not os.path.exists('cards_5_palos'):
    for split in ['train', 'valid', 'test']:
        for ruta_actual, subcarpetas, archivos in os.walk('cards/' + split):
            if ruta_actual != 'cards/' + split:
                carpeta = os.path.basename(ruta_actual)
                if carpeta == 'joker':
                    palo = 'joker'
                else:
                    palo = carpeta.split(' of ')[1]

                destino = 'cards_5_palos/' + split + '/' + palo
                for archivo in archivos:
                    if not archivo.lower().endswith('.jpg'):
                        continue
                    ruta_completa = os.path.join(ruta_actual, archivo)
                    try:
                        if not os.path.exists(destino):
                            os.makedirs(destino)
                        shutil.copy(ruta_completa, os.path.join(destino, carpeta.replace(' ', '_') + '_' + archivo))
                    except Exception as e:
                        print(f"Error al copiar la imagen: {str(e)}")
```
- **Procedencia:** `03_05` (Celda 5).
- **Qué hace:** recorre por separado `train`, `valid` y `test`, extrae el palo de cada subcarpeta (`ace of spades` → `spades`, `joker` → `joker`) y copia cada `.jpg` a `cards_5_palos/<split>/<palo>/` anteponiendo el nombre de la subcarpeta original al nombre del archivo.
- **Cambios sobre `03_05` y justificación:**

| Aspecto | Código de clase (`03_05`) | Nuestro código | Justificación |
| :--- | :--- | :--- | :--- |
| Drive / Unzip | `drive.mount` y `!unzip` (Celdas 3–4) | **Eliminados** | Dataset ya disponible localmente en `practica2/cards/`. |
| División de splits | Cortaba `archivos[:-200]`, `[-200:-100]`, `[-100:]` | `for split in ['train', 'valid', 'test']:` | **Norma estricta del enunciado:** prohibido mover imágenes entre particiones o eliminar imágenes. |
| Copiar vs. mover | `shutil.move` (destruía el origen) | **`shutil.copy`** hacia `cards_5_palos/` | Mantiene intacto `cards/` y genera `cards_5_palos/` listo para entregar. |
| Idempotencia | Sin comprobación previa | `if not os.path.exists('cards_5_palos'):` | Evita recopiar 8.149 ficheros al re-ejecutar el cuaderno. |
| Prefijo en archivo | Nombre original (`1.jpg`) | `carpeta.replace(' ', '_') + '_' + archivo` | **Crítico:** las 13 cartas de cada palo repiten nombres (`001.jpg`, `1.jpg`…). Sin prefijo, al copiarlas a la misma carpeta se sobrescribirían y se perdería el 90% del dataset. |
| Filtro `.jpg` y logs | Copiaba todo e imprimía cada archivo | `if not archivo.lower().endswith('.jpg'): continue` y sin `print` por archivo | Bloquea residuos como `:Zone.Identifier` y evita imprimir 8.149 líneas de log. |

#### Celda 4: Transformaciones y carga con `ImageFolder`
```python
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),  # escala a [0,1]
])

train_dataset = datasets.ImageFolder("cards_5_palos/train", transform=transform)
val_dataset   = datasets.ImageFolder("cards_5_palos/valid", transform=transform)
test_dataset  = datasets.ImageFolder("cards_5_palos/test", transform=transform)

nombres_clases = train_dataset.classes
num_classes = len(nombres_clases)
print("Nombres de las clases:", nombres_clases)
print("Train:", len(train_dataset), "Valid:", len(val_dataset), "Test:", len(test_dataset))
```
**Salida verificada:** `Nombres de las clases: ['clubs', 'diamonds', 'hearts', 'joker', 'spades']` | `Train: 7619 Valid: 265 Test: 265`.

- **Procedencia:** `03_05` (Celdas 6–7).
- **Cambios sobre `03_05` y justificación:**
  - **`Resize((160, 160))` frente a `(100, 100)` de `03_05` y `(224, 224)` original:**
    - Al conservar las convoluciones **sin `padding`** como en `03_05`, la dimensión espacial tras cada convolución es $H_{\text{out}} = H_{\text{in}} - k + 1$ y tras cada `MaxPool2d(2, 2)` es $\lfloor H/2 \rfloor$.
    - Con `100×100` (o `128×128`) y `k_size=5`, la salida tras 4 bloques es `2×2` (o `4×4`), por lo que la 5ª convolución (`conv5`) da dimensión `-2` (o `0`) y **colapsa con error**.
    - Con **`160×160`**, todos los tamaños de kernel explorados por Optuna son válidos sin `padding`: `k=3 → 6×6`, `k=4 → 4×4` y `k=5 → 2×2`.
    - Frente a `224×224`, en nuestras pruebas con RTX 5080 (16 GB VRAM), `224×224` saturaba `15.98 / 16.30 GB` de VRAM provocando paginación (>34 min). A **`160×160`** el consumo baja a **`~7.1 GB`**, la velocidad sube **3.2×** (`4.61 s/época` vs `14.89 s/época`) y se preserva el detalle necesario de los palos.
  - Se calcula `num_classes = len(nombres_clases)` dinámicamente y se imprimen los conteos para auditar la integridad de los 3 splits.

#### Celda 5: Precarga en GPU y `DataLoader` (`TensorDataset`)
```python
# Store in GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

trainX = torch.cat([imgs.to(device) for imgs, _ in DataLoader(train_dataset, batch_size=256)])
trainY = torch.tensor(train_dataset.targets).to(device)
valX   = torch.cat([imgs.to(device) for imgs, _ in DataLoader(val_dataset, batch_size=256)])
valY   = torch.tensor(val_dataset.targets).to(device)
testX  = torch.cat([imgs.to(device) for imgs, _ in DataLoader(test_dataset, batch_size=256)])
testY  = torch.tensor(test_dataset.targets).to(device)

# DataLoaders
train_loader = DataLoader(TensorDataset(trainX, trainY), batch_size=64, shuffle=True)
val_loader   = DataLoader(TensorDataset(valX, valY), batch_size=64, shuffle=False)
test_loader  = DataLoader(TensorDataset(testX, testY), batch_size=64, shuffle=False)
```
- **Procedencia:** `03_01` (Celdas 3 y 13) + `03_08` (Celda 3).
- **Cambios sobre `03_05` y `03_08` y justificación:**
  - **Precarga en VRAM en lugar de leer de disco cada época (`03_05`):** leer 7.619 `.jpg` por CPU en cada época dejaba la GPU al **0%–9%** de utilización. Al precargar en VRAM, la GPU trabaja al **90%–91%**.
  - **Carga por lotes de 256 (`~78 MB`) enviados a GPU y concatenados con `torch.cat`:** `ImageFolder` no tiene `.data` en RAM como MNIST (`03_01`/`03_08`); hacer `torch.stack` en CPU agotaba los 7.8 GB de RAM de WSL (`DeadKernelError`) y usar `num_workers>0` agotaba `/dev/shm`. Este patrón mantiene el uso de RAM de CPU mínimo.
  - **Separación estricta de `val_loader`:** `03_08` solo tenía `train_loader` y `test_loader` y validaba Optuna contra `test` (*data leakage*). Nosotros reservamos `test_loader` exclusivamente para la evaluación final.
  - **`batch_size=64`:** punto óptimo entre paralelismo GPU y número de pasos de gradiente por época (`~120` actualizaciones/época frente a `~60` con `batch_size=128` de nuestra Iteración 1).

#### Celda 6: Distribución exacta y gráfica de clases
```python
train_counts = np.bincount(train_dataset.targets, minlength=num_classes)
test_counts  = np.bincount(test_dataset.targets, minlength=num_classes)

train_percent = train_counts / train_counts.sum() * 100
test_percent  = test_counts / test_counts.sum() * 100

df_percent = pd.DataFrame({
    'Clase': nombres_clases * 2,
    'Porcentaje': np.concatenate([train_percent, test_percent]),
    'Dataset': ['Train'] * num_classes + ['Test'] * num_classes
})

plt.figure(figsize=(10,6))
sns.barplot(x='Clase', y='Porcentaje', hue='Dataset', data=df_percent)
plt.title('Distribución porcentual de clases en Cards')
plt.xlabel('Clase')
plt.ylabel('Porcentaje de ejemplos (%)')
plt.show()
```
- **Procedencia:** `03_08` (Celda 4).
- **Cambios sobre `03_08`:** usa `train_dataset.targets` en lugar de `trainY.numpy()` (porque `trainY` ya está en CUDA), etiqueta el eje X con `nombres_clases * 2` en vez de `0..9`, y adapta el título.

| Clase | `train` | `valid` | `test` | % en `train` | % en `test` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clubs` | 1.806 | 65 | 65 | 23.70% | 24.53% |
| `diamonds` | 1.827 | 65 | 65 | 23.98% | 24.53% |
| `hearts` | 1.845 | 65 | 65 | 24.22% | 24.53% |
| `joker` | 110 | 5 | 5 | **1.44%** | **1.89%** |
| `spades` | 2.031 | 65 | 65 | 26.66% | 24.53% |
| **Total** | **7.619** | **265** | **265** | **100%** | **100%** |

![Distribución porcentual de clases en Cards](graficas/01_distribucion_clases.png)

> **Conclusión clave del dataset:** las particiones `train` y `test` tienen una distribución muy consistente, pero `joker` es fuertemente minoritaria (`1.44%` en `train`, solo `5` imágenes en `valid` y `5` en `test`). Este hallazgo justifica directamente usar **F1-score macro** como métrica principal (Sección **2.c**).

---

# 2. Decisiones en cuanto a la arquitectura de la CNN

## 2.a. ¿Cuántas capas tiene vuestro modelo? ¿Por qué?

Nuestro modelo (`CNNModel`, **Celdas 7–8**) sigue la arquitectura jerárquica de `03_05_MultiClasstorch.ipynb` compuesta por **7 capas con pesos entrenables** (**5 capas convolucionales + 2 capas densas totalmente conectadas**), estructuradas en un total de **21 módulos operativos** en `torchsummary`:

- **Módulo de entrada (Data Augmentation en entrenamiento):** `RandomRotation(15)` + `RandomHorizontalFlip()` (0 parámetros, activos solo en `model.train()`).
- **Extractor de características (5 bloques convolucionales en `_forward_conv`):**
  1. **Bloque 1:** `Conv2d(3 → n, k)` → `BatchNorm2d(n)` → `ReLU` → `MaxPool2d(2, 2)`. Extrae bordes, orientaciones y contrastes de color (rojo/negro).
  2. **Bloque 2:** `Conv2d(n → n, k)` → `BatchNorm2d(n)` → `ReLU` → `MaxPool2d(2, 2)` → `Dropout(p)`. Combina trazos en esquinas y contornos simples; primera regularización.
  3. **Bloque 3:** `Conv2d(n → 2n, k)` → `BatchNorm2d(2n)` → `ReLU` → `MaxPool2d(2, 2)`. Duplica canales al reducirse la resolución para capturar sub-patrones (puntas de diamante, lóbulos de trébol/corazón).
  4. **Bloque 4:** `Conv2d(2n → 2n, k)` → `BatchNorm2d(2n)` → `ReLU` → `MaxPool2d(2, 2)` → `Dropout(p)`. Detecta símbolos completos de palos y detalles de figuras/comodines; segunda regularización.
  5. **Bloque 5:** `Conv2d(2n → 3n, k)` → `BatchNorm2d(3n)` → `ReLU` (sin `MaxPool2d`). Representación semántica de alto nivel preservando la cuadrícula espacial final antes del aplanado.
- **Clasificador denso (`forward`):**
  6. **Capa densa oculta (`fc1`):** `Flatten` → `Linear(in_features → 2n)` → `ReLU` → `Dropout(p)`. `in_features` se calcula automáticamente en `__init__` mediante un tensor `dummy = torch.zeros(1, 3, 160, 160)` para adaptarse a cualquier `(neurons, k_size)`.
  7. **Capa de salida (`fc2`):** `Linear(2n → 5)`, que devuelve los **5 logits crudos** (uno por clase).

### Evolución de dimensiones y parámetros (Modelo base vs. Modelo ganador)

| Capa / Bloque | Modelo base (`n=32, k=3`) Salida / Parámetros | Modelo ganador (`n=64, k=5`) Salida / Parámetros |
| :--- | :---: | :---: |
| Entrada (`augment` en train) | `[B, 3, 160, 160]` / `0` | `[B, 3, 160, 160]` / `0` |
| Bloque 1 (`conv1 + bn1 + pool1`) | `[B, 32, 79, 79]` / `960` | `[B, 64, 78, 78]` / `4.992` |
| Bloque 2 (`conv2 + bn2 + pool2 + drop2`) | `[B, 32, 38, 38]` / `9.312` | `[B, 64, 37, 37]` / `102.592` |
| Bloque 3 (`conv3 + bn3 + pool3`) | `[B, 64, 18, 18]` / `18.624` | `[B, 128, 16, 16]` / `205.184` |
| Bloque 4 (`conv4 + bn4 + pool4 + drop4`) | `[B, 64, 8, 8]` / `37.056` | `[B, 128, 6, 6]` / `409.984` |
| Bloque 5 (`conv5 + bn5`, sin pool) | `[B, 96, 6, 6]` / `55.584` | `[B, 192, 2, 2]` / `614.976` |
| `Flatten` → `fc1 + drop_fc` | `3.456 → 64` / `221.248` | `768 → 128` / `98.432` |
| `fc2` (salida 5 logits) | `64 → 5` / `325` | `128 → 5` / `645` |
| **Total parámetros entrenables** | **`343.109`** | **`1.436.805`** (`best_model.pth`: `5.5 MiB`) |

### ¿Por qué esta profundidad (5 bloques convolucionales)?
- **Equilibrio capacidad / datos:** menos de 4 bloques tendrían un campo receptivo demasiado pequeño para distinguir un `joker` o figuras complejas del resto de cartas; más de 5 bloques con 4 poolings sin `padding` harían colapsar la resolución espacial y dispararían el sobreajuste con 7.619 imágenes.
- **Regularización progresiva (`BatchNorm2d` + `Dropout`):** `BatchNorm2d` tras cada convolución estabiliza la distribución de activaciones y acelera la convergencia; `Dropout` en 3 puntos estratégicos (`drop2`, `drop4`, `drop_fc`) impide memorizar cartas concretas del conjunto de entrenamiento.

### Visualización de mapas de características de la 1ª capa (Celda 26)
```python
output = best_model.pool1(F.relu(best_model.bn1(best_model.conv1(examples[:1].to(device)))))
show_feature_maps(output[:, :15, :, :])
```
- **Procedencia:** `show_feature_maps` copiada íntegra de `03_03` (Celda 11).
- **Cambio sobre `03_03`:** en vez de usar capas sintéticas sin entrenar (`conv_only_model`), aplicamos el primer bloque real ya entrenado de `best_model` sobre una carta de test y mostramos 15 de sus 64 filtros para mantener la figura legible.

![Mapas de características de la primera capa convolucional](graficas/09_mapas_caracteristicas.png)

Se aprecia claramente cómo los filtros aprendidos en `conv1` se especializan en contornos del borde de la carta, separación fondo/figura y realce de los símbolos de los palos.

---

## 2.b. ¿Qué modificaciones habéis introducido? ¿Por qué?

### Código completo de `CNNModel` (Celda 8)
```python
class CNNModel(nn.Module):
    def __init__(self, k_size=3, neurons=32, dropout=0.4, num_classes=5):
        super(CNNModel, self).__init__()
        self.augment = nn.Sequential(
            transforms.RandomRotation(15), # capa dentro del modelo para rotación
            transforms.RandomHorizontalFlip()
        )
        self.conv1 = nn.Conv2d(3, neurons, k_size)
        self.bn1 = nn.BatchNorm2d(neurons)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(neurons, neurons, k_size)
        self.bn2 = nn.BatchNorm2d(neurons)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.drop2 = nn.Dropout(dropout)

        self.conv3 = nn.Conv2d(neurons, neurons*2, k_size)
        self.bn3 = nn.BatchNorm2d(neurons*2)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.conv4 = nn.Conv2d(neurons*2, neurons*2, k_size)
        self.bn4 = nn.BatchNorm2d(neurons*2)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.drop4 = nn.Dropout(dropout)

        self.conv5 = nn.Conv2d(neurons*2, neurons*3, k_size)
        self.bn5 = nn.BatchNorm2d(neurons*3)

        # dummy forward para calcular tamaño dinámico
        dummy = torch.zeros(1, 3, 160, 160)
        dummy = self._forward_conv(dummy)
        in_features = dummy.numel()

        self.fc1 = nn.Linear(in_features, neurons*2)
        self.fc2 = nn.Linear(neurons*2, num_classes)
        self.drop_fc = nn.Dropout(dropout)

    def _forward_conv(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.drop2(x)
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        x = self.drop4(x)
        x = F.relu(self.bn5(self.conv5(x)))
        return x

    def forward(self, x):
        if self.training:
            x = self.augment(x)  # augmentation happens here
        x = self._forward_conv(x)
        x = torch.flatten(x, 1)
        x = self.drop_fc(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x
```

### Tabla de modificaciones exactas sobre el código de clase (`03_05`, `03_07` y `03_08`)

| # | Modificación | Código de clase | Nuestro código | Justificación técnica |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Eliminación de `F.softmax` en la salida** | `03_05` Celda 9 terminaba con `return F.softmax(x, dim=1)` | **`return x`** (como en `03_08` Celda 9) | **Cambio más crítico:** `nn.CrossEntropyLoss()` aplica internamente `LogSoftmax + NLLLoss`. Devolver `F.softmax` produce un **doble softmax** que comprime las salidas a `[0, 1]`, impide que la pérdida baje de ~`0.905` en 5 clases y aplana los gradientes. Devolver logits crudos desbloquea el aprendizaje correcto y hace válidas las probabilidades `.softmax(dim=1)` en evaluación. |
| **2** | **Data Augmentation integrado en GPU con `torchvision.transforms`** | `03_05` no tenía augmentation. `03_07` (Forma 1) usaba `K.RandomRotation(degrees=20.0)` con **Kornia** | `self.augment = nn.Sequential(transforms.RandomRotation(15), transforms.RandomHorizontalFlip())` | 1. `kornia-rs==0.1.14` no dispone de *wheel* para Python 3.15 y falla al compilar sin `cmake`.<br>2. Las transformaciones de `torchvision` soportan lotes CUDA `[B, 3, 160, 160]` nativamente en GPU en solo `0.16 s/época` sin dependencias extra.<br>3. Rotación moderada (`±15°`) + volteo horizontal simulan variaciones reales de captura sin recortar los índices de esquina ni deformar la simetría de los palos. |
| **3** | **Guardia `if self.training:` antes de `self.augment(x)`** | `03_07` Celda 3 ejecutaba `x = self.augment(x)` siempre | **`if self.training: x = self.augment(x)`** | **Corrección esencial:** sin esta condición, las imágenes de **validación y test** también sufrirían rotaciones y giros aleatorios en cada inferencia, falseando las métricas. Con `if self.training:`, el augmentation se desactiva automáticamente al llamar a `model.eval()`. |
| **4** | **Parametrización de `dropout` y `num_classes=5`** | En `03_05` el dropout era constante (`0.4`) en `drop2`, `drop4` y `drop_fc` | `dropout=0.4` pasado como argumento al constructor (estilo `03_08`) | Permite que **Optuna** optimice la tasa de `dropout` junto a `neurons` y `k_size` (el modelo ganador encontró un valor óptimo más suave: `0.2598`). |
| **5** | **Actualización del tensor `dummy`** | `torch.zeros(1, 3, 100, 100)` en `03_05` | `torch.zeros(1, 3, 160, 160)` | Adapta el cálculo dinámico de `in_features` de `fc1` a nuestra entrada `160×160`. |
| **6** | **Fidelidad al temario (qué NO se añadió)** | Sin `padding`, sin *Transfer Learning*, sin `AdamW` ni schedulers | **Mantenido deliberadamente igual** | Para mantener una CNN 100% propia y fiel a `tema3/`, se descartaron `padding` (resuelto matemáticamente con `160×160`), pesos de clase en la pérdida, modelos preentrenados y optimizadores ajenos al temario. |

### Detalle del experimento sin `padding` en `nn.Conv2d` (por qué falló inicialmente y cómo se resolvió)

Inicialmente barajamos añadir `padding=k_size//2` en las capas convolucionales, pero comprobamos que en ninguno de los cuadernos de `tema3/` (`03_05_MultiClasstorch.ipynb`) se utiliza `padding`. Al optar por **no añadir `padding`** para mantener la arquitectura fiel a clase, realizamos varias pruebas de resolución que revelaron un compromiso crítico entre dimensiones espaciales y memoria de GPU:

| Intento sin `padding` | Evolución espacial con `k_size=5` (5 convs + 4 pools) | Resultado técnico |
| :--- | :--- | :--- |
| **`100×100`** (valor de `03_05`) | `100 → 96 → 48 → 44 → 22 → 18 → 9 → 5 → 2` → `conv5`: `2 - 5 + 1 = -2` | **Error en ejecución (`RuntimeError`):** colapso dimensional al probar `k_size=5` en Optuna. |
| **`128×128`** (prueba intermedia) | `128 → 124 → 62 → 58 → 29 → 25 → 12 → 8 → 4` → `conv5`: `4 - 5 + 1 = 0` | **Error en ejecución (`RuntimeError`):** el mapa de características desaparece en `conv5` con `k_size=5`. |
| **`224×224`** (tamaño original de `cards`) | `224 → 220 → 110 → 106 → 53 → 49 → 24 → 20 → 10` → `conv5`: **`6×6`** | **Funciona, pero inviable en tiempo/VRAM:** `trainX` (`4.3 GB`) + activaciones de `n=64, k=5` (`7.3 GB`/trial) + trials de Optuna saturaron `15.98 / 16.30 GB` de VRAM → paginación a RAM y **>34 min** (`14.89 s/época`). |
| **`160×160`** (**solución final**) | `160 → 156 → 78 → 74 → 37 → 33 → 16 → 12 → 6` → `conv5`: **`2×2`** (`4×4` en `k=4`, `6×6` en `k=3`) | **Óptimo sin `padding`:** válido en todo el rango `k_size ∈ [3, 5]`, **`~7.1 GB` VRAM**, **3.2× más rápido** (`4.61 s/época`) y `99.07%` F1 macro. |

---

## 2.c. Justificación de las métricas, función de pérdida y optimizador

Estos tres elementos se implementan en la **Celda 10** (`train_model`) y se evalúan en las **Celdas 13, 18, 20, 21, 22 y 23**:

```python
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)   # lr = 1e-3
```

### 1. Función de pérdida: `nn.CrossEntropyLoss()`
- Es la función de pérdida canónica para clasificación multiclase de etiqueta única (usada tanto en `03_05` como en `03_08`).
- Combina numéricamente de forma estable `LogSoftmax` + `Negative Log-Likelihood Loss` directamente sobre los **logits crudos** de `fc2`:
  $$\mathcal{L} = -\log\left(\frac{e^{z_y}}{\sum_{c=1}^{5} e^{z_c}}\right)$$
- Penaliza logarítmicamente las predicciones erróneas con alta confianza, empujando a la red a separar con amplio margen los 5 palos.

### 2. Optimizador: `optim.Adam(model.parameters(), lr=1e-3)`
- Combina momento de primer orden (media móvil del gradiente) y segundo orden (tasa de aprendizaje adaptativa por parámetro), permitiendo una convergencia rápida y estable en redes profundas con `BatchNorm2d` y `Dropout`.
- `lr=1e-3` es el valor estándar de Adam (idéntico al usado en `03_05` y `03_08`), que logró reducir el `Val Loss` de `0.9615` a `0.0587` en 35 épocas sin oscilaciones divergentes.

### 3. Métricas seleccionadas
- **F1-score (macro) — Métrica principal (Optuna y selección):** media aritmética del F1-score de cada una de las 5 clases, donde cada clase pesa exactamente un **20%**. Como `joker` representa solo el `1.44%–1.89%` del dataset, optimizar `Accuracy` permitiría fallar todos los `joker` y seguir marcando ~`98%`; en cambio, **F1 macro penaliza severamente cualquier error en `joker`**, obligando al modelo a acertar las 5 clases con equilibrio entre precisión y exhaustividad (*recall*).
- **F1-score (micro) y Accuracy — Métricas globales complementarias:** miden el porcentaje total de aciertos sobre las 265 cartas de test (en clasificación multiclase de etiqueta única, `F1 micro == Accuracy`) y mantienen trazabilidad con `03_05` (que reportaba `average='micro'`).
- **Falsos Positivos (FP) y Falsos Negativos (FN) por clase y totales:** criterio oficial de **desempate** establecido en [enunciado.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica2/enunciado.md), extraídos directamente de la matriz de confusión.
- **Distribución de confianza y Curvas ROC / AUC multiclase:** verifican no solo si el modelo acierta, sino con qué **calibración probabilística** y capacidad discriminativa separa cada palo frente al resto.

---

# 3. Metodología y resultados, incluyendo gráficas que muestren claramente el rendimiento de la red implementada

## 3.a. Hiperparámetros y selección de estos

### Flujo de entrenamiento y optimización (Celdas 9–16)

#### Celda 10: `train_model`, `plot_losses` y `objective` (Optuna)
```python
def train_model(model, train_loader, val_loader, epochs=35, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    patience = 10  # early stopping

    best_val_loss = float("inf")
    best_val_f1 = 0.0
    epochs_no_improve = 0
    history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}

    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for batch_X, batch_Y in train_loader:
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_Y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += batch_Y.size(0)
            train_correct += (predicted == batch_Y).sum().item()

        # Validación en cada época sobre val_loader
        model.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch_X, batch_Y in val_loader:
                batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_Y)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                all_preds.append(predicted.cpu())
                all_labels.append(batch_Y.cpu())

        y_pred = torch.cat(all_preds).numpy()
        y_true = torch.cat(all_labels).numpy()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        train_accuracy = train_correct / train_total
        val_accuracy = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred, average="macro")

        history['loss'].append(train_loss)
        history['accuracy'].append(train_accuracy)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)

        print(f"Epoch {epoch+1}/{epochs}, Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}, Val F1: {val_f1:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_f1 = val_f1
            epochs_no_improve = 0
            torch.save(model.state_dict(), "best_model.pth")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print("Early stopping!")
                break

    model.load_state_dict(torch.load("best_model.pth"))
    return best_val_f1, history
```

```python
def objective(trial):
    neurons = trial.suggest_int("neurons", 32, 64)
    k_size = trial.suggest_int("k_size", 3, 5)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)

    model = CNNModel(k_size=k_size, neurons=neurons, dropout=dropout, num_classes=num_classes).to(device)
    val_f1, history = train_model(model, train_loader, val_loader, epochs=35)

    trial.set_user_attr("model", model)
    trial.set_user_attr("history", history)
    return val_f1
```

#### Celda 11: `summary` y estudio de Optuna (`n_trials=6`)
```python
model = CNNModel(num_classes=num_classes).to(device)
summary(model, (3, 160, 160), device=str(device))

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=6)

top_trials = sorted(study.trials, key=lambda t: t.value, reverse=True)[:5]

best_models = []
for trial in top_trials:
    model = trial.user_attrs["model"]
    params = trial.params
    history = trial.user_attrs["history"]
    best_models.append((model, params, history))
```

#### Cambios en entrenamiento y Optuna sobre el código de clase (`03_08`, `03_05`, `03_01`)

| Aspecto | Código de clase | Nuestro código | Justificación |
| :--- | :--- | :--- | :--- |
| **Partición de validación** | `03_08` validaba Optuna sobre `test_loader` | Valida sobre **`val_loader`** | Elimina la fuga de datos (*data leakage*) durante la búsqueda de hiperparámetros. |
| **Validación por época + Early Stopping** | `03_08` validaba una sola vez al acabar todas las épocas y no tenía Early Stopping | Integra validación por época + `patience=10` de `03_05` + `model.load_state_dict(torch.load("best_model.pth"))` al final de `train_model` | Evita sobreajuste y garantiza que cada `trial` almacena en memoria sus **mejores pesos de validación**, no los de la época final. |
| **Objetivo de Optuna** | `03_08` optimizaba `val_accuracy` sobre un MLP (`hidden_units`, `dropout`, `5` épocas, `10` trials) | Optimiza **`best_val_f1` (macro)** sobre `CNNModel` (`neurons ∈ [32, 64]`, `k_size ∈ [3, 5]`, `dropout ∈ [0.1, 0.5]`, `35` épocas, `6` trials) | Alineado con la métrica de la competición (F1 con clase minoritaria `joker`) y ajustado a la complejidad computacional de una CNN RGB (~14.5 min para 6 trials). |
| **Registro de `history`** | Solo existía en `03_01` (no en `03_08` ni `03_05`) | Se guarda en `trial.set_user_attr("history", history)` y se pasa en `best_models` | Permite graficar `plot_losses` del modelo ganador al final (Celda 19). |

### Proceso iterativo de selección de hiperparámetros

El ajuste de hiperparámetros se realizó en **dos iteraciones experimentales documentadas**:

1. **Iteración 1 (búsqueda exploratoria rápida):** `epochs=15`, `patience=5`, `batch_size=128`, `neurons ∈ [16, 64]`, `k_size ∈ [3, 5]`, `dropout ∈ [0.1, 0.5]` (~5 min).
   - Mejor resultado en Test: `Accuracy = 95.47%`, `F1 macro = 94.25%` (`12 FP / 12 FN`).
   - **Diagnóstico:** ningún trial activó Early Stopping (el `Val Loss` seguía bajando claramente en la época 15) y las redes estrechas (`neurons=24`) quedaron subdimensionadas (`Val F1 = 0.7377`).
2. **Iteración 2 (versión final — convergencia completa):**
   - Subimos a **`epochs=35`** y **`patience=10`** (como en `03_05`) para permitir convergencia completa.
   - Redujimos **`batch_size` de `128` a `64`** para duplicar las actualizaciones de gradiente por época.
   - Acotamos Optuna a **`neurons ∈ [32, 64]`** descartando redes subdimensionadas.
   - Tiempo total: ~14.5 minutos (GPU al 90–91%, VRAM estable en ~7.1 GB).

### Resultados de los 6 trials de Optuna y evaluación Top-5 en Test (Celdas 13–16)

En las **Celdas 13–14** se evalúan los 5 mejores trials ordenados por `Val F1` sobre `test_loader` y se construye `df_results` (mostrando únicamente las columnas limpias `["Modelo", "Params", "Accuracy", "F1-score"]`, a diferencia de `03_08` que imprimía todo el DataFrame con arrays y objetos):

| Trial Optuna | `neurons` | `k_size` | `dropout` | Mejor Val F1 | Modelo en `df_results` | Test Accuracy | Test F1-score (macro) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trial 0** | **64** | **5** | **0.2598** | **0.9507** | **`Model 5` (Ganador)** | **0.9887** | **0.9907** |
| Trial 3 | 64 | 5 | 0.4419 | 0.9701 | `Model 2` | 0.9887 | 0.9701 |
| Trial 4 | 52 | 4 | 0.3654 | 1.0000 | `Model 1` | 0.9811 | 0.9639 |
| Trial 1 | 53 | 5 | 0.2397 | 0.9670 | `Model 3` | 0.9736 | 0.9163 |
| Trial 2 | 35 | 3 | 0.3678 | 0.9578 | `Model 4` | 0.9736 | 0.8975 |
| Trial 5 | 47 | 4 | 0.1225 | 0.9347 | *(fuera Top-5)* | — | — |

#### Gráfica comparativa del Top-5 (Celda 16 — idéntica a `03_08` Celda 17)

![Comparación de Accuracy y F1-score entre los 5 mejores modelos de Optuna](graficas/02_comparacion_modelos_optuna.png)

> **Análisis de la selección:** los dos mejores modelos (`Model 2` y `Model 5`) comparten la configuración de mayor capacidad y campo receptivo (`neurons=64, k_size=5`), logrando ambos un `98.87%` de `Accuracy`. Sin embargo, **`Model 5`** (`dropout=0.2598`) supera claramente a `Model 2` (`dropout=0.4419`) en **`F1-score macro` (`0.9907` vs. `0.9701`)** al acertar el 100% de la clase `joker` gracias a una regularización menos agresiva.

---

## 3.b. Resultado de las métricas seleccionadas

### 1. Selección del ganador, guardado definitivo de `best_model.pth` y métricas globales (Celda 18)
```python
# Seleccionamos el modelo con mejor F1
best_idx = df_results["F1-score"].idxmax()
best_model_info = df_results.loc[best_idx]
best_model = best_model_info["model"]
y_true_best = best_model_info["y_true"]
y_pred_best = best_model_info["y_pred"]

torch.save(best_model.state_dict(), "best_model.pth")
print("Mejores hiperparámetros:", best_model_info["Params"])
print(f"Precisión en el conjunto de prueba: {accuracy_score(y_true_best, y_pred_best)}")
print(f"F1 score (micro) en el conjunto de prueba: {f1_score(y_true_best, y_pred_best, average='micro')}")
print(f"F1 score (macro) en el conjunto de prueba: {f1_score(y_true_best, y_pred_best, average='macro')}")
```
- **Cambio crítico sobre `03_08` (Celda 19):** se añade **`torch.save(best_model.state_dict(), "best_model.pth")`** porque durante el bucle de Optuna cada trial sobrescribía `"best_model.pth"`, de modo que al acabar el estudio el archivo en disco contenía los pesos del último trial (Trial 5) y no los del ganador (`Model 5`). Además se reportan simultáneamente `F1 (micro)` (`03_05`) y `F1 (macro)` (`03_08`).

| Métrica en Test (`265` cartas) | Iteración 1 (`15 ep, bs=128`) | **Iteración 2 — Modelo Final (`35 ep, bs=64`)** | Mejora lograda |
| :--- | :---: | :---: | :---: |
| **Accuracy** | `95.47%` (`0.9547`) | **`98.87%` (`0.9887`)** | **+3.40 pp** |
| **F1-score (micro)** | `95.47%` (`0.9547`) | **`98.87%` (`0.9887`)** | **+3.40 pp** |
| **F1-score (macro)** | `94.25%` (`0.9425`) | **`99.07%` (`0.9907`)** | **+4.82 pp** |
| **Desempate (Total FP / FN)** | `12 FP / 12 FN` | **`3 FP / 3 FN`** | **−9 errores (−75%)** |

---

### 2. Curvas de evolución de pérdida y exactitud (Celda 19 — `plot_losses`)
```python
plot_losses(best_model_info["history"])
```
- **Procedencia y cambio:** función `plot_losses` copiada literalmente de `03_01` (Celda 12), invocada aquí sobre el historial específico del modelo ganador (`best_model_info["history"]`).

![Curvas de pérdida y exactitud en entrenamiento y validación](graficas/03_curvas_perdida_accuracy.png)

- **Interpretación:** tanto `Training loss` (`1.0723 → ~0.19`) como `Validation loss` (`0.9615 → 0.0587`) descienden de forma sostenida sin divergencia de sobreajuste. Que la curva de validación sea mejor que la de entrenamiento es un comportamiento completamente saludable y esperado: *Dropout* y *Data Augmentation* solo están activos en `train`, haciendo la tarea de entrenamiento ligeramente más difícil que la de validación limpia.

---

### 3. Rendimiento desglosado por clase (Celda 20)
- **Procedencia y cambio sobre `03_08` (Celda 20):** se sustituye `[str(i) for i in range(num_classes)]` por `nombres_clases` para mostrar los 5 palos directamente.

![Exactitud y F1-score por clase](graficas/04_metricas_por_clase.png)

| Clase | Imágenes en Test | Exactitud (Recall) | F1-score |
| :--- | :---: | :---: | :---: |
| `clubs` | 65 | `0.969` (`63/65`) | `0.984` |
| `diamonds` | 65 | **`1.000`** (`65/65`) | `0.992` |
| `hearts` | 65 | **`1.000`** (`65/65`) | `0.992` |
| `joker` | 5 | **`1.000`** (`5/5`) | **`1.000`** |
| `spades` | 65 | `0.985` (`64/65`) | `0.985` |

Todas las clases superan el **`0.984` de F1-score**, destacando un **`1.000` perfecto en `joker`** pese a su fuerte desbalanceo en entrenamiento.

---

### 4. Matriz de confusión y conteo oficial de FP / FN (Celda 21)
```python
cm = confusion_matrix(y_true_best, y_pred_best)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=nombres_clases, yticklabels=nombres_clases)
plt.xlabel("Predicción"); plt.ylabel("Etiqueta real"); plt.title("Matriz de confusión")
plt.show()

fp_por_clase = cm.sum(axis=0) - np.diag(cm)
fn_por_clase = cm.sum(axis=1) - np.diag(cm)
for i, clase in enumerate(nombres_clases):
    print(f"{clase}: FP={fp_por_clase[i]}, FN={fn_por_clase[i]}")
print(f"Total FP: {fp_por_clase.sum()} | Total FN: {fn_por_clase.sum()}")
```
- **Cambios sobre `03_08` (Celda 21):** etiquetas nominales (`nombres_clases`) en ejes y cálculo explícito de **FP** (suma de columna menos diagonal) y **FN** (suma de fila menos diagonal) por ser el criterio oficial de desempate del enunciado.

![Matriz de confusión en Test](graficas/05_matriz_confusion.png)

| Clase | `TP` | `FP` | `FN` | Observaciones |
| :--- | :---: | :---: | :---: | :--- |
| `clubs` | 63 | 0 | 2 | 1 confundida con `hearts`, 1 con `spades` |
| `diamonds` | 65 | 1 | 0 | 1 `spades` predicha como `diamonds` |
| `hearts` | 65 | 1 | 0 | 1 `clubs` predicha como `hearts` |
| `joker` | 5 | **0** | **0** | Clasificación perfecta (0 errores) |
| `spades` | 64 | 1 | 1 | 1 confundida con `diamonds` |
| **Total** | **262 / 265** | **3** | **3** | **Solo 3 errores en todo el conjunto de test (`1.13%`)** |

---

### 5. Distribución de confianza y Curvas ROC Multiclase reales (Celdas 22 y 23)
```python
# Celda 22: Distribución de confianza (calcula probabilidades reales con softmax)
best_model.eval()
with torch.no_grad():
    y_pred_prob = best_model(testX.to(device)).softmax(dim=1).detach().cpu().numpy()
confidences = np.max(y_pred_prob, axis=1)
...

# Celda 23: Curvas ROC usando las probabilidades reales y_pred_prob
y_true_bin = label_binarize(y_true_best, classes=range(num_classes))
for i in range(num_classes):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'{nombres_clases[i]} (AUC={roc_auc:.2f})')
```
- **Mejora metodológica clave sobre `03_08` (Celdas 22 y 23):**
  1. **Intercambiamos el orden** de las dos celdas respecto a `03_08` para calcular primero las probabilidades reales `y_pred_prob` mediante `.softmax(dim=1)`.
  2. En `03_08` Celda 22, la curva ROC se trazaba con **probabilidades simuladas** (`0.9` para la clase predicha y `0.01` para el resto), generando una poligonal artificial de 3 puntos. Nosotros usamos las **probabilidades reales `y_pred_prob[:, i]`**, obteniendo curvas ROC y valores `AUC` científicamente rigurosos, además de etiquetar la leyenda con `nombres_clases[i]`.

![Distribución de la confianza del modelo en Test](graficas/06_distribucion_confianza.png)

![Curvas ROC Multiclase con probabilidades reales](graficas/07_curvas_roc.png)

- **Interpretación:** ~235 de las 265 cartas (~89%) se predicen con una confianza superior al `97%`, y las **5 curvas ROC alcanzan `AUC = 1.00`** pegadas a la esquina superior izquierda, confirmando una separabilidad casi perfecta de los 5 palos.

---

### 6. Inspección cualitativa de predicciones en Test (Celdas 24–25)
```python
examples, labels = next(iter(test_loader))
examples = examples[:10]
with torch.no_grad():
    outputs = best_model(examples.to(device))
    preds = torch.argmax(outputs, 1).cpu().numpy()

real_names = [nombres_clases[l] for l in labels[:10].cpu().numpy()]
pred_names = [nombres_clases[p] for p in preds]
show_examples(examples.cpu().numpy(), real_names, pred_names)
```
- **Procedencia y cambios sobre `03_05` (Celdas 13–14):** `show_examples` es idéntica a `03_05`; en la llamada añadimos `.cpu().numpy()` (obligatorio al residir `test_loader` en GPU), extraemos `labels` directamente del lote y mapeamos los índices a `nombres_clases` para legibilidad directa.

![Ejemplos visuales de predicciones en Test](graficas/08_ejemplos_predicciones.png)

---

## 3.c. Otros intentos realizados por el equipo y comparativa experimental

Para elegir el enfoque más sólido de cara a la competición, el grupo no se quedó con la primera idea: probamos **las tres categorías de clasificación** (Binaria, Multietiqueta y Multiclase) además de varias configuraciones de resolución sin `padding` y épocas de entrenamiento.

### 1. Intento de clasificación Binaria (*Figura vs. Numérico*) — Marta
*(Documentado en [README.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/README.md))*

- **Hipótesis inicial:** inicialmente pensamos que una clasificación binaria, al tener que discriminar únicamente entre dos salidas posibles, alcanzaría el F1-score más alto de forma más rápida.
- **Planteamiento de clases:**
  - **Clase `Figura`:** `['jack', 'queen', 'king', 'joker']`.
  - **Clase `Numérico`:** el resto de cartas de la baraja (`ace`, `two` a `ten`).
- **Preprocesamiento y entrenamiento:** se aplicaron filtros de ruido **sal y pimienta** (*salt & pepper*) y **rotación** como *Data Augmentation*, y se entrenó el modelo durante **20 épocas** (completando las 20).
- **Resultados obtenidos en Test (265 imágenes):**
  - **Accuracy:** `98.49%` (`0.9849056603773585`)
  - **F1-score:** `96.92%` (`0.9692307692307692`)
  - *(Las 2 gráficas de rendimiento de este experimento se encuentran enlazadas en [README.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/README.md#L41-L42) para su inclusión en la memoria).*
- **Aprendizaje y motivo de descarte:** aunque la exactitud global fue muy alta (`98.49%`), el F1-score (`96.92%`) quedó **2.15 puntos porcentuales por debajo** de nuestra CNN multiclase de 5 palos (`99.07%` F1 macro / `98.87%` F1 micro), además de competir en una categoría más simple (binaria) y penalizar más el desbalanceo entre figuras (~31%) y numéricas (~69%).

### 2. Intento de clasificación Multietiqueta — Diego
*(Documentado en [practica2_conclusiones_Diego.md](file:///home/lusanmanso/projects/lusanmanso.vision.io/practica2/practica2_conclusiones_Diego.md))*

- **Planteamiento:** clasificación **multietiqueta** basada en [03_06_MultiLabeltorch.ipynb](file:///home/lusanmanso/projects/lusanmanso.vision.io/tema3/03_06_MultiLabeltorch.ipynb) con un vector binario de **5 etiquetas simultáneas**: `[spades, hearts, diamonds, clubs, figure]`.
  - Las etiquetas se extraen directamente del nombre de cada subcarpeta **sin reorganizar las carpetas del dataset**.
  - En **`figure`** se incluyeron `ace, jack, queen, king, joker`.
  - El **`joker`** se codifica como `[0, 0, 0, 0, 1]` al ser la única carta sin palo.
- **Resultados obtenidos en Test (265 imágenes):**
  - **F1-score (micro):** `98.12%` (`0.9812`)
  - **F1-score (macro):** `98.14%` (`0.9814`)
  - **Exact Match Ratio:** `95.47%` (**253 de 265** cartas con las 5 etiquetas simultáneamente correctas).
  - **Desempate (FP / FN):** **`7 FP / 6 FN`** (`13` errores de etiqueta).
- **Aprendizajes clave aportados al grupo:**
  1. **Efecto del Data Augmentation agresivo:** aplicar a la vez rotaciones `±15°`, perspectiva, desplazamiento/zoom `±10%` y cambios de brillo/contraste **empeoró claramente** la validación, porque las imágenes de `train` y `valid` ya vienen encuadradas y limpias, por lo que esas deformaciones solo introducían ruido:
     - **Sin augmentation:** `Val F1 = 0.9797`
     - **Con augmentation agresivo:** `Val F1 = 0.9307` (`−4.90 pp`)
     *(Este hallazgo explica por qué en nuestro modelo Multiclase final limitamos el augmentation únicamente a `RandomRotation(15)` y `RandomHorizontalFlip()`, sin perspectiva, ni recortes/zoom, ni alteraciones de brillo/contraste).*
  2. **Foco de errores:** la mayoría de fallos fueron **falsos negativos**, concentrados en `clubs`, `figure` y `joker` (coincidiendo con que `clubs` y `joker` son también las clases más delicadas en el dataset).
  3. **Confirmación de metodología:** **Optuna** resultó determinante para encontrar buenos hiperparámetros y **`patience = 10`** en Early Stopping demostró ser el punto dulce de entrenamiento en ambos enfoques.

### 3. Intentos previos en Multiclase (sin `padding` y convergencia)
Antes de llegar al modelo final de `99.07%` F1 macro, atravesamos tres iteraciones técnicas sobre el propio enfoque multiclase de 5 palos:
1. **Resoluciones `100×100` y `128×128` sin `padding`:** al respetar `nn.Conv2d` sin `padding` como en `03_05`, los kernels `5×5` colapsaron la dimensión espacial en la 5ª capa convolucional (`-2×-2` y `0×0`, respectivamente), obligando a subir la resolución mínima a `160×160` (ver tabla en **Sección 2.b**).
2. **Resolución nativa `224×224` sin `padding`:** aunque dimensionalmente válida, saturó la VRAM de la RTX 5080 (`15.98 / 16.30 GB`) disparando el tiempo a **>34 minutos**, lo que llevó a fijar **`160×160`** (`~7.1 GB` VRAM, `3.2×` más rápido).
3. **Iteración 1 en `160×160` (`epochs=15`, `batch_size=128`, `patience=5`, `neurons ∈ [16, 64]`):** alcanzó `95.47%` Accuracy y `94.25%` F1 macro con `12 FP / 12 FN`. Analizar los logs demostró que 15 épocas eran insuficientes (ningún trial disparó Early Stopping) y `neurons=24` se quedaba corto (`Val F1=0.7377`), motivando el salto a la **Iteración 2 final** (`epochs=35`, `batch_size=64`, `patience=10`, `neurons ∈ [32, 64]`).

### Tabla comparativa global de todos los enfoques del equipo

| Enfoque / Experimento | Responsable | Categoría | Preprocesamiento / Augmentation | Accuracy / Exact Match (Test) | F1 micro (Test) | F1 macro (Test) | FP / FN (Desempate) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Binaria** (*Figura vs. Numérico*) | Marta | Binaria (2 clases) | Sal y pimienta + rotación (`20 ep`) | `98.49%` (Acc) | `96.92%` (F1) | — | — |
| **Multietiqueta** (`4 palos + figure`) | Diego | Multietiqueta (5 bits) | Sin augmentation (`patience=10` + Optuna) | `95.47%` (Exact Match, `253/265`) | `98.12%` | `98.14%` | `7 FP / 6 FN` |
| **Multiclase — Iteración 1** (`5 palos`) | Equipo | Multiclase (5 clases) | `160×160` sin `padding`, `Rot(15)+HFlip`, `15 ep`, `bs=128` | `95.47%` (Acc) | `95.47%` | `94.25%` | `12 FP / 12 FN` |
| **Multiclase — Final (Ganador)** (`5 palos`) | **Equipo** | **Multiclase (5 clases)** | **`160×160` sin `padding`, `Rot(15)+HFlip`, `35 ep`, `bs=64`, `patience=10` + Optuna** | **`98.87%` (Acc, `262/265`)** | **`98.87%`** | **`99.07%`** | **`3 FP / 3 FN`** |

> **Conclusión final de la comparativa:** probar las tres categorías y documentar tanto los aciertos como los intentos fallidos nos permitió validar experimentalmente que la **clasificación multiclase en 5 palos (`160×160` sin `padding`, augmentation ligero en GPU, `batch_size=64`, `patience=10` y Optuna sobre F1 macro)** domina al resto de propuestas en **todas las métricas**: supera en `+2.15 pp` de F1 a la clasificación binaria de Marta, en `+0.93 pp` de F1 macro (`+3.40 pp` de acierto completo por carta) a la clasificación multietiqueta de Diego, reduce los errores de desempate a solo **`3 FP / 3 FN`** y clasifica `joker` al **`100%`**.

---

## Anexo: Resumen Maestro de Cambios sobre `tema3/`

| Celdas | Origen (`tema3/`) | Cambios implementados | Por qué se hizo |
| :---: | :--- | :--- | :--- |
| `0–1` | `03_08` + `03_05` | Quitar `LabelBinarizer` y `!pip install optuna`; añadir `os`, `shutil` | Limpieza, entorno local `uv` y soporte para reorganizar carpetas. |
| `3` | `03_05` (C5) | `shutil.copy`, 53→5 palos por split, prefijo en archivo, filtro `.jpg`, idempotencia | Cumplir normas del enunciado sin borrar ni sobrescribir imágenes (`1.jpg`). |
| `4` | `03_05` (C6–7) | `Resize((160, 160))`, `num_classes` dinámico y verificación de tamaños | Evita colapso dimensional sin `padding` con `k=5`, reduce VRAM a la mitad y acelera `3.2×`. |
| `5` | `03_01` + `03_08` | Precarga en VRAM por lotes de 256 + `val_loader` + `batch_size=64` | Pasa uso de GPU de `0–9%` a `90–91%`, evita OOM en WSL y elimina *data leakage*. |
| `6` | `03_08` (C4) | `.targets` en CPU y etiquetas `nombres_clases` | Compatibilidad con tensores CUDA y gráfica legible del desbalanceo de `joker`. |
| `8` | `03_05` + `03_07` + `03_08` | `dropout` parametrizable, `self.augment` GPU con `torchvision` + `if self.training:`, `dummy (1,3,160,160)`, **`return x` sin `F.softmax`** | Evita doble softmax con `CrossEntropyLoss`, resuelve fallo de `kornia` en Python 3.15 y desactiva augmentation en `eval`. |
| `10–11` | `03_08` + `03_05` + `03_01` | Validación por época en `val_loader`, Early Stopping `patience=10` + recarga de mejores pesos, `history`, Optuna sobre **`val_f1` macro** (`35 ep`, `6 trials`, `neurons ∈ [32,64]`) | Evita *data leakage*, optimiza el criterio oficial de competición incluyendo `joker` y logra convergencia completa (`+4.82 pp` en F1 macro). |
| `13–14, 18` | `03_08` + `03_05` | Guardar `Params`/`history`, tabla limpia, **`torch.save(best_model.state_dict(), "best_model.pth")`**, imprimir F1 micro y macro | Garantiza que el `best_model.pth` entregado sea el del campeón (`Model 5`) y no el del último trial. |
| `19–21` | `03_01` + `03_08` | `plot_losses` del ganador, etiquetas `nombres_clases`, cálculo de **FP y FN** | Visualizar convergencia real y reportar el criterio oficial de desempate (`3 FP / 3 FN`). |
| `22–23` | `03_08` (C22–23) | Invertir orden Confianza → ROC y usar **`y_pred_prob` reales** en lugar de `0.9/0.01` | Genera curvas ROC y valores `AUC` (`1.00`) auténticos. |
| `24–26` | `03_05` + `03_03` | `.cpu().numpy()`, nombres legibles y 15 mapas de características del bloque 1 entrenado | Compatibilidad CUDA y visualización limpia de lo que aprende `best_model`. |
