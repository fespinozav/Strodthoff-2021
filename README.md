# Strodthoff-2021

Replicación práctica del paper **“Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL” (Strodthoff et al., 2021)** usando el dataset **PTB-XL**.

- Repo base de benchmarking: https://github.com/helme/ecg_ptbxl_benchmarking
- Guía de replicación (inspiración): https://github.com/Bsingstad/Strodthoff-2021

Este repo está pensado para:

1) **Correr scripts `.py` reproducibles** (sin depender de notebooks).
2) Trabajar con **PTB-XL records100 (100 Hz)** y tareas **multilabel** (SCP codes).
3) Tener un “manual” para retomar el proyecto rápidamente meses después.

---

## Estructura esperada

- `ptbxl_top10_diag_train_cnn.py`  
  Entrenamiento simple con *diagnostic_superclass* (máximo 5 clases: `NORM, MI, STTC, CD, HYP`).

- `ptbxl_scp_multilabel_train_cnn.py`  
  Baseline CNN multilabel usando **SCP codes** (`scp_codes`) con **top-K etiquetas**.


- `ptbxl_scp_multilabel_inception1d.py`  
  Inception1D (PyTorch) para SCP multilabel + métricas (AUROC/AUPRC/F1) + (opcional) **pos_weight** + (opcional) **early stopping**.

### Nota sobre el último script: `ptbxl_scp_multilabel_inception1d.py`

Este es el script principal (hasta ahora) para acercarse al setup del artículo, porque implementa una tarea **multilabel** realista sobre PTB-XL usando **SCP codes** (`scp_codes`).

En términos prácticos, el script:
- Lee `ptbxl_database.csv` y parsea `scp_codes`.
- Construye un **vocabulario de etiquetas** usando el **top-K** de códigos más frecuentes en TRAIN.
- Crea targets multilabel **multi-hot** (vector binario de tamaño K por ECG).
- Entrena un **Inception1D** en PyTorch con `BCEWithLogitsLoss`.
- Reporta métricas en **VAL y TEST**: **AUROC** (micro/macro), **AUPRC** (micro/macro), y **F1** (micro/macro) con threshold global.
- (Opcional) Mitiga desbalance con `--use-pos-weight` y evita sobreentrenamiento con **early stopping**.

#### Contexto del modelo (Inception1D / InceptionTime)

El backbone `Inception1D` implementa una idea inspirada en **InceptionTime**: en cada bloque se aplican **convoluciones 1D paralelas con distintos tamaños de kernel** (multi-escala) y luego se **concatenan** los mapas de activación. Esto permite capturar patrones ECG a distintas escalas temporales (p. ej., morfología del QRS vs. cambios más lentos en ST/T). Además, se suele usar un **bottleneck 1×1** para reducir costo computacional y **conexiones residuales** para estabilizar el entrenamiento en redes profundas.

Referencias clave:
- Strodthoff, N., Wagner, P., Schaeffter, T., & Samek, W. (2021). *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL*. IEEE JBHI. doi: **10.1109/JBHI.2020.3022989**
- Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). *PTB-XL, a large publicly available electrocardiography dataset*. Scientific Data. doi: **10.1038/s41597-020-0495-6**
- Fawaz, H. I., Lucas, B., Forestier, G., Pelletier, C., Schmidt, D. F., Weber, J., Webb, G. I., Idoumghar, L., Muller, P.-A., & Petitjean, F. (2020). *InceptionTime: Finding AlexNet for time series classification*. DMKD. doi: **10.1007/s10618-020-00710-y**

---

## Tabla de avance (replicación por modelos)

El artículo evalúa varias arquitecturas (p. ej., Inception/ResNet/LSTM/Wavelet) sobre tareas tipo “statement prediction” en PTB-XL. Esta tabla sirve como checklist para ir replicando **modelo por modelo** en scripts separados.

| Modelo (paper) | Script en este repo | Estado | Notas |
|---|---|---|---|
| Baseline CNN (sanity / warm-up) | `ptbxl_scp_multilabel_train_cnn.py` | ✅ Listo | Punto de comparación rápido para multilabel SCP (top-K). |
| Inception1D | `ptbxl_scp_multilabel_inception1d.py` | ✅ En progreso | Primer modelo “serio” replicado; reporta AUROC/AUPRC/F1 en VAL/TEST. |
| ResNet1D (Wang) | *(pendiente)* | ⏳ Pendiente | Próximo modelo recomendado para implementar. |
| FCN (Wang) | *(pendiente)* | ⏳ Pendiente | Modelo CNN 1D simple muy usado en TSC. |
| LSTM | *(pendiente)* | ⏳ Pendiente | Comparación recurrente vs. convolucional. |
| BiLSTM | *(pendiente)* | ⏳ Pendiente | Recurrente bidireccional. |
| XResNet1D (profundo) | *(pendiente)* | ⏳ Pendiente | Variante residual profunda para series. |
| Wavelet + NN | *(pendiente)* | ⏳ Pendiente | Baseline con wavelets + red simple. |
| Ensemble | *(pendiente)* | ⏳ Pendiente | Ensamble de varios modelos del zoo. |

---

## Requisitos

- **macOS (Apple Silicon)**: soporta `mps` con PyTorch (aceleración por GPU integrada).
- **Linux/Cluster**: se ejecuta en CPU/GPU según disponibilidad.
- **Python 3.11.x** recomendado (compatibilidad amplia en paquetes científicos).

> Nota: este proyecto usa **PyTorch + WFDB** para leer PTB-XL. Si además deseas replicar partes del repo original que dependen de `fastai` o `tensorflow`, podrías requerir ajustes de versiones (y en particular `tensorflow-addons` puede ser incompatible con Python 3.12+).

---

## Instalación recomendada (uv)

### 1) Instalar `uv`

**macOS / Linux**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Abre una terminal nueva o carga el PATH:
```bash
source "$HOME/.local/bin/env"
```

Verifica:
```bash
uv --version
```

### 2) Crear el entorno virtual del proyecto

Desde la carpeta del repo:
```bash
cd /ruta/a/Strodthoff-2021

# Instalar Python 3.11 (si no existe en tu sistema)
uv python install 3.11

# Crear .venv con Python 3.11
uv venv --python 3.11

# Verificar que uv usa el Python del proyecto
uv run python -V
uv run python -c "import sys; print(sys.executable)"
```

### 3) Instalar dependencias

Para los scripts PyTorch (baseline + Inception1D):
```bash
uv pip install -U pip
uv pip install numpy pandas wfdb scikit-learn torch
```

> Si trabajas en Apple Silicon, PyTorch debe detectar `mps` automáticamente.

### 4) (Opcional) Soporte Jupyter en VS Code

```bash
uv pip install ipykernel
uv run python -m ipykernel install --user \
  --name strodthoff2021-py311 \
  --display-name "strodthoff2021 (py311)"
```

---

## Dataset: PTB-XL (records100)

### Opción A (recomendada): ya lo tienes descargado

Dejaste el dataset en una carpeta como:

- `ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1/`

Dentro deberían existir, al menos:
- `ptbxl_database.csv`
- `scp_statements.csv`
- `records100/` (carpetas `00000/`, `01000/`, etc.)

Verifica:
```bash
ls -lah ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1 | head
ls -lah ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1/records100 | head
```

### Opción B: descargar desde PhysioNet

PhysioNet puede requerir aceptación de términos / sesión web. En general:

1) Descarga el ZIP desde la página del dataset.
2) Copia el ZIP dentro de este repo.
3) Descomprime y asegúrate de tener `records100/` y los CSV.

---

## Cómo correr scripts (comandos listos)

> Todos los comandos asumen que estás parado en la carpeta del repo (`Strodthoff-2021/`).

### 0) Verificación rápida de imports

```bash
uv run python -c "import torch, wfdb, numpy, pandas, sklearn; print('OK', torch.__version__)"
```

### 1) Clasificación simple (diagnostic_superclass)

> Nota: *diagnostic_superclass* tiene **5 clases** (no 10). Este script lo maneja automáticamente.

```bash
uv run python ptbxl_top10_diag_train_cnn.py \
  --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1" \
  --epochs 1 \
  --top-k 10
```

Para un smoke test rápido:
```bash
uv run python ptbxl_top10_diag_train_cnn.py \
  --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1" \
  --epochs 1 \
  --max-train 200 --max-val 200
```

### 2) SCP multilabel (baseline CNN)

Entrena un CNN 1D simple usando `scp_codes` como multilabel, con **top-K** etiquetas más frecuentes (definidas en TRAIN):

```bash
uv run python ptbxl_scp_multilabel_train_cnn.py \
  --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1" \
  --top-k 50 \
  --epochs 1
```

Test rápido:
```bash
uv run python ptbxl_scp_multilabel_train_cnn.py \
  --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1" \
  --top-k 50 \
  --epochs 1 \
  --max-train 200 --max-val 200
```

### 3) SCP multilabel (Inception1D + métricas)

Este script reporta en **VAL y TEST**:
- AUROC (micro/macro)
- AUPRC (micro/macro)
- F1 (micro/macro) con un threshold global

```bash
uv run python ptbxl_scp_multilabel_inception1d.py \
  --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1" \
  --top-k 50 \
  --epochs 1
```

#### Recomendado (desbalance): `pos_weight`

```bash
uv run python ptbxl_scp_multilabel_inception1d.py \
  --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1" \
  --top-k 50 \
  --epochs 20 \
  --use-pos-weight
```

#### Ajuste de threshold (F1)

`--threshold 0.5` puede ser conservador. Prueba valores más bajos:

```bash
uv run python ptbxl_scp_multilabel_inception1d.py \
  --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1" \
  --top-k 50 \
  --epochs 20 \
  --use-pos-weight \
  --threshold 0.3
```

#### Early stopping (si lo activaste en tu script)

Si tu script incluye `--patience` y `--min-delta`, puedes usar:

```bash
uv run python ptbxl_scp_multilabel_inception1d.py \
  --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1" \
  --top-k 50 \
  --epochs 100 \
  --use-pos-weight \
  --threshold 0.3 \
  --patience 5 \
  --min-delta 0.0005
```

---

## Manual corto para retomar el proyecto (checklist)

Cuando vuelvas a este repo más adelante:

1) **Ir a la carpeta**
```bash
cd /ruta/a/Strodthoff-2021
```

2) **Verificar uv y el entorno**
```bash
uv --version
uv run python -V
```

3) **Verificar que PTB-XL está donde el script espera**
```bash
ls -lah ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1 | head
```

4) **Smoke test (rápido)**
```bash
uv run python ptbxl_scp_multilabel_inception1d.py \
  --root "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1" \
  --top-k 50 --epochs 1 \
  --max-train 200 --max-val 200 --max-test 200
```

5) **Entrenamiento “real”**
- sube `--epochs`
- activa `--use-pos-weight`
- ajusta `--threshold`
- (opcional) early stopping

---

## Ejecutar en otro equipo / servidor (ej. cluster Faraday)

A continuación un paso a paso genérico (asumiendo **Linux + SLURM**). Ajusta los nombres de partición/colas según tu cluster.

### 1) Preparar el repo en el cluster

**Opción A: clonar desde GitHub**
```bash
git clone <URL_DE_TU_REPO_O_FORK>
cd Strodthoff-2021
```

**Opción B: copiar desde tu máquina**
```bash
# desde tu laptop
rsync -av Strodthoff-2021/ usuario@faraday:/ruta/destino/Strodthoff-2021/
```

### 2) Preparar el dataset en el cluster

Recomendación: pon PTB-XL en un filesystem rápido (ej. `$SCRATCH`).

```bash
mkdir -p $SCRATCH/datasets
# copiar desde tu laptop (ejemplo)
rsync -av ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1/ \
  usuario@faraday:$SCRATCH/datasets/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1/
```

Luego usarás `--root "$SCRATCH/datasets/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"`.

### 3) Crear entorno con `uv` en el cluster

Si el cluster permite `curl` y escribir en `$HOME`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"

cd /ruta/a/Strodthoff-2021
uv python install 3.11
uv venv --python 3.11
uv pip install -U pip
uv pip install numpy pandas wfdb scikit-learn torch
```

> Si el cluster NO permite descargas externas, alternativa típica: usar módulos del sistema (`module load python/3.11`) y crear un venv tradicional; luego instalar paquetes desde un mirror interno. El objetivo final es que `python`, `torch`, `wfdb`, `numpy`, `pandas`, `sklearn` estén disponibles.

### 4) Correr un job SLURM (ejemplo)

Crea un archivo `run_inception.slurm` (en el cluster) con este contenido:

```bash
#!/bin/bash
#SBATCH --job-name=ptbxl_inception
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

# (opcional) si usas GPU, agrega lo requerido por tu cluster
# SBATCH --gres=gpu:1

set -euo pipefail

mkdir -p logs

# Asegurar uv en PATH
source "$HOME/.local/bin/env" || true

cd /ruta/a/Strodthoff-2021

DATA_ROOT="$SCRATCH/datasets/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"

uv run python ptbxl_scp_multilabel_inception1d.py \
  --root "$DATA_ROOT" \
  --top-k 50 \
  --epochs 50 \
  --use-pos-weight \
  --threshold 0.3 \
  --patience 5 \
  --min-delta 0.0005
```

Enviar el job:
```bash
sbatch run_inception.slurm
```

Ver logs:
```bash
tail -f logs/ptbxl_inception-<JOBID>.out
```

---

## Troubleshooting (comunes)

### `--root` incorrecto
Si el script no encuentra archivos, verifica que `--root` apunta a la carpeta donde existen `ptbxl_database.csv`, `scp_statements.csv` y `records100/`.

### `wfdb.rdsamp` falla
Suele ser por:
- ruta incorrecta
- archivos incompletos
- permisos

### Rendimiento lento
- En macOS, manten `num_workers=0` (es lo más estable).
- En cluster, puedes aumentar CPU y/o batch size.

### Métricas AUROC/AUPRC salen `nan`
En subsets muy pequeños, algunas clases quedan con todos 0s o todos 1s → AUROC/AUPRC no se puede definir para esa clase.

---

## Créditos

- Strodthoff et al. (2021) por el trabajo original.
- `helme/ecg_ptbxl_benchmarking` por el repo base de benchmarking.
- `Bsingstad/Strodthoff-2021` por la guía de replicación.

---

## Licencia

Revisa la licencia del repositorio original y las dependencias utilizadas.

