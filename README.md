# Strodthoff-2021
A replication of Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL by Strodthoff et al. 2021

Original github repository: https://github.com/helme/ecg_ptbxl_benchmarking

Replication guide by: https://github.com/Bsingstad/Strodthoff-2021

---



# Strodthoff-2021

Replicación del paper **“Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL” (Strodthoff et al., 2021)**.

- Repo original: https://github.com/helme/ecg_ptbxl_benchmarking
- Guía de replicación: https://github.com/Bsingstad/Strodthoff-2021

---

## Requisitos

- **macOS / Linux / Windows**
- **Python 3.11.x (recomendado)**
  - Este proyecto usa `tensorflow` y (opcionalmente) `tensorflow-addons`. En la práctica, `tensorflow-addons` funciona de forma más estable con **Python 3.11**.
- VS Code (opcional, recomendado para notebooks)

> Nota: `os` y `zipfile` **NO se instalan** (son parte de la librería estándar de Python).

---

## Instalación recomendada: `uv` (entorno reproducible)

### 1) Instalar `uv`

**macOS / Linux**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Luego abre una terminal nueva o carga el PATH:
```bash
source "$HOME/.local/bin/env"
```

Verifica:
```bash
uv --version
```

> Si `uv` no aparece, asegúrate de que `~/.local/bin` esté en tu `PATH`.

---

## Crear el entorno del proyecto

Desde la carpeta del repo:

```bash
cd /ruta/a/Strodthoff-2021
```

### 2) Crear un `.venv` con Python 3.11

```bash
# Instala Python 3.11 si no está
uv python install 3.11

# Crea el entorno virtual del proyecto
uv venv --python 3.11
```

Verifica que estás usando el Python del proyecto:
```bash
uv run python -V
uv run python -c "import sys; print(sys.executable)"
```

---

## Instalar dependencias

### 3) Instalar dependencias principales

```bash
uv pip install -U pip
uv pip install \
  wget numpy pandas seaborn scikit-learn wfdb \
  "tensorflow==2.15.*" "tensorflow-addons==0.23.0"
```

### 4) Dependencias para Jupyter / VS Code (si usarás notebooks)

```bash
uv pip install ipykernel

# (Opcional) registra el kernel para que aparezca en VS Code/Jupyter
uv run python -m ipykernel install --user \
  --name strodthoff2021-py311 \
  --display-name "strodthoff2021 (py311)"
```

---

## Verificación rápida (imports)

Ejecuta:

```bash
uv run python -c "\
import wget; \
import numpy as np; \
import os; \
import zipfile; \
import tensorflow as tf; \
import pandas as pd; \
import seaborn as sns; \
from sklearn.utils.class_weight import compute_class_weight; \
from sklearn.metrics import confusion_matrix; \
import tensorflow_addons as tfa; \
print('OK', tf.__version__)\
"
```

Si imprime `OK ...`, el entorno está listo.

---

## Usar el entorno en VS Code (Jupyter)

1. Abre el proyecto en VS Code.
2. `Cmd/Ctrl + Shift + P` → **Python: Select Interpreter**.
3. Selecciona el intérprete del proyecto:
   - `.../Strodthoff-2021/.venv/bin/python`
4. En el notebook: **Select Kernel** → elige:
   - `strodthoff2021 (py311)` (si lo registraste) o el `.venv`.

---

## Comandos útiles

- Ejecutar Python usando el venv del proyecto (sin activar manualmente):
  ```bash
  uv run python script.py
  ```

- Instalar un paquete adicional:
  ```bash
  uv pip install <paquete>
  ```

- Listar paquetes instalados:
  ```bash
  uv pip list
  ```

- Actualizar dependencias (según tus requerimientos):
  ```bash
  uv pip install -U <paquete>
  ```

---

## Troubleshooting

### 1) `No module named pip`
Tu `.venv` se creó incompleta. Recréala:

```bash
rm -rf .venv
uv venv --python 3.11
uv pip install -U pip
```

### 2) VS Code usa otro Python (conda/base, pyenv, 3.13, etc.)
Asegúrate de seleccionar `.../.venv/bin/python` en **Python: Select Interpreter**.

### 3) `pip install os` o `uv pip install os` falla
`os` (y `zipfile`) son módulos estándar: solo se importan, no se instalan.

### 4) TensorFlow no instala en tu versión de Python
Usa **Python 3.11** para este proyecto (sección “Crear el entorno del proyecto”).

---

## Créditos

- Strodthoff et al. (2021) por el trabajo original.
- `helme/ecg_ptbxl_benchmarking` por el repositorio base.
- `Bsingstad/Strodthoff-2021` por la guía de replicación.

---

## Licencia

Revisa la licencia del repositorio original y las dependencias utilizadas.