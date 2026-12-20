# Yield Prediction with Physics-Informed Models

## Overview

This project investigates semiconductor yield prediction
using machine learning and physics-informed modelling.

The research covers two problems:

- Predicting production failures using the UCI SECOM dataset.
- Estimating crystal yield using the Scheil equation and
  machine learning models.

## Environment

- Python 3.12.10
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Jupyter
- PyTorch (CPU)
- Pytest

## Project Structure

| Directory | Purpose |
|-----------|---------|
| src/yieldpred/ | Reusable Python modules |
| scripts/ | Data download and utility scripts |
| notebooks/ | Research experiments |
| tests/ | Automated tests |
| data/raw/ | Original datasets |
| results/ | Experiment results and figures |
| reports/ | Research documentation |

## Setup

Run the following commands from the project root
using PowerShell.

### Create a virtual environment

```powershell
python -m venv .venv
```

### Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

### Install the local package

```powershell
python -m pip install -e .
```

### Verify dependencies

```powershell
python -m pip check
```

## Dataset

The SECOM dataset is available from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/179/secom).

License: CC BY 4.0.

## Reproducibility

The project uses a dedicated virtual environment and
pinned dependency versions to support reproducible
experiments.

## Research Log

Research activities, experimental results and
limitations are documented in LOG.md.

