# Yield Prediction with Physics-Informed Models

Data: [UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom) (CC BY 4.0).

## Folders

| Folder | Content |
|--------|---------|
| `notebooks/` | One notebook per task: `task1_explore.ipynb` … `task6_physics_informed_ml.ipynb` |
| `results/task1/` … `results/task6/` | Tables (`.csv`), figures (`.png`) and `summary.json` of each task |
| `src/yieldpred/` | Python functions used by the notebooks |
| `scripts/download_data.py` | Downloads the SECOM data into `data/raw/` |
| `tests/` | Tests of the functions |
| `LOG.md` | Research log |

## Requirements

- Windows 10 or 11
- Python 3.12 from [python.org](https://www.python.org/downloads/)
- Internet access for the setup

## Setup (once)

Open PowerShell in the project folder (the folder that contains this `README.md`) and run:

Step 1. Create a virtual environment:

```
py -3.12 -m venv .venv
```

Step 2. Install the packages (about 5–15 minutes):

```
.venv\Scripts\python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install --no-build-isolation --no-deps -e .
```

Step 3. Download the SECOM data:

```
.venv\Scripts\python scripts\download_data.py
```

Step 4. Run the tests. All tests should pass:

```
.venv\Scripts\python -m pytest -q
```

## How to run a notebook

Run the tasks in order, 1 to 6. Each notebook must be run from the first cell to the last, because every cell uses the results of the cells above it. There are two ways:

**A. From PowerShell (one command per task).** The command runs all cells and saves the outputs in the notebook:

```
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks\<notebook name>
```

**B. In Jupyter.** Start Jupyter with `.venv\Scripts\python -m jupyter lab`, open the notebook from the `notebooks` folder and choose **Run → Run All Cells**. (In VS Code: open the notebook, select the `.venv` kernel and click **Run All**.) You can also run the cells one by one from the top with Shift+Enter.

After a notebook has run, its tables and figures appear under each cell, and its files are saved in `results/taskN/`.

## Task 1 – Explore

Loads and joins the two SECOM files; reports missing values, constant sensors, pass and fail counts, the date range, and the accuracy of always predicting pass.

Step 1. Run the notebook (about 30 seconds):

```
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks\task1_explore.ipynb
```

Step 2. See the results in the notebook and in `results/task1/`:

| File | Content |
|------|---------|
| `missing_per_column.csv` | Missing values per sensor |
| `constant_columns.csv` | Constant sensors |
| `class_distribution.png` | Number of pass and fail runs |
| `failure_rate_over_time.png` | Weekly failure rate and date range |
| `summary.json` | Dataset summary and the always-pass baseline |

## Task 2 – Time split

Trains a regularised logistic regression on the first 70% of runs by date and tests it on the last 30%.

Step 1. Run the notebook (about 1 minute):

```
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks\task2_time_split.ipynb
```

Step 2. See the results in the notebook and in `results/task2/`:

| File | Content |
|------|---------|
| `comparison.csv` | Baseline and logistic regression: balanced error rate, ROC AUC and fails caught |
| `roc_test.png` | ROC curve on the test runs |
| `confusion_matrix.png` | Confusion matrix on the test runs |

## Task 3 – Models

Compares logistic regression, random forest, gradient boosting and an SVM, with missing values and class imbalance handled inside the training data. Run Task 2 first; this notebook uses its results.

Step 1. Run the notebook (about 15–20 minutes):

```
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks\task3_models.ipynb
```

Step 2. See the results in the notebook and in `results/task3/`:

| File | Content |
|------|---------|
| `comparison.csv` | All models on the test runs |
| `cv_summary.csv` | Cross-validation AUC of every model |
| `roc_comparison.png` | ROC curves of all models |

## Task 4 – Leakage

Runs the selected model again with a random split, and with imputation and feature selection done before the split, over 5 seeds; checks which sensors stay in the top 10 over 20 bootstrap samples. Run Tasks 2 and 3 first.

Step 1. Run the notebook (about 2–3 minutes):

```
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks\task4_leakage.ipynb
```

Step 2. See the results in the notebook and in `results/task4/`:

| File | Content |
|------|---------|
| `comparison.csv` | Correct vs leaky scores, with mean and spread over 5 seeds |
| `score_comparison.png` | Correct vs leaky scores |
| `feature_stability.csv` | How often each sensor stays in the top 10 |

## Task 5 – Physics fit

Simulates 500 crystals with the Scheil equation, samples each at 4 positions with noise, and estimates the yield with straight lines and with a Scheil fit, also with moved slice positions.

Step 1. Run the notebook (about 1–2 minutes):

```
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks\task5_physics_fit.ipynb
```

Step 2. See the results in the notebook and in `results/task5/`:

| File | Content |
|------|---------|
| `estimated_vs_true.png` | Estimated vs true yield for both methods |
| `errors.png` | Errors of both methods, with nominal and moved slice positions |
| `comparison.csv` | Error of each method under each condition |

## Task 6 – Physics-informed ML

Predicts yield from the melt impurity on the realistic crystals and compares a median guess, plain ML, a network pretrained on the simulated crystals and fine-tuned, and a hybrid model. Run Task 5 first; this notebook uses its results.

Step 1. Run the notebook (about 1–2 minutes):

```
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks\task6_physics_informed_ml.ipynb
```

Step 2. See the results in the notebook and in `results/task6/`:

| File | Content |
|------|---------|
| `model_comparison.csv` | Error of every model and the median guess |
| `mae_comparison.png` | Mean absolute error of each model |
