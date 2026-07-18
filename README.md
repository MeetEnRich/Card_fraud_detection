# Fraud Detection System
### Adaptive Unsupervised Streaming Framework for Payment Card Fraud Detection

---

## Overview

This project implements an **Adaptive Unsupervised Streaming Framework** for real-time payment card fraud detection. Unlike traditional batch-based models that require periodic retraining, this framework processes transactions one at a time in a continuous stream — updating its understanding of normality with every arriving transaction, without ever storing historical data.

The system is built around three core components:

- **Half-Space Trees (HST)** — the primary anomaly scoring engine, designed for high-velocity streaming data
- **ADWIN (Adaptive Windowing)** — automated concept drift detection that monitors the score stream for distributional shifts
- **Quantile-based Adaptive Threshold** — a dynamic decision boundary that recalibrates continuously based on the current stream density

A baseline **Isolation Forest** model is also implemented for comparative evaluation.

---

## Project Structure

```
fraud_detection_system/
│
├── data/
│   └── creditcard.csv              ← MLG-ULB dataset (download separately)
│
├── notebooks/
│   └── fraud_detection.ipynb       ← Main notebook (all implementation)
│
├── app.py                          ← Real-Time Streamlit Streaming Dashboard
├── .streamlit/
│   └── config.toml                 ← Enterprise Dark Mode UI configuration
│
├── src/                            ← Reserved for future modular extensions
│
├── outputs/
│   ├── dataset_distribution.png    ← Class imbalance + amount distribution
│   ├── iforest_confusion_matrix.png
│   ├── iforest_roc_curve.png
│   ├── hst_confusion_matrix.png
│   ├── combined_roc_curve.png
│   ├── score_distribution.png      ← Anomaly score separation by class
│   ├── adwin_drift_detection.png   ← Drift timeline visualisation
│   ├── results.csv                 ← Per-transaction scores and predictions
│   ├── drift_events.csv            ← All detected drift event indices
│   └── metrics_summary.txt        ← Final metrics comparison
│
└── venv/                           ← Python virtual environment (created during setup)
```

---

## Dataset

This project uses the **MLG-ULB Credit Card Fraud Detection Dataset**, compiled by the Machine Learning Group at Université Libre de Bruxelles.

| Attribute | Detail |
|---|---|
| Total transactions | 284,807 |
| Fraudulent transactions | 492 (0.172%) |
| Features | V1–V28 (PCA-transformed), Time, Amount, Class |
| Time period | 48 hours (September 2013) |

**Download the dataset here:**
👉 https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

After downloading, place `creditcard.csv` inside the `data/` folder.

---

## Requirements

### Hardware

| Component | Minimum | Recommended |
|---|---|---|
| Processor | Intel Core i3 | Intel Core i5 or higher |
| RAM | 4 GB | 8 GB |
| Storage | 10 GB free | SSD preferred |
| OS | Windows 10 / Ubuntu 20.04 | Windows 11 / Ubuntu 22.04 |

> **Note:** No GPU required. The framework runs entirely on CPU.

### Software

| Tool | Version |
|---|---|
| Python | 3.10 or higher |
| pip | Latest |
| VS Code (recommended) | Latest |

---

## Setup Instructions

### Step 1 — Clone or Download the Project

If you have Git installed:
```bash
git clone <https://github.com/MeetEnRich/Card_fraud_detection.git>
cd fraud_detection_system
```

Or download and extract the project ZIP, then open a terminal inside the `fraud_detection_system` folder.

---

### Step 2 — Create the Virtual Environment

```bash
python -m venv venv
```

---

### Step 3 — Activate the Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

**Mac / Linux:**
```bash
source venv/bin/activate
```

You should see `(venv)` at the start of your terminal prompt. This confirms the environment is active.

---

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required libraries. Full version list:

| Library | Version | Purpose |
|---|---|---|
| river | 0.24.2 | HST, ADWIN, MinMaxScaler |
| scikit-learn | 1.8.0 | Isolation Forest, metrics |
| pandas | 2.3.3 | Dataset loading |
| numpy | 2.4.4 | Numerical operations |
| matplotlib | 3.10.9 | Visualisations |
| seaborn | 0.13.2 | Confusion matrix heatmaps |
| notebook / ipykernel | Latest | Jupyter environment |
| kafka-python | 2.3.1 | Streaming demo |
| streamlit | Latest | Real-Time Interactive Dashboard |
| altair | Latest | Dynamic dashboard charts |

---

### Step 5 — Place the Dataset

Copy `creditcard.csv` into the `data/` folder:

```
fraud_detection_system/
└── data/
    └── creditcard.csv     ← place here
```

---

### Step 6 — Open the Notebook

**Option A — VS Code (recommended):**
```bash
code .
```
Open `notebooks/fraud_detection.ipynb` in VS Code. When prompted to select a kernel, choose the `venv` environment.

**Option B — JupyterLab in browser:**
```bash
jupyter lab
```
Navigate to `notebooks/fraud_detection.ipynb` in the browser interface.

---

## Running the Real-Time Dashboard (Recommended for Presentation)

The project includes a fully interactive, Enterprise Cybersecurity Dark Mode dashboard built with Streamlit. This dashboard simulates a live transaction feed, piping data through the pre-trained Half-Space Trees model in real-time.

To launch the presentation dashboard:
1. Ensure your virtual environment is active.
2. Run the following command in the terminal:
   ```bash
   streamlit run app.py
   ```
3. A browser window will open automatically at `http://localhost:8501`.

**Dashboard Features:**
- **Live Risk Distribution:** A real-time Altair scatter plot mapping transaction sequences against anomaly scores, with a dynamically drawn 99.8th percentile threshold line.
- **Threat Intelligence Feed:** A strictly mathematical alert feed that instantly identifies the principal component (V1-V28) causing the extreme variance for any flagged anomaly.
- **Silent Warm-up Phase:** The dashboard instantly and invisibly pre-trains on the first 5,000 transactions upon load, ensuring the live stream starts cleanly without a burst of initial false positives.
- **Static Evaluation Expander:** Instantly access pre-computed static evaluation charts (ROC curves, ADWIN drift detection, and confusion matrices) without leaving the live simulation view.

---

## Running the Core Notebook (Training & Evaluation)

The notebook is organised into **19 cells** that implement the full pipeline in sequence. Run them top to bottom using **Shift + Enter** on each cell.

| Cell | Description | Est. Runtime |
|---|---|---|
| 1 | Imports and environment check | < 5 sec |
| 2 | Load and inspect dataset | < 5 sec |
| 3 | Dataset visualisation | < 10 sec |
| 4 | Baseline Isolation Forest training | 30–60 sec |
| 5 | Isolation Forest confusion matrix | < 5 sec |
| 6 | Isolation Forest ROC curve | < 5 sec |
| 7 | HST streaming pipeline | ~25–35 min |
| 8 | HST metrics | < 5 sec |
| 9 | Threshold optimisation | < 5 sec |
| 10 | Extended threshold search | < 5 sec |
| 11 | Apply optimal threshold | < 5 sec |
| 12 | HST confusion matrix | < 5 sec |
| 13 | Combined ROC curve | < 5 sec |
| 14 | Anomaly score distribution | < 5 sec |
| 15 | ADWIN drift simulation | < 30 sec |
| 16 | ADWIN drift visualisation | < 10 sec |
| 17 | Save results and comparison table | < 5 sec |
| 18 | Outputs verification | < 5 sec |
| 19 | Kafka-style streaming demo | ~5–10 sec |

> **Important:** Cell 7 is the longest-running cell (~30 minutes). This is the full sequential streaming pipeline processing all 284,807 transactions one by one. Do not interrupt it. All subsequent cells depend on the outputs it produces.

---

## Key Results

| Metric | Isolation Forest | HST Framework |
|---|---|---|
| Precision | 0.2561 | 0.2263 |
| Recall | 0.2561 | 0.2622 |
| F1-Score | 0.2561 | 0.2429 |
| ROC-AUC | 0.9451 | 0.9349 |
| True Positives | 126 | 129 |
| False Positives | 366 | 441 |
| Memory Mode | O(n) Batch | O(1) Stream |
| Retraining Required | Yes | No |
| Drift Detection Delay 1 | N/A | 63 transactions |
| Drift Detection Delay 2 | N/A | 31 transactions |

---

## Streaming Architecture

The system uses a **Prequential (interleaved test-then-train)** evaluation protocol:

```
For each arriving transaction:
  1. Scale features (streaming MinMaxScaler)
  2. Score transaction (HST ensemble) ← BEFORE learning
  3. Compare score to adaptive threshold → classify as Fraud or Legitimate
  4. Update rolling threshold window
  5. Update HST mass counters (learn_one) ← AFTER scoring
  6. Feed score to ADWIN monitor → check for drift
  7. If drift detected → reset threshold window + log event
```

The **Kafka-style demo** (Cell 19) demonstrates this pipeline in a producer/consumer architecture using Python threading — one thread publishes transactions, another consumes and scores them concurrently.

---

## Concept Drift Detection

ADWIN monitors the rolling distribution of HST anomaly scores. When it detects a statistically significant shift in the mean of recent scores versus older scores (using the Hoeffding bound), it raises a drift alert.

In this study, two simulated drift events were injected at known positions:
- **Drift 1** at transaction 100,000 → detected after **63 transactions**
- **Drift 2** at transaction 200,000 → detected after **31 transactions**

---

## Reproducing Results

To reproduce all results from scratch:

1. Complete setup steps 1–6 above
2. Ensure `creditcard.csv` is in `data/`
3. Open `notebooks/fraud_detection.ipynb`
4. Select the `venv` kernel
5. Run all cells in order (Kernel → Restart & Run All)

All output files will be regenerated in the `outputs/` folder.

---

## Troubleshooting

**`AttributeError: 'NoneType' object has no attribute 'transform_one'`**
River 0.24.2 separates `learn_one` and `transform_one`. Call them separately:
```python
scaler.learn_one(x)
x_scaled = scaler.transform_one(x)
```

**Kernel not showing `venv`**
Run this inside the activated venv:
```bash
python -m ipykernel install --user --name=venv --display-name "Python (venv)"
```
Then restart VS Code and reselect the kernel.

**Cell 7 runs very slowly**
This is expected on the first run. The sequential pandas `iterrows()` loop processes 284,807 transactions one by one. On a standard laptop this takes 25–35 minutes. Do not interrupt — all downstream cells depend on the `hst_scores` array it produces.

**`ModuleNotFoundError`**
Ensure the virtual environment is activated (`(venv)` visible in terminal) before running the notebook. If using VS Code, confirm the correct kernel is selected in the top-right corner of the notebook.

---

## Technologies Used

- [Python](https://www.python.org/) 3.10+
- [River](https://riverml.xyz/) — Online machine learning library
- [scikit-learn](https://scikit-learn.org/) — Machine learning utilities
- [pandas](https://pandas.pydata.org/) — Data manipulation
- [matplotlib](https://matplotlib.org/) / [seaborn](https://seaborn.pydata.org/) — Visualisation
- [kafka-python](https://kafka-python.readthedocs.io/) — Streaming demo

---

## Academic Context

This system was developed as a final year project in partial fulfilment of the requirements for a Bachelor's degree. The framework addresses three specific gaps identified in the literature:

1. **Static Threshold Problem** — solved by quantile-based adaptive thresholding
2. **Concept Drift Latency Gap** — solved by ADWIN integration
3. **Resource Feasibility Gap** — solved by HST's O(1) constant memory architecture

---

## Reference
- MLG-ULB Credit Card Fraud Detection Dataset. Kaggle. https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

---

*For questions regarding this implementation, refer to the project documentation (Chapters 3 and 4) for detailed methodology and results.*