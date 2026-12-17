# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is a machine-learning and AI-powered customer support project designed to predict refund risk, classify customer support tickets, retrieve relevant policies and provide automated customer assistance.

The project uses synthetic order and ticket datasets and focuses on data analysis, feature engineering, machine learning, text classification, Retrieval-Augmented Generation (RAG), and agent-based workflows.

## Setup

### Requirements

- Python 3.13.17
- NumPy 2.2.6
- Pandas 2.2.3
- Scikit-learn 1.6.1
- Tabulate 0.9.0

### Installation

Clone the repository and navigate to the project directory.

Create and activate a virtual environment:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## How to Reproduce

Run the following commands from the project root directory.

### 1. Generate Synthetic Data

```powershell
python src/generate_data.py
```

This generates:

- `data/raw/orders.csv`
- `data/raw/tickets.csv`
- `data/raw/policies.md`

### 2. Generate Cleaned Orders Dataset

```powershell
python -c "from src.data import read_orders, clean_orders; clean_orders(read_orders()).to_csv('data/processed/orders_clean.csv', index=False)"
```

### 3. Generate Feature Dataset

```powershell
python -c "from src.data import read_orders, clean_orders; from src.features import build_features; build_features(clean_orders(read_orders())).to_csv('data/processed/orders_features.csv', index=False)"
```

## Repository Layout

```text
Swiggy-Care-Copilot/
│
├── data/
│   ├── raw/
│   │   ├── orders.csv
│   │   ├── tickets.csv
│   │   └── policies.md
│   │
│   └── processed/
│       ├── orders_clean.csv
│       └── orders_features.csv
│
├── docs/
│   ├── data_audit.md
│   └── eda_findings.md
│
├── src/
│   ├── generate_data.py
│   ├── data.py
│   └── features.py
│
├── models/
├── notebooks/
├── prompts/
├── requirements.txt
├── README.md
└── .gitignore
```

## Versions Used

| Component | Version |
|---|---|
| Python | 3.13.17 |
| NumPy | 2.2.6 |
| Pandas | 2.2.3 |
| Scikit-learn | 1.6.1 |
| Tabulate | 0.9.0 |

More project details, model evaluation results, responsible AI considerations and monitoring information will be added as the project progresses.
