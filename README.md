# NeuralPricer

A neural network pipeline for pricing American-style equity options. The model learns to price calls and puts from market data fetched via Yahoo Finance, benchmarks itself against the Cox–Ross–Rubinstein (CRR) binomial tree, and exposes a command-line interface for the full workflow: fetch → preprocess → train → evaluate → greeks.

---

## Table of Contents

1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Requirements](#requirements)
4. [Installation](#installation)
5. [Pipeline Walkthrough](#pipeline-walkthrough)
   - [1. Fetch](#1-fetch)
   - [2. Preprocess](#2-preprocess)
   - [3. Train](#3-train)
   - [4. Evaluate](#4-evaluate)
   - [5. Greeks](#5-greeks)
6. [Model Architecture](#model-architecture)
7. [Features & Target](#features--target)
8. [Baseline: CRR Binomial Tree](#baseline-crr-binomial-tree)
9. [Numerical Greeks](#numerical-greeks)
10. [Configuration Reference](#configuration-reference)
11. [Output Files](#output-files)

---

## Overview

Traditional closed-form pricing models (Black–Scholes) cannot price early-exercise (American) options exactly, and tree methods such as CRR are slow for large option chains. This project trains a multilayer perceptron (MLP) directly on live market bid/ask quotes, letting it implicitly learn the early-exercise premium as well as market microstructure effects such as bid-ask spreads and liquidity skews.

Key design choices:

| Choice | Detail |
|---|---|
| **Target** | `mid_price / spot` (spot-normalised price) so the network learns a scale-invariant payoff |
| **Feature set** | Log-moneyness, time to expiry, implied vol, risk-free rate, option type |
| **Normalisation** | Per-feature z-score computed on the training set, stored inside the model checkpoint |
| **Split** | Chronological (time-based) to prevent look-ahead leakage |
| **Benchmark** | CRR binomial tree with 200 steps using identical inputs |

---

## Project Structure

```
options_nn/
├── main.py              # Unified CLI entry point
├── train.py             # Training loop, checkpointing, early stopping
├── evaluate.py          # Test-set evaluation & mispricing report
├── greeks.py            # Numerical Greeks via finite differences
├── requirements.txt     # Python dependencies
│
├── data/
│   ├── fetch.py         # Yahoo Finance options chain downloader
│   └── preprocess.py    # Feature engineering, filtering, and train/val/test split
│
├── models/
│   ├── network.py       # OptionsPricingNet, FeatureNormalizer, OptionsDataset
│   └── baseline.py      # CRR binomial tree implementation
│
├── checkpoints/         # Saved model weights (model_best.pt written here)
├── data/                # Raw and processed Parquet files
└── outputs/             # Evaluation CSVs and training logs
```

---

## Requirements

- Python 3.10+
- PyTorch 2.2+
- See [requirements.txt](requirements.txt) for the full pinned list

```
yfinance>=0.2.40
pandas>=2.0.0
numpy>=1.26.0
pyarrow>=14.0.0
torch>=2.2.0
scikit-learn>=1.4.0
tqdm>=4.66.0
```

---

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd options_nn

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

CUDA is used automatically if available. To pin a specific device, pass `--device cuda` or `--device cpu` to the `train` command.

---

## Pipeline Walkthrough

All commands are run through the unified `main.py` entry point:

```bash
python main.py <command> [options]
```

### 1. Fetch

Download the full options chain for a ticker from Yahoo Finance and save it as a Parquet file. The risk-free rate is sourced from the 13-week T-bill yield (`^IRX`), with a fallback of 5%.

```bash
python main.py fetch \
    --ticker SPY \
    --output data/raw.parquet \
    --pause 0.5
```

| Argument | Default | Description |
|---|---|---|
| `--ticker` | `SPY` | Equity ticker symbol |
| `--output` | `data/raw.parquet` | Output path for raw data |
| `--pause` | `0.5` | Seconds to sleep between expiry requests (rate limiting) |
| `--verbose` | off | Enable DEBUG logging |

The fetcher iterates over every available expiry date, skipping expired contracts. Each row records: `bid`, `ask`, `impliedVolatility`, `strike`, `option_type`, `expiry`, `spot`, `risk_free_rate`, `fetch_date`.

---

### 2. Preprocess

Engineer features, apply quality filters, and split into train/val/test sets using a chronological split (no shuffling across time boundaries).

```bash
python main.py preprocess \
    --input data/raw.parquet \
    --output data/processed.parquet \
    --val-frac 0.10 \
    --test-frac 0.10
```

| Argument | Default | Description |
|---|---|---|
| `--input` | `data/raw.parquet` | Path to raw Parquet |
| `--output` | `data/processed.parquet` | Path to write processed Parquet |
| `--val-frac` | `0.10` | Fraction of data held out for validation |
| `--test-frac` | `0.10` | Fraction of data held out for testing |

**Filters applied** (rows failing any filter are dropped):

| Filter | Rule |
|---|---|
| Zero bid/ask | `bid > 0` and `ask > 0` |
| Positive mid | `mid_price > 0` |
| Valid IV | `sigma > 0` and `isfinite(sigma)` |
| Minimum expiry | `days_to_expiry >= 7` |
| Moneyness bounds | `log(S/K) ∈ [−1.5, 1.5]` |
| Spread fraction | `spread / mid_price <= 0.50` |
| Valid target | `price_norm > 0` and finite |

---

### 3. Train

Train the MLP on the processed data. Validation RMSE is monitored every epoch; the best checkpoint is saved automatically. Training stops early when validation loss does not improve for `--patience` epochs.

```bash
python main.py train \
    --processed data/processed.parquet \
    --checkpoint-dir checkpoints \
    --log outputs/training_log.csv \
    --epochs 200 \
    --batch-size 512 \
    --lr 1e-3 \
    --hidden-dim 256 \
    --n-layers 4 \
    --dropout 0.1 \
    --patience 20 \
    --device auto
```

| Argument | Default | Description |
|---|---|---|
| `--processed` | `data/processed.parquet` | Processed data path |
| `--checkpoint-dir` | `checkpoints` | Directory to save `model_best.pt` |
| `--log` | `outputs/training_log.csv` | Per-epoch CSV log |
| `--epochs` | `200` | Maximum training epochs |
| `--batch-size` | `512` | Mini-batch size |
| `--lr` | `1e-3` | Initial Adam learning rate |
| `--hidden-dim` | `256` | Hidden units per layer |
| `--n-layers` | `4` | Number of hidden layers |
| `--dropout` | `0.1` | Dropout rate (applied after each hidden layer) |
| `--patience` | `20` | Early-stopping patience (epochs) |
| `--device` | `auto` | `auto`, `cpu`, or `cuda` |

The learning rate follows a cosine annealing schedule that decays from `lr` to `lr / 100` over the full epoch budget. Gradient norms are clipped to 1.0. Feature statistics (mean and standard deviation) are computed on the training set and saved inside the checkpoint so the model is self-contained.

---

### 4. Evaluate

Run the trained model on the held-out test set and compare predictions against the CRR binomial tree and market mid-prices. Outputs a ranked mispricing CSV.

```bash
python main.py evaluate \
    --processed data/processed.parquet \
    --checkpoint checkpoints/model_best.pt \
    --output outputs/mispricings.csv \
    --hidden-dim 256 \
    --n-layers 4 \
    --crr-steps 200 \
    --top-n 20
```

| Argument | Default | Description |
|---|---|---|
| `--processed` | `data/processed.parquet` | Processed data path |
| `--checkpoint` | `checkpoints/model_best.pt` | Model checkpoint |
| `--output` | `outputs/mispricings.csv` | Output CSV path |
| `--hidden-dim` | `256` | Must match training value |
| `--n-layers` | `4` | Must match training value |
| `--crr-steps` | `200` | Binomial tree steps |
| `--top-n` | `20` | Number of largest mispricings to print |

The output CSV includes `nn_price`, `crr_price`, `mid_price`, `nn_mispricing`, `crr_mispricing`, and `nn_abs_misprice` for every test row.

---

### 5. Greeks

Compute Delta, Gamma, Vega, and Theta for a single option using central-difference finite differences applied through the model.

```bash
python main.py greeks \
    --checkpoint checkpoints/model_best.pt \
    --S 530.00 \
    --K 540.00 \
    --T 0.25 \
    --sigma 0.18 \
    --r 0.05 \
    --type call
```

| Argument | Default | Description |
|---|---|---|
| `--checkpoint` | `checkpoints/model_best.pt` | Model checkpoint |
| `--hidden-dim` | `256` | Must match training value |
| `--n-layers` | `4` | Must match training value |
| `--S` | required | Current spot price ($) |
| `--K` | required | Strike price ($) |
| `--T` | required | Time to expiry in years (e.g. `0.25` = 3 months) |
| `--sigma` | required | Implied volatility (e.g. `0.20` for 20%) |
| `--r` | `0.05` | Risk-free rate (e.g. `0.05` for 5%) |
| `--type` | `call` | `call` or `put` |

Example output:

```
Model price : $4.2173
Delta       : +0.382541
Gamma       : +0.012034
Vega        : +0.083210  (per 1% sigma move)
Theta       : -0.041822  ($ / calendar day)
```

---

## Model Architecture

`OptionsPricingNet` is a fully-connected MLP with the following structure:

```
Input (5 features)
  └─ FeatureNormalizer  (z-score, baked into checkpoint)
       └─ [Linear → BatchNorm1d → ReLU → Dropout] × n_layers
            └─ Linear (1 output)
                 └─ clamp(min=0)   (option prices are non-negative)
```

The network predicts `mid_price / spot` (spot-normalised price). To recover the dollar price the output is multiplied by the spot price at inference time.

The `FeatureNormalizer` is an `nn.Module` with registered buffers (`mean`, `std`) so the training-set statistics travel with the model weights in the `.pt` checkpoint.

---

## Features & Target

| Column | Formula | Meaning |
|---|---|---|
| `moneyness` | $\ln(S / K)$ | Log-moneyness; 0 = at-the-money |
| `T` | `days_to_expiry / 365` | Time to expiry in years |
| `sigma` | `impliedVolatility` | Market-implied volatility |
| `r` | `risk_free_rate` | Annualised risk-free rate |
| `option_type_num` | `1.0` if put, `0.0` if call | Option type indicator |
| **`price_norm`** *(target)* | `mid_price / spot` | Spot-normalised option price |

---

## Baseline: CRR Binomial Tree

`models/baseline.py` implements a standard Cox–Ross–Rubinstein recombining binomial tree with early-exercise (American) check at every node:

$$u = e^{\sigma\sqrt{\Delta t}}, \quad d = \frac{1}{u}, \quad p = \frac{e^{r\Delta t} - d}{u - d}$$

At each backward-induction step the node value is:

$$V_i = \max\!\left( \text{intrinsic},\; e^{-r\Delta t}\!\left(p\, V_{i+1} + (1-p)\, V_i\right) \right)$$

With 200 steps this achieves sub-cent accuracy for most strikes and is used as the benchmark in `evaluate`.

---

## Numerical Greeks

Greeks are computed via **central finite differences** applied through the forward pass of the trained model:

| Greek | Formula |
|---|---|
| **Delta** $\Delta$ | $\dfrac{P(S+\varepsilon_S) - P(S-\varepsilon_S)}{2\varepsilon_S}$ |
| **Gamma** $\Gamma$ | $\dfrac{P(S+\varepsilon_S) - 2P(S) + P(S-\varepsilon_S)}{\varepsilon_S^2}$ |
| **Vega** $\nu$ | $\dfrac{P(\sigma+\varepsilon_\sigma) - P(\sigma-\varepsilon_\sigma)}{2\varepsilon_\sigma} \times 0.01$ (per 1% move) |
| **Theta** $\Theta$ | $-\dfrac{P(T+\varepsilon_T) - P(T-\varepsilon_T)}{2\varepsilon_T} \div 365$ ($ / calendar day) |

Step sizes default to 1% of the input value, with small absolute floors to avoid division by zero.

---

## Configuration Reference

The table below lists every CLI flag across all sub-commands.

| Sub-command | Flag | Default | Type |
|---|---|---|---|
| `fetch` | `--ticker` | `SPY` | `str` |
| `fetch` | `--output` | `data/raw.parquet` | `path` |
| `fetch` | `--pause` | `0.5` | `float` |
| `preprocess` | `--input` | `data/raw.parquet` | `path` |
| `preprocess` | `--output` | `data/processed.parquet` | `path` |
| `preprocess` | `--val-frac` | `0.10` | `float` |
| `preprocess` | `--test-frac` | `0.10` | `float` |
| `train` | `--processed` | `data/processed.parquet` | `path` |
| `train` | `--checkpoint-dir` | `checkpoints` | `path` |
| `train` | `--log` | `outputs/training_log.csv` | `path` |
| `train` | `--epochs` | `200` | `int` |
| `train` | `--batch-size` | `512` | `int` |
| `train` | `--lr` | `1e-3` | `float` |
| `train` | `--hidden-dim` | `256` | `int` |
| `train` | `--n-layers` | `4` | `int` |
| `train` | `--dropout` | `0.1` | `float` |
| `train` | `--patience` | `20` | `int` |
| `train` | `--device` | `auto` | `str` |
| `evaluate` | `--processed` | `data/processed.parquet` | `path` |
| `evaluate` | `--checkpoint` | `checkpoints/model_best.pt` | `path` |
| `evaluate` | `--output` | `outputs/mispricings.csv` | `path` |
| `evaluate` | `--hidden-dim` | `256` | `int` |
| `evaluate` | `--n-layers` | `4` | `int` |
| `evaluate` | `--crr-steps` | `200` | `int` |
| `evaluate` | `--top-n` | `20` | `int` |
| `greeks` | `--checkpoint` | `checkpoints/model_best.pt` | `path` |
| `greeks` | `--hidden-dim` | `256` | `int` |
| `greeks` | `--n-layers` | `4` | `int` |
| `greeks` | `--S` | required | `float` |
| `greeks` | `--K` | required | `float` |
| `greeks` | `--T` | required | `float` |
| `greeks` | `--sigma` | required | `float` |
| `greeks` | `--r` | `0.05` | `float` |
| `greeks` | `--type` | `call` | `call\|put` |

All sub-commands accept `--verbose` to enable DEBUG-level logging.

---

## Output Files

| Path | Created by | Contents |
|---|---|---|
| `data/raw.parquet` | `fetch` | Raw options chain with spot, rate, and timestamps |
| `data/processed.parquet` | `preprocess` | Engineered features, filtered rows, with a `split` column (`train`/`val`/`test`) |
| `checkpoints/model_best.pt` | `train` | Best model weights (lowest validation loss) |
| `outputs/training_log.csv` | `train` | Per-epoch: `epoch`, `train_loss`, `val_loss`, `val_rmse`, `lr` |
| `outputs/mispricings.csv` | `evaluate` | Per-row NN price, CRR price, market mid-price, and mispricing metrics |
