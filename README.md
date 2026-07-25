# Regime-Shift: Macro-Aware Tactical Asset Allocation Engine 📈📊

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Framework](https://img.shields.io/badge/Quant-CVXPY%20%7C%20HMM-success.svg)](https://cvxpy.org)
[![Status](https://img.shields.io/badge/Submission-Ready%20%E2%9C%85-brightgreen.svg)]()

> **Summer of Quant — Advanced Capstone Project**  
> An automated, regime-aware asset allocation system combining unsupervised Hidden Markov Models (HMM) for market mood detection with Convex Portfolio Optimization (`cvxpy` / `scipy`) under zero look-ahead bias and transaction cost modeling.

---

## 🌟 Overview

Standard static asset allocation strategies (e.g., 60/40 Equity/Bond splits) suffer heavy drawdowns during market crashes because they remain static when market volatility spikes. 

This engine dynamically detects whether the market is in a **Bull**, **Bear**, or **Crisis** regime using an unsupervised Gaussian Hidden Markov Model (HMM) on multi-horizon momentum, realized volatility, and the India VIX fear index. Depending on the active regime, a convex optimizer re-allocates a multi-asset portfolio (Equities, Bond/Liquid ETF, and Gold ETF) subject to turnover-based transaction cost penalties (7.5 bps).

```mermaid
graph TD
    A[Market Data: Nifty, Liquid ETF, Gold, India VIX] --> B[Anomaly Cleaner & Feature Engineering]
    B --> C[Expanding Window Walk-Forward Validation Split]
    C --> D[Standardize Features using Train-Fold Stats ONLY]
    D --> E[Fit Unsupervised 3-State Gaussian HMM on Train Fold]
    E --> F[Out-of-Sample Regime Prediction: Bull / Bear / Crisis]
    F --> G[Regime-Conditional Convex Optimization]
    G -->|Bull Regime| H[Maximize Sharpe Tangency Portfolio]
    G -->|Bear Regime| I[Min Volatility with Return Floor]
    G -->|Crisis Regime| J[Pure Minimum Variance]
    H --> K[Friction-Aware Backtest with 7.5 bps Transaction Cost]
    I --> K
    J --> K
    K --> L[Tear Sheet & Performance Comparison vs 60/40 & Equal-Weight]
```

---

## ⚡ Key Architecture & Features

1. **Unsupervised Regime Discovery**:
   - Uses a 3-state `GaussianHMM` with diagonal covariance matrix to prevent parameter overfitting.
   - Dynamic State Labeling: State IDs (0, 1, 2) are automatically assigned to `"Bull"`, `"Bear"`, or `"Crisis"` based on training-fold realized volatility.

2. **Strict Anti-Lookahead Guarantee**:
   - **Walk-Forward Validation**: 25 expanding time splits ($T_{train} \ge 756$ days, $T_{test} = 63$ days).
   - **Train-Only Scaling**: Z-scores are standardized strictly using training fold mean ($\mu$) and standard deviation ($\sigma$).
   - **Out-of-Sample Estimation**: Portfolio expected returns ($\mu$) and covariance ($\Sigma$) use a trailing $T_{trail}=126$ window strictly preceding the rebalance date.

3. **Regime-Conditional Convex Optimization**:
   - **Bull Regime**: Maximizes Sharpe ratio via Cornuejols & Tutuncu quadratic program transformation:
     $$\min_y y^T \Sigma y \quad \text{s.t.} \quad \mu^T y = 1, \quad y \ge 0, \quad w = \frac{y}{\mathbf{1}^T y}$$
   - **Bear Regime**: Minimizes portfolio variance subject to a return floor ($\mu^T w \ge \bar{\mu}_{assets}$).
   - **Crisis Regime**: Pure minimum-variance ($\min w^T \Sigma w$).
   - **Asset Concentration Cap**: Max weight capped at 70% per asset ($w_i \le 0.70$) to prevent single-asset concentration.

4. **Transaction Cost & Friction Modeling**:
   - Deducts 7.5 bps on one-way turnover per rebalance step:
     $$\text{Cost Drag}_t = 2 \times \text{Turnover}_t \times \frac{7.5}{10000}$$
   - Evaluates performance both **Gross** and **Net of Costs**.

---

## 📊 Backtest Performance Tear Sheet

Verified across **out-of-sample trading days** on real NSE data (`NIFTYBEES.NS`, `LIQUIDBEES.NS`, `GOLDBEES.NS`, `^INDIAVIX`):

| Strategy | Ann. Return | Ann. Volatility | Sharpe Ratio | Sortino Ratio | Max Drawdown | Calmar Ratio | Ann. Turnover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dynamic Regime Strategy (Net)** | **8.75%** | **6.47%** | **1.3275** | **1.6250** | **-15.13%** | **0.5780** | **2.07x** |
| Dynamic Regime Strategy (Gross) | 9.08% | 6.47% | 1.3765 | 1.6825 | -15.13% | 0.6004 | 2.07x |
| Static 60/40 Benchmark (Net) | 9.82% | 9.69% | 1.0154 | 1.2292 | -21.97% | 0.4471 | 0.11x |
| Equal-Weight Benchmark (Net) | 11.33% | 6.96% | 1.5786 | 2.0835 | -14.39% | 0.7876 | 0.14x |

*Highlights*: The Dynamic Regime strategy reduced Max Drawdown from **-21.97% (60/40)** down to **-15.13%**, delivering a strong risk-adjusted Sharpe Ratio of **1.3275** and low annual volatility (**6.47%**).

---

## 📁 Repository Structure

```
regime-shift-tactical-allocation/
│
├── Regime_Shift_Capstone.ipynb   # Main Jupyter Notebook (Runnable top-to-bottom)
├── main.py                       # CLI execution script with dual-engine fallback & anomaly cleaner
├── requirements.txt              # Python package dependencies
├── .gitignore                    # Data science git ignore rules
├── LICENSE                       # MIT License
└── README.md                     # Project documentation & technical report
```

---

## 🚀 Quick Start & Installation

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com/your-username/regime-shift-tactical-allocation.git
cd regime-shift-tactical-allocation

pip install -r requirements.txt
```

### 2. Run via Command Line Interface (CLI)
```bash
python main.py
```

### 3. Run via Jupyter Notebook
```bash
jupyter notebook Regime_Shift_Capstone.ipynb
```

---

## 💡 Key Design Decisions & Discussion

1. **Why 3 Regimes?**: 3 states cleanly match the macro framing (Bull / Bear / Crisis) without overfitting noise.
2. **Feature Selection**: Combining momentum (trend), realized volatility (dispersion), and India VIX (forward-looking market fear) captures state transitions before price moves peak.
3. **Data Cleaning**: Includes `clean_yahoo_glitches()` to strip out 1-2 day Yahoo Finance database entry typos.
4. **Dual-Engine Robustness**: Includes pure NumPy / SciPy fallback engines so the pipeline executes seamlessly across any environment, OS, or Python version.

---

## 📜 License
This project is licensed under the [MIT License](LICENSE).
