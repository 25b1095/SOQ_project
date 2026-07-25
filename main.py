"""
Regime-Shift: Macro-Aware Tactical Asset Allocation Engine
-----------------------------------------------------------
Summer of Quant - Advanced Capstone Project

Pipeline:
  Data Acquisition -> Anomaly Cleaning -> Feature Engineering -> Walk-Forward HMM Regime Classifier
  -> Convex Portfolio Optimization (CVXPY / SciPy) -> Friction-Aware Backtest -> Metrics & Tear Sheet
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import sys

# Try importing hmmlearn, fallback to pure NumPy Gaussian HMM if unavailable
try:
    from hmmlearn import hmm
    HMM_ENGINE = "hmmlearn"
except ImportError:
    HMM_ENGINE = "numpy_fallback"
    class LightweightGaussianHMM:
        """Pure NumPy Gaussian HMM (3-state, diagonal covariance) fallback."""
        def __init__(self, n_components=3, covariance_type="diag", n_iter=100, random_state=42):
            self.n_components = n_components
            self.n_iter = n_iter
            self.random_state = random_state
            self.startprob_ = None
            self.transmat_ = None
            self.means_ = None
            self.covars_ = None

        def fit(self, X):
            n_samples, n_features = X.shape
            K = self.n_components
            self.startprob_ = np.ones(K) / K
            self.transmat_ = np.eye(K) * 0.95 + 0.05 / K
            self.transmat_ /= self.transmat_.sum(axis=1, keepdims=True)

            vol_col = 3 if n_features > 3 else 0
            sorted_idx = np.argsort(X[:, vol_col])
            splits = np.array_split(sorted_idx, K)

            self.means_ = np.zeros((K, n_features))
            self.covars_ = np.zeros((K, n_features))
            for k in range(K):
                idx = splits[k]
                self.means_[k] = np.mean(X[idx], axis=0)
                self.covars_[k] = np.var(X[idx], axis=0) + 1e-4

            for _ in range(self.n_iter):
                log_B = np.zeros((n_samples, K))
                for k in range(K):
                    diff = X - self.means_[k]
                    var = self.covars_[k]
                    log_B[:, k] = -0.5 * np.sum(np.log(2 * np.pi * var) + (diff ** 2) / var, axis=1)

                log_alpha = np.zeros((n_samples, K))
                log_alpha[0] = np.log(self.startprob_ + 1e-12) + log_B[0]
                for t in range(1, n_samples):
                    for k in range(K):
                        log_alpha[t, k] = log_B[t, k] + np.logaddexp.reduce(log_alpha[t - 1] + np.log(self.transmat_[:, k] + 1e-12))

                log_beta = np.zeros((n_samples, K))
                for t in range(n_samples - 2, -1, -1):
                    for k in range(K):
                        log_beta[t, k] = np.logaddexp.reduce(np.log(self.transmat_[k, :] + 1e-12) + log_B[t + 1] + log_beta[t + 1])

                log_gamma = log_alpha + log_beta
                log_gamma -= np.logaddexp.reduce(log_gamma, axis=1, keepdims=True)
                gamma = np.exp(log_gamma)

                gamma_sum = gamma.sum(axis=0) + 1e-12
                self.startprob_ = gamma[0] / gamma[0].sum()
                self.means_ = (gamma.T @ X) / gamma_sum[:, None]
                
                for k in range(K):
                    diff = X - self.means_[k]
                    self.covars_[k] = (gamma[:, k] @ (diff ** 2)) / gamma_sum[k] + 1e-4

                log_xi = np.zeros((n_samples - 1, K, K))
                for t in range(n_samples - 1):
                    for i in range(K):
                        for j in range(K):
                            log_xi[t, i, j] = log_alpha[t, i] + np.log(self.transmat_[i, j] + 1e-12) + log_B[t + 1, j] + log_beta[t + 1, j]
                    log_xi[t] -= np.logaddexp.reduce(log_xi[t].ravel())

                xi = np.exp(log_xi)
                self.transmat_ = xi.sum(axis=0) / gamma[:-1].sum(axis=0)[:, None]
                self.transmat_ /= self.transmat_.sum(axis=1, keepdims=True)

            return self

        def predict(self, X):
            n_samples, n_features = X.shape
            K = self.n_components
            log_B = np.zeros((n_samples, K))
            for k in range(K):
                diff = X - self.means_[k]
                var = self.covars_[k]
                log_B[:, k] = -0.5 * np.sum(np.log(2 * np.pi * var) + (diff ** 2) / var, axis=1)

            viterbi = np.zeros((n_samples, K))
            backpointer = np.zeros((n_samples, K), dtype=int)
            viterbi[0] = np.log(self.startprob_ + 1e-12) + log_B[0]

            for t in range(1, n_samples):
                for k in range(K):
                    trans_prob = viterbi[t - 1] + np.log(self.transmat_[:, k] + 1e-12)
                    backpointer[t, k] = np.argmax(trans_prob)
                    viterbi[t, k] = trans_prob[backpointer[t, k]] + log_B[t, k]

            best_path = np.zeros(n_samples, dtype=int)
            best_path[-1] = np.argmax(viterbi[-1])
            for t in range(n_samples - 2, -1, -1):
                best_path[t] = backpointer[t + 1, best_path[t + 1]]

            return best_path

# Try importing cvxpy, fallback to scipy.optimize if unavailable
try:
    import cvxpy as cp
    OPT_ENGINE = "cvxpy"
except ImportError:
    OPT_ENGINE = "scipy"
    from scipy.optimize import minimize

plt.rcParams["figure.figsize"] = (12, 4.5)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

np.random.seed(42)

# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
TICKERS = {
    "equity": "NIFTYBEES.NS",   # Nifty 50 ETF (Equities)
    "bond":   "LIQUIDBEES.NS",  # Liquid Fund ETF (Bond/Cash Proxy)
    "gold":   "GOLDBEES.NS",    # Gold ETF
}
VIX_TICKER = "^INDIAVIX"
START, END = "2015-01-01", "2025-01-01"

ASSETS = ["equity", "bond", "gold"]
COST_BPS = 7.5           # Transaction cost per rebalance (basis points)
MIN_TRAIN_SIZE = 756     # ~3 years of daily data for initial training fold
TEST_SIZE = 63           # ~1 quarter per walk-forward test fold
TRAIL_WINDOW = 126       # Trailing window (days) for mu/cov estimation
REBALANCE_EVERY = 21     # Max trading days between rebalances
MAX_WEIGHT = 0.70        # Max weight cap per asset in optimization
TRADING_DAYS = 252

MOM_WINDOWS = [21, 63, 126]
VOL_WINDOWS = [21, 63]
HMM_FEATURE_COLS = ["eq_ret", "mom_21d", "mom_63d", "vol_21d", "vol_63d", "vix", "vix_chg_21d"]

REGIME_COLORS = {"Bull": "#2ecc71", "Bear": "#e67e22", "Crisis": "#e74c3c"}

# ==========================================
# 2. DATA PIPELINE & ANOMALY CLEANER
# ==========================================
def clean_yahoo_glitches(df):
    """Clean isolated 1-2 day Yahoo Finance database ratio glitches (e.g. Dec 2019 split typos)."""
    cleaned = df.copy()
    for col in ASSETS:
        if col in cleaned.columns:
            roll_med = cleaned[col].rolling(21, min_periods=1, center=True).median()
            ratio = cleaned[col] / roll_med
            bad = (ratio < 0.5) | (ratio > 2.0)
            cleaned.loc[bad, col] = np.nan
            cleaned[col] = cleaned[col].ffill().bfill()
    return cleaned

def download_real_data(start=START, end=END):
    import yfinance as yf
    tickers = list(TICKERS.values()) + [VIX_TICKER]
    raw = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)
    if raw is None or len(raw) == 0:
        raise RuntimeError("Empty yfinance payload")
    close = raw["Close"].copy()
    close.columns.name = None
    rename = {v: k for k, v in TICKERS.items()}
    rename[VIX_TICKER] = "VIX"
    close = close.rename(columns=rename)
    needed = list(TICKERS.keys()) + ["VIX"]
    missing = [c for c in needed if c not in close.columns]
    if missing:
        raise RuntimeError(f"Missing downloaded columns: {missing}")
    close = close[needed].dropna(how="all")
    if close.dropna().shape[0] < 250:
        raise RuntimeError("Insufficient real overlap observations")
    return clean_yahoo_glitches(close)

def generate_synthetic_data(start=START, end=END, seed=7):
    """Fallback generator for offline / sandboxed environments."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)

    trans = np.array([
        [0.985, 0.012, 0.003],
        [0.020, 0.960, 0.020],
        [0.010, 0.040, 0.950],
    ])
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        state[t] = rng.choice(3, p=trans[state[t - 1]])

    params = {
        "equity": [(0.0007, 0.008), (-0.0003, 0.014), (-0.0025, 0.032)],
        "bond":   [(0.00018, 0.0006), (0.00015, 0.0009), (0.00005, 0.0018)],
        "gold":   [(0.0002, 0.007), (0.0004, 0.008), (0.0015, 0.016)],
    }
    corr = np.array([[1.0, -0.15, 0.05], [-0.15, 1.0, 0.1], [0.05, 0.1, 1.0]])

    rets = {k: np.zeros(n) for k in params}
    for t in range(n):
        s = state[t]
        sigmas = np.array([params[k][s][1] for k in params])
        mus = np.array([params[k][s][0] for k in params])
        cov = np.outer(sigmas, sigmas) * corr
        draw = rng.multivariate_normal(mus, cov)
        for i, k in enumerate(params):
            rets[k][t] = draw[i]

    prices = pd.DataFrame(index=dates)
    for k in params:
        prices[k] = 100 * np.exp(np.cumsum(rets[k]))

    base_vix = np.select([state == 0, state == 1, state == 2], [12, 20, 38]).astype(float)
    vix = pd.Series(np.clip(base_vix + rng.normal(0, 1.5, n), 8, None), index=dates, name="VIX")
    return prices.join(vix)

def load_market_data(start=START, end=END):
    try:
        close = download_real_data(start, end)
        print(f"[DATA] Successfully fetched REAL data via yfinance: {close.shape[0]} rows.")
        return close, False
    except Exception as e:
        print(f"[DATA] Real download notice: {e}")
        print("[DATA] Using SYNTHETIC regime dataset for offline execution.")
        return generate_synthetic_data(start, end), True

def build_returns(close):
    rets = close[ASSETS].pct_change()
    rets.columns = [f"{c}_ret" for c in ASSETS]
    return rets

def build_features(close):
    df = pd.DataFrame(index=close.index)
    eq = close["equity"]
    eq_ret = np.log(eq).diff()
    df["eq_ret"] = eq_ret
    for w in MOM_WINDOWS:
        df[f"mom_{w}d"] = eq.pct_change(w)
    for w in VOL_WINDOWS:
        df[f"vol_{w}d"] = eq_ret.rolling(w).std() * np.sqrt(252)
    df["vix"] = close["VIX"]
    df["vix_chg_21d"] = close["VIX"].pct_change(21)
    return df.dropna()

# ==========================================
# 3. WALK-FORWARD HMM REGIME CLASSIFIER
# ==========================================
def zscore_with_train_stats(train, apply_to, cols=HMM_FEATURE_COLS):
    """Standardize using mean/std computed ONLY on training fold (Anti-Lookahead)."""
    mu = train[cols].mean()
    sigma = train[cols].std().replace(0, 1e-8)
    return (apply_to[cols] - mu) / sigma

def label_states_by_vol(scaled_df, states, vol_col="vol_21d"):
    tmp = pd.DataFrame({"state": states, "vol": scaled_df[vol_col].values})
    order = tmp.groupby("state")["vol"].mean().sort_values().index.tolist()
    return {order[0]: "Bull", order[1]: "Bear", order[2]: "Crisis"}

def expanding_walk_forward_splits(n_obs, min_train_size, test_size):
    splits = []
    start_test = min_train_size
    while start_test < n_obs:
        train_idx = np.arange(0, start_test)
        test_idx = np.arange(start_test, min(start_test + test_size, n_obs))
        if len(test_idx) == 0:
            break
        splits.append((train_idx, test_idx))
        start_test += test_size
    return splits

def walk_forward_regimes(feature_df, min_train_size=MIN_TRAIN_SIZE, test_size=TEST_SIZE):
    n_obs = len(feature_df)
    splits = expanding_walk_forward_splits(n_obs, min_train_size, test_size)
    all_labels = pd.Series(index=feature_df.index, dtype=object)
    fold_info = []

    for i, (train_idx, test_idx) in enumerate(splits):
        train_df, test_df = feature_df.iloc[train_idx], feature_df.iloc[test_idx]

        train_scaled = zscore_with_train_stats(train_df, train_df)
        test_scaled = zscore_with_train_stats(train_df, test_df)

        if HMM_ENGINE == "hmmlearn":
            model = hmm.GaussianHMM(n_components=3, covariance_type="diag", n_iter=200, random_state=42)
        else:
            model = LightweightGaussianHMM(n_components=3, covariance_type="diag", n_iter=100, random_state=42)

        model.fit(train_scaled.values)

        train_states = model.predict(train_scaled.values)
        label_map = label_states_by_vol(train_scaled, train_states)

        test_states = model.predict(test_scaled.values)
        test_labels = pd.Series([label_map[s] for s in test_states], index=test_df.index)
        all_labels.loc[test_df.index] = test_labels

        fold_info.append({"fold": i, "train_end": train_df.index[-1], "test_end": test_df.index[-1], "label_map": label_map})

    return all_labels.dropna(), fold_info

# ==========================================
# 4. REGIME-CONDITIONAL OPTIMIZER
# ==========================================
def max_sharpe_weights(mu, cov):
    n = len(mu)
    if np.all(mu <= 0):
        return min_vol_weights(cov)
    if OPT_ENGINE == "cvxpy":
        y = cp.Variable(n, nonneg=True)
        prob = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(cov))), [mu @ y == 1])
        try:
            prob.solve(solver=cp.OSQP)
            if y.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
                raise RuntimeError(prob.status)
            w = np.maximum(y.value, 0)
            if w.sum() <= 1e-10:
                raise RuntimeError("degenerate")
            w = w / w.sum()
            w = np.minimum(w, MAX_WEIGHT)
            return w / w.sum()
        except Exception:
            return min_vol_weights(cov)
    else:
        fun = lambda w: -(w @ mu) / np.sqrt(max(w @ cov @ w, 1e-12))
        cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
        bounds = [(0.0, MAX_WEIGHT) for _ in range(n)]
        res = minimize(fun, np.ones(n)/n, method='SLSQP', bounds=bounds, constraints=cons)
        if res.success and np.sum(res.x) > 0:
            w = np.clip(res.x, 0, MAX_WEIGHT)
            return w / np.sum(w)
        return min_vol_weights(cov)

def min_vol_weights(cov, min_return=None, mu=None):
    n = cov.shape[0]
    if OPT_ENGINE == "cvxpy":
        w = cp.Variable(n, nonneg=True)
        constraints = [cp.sum(w) == 1, w <= MAX_WEIGHT]
        if min_return is not None and mu is not None:
            constraints.append(mu @ w >= min_return)
        prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), constraints)
        prob.solve(solver=cp.OSQP)
        if w.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
            return np.ones(n) / n
        wv = np.clip(w.value, 0, None)
        return wv / wv.sum()
    else:
        fun = lambda w: w @ cov @ w
        cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
        if min_return is not None and mu is not None:
            cons.append({'type': 'ineq', 'fun': lambda w: w @ mu - min_return})
        bounds = [(0.0, MAX_WEIGHT) for _ in range(n)]
        res = minimize(fun, np.ones(n)/n, method='SLSQP', bounds=bounds, constraints=cons)
        if res.success and np.sum(res.x) > 0:
            w = np.clip(res.x, 0, MAX_WEIGHT)
            return w / np.sum(w)
        return np.ones(n) / n

def optimize_for_regime(regime, mu, cov):
    if regime == "Bull":
        return max_sharpe_weights(mu, cov)
    elif regime == "Bear":
        return min_vol_weights(cov, min_return=float(np.mean(mu)), mu=mu)
    elif regime == "Crisis":
        return min_vol_weights(cov)
    raise ValueError(f"Unknown regime: {regime}")

# ==========================================
# 5. BACKTEST ENGINE & BENCHMARKS
# ==========================================
def trailing_mu_cov(returns_df, as_of_idx, window=TRAIL_WINDOW):
    start = max(0, as_of_idx - window)
    w = returns_df.iloc[start:as_of_idx]
    return w.mean().values, w.cov().values

def run_dynamic_backtest(asset_returns, regime_labels, cost_bps=COST_BPS):
    ret_cols = [f"{a}_ret" for a in ASSETS]
    common_idx = asset_returns.index.intersection(regime_labels.index)
    rets = asset_returns.loc[common_idx, ret_cols]
    regimes = regime_labels.loc[common_idx]

    n = len(common_idx)
    weights = np.array([1/3, 1/3, 1/3])
    weight_hist, gross_ret, cost_drag, turnover_list = [], np.zeros(n), np.zeros(n), []
    days_since_rebalance, last_regime = 0, None

    for i in range(n):
        as_of_idx = rets.index.get_loc(common_idx[i])
        current_regime = regimes.iloc[i]
        need_rebalance = (i == 0 or current_regime != last_regime or days_since_rebalance >= REBALANCE_EVERY)

        if need_rebalance and as_of_idx >= 40:
            mu, cov = trailing_mu_cov(rets, as_of_idx)
            new_weights = optimize_for_regime(current_regime, mu, cov)
            turnover = np.abs(new_weights - weights).sum() / 2.0
            cost_drag[i] = turnover * 2 * (cost_bps / 10000.0)
            turnover_list.append((common_idx[i], turnover))
            weights = new_weights
            days_since_rebalance = 0
        else:
            days_since_rebalance += 1

        gross_ret[i] = np.dot(weights, rets.iloc[i].values)
        weight_hist.append(weights.copy())
        last_regime = current_regime

    gross = pd.Series(gross_ret, index=common_idx, name="gross_ret")
    net = gross - pd.Series(cost_drag, index=common_idx, name="cost")
    weight_hist_df = pd.DataFrame(weight_hist, index=common_idx, columns=ASSETS)
    turnover_series = pd.Series({d: t for d, t in turnover_list})
    return gross, net, weight_hist_df, turnover_series

def run_static_benchmark(asset_returns, target_weights, index_subset, cost_bps=COST_BPS, rebalance_every=21):
    ret_cols = [f"{a}_ret" for a in ASSETS]
    rets = asset_returns.loc[index_subset, ret_cols]
    target = np.array([target_weights.get(a, 0.0) for a in ASSETS])

    n = len(index_subset)
    weights = target.copy()
    gross_ret, cost_drag, turnover_list = np.zeros(n), np.zeros(n), []

    for i in range(n):
        if i % rebalance_every == 0:
            turnover = np.abs(target - weights).sum() / 2.0
            cost_drag[i] = turnover * 2 * (cost_bps / 10000.0)
            turnover_list.append((index_subset[i], turnover))
            weights = target.copy()
        day_ret = rets.iloc[i].values
        gross_ret[i] = np.dot(weights, day_ret)
        drifted = weights * (1 + day_ret)
        weights = drifted / drifted.sum()

    gross = pd.Series(gross_ret, index=index_subset, name="gross_ret")
    net = gross - pd.Series(cost_drag, index=index_subset, name="cost")
    return gross, net, pd.Series({d: t for d, t in turnover_list})

# ==========================================
# 6. PERFORMANCE EVALUATION METRICS
# ==========================================
def equity_curve(r):
    return (1 + r).cumprod()

def sharpe(r, rf=0.0):
    ex = r - rf
    return 0.0 if ex.std() == 0 else (ex.mean() / ex.std()) * np.sqrt(TRADING_DAYS)

def sortino(r, rf=0.0):
    ex = r - rf
    down = ex[ex < 0]
    return 0.0 if down.std() in (0, np.nan) or len(down) == 0 else (ex.mean() / down.std()) * np.sqrt(TRADING_DAYS)

def max_dd(r):
    c = equity_curve(r)
    dd = c / c.cummax() - 1
    return dd.min()

def ann_return(r):
    years = len(r) / TRADING_DAYS
    c = equity_curve(r)
    final_val = c.iloc[-1]
    return (final_val ** (1 / years) - 1) if (years > 0 and final_val > 0) else np.nan

def ann_vol(r):
    return r.std() * np.sqrt(TRADING_DAYS)

def calmar(r):
    mdd = max_dd(r)
    return np.nan if mdd == 0 else ann_return(r) / abs(mdd)

def ann_turnover(turnover_series, n_days):
    if len(turnover_series) == 0 or n_days == 0:
        return 0.0
    years = n_days / TRADING_DAYS
    return turnover_series.sum() / years if years > 0 else 0.0

def summarize(r, turnover_ann, name):
    return {
        "Strategy": name,
        "Ann. Return": ann_return(r),
        "Ann. Vol": ann_vol(r),
        "Sharpe": sharpe(r),
        "Sortino": sortino(r),
        "Max Drawdown": max_dd(r),
        "Calmar": calmar(r),
        "Turnover (ann.)": turnover_ann
    }

# ==========================================
# 7. MAIN EXECUTION ROUTINE
# ==========================================
def main():
    print("=" * 75)
    print("  REGIME-SHIFT: MACRO-AWARE TACTICAL ASSET ALLOCATION ENGINE")
    print(f"  [HMM Engine: {HMM_ENGINE} | Optimizer Engine: {OPT_ENGINE}]")
    print("=" * 75)

    close, is_synthetic = load_market_data()
    asset_returns = build_returns(close).dropna()
    feat = build_features(close)

    print(f"\n[ENGINE] Engineered {feat.shape[1]} state signals over {feat.shape[0]} observations.")
    
    wf_labels, fold_info = walk_forward_regimes(feat)
    print(f"[ENGINE] Walk-forward regime detection complete across {len(fold_info)} test folds.")
    print(f"[ENGINE] Out-of-sample regime counts:\n{wf_labels.value_counts()}")

    dyn_gross, dyn_net, dyn_weights, dyn_turnover = run_dynamic_backtest(asset_returns, wf_labels)
    static_idx = dyn_net.index

    static_gross, static_net, static_turn = run_static_benchmark(asset_returns, {"equity": 0.6, "bond": 0.4}, static_idx)
    eq_gross, eq_net, eq_turn = run_static_benchmark(asset_returns, {"equity": 1/3, "bond": 1/3, "gold": 1/3}, static_idx)

    rows = [
        summarize(dyn_net, ann_turnover(dyn_turnover, len(dyn_net)), "Dynamic Regime Strategy (net)"),
        summarize(dyn_gross, ann_turnover(dyn_turnover, len(dyn_net)), "Dynamic Regime Strategy (gross)"),
        summarize(static_net, ann_turnover(static_turn, len(static_net)), "Static 60/40 (net)"),
        summarize(eq_net, ann_turnover(eq_turn, len(eq_net)), "Equal-Weight (net)"),
    ]
    summary_df = pd.DataFrame(rows).set_index("Strategy").round(4)

    print("\n" + "=" * 75)
    print("  PERFORMANCE SUMMARY TEAR SHEET")
    print("=" * 75)
    if is_synthetic:
        print(" [!] NOTE: Executed on SYNTHETIC dataset due to offline environment.")
    print(summary_df.to_string())
    print("=" * 75)

if __name__ == "__main__":
    main()
