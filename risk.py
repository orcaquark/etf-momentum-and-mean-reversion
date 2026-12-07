from AlgorithmImports import *
from typing import Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from config import (
    ACTIVE_SIGNAL_THRESHOLD,
    COV_MIN_DIAG,
    COV_SHRINKAGE,
    EQUITY_TICKERS,
    ERC_MAX_ITER,
    ERC_TOL,
    EWMA_MIN_PERIODS,
    EWMA_SLOW_SPAN,
    TRADING_DAYS_PER_YEAR,
    VOL_FLOOR,
)


def _sanitize_cov_array(
    mat: np.ndarray,
    min_diag: float = COV_MIN_DIAG,
) -> np.ndarray:
    """Symmetrize, clean non-finite entries, floor diagonal, and ensure strict SPD."""
    n = int(mat.shape[0])
    if n == 0:
        return np.empty((0, 0), dtype=float)

    floor = max(float(min_diag), 1e-15)
    arr = np.array(mat, dtype=float, copy=True)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = 0.5 * (arr + arr.T)

    np.fill_diagonal(arr, np.maximum(np.diag(arr), floor))

    eigvals, eigvecs = np.linalg.eigh(arr)
    min_eig = float(np.min(eigvals))
    if not np.isfinite(min_eig) or min_eig < floor:
        eigvals_clean = np.where(np.isfinite(eigvals), eigvals, floor)
        eigvals_clipped = np.maximum(eigvals_clean, floor)
        arr = (eigvecs * eigvals_clipped) @ eigvecs.T
        arr = 0.5 * (arr + arr.T)
        np.fill_diagonal(arr, np.maximum(np.diag(arr), floor))

    return np.asarray(arr, dtype=float)


def portfolio_vol(
    weights: Union[Mapping[str, float], pd.Series],
    cov: pd.DataFrame,
    tickers: Optional[Sequence[str]] = None,
    min_diag: float = COV_MIN_DIAG,
) -> float:
    """Compute ex-ante portfolio volatility sqrt(w^T Sigma w) without mutating inputs."""
    if cov is None or cov.empty:
        return 0.0

    cand = list(cov.index) if tickers is None else list(tickers)
    avail = [
        t for t in cand
        if t in cov.index
        and t in cov.columns
        and np.isfinite(float(weights.get(t, 0.0)))
        and abs(float(weights.get(t, 0.0))) > 1e-15
    ]
    if not avail:
        return 0.0

    w_vec = np.array([float(weights.get(t, 0.0)) for t in avail], dtype=float)
    mat = cov.loc[avail, avail].to_numpy(dtype=float, copy=True)
    mat = np.where(np.isfinite(mat), mat, 0.0)
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, np.maximum(np.diag(mat), float(min_diag)))

    var = float(w_vec @ mat @ w_vec)
    return float(np.sqrt(var)) if (np.isfinite(var) and var > 0.0) else 0.0


def ewma_cov(
    returns: pd.DataFrame,
    span: int = EWMA_SLOW_SPAN,
    min_periods: int = EWMA_MIN_PERIODS,
    annualize: bool = True,
    trading_days: int = TRADING_DAYS_PER_YEAR,
    min_diag: float = COV_MIN_DIAG,
) -> pd.DataFrame:
    """Compute the latest EWMA covariance matrix from daily returns without mutating inputs."""
    cols = returns.columns
    n_cols = len(cols)
    if n_cols == 0:
        return pd.DataFrame(index=cols, columns=cols, dtype=float)

    floor = max(float(min_diag), 1e-15)
    if returns.empty:
        return pd.DataFrame(np.eye(n_cols, dtype=float) * floor, index=cols, columns=cols, dtype=float)

    clean = returns.astype(float).dropna(how="all")
    if len(clean) < 2:
        return pd.DataFrame(np.eye(n_cols, dtype=float) * floor, index=cols, columns=cols, dtype=float)

    span_int = max(2, int(span))
    req_min = max(2, int(min_periods))
    if int(min_periods) == int(EWMA_MIN_PERIODS) and span_int < int(EWMA_MIN_PERIODS):
        req_min = span_int

    ewm_cov_all = clean.ewm(span=span_int, min_periods=req_min).cov()
    latest = ewm_cov_all.iloc[-n_cols:].droplevel(0).reindex(index=cols, columns=cols)

    arr = latest.to_numpy(dtype=float, copy=True)
    if annualize:
        arr = arr * float(trading_days)

    arr = _sanitize_cov_array(arr, min_diag=floor)
    return pd.DataFrame(arr, index=cols, columns=cols, dtype=float)


def shrink_to_diag(
    cov: pd.DataFrame,
    shrinkage: float = COV_SHRINKAGE,
    min_diag: float = COV_MIN_DIAG,
) -> pd.DataFrame:
    """Shrink a covariance matrix linearly toward its diagonal: (1 - a) * Sigma + a * diag(Sigma)."""
    if cov.empty:
        return cov.copy()

    alpha = min(1.0, max(0.0, float(shrinkage)))
    floor = max(float(min_diag), 1e-15)
    arr = _sanitize_cov_array(cov.to_numpy(dtype=float, copy=True), min_diag=floor)
    shrunk = (1.0 - alpha) * arr + alpha * np.diag(np.diag(arr))
    shrunk = _sanitize_cov_array(shrunk, min_diag=floor)
    return pd.DataFrame(shrunk, index=cov.index, columns=cov.columns, dtype=float)


def reallocate_class_budgets(
    active_classes: Union[Iterable[str], dict[str, bool]],
    base_budgets: dict[str, float],
    max_budgets: dict[str, float],
) -> dict[str, float]:
    """Redistribute inactive class budgets proportionally to active classes under max caps."""
    if isinstance(active_classes, dict):
        active_set = {cls_name for cls_name, flag in active_classes.items() if flag}
    else:
        active_set = set(active_classes)

    result: dict[str, float] = {cls_name: 0.0 for cls_name in base_budgets}
    active_list = [cls_name for cls_name in base_budgets if cls_name in active_set]
    if not active_list:
        return result

    caps: dict[str, float] = {
        cls_name: max(0.0, float(max_budgets.get(cls_name, base_budgets[cls_name])))
        for cls_name in base_budgets
    }

    pool = 0.0
    for cls_name, base_val in base_budgets.items():
        b_val = max(0.0, float(base_val))
        if cls_name in active_set:
            capped_start = min(b_val, caps[cls_name])
            result[cls_name] = capped_start
            if b_val > capped_start:
                pool += b_val - capped_start
        else:
            pool += b_val

    tol = 1e-12
    for _ in range(len(active_list) + 1):
        if pool <= tol:
            break
        uncapped = [
            cls_name
            for cls_name in active_list
            if (caps[cls_name] - result[cls_name]) > tol
        ]
        if not uncapped:
            break

        base_sum = sum(max(0.0, float(base_budgets[c])) for c in uncapped)
        if base_sum > tol:
            weights = {c: max(0.0, float(base_budgets[c])) / base_sum for c in uncapped}
        else:
            eq_w = 1.0 / float(len(uncapped))
            weights = {c: eq_w for c in uncapped}

        alpha_cap = pool
        for c in uncapped:
            w_c = weights[c]
            if w_c > tol:
                alpha_cap = min(alpha_cap, (caps[c] - result[c]) / w_c)

        if alpha_cap <= tol:
            break

        used = 0.0
        for c in uncapped:
            new_val = min(caps[c], result[c] + alpha_cap * weights[c])
            used += new_val - result[c]
            result[c] = new_val
        pool = max(0.0, pool - used)

    return result


def _solve_erc_ccd(
    cov_arr: np.ndarray,
    budgets_arr: np.ndarray,
    max_iter: int = ERC_MAX_ITER,
    tol: float = ERC_TOL,
    min_diag: float = COV_MIN_DIAG,
) -> np.ndarray:
    """Solve positive unit-sum ERC weights via Spinu/Roncalli cyclical coordinate descent."""
    n = int(cov_arr.shape[0])
    if n == 0:
        return np.empty(0, dtype=float)

    b = np.maximum(np.asarray(budgets_arr, dtype=float), 0.0)
    b_sum = float(np.sum(b))
    if b_sum <= 0.0:
        return np.zeros(n, dtype=float)

    active_mask = b > 0.0
    if not np.all(active_mask):
        sub_idx = np.flatnonzero(active_mask)
        sub_x = _solve_erc_ccd(
            cov_arr[np.ix_(sub_idx, sub_idx)],
            b[sub_idx],
            max_iter=max_iter,
            tol=tol,
            min_diag=min_diag,
        )
        out = np.zeros(n, dtype=float)
        out[sub_idx] = sub_x
        return out

    if n == 1:
        return np.array([1.0], dtype=float)

    b = b / b_sum
    sigma = _sanitize_cov_array(cov_arr, min_diag=min_diag)
    diag_s = np.diag(sigma)

    y = np.sqrt(b / diag_s)
    sigma_y = sigma @ y

    n_iter = max(1, int(max_iter))
    tol_val = max(float(tol), 1e-14)

    for _ in range(n_iter):
        for i in range(n):
            s_ii = float(diag_s[i])
            y_old = float(y[i])
            g_i = float(sigma_y[i]) - s_ii * y_old
            b_i = float(b[i])
            disc = float(np.sqrt(max(0.0, g_i * g_i + 4.0 * s_ii * b_i)))
            if g_i >= 0.0:
                y_new = (2.0 * b_i) / (g_i + disc)
            else:
                y_new = (-g_i + disc) / (2.0 * s_ii)
            delta = y_new - y_old
            if delta != 0.0:
                y[i] = y_new
                sigma_y = sigma_y + sigma[:, i] * delta

        sigma_y = sigma @ y
        y_sum = float(np.sum(y))
        if y_sum <= 0.0 or not np.isfinite(y_sum):
            return np.ones(n, dtype=float) / float(n)
        x = np.asarray(y / y_sum, dtype=float)
        port_var = float(y @ sigma_y)
        if port_var > 0.0 and np.isfinite(port_var):
            rc = (y * sigma_y) / port_var
            if float(np.max(np.abs(rc - b))) <= tol_val:
                return x

    y_sum = float(np.sum(y))
    if y_sum <= 0.0 or not np.isfinite(y_sum):
        return np.ones(n, dtype=float) / float(n)
    return np.asarray(y / y_sum, dtype=float)


def erc_weights(
    cov: Union[pd.DataFrame, np.ndarray],
    budgets: Optional[Union[pd.Series, dict[str, float], np.ndarray, list[float]]] = None,
    max_iter: int = ERC_MAX_ITER,
    tol: float = ERC_TOL,
    min_diag: float = COV_MIN_DIAG,
) -> pd.Series:
    """Compute positive unit-sum Equal Risk Contribution (or risk-budgeted) weights."""
    if isinstance(cov, pd.DataFrame):
        index = cov.index
        arr = cov.to_numpy(dtype=float, copy=True)
    else:
        arr = np.asarray(cov, dtype=float).copy()
        index = pd.RangeIndex(start=0, stop=int(arr.shape[0]), step=1)

    n = int(arr.shape[0])
    if n == 0:
        return pd.Series(dtype=float, index=index)

    if budgets is None:
        b_arr = np.ones(n, dtype=float) / float(n)
    elif isinstance(budgets, dict):
        budget_lookup: dict[object, float] = {k: float(v) for k, v in budgets.items()}
        b_arr = np.array([budget_lookup.get(k, 0.0) for k in index], dtype=float)
    elif isinstance(budgets, pd.Series):
        b_arr = budgets.reindex(index).fillna(0.0).to_numpy(dtype=float, copy=True)
    else:
        b_arr = np.asarray(budgets, dtype=float).copy()

    b_arr = np.where(np.isfinite(b_arr), b_arr, 0.0)
    x = _solve_erc_ccd(arr, b_arr, max_iter=max_iter, tol=tol, min_diag=min_diag)
    return pd.Series(x, index=index, dtype=float)


def _cov_matrix_and_positions(
    cov: pd.DataFrame,
) -> tuple[np.ndarray, dict[object, int], dict[object, int]]:
    """Extract float array and label-to-position mappings for a covariance DataFrame."""
    mat = cov.to_numpy(dtype=float, copy=False)
    row_pos: dict[object, int] = {lbl: idx for idx, lbl in enumerate(cov.index)}
    col_pos: dict[object, int] = {lbl: idx for idx, lbl in enumerate(cov.columns)}
    return mat, row_pos, col_pos


def basket_vol_ratio(
    cov_fast: pd.DataFrame,
    cov_slow: pd.DataFrame,
    tickers: Sequence[str],
    vol_floor: float = VOL_FLOOR,
) -> float:
    """Compute ratio of fast to slow ex-ante volatility on an equal-weight ticker basket."""
    if cov_fast.empty or cov_slow.empty or not tickers:
        return 1.0

    fast_mat, fast_row_pos, fast_col_pos = _cov_matrix_and_positions(cov_fast)
    slow_mat, slow_row_pos, slow_col_pos = _cov_matrix_and_positions(cov_slow)

    avail_fast_r: list[int] = []
    avail_fast_c: list[int] = []
    avail_slow_r: list[int] = []
    avail_slow_c: list[int] = []
    for t in tickers:
        if (
            t in fast_row_pos
            and t in fast_col_pos
            and t in slow_row_pos
            and t in slow_col_pos
        ):
            r_f, c_f = fast_row_pos[t], fast_col_pos[t]
            r_s, c_s = slow_row_pos[t], slow_col_pos[t]
            d_fast = float(fast_mat[r_f, c_f])
            d_slow = float(slow_mat[r_s, c_s])
            if np.isfinite(d_fast) and np.isfinite(d_slow) and d_fast > 0.0 and d_slow > 0.0:
                avail_fast_r.append(r_f)
                avail_fast_c.append(c_f)
                avail_slow_r.append(r_s)
                avail_slow_c.append(c_s)

    if not avail_fast_r:
        return 1.0

    sub_fast = _sanitize_cov_array(
        np.array(fast_mat[np.ix_(avail_fast_r, avail_fast_c)], dtype=float, copy=True),
        min_diag=COV_MIN_DIAG,
    )
    sub_slow = _sanitize_cov_array(
        np.array(slow_mat[np.ix_(avail_slow_r, avail_slow_c)], dtype=float, copy=True),
        min_diag=COV_MIN_DIAG,
    )

    w_eq = np.ones(len(avail_fast_r), dtype=float) / float(len(avail_fast_r))
    var_fast = float(w_eq @ sub_fast @ w_eq)
    var_slow = float(w_eq @ sub_slow @ w_eq)
    if (
        not np.isfinite(var_fast)
        or not np.isfinite(var_slow)
        or var_fast <= 0.0
        or var_slow <= 0.0
    ):
        return 1.0

    vol_fast = float(np.sqrt(var_fast))
    vol_slow = float(np.sqrt(var_slow))
    if vol_slow <= float(vol_floor):
        return 1.0

    ratio = vol_fast / vol_slow
    return float(ratio) if (np.isfinite(ratio) and ratio > 0.0) else 1.0


def equity_vol_ratio(
    cov_fast: pd.DataFrame,
    cov_slow: pd.DataFrame,
    equity_tickers: tuple[str, ...] = EQUITY_TICKERS,
    vol_floor: float = VOL_FLOOR,
) -> float:
    """Compute ratio of fast to slow ex-ante volatility on an equal-weight equity basket."""
    return basket_vol_ratio(cov_fast, cov_slow, equity_tickers, vol_floor=vol_floor)


def class_vol_ratios(
    cov_fast: pd.DataFrame,
    cov_slow: pd.DataFrame,
    tickers_by_class: Mapping[str, Sequence[str]],
    vol_floor: float = VOL_FLOOR,
) -> dict[str, float]:
    """Compute fast-to-slow ex-ante volatility ratio for every asset class."""
    return {
        cls_name: basket_vol_ratio(cov_fast, cov_slow, cls_tickers, vol_floor=vol_floor)
        for cls_name, cls_tickers in tickers_by_class.items()
    }


def portfolio_vol_ratio(
    weights: Union[Mapping[str, float], pd.Series],
    cov_fast: pd.DataFrame,
    cov_slow: pd.DataFrame,
    tickers: Optional[Sequence[str]] = None,
    min_diag: float = COV_MIN_DIAG,
    vol_floor: float = VOL_FLOOR,
) -> float:
    """Compute fast-to-slow ex-ante volatility ratio of the currently held portfolio."""
    if cov_fast.empty or cov_slow.empty:
        return 1.0
    vol_fast = portfolio_vol(weights, cov_fast, tickers=tickers, min_diag=min_diag)
    vol_slow = portfolio_vol(weights, cov_slow, tickers=tickers, min_diag=min_diag)
    if vol_slow <= float(vol_floor) or not np.isfinite(vol_fast) or not np.isfinite(vol_slow):
        return 1.0
    ratio = vol_fast / vol_slow
    return float(ratio) if (np.isfinite(ratio) and ratio > 0.0) else 1.0


def compute_signed_erc(
    cov_slow: pd.DataFrame,
    cov_fast: pd.DataFrame,
    signals: Union[pd.Series, dict[str, float]],
    asset_class: dict[str, str],
    base_budgets: dict[str, float],
    max_budgets: dict[str, float],
    equity_tickers: tuple[str, ...] = EQUITY_TICKERS,
) -> tuple[pd.Series, float, float]:
    """Compute signed-covariance ERC reference weights and asymmetric portfolio volatility."""
    sig_series = (
        pd.Series(signals, dtype=float)
        if isinstance(signals, dict)
        else signals.astype(float).copy()
    )

    if len(sig_series) > 0:
        out_index = sig_series.index
    elif len(asset_class) > 0:
        out_index = pd.Index(list(asset_class.keys()))
    else:
        out_index = cov_slow.index

    signed_ref = pd.Series(0.0, index=out_index, dtype=float)
    eq_ratio = equity_vol_ratio(cov_fast, cov_slow, equity_tickers=equity_tickers)

    if cov_slow.empty or cov_fast.empty or sig_series.empty:
        return signed_ref, 0.0, eq_ratio

    sig_vals = sig_series.to_numpy(dtype=float, copy=False)
    sig_labels = list(sig_series.index)
    slow_mat, slow_row_pos, slow_col_pos = _cov_matrix_and_positions(cov_slow)
    fast_mat, fast_row_pos, fast_col_pos = _cov_matrix_and_positions(cov_fast)

    active_tickers: list[str] = []
    active_sig_vals: list[float] = []
    active_sig_pos: list[int] = []
    active_slow_r: list[int] = []
    active_slow_c: list[int] = []
    active_fast_r: list[int] = []
    active_fast_c: list[int] = []

    for sig_idx, raw_ticker in enumerate(sig_labels):
        if not isinstance(raw_ticker, str):
            continue
        s_val = float(sig_vals[sig_idx])
        if not np.isfinite(s_val) or abs(s_val) <= float(ACTIVE_SIGNAL_THRESHOLD):
            continue
        if raw_ticker not in asset_class or asset_class[raw_ticker] not in base_budgets:
            continue
        if (
            raw_ticker not in slow_row_pos
            or raw_ticker not in slow_col_pos
            or raw_ticker not in fast_row_pos
            or raw_ticker not in fast_col_pos
        ):
            continue
        r_s, c_s = slow_row_pos[raw_ticker], slow_col_pos[raw_ticker]
        r_f, c_f = fast_row_pos[raw_ticker], fast_col_pos[raw_ticker]
        if not (np.isfinite(float(slow_mat[r_s, c_s])) and np.isfinite(float(fast_mat[r_f, c_f]))):
            continue
        active_tickers.append(raw_ticker)
        active_sig_vals.append(s_val)
        active_sig_pos.append(sig_idx)
        active_slow_r.append(r_s)
        active_slow_c.append(c_s)
        active_fast_r.append(r_f)
        active_fast_c.append(c_f)

    if not active_tickers:
        return signed_ref, 0.0, eq_ratio

    active_classes = {asset_class[t] for t in active_tickers}
    class_budgets = reallocate_class_budgets(active_classes, base_budgets, max_budgets)
    total_budget = sum(float(v) for v in class_budgets.values())
    if total_budget <= 0.0 or not np.isfinite(total_budget):
        return signed_ref, 0.0, eq_ratio

    class_counts: dict[str, int] = {}
    for t in active_tickers:
        cls_name = asset_class[t]
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

    ticker_budgets = np.array(
        [
            float(class_budgets[asset_class[t]]) / float(class_counts[asset_class[t]])
            for t in active_tickers
        ],
        dtype=float,
    )
    directions = np.array(
        [1.0 if s_val > 0.0 else -1.0 for s_val in active_sig_vals],
        dtype=float,
    )

    sigma_slow_act = _sanitize_cov_array(
        np.array(slow_mat[np.ix_(active_slow_r, active_slow_c)], dtype=float, copy=True),
        min_diag=COV_MIN_DIAG,
    )
    sigma_fast_act = _sanitize_cov_array(
        np.array(fast_mat[np.ix_(active_fast_r, active_fast_c)], dtype=float, copy=True),
        min_diag=COV_MIN_DIAG,
    )

    sigma_tilde = _sanitize_cov_array(
        np.outer(directions, directions) * sigma_slow_act,
        min_diag=COV_MIN_DIAG,
    )

    x_unit = _solve_erc_ccd(
        sigma_tilde,
        ticker_budgets,
        max_iter=ERC_MAX_ITER,
        tol=ERC_TOL,
        min_diag=COV_MIN_DIAG,
    )
    w_act = directions * (x_unit * total_budget)

    ref_arr = np.zeros(len(out_index), dtype=float)
    for idx_pos, sig_idx in enumerate(active_sig_pos):
        ref_arr[sig_idx] = float(w_act[idx_pos])
    signed_ref = pd.Series(ref_arr, index=out_index, dtype=float)

    var_slow = float(w_act @ sigma_slow_act @ w_act)
    var_fast = float(w_act @ sigma_fast_act @ w_act)
    vol_slow = float(np.sqrt(max(0.0, var_slow))) if np.isfinite(var_slow) else 0.0
    vol_fast = float(np.sqrt(max(0.0, var_fast))) if np.isfinite(var_fast) else 0.0
    return signed_ref, max(vol_fast, vol_slow), eq_ratio