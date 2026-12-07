from AlgorithmImports import *
import numpy as np
import pandas as pd

from config import PathBConfig
from risk import equity_vol_ratio, portfolio_vol
from types_spec import SleeveOutput


def _valid_positive_series(raw_col: pd.Series) -> pd.Series:
    if len(raw_col) == 0 or pd.isna(raw_col.iloc[-1]):
        return pd.Series(dtype=float)
    last_px = float(raw_col.iloc[-1])
    if not np.isfinite(last_px) or last_px <= 0.0:
        return pd.Series(dtype=float)
    valid = raw_col.dropna().astype(float)
    return valid[np.isfinite(valid) & (valid > 0.0)]


def _annualized_ewma_vol(
    valid: pd.Series,
    vol_span: int,
    min_vol_periods: int,
    trading_days_per_year: int,
    vol_floor: float,
) -> float:
    """Compute latest annualized EWMA log-return volatility for a clean positive series."""
    if len(valid) < 2:
        return float(vol_floor)
    log_px = pd.Series(np.log(valid.to_numpy(dtype=float)), index=valid.index, dtype=float)
    daily_ret = log_px.diff().dropna()
    if len(daily_ret) < 2:
        sigma_daily = 0.0
    else:
        eff_min = max(1, min(int(min_vol_periods), len(daily_ret)))
        ewm_val = daily_ret.ewm(span=int(vol_span), min_periods=eff_min).std().iloc[-1]
        sigma_daily = 0.0 if pd.isna(ewm_val) else float(ewm_val)
    return max(sigma_daily * float(np.sqrt(float(trading_days_per_year))), float(vol_floor))


def tsmom_score(
    px_daily: pd.DataFrame,
    lookbacks: tuple[int, ...] = (21, 63, 126, 252),
    tanh_scale: float = 2.0,
    vol_span: int = 63,
    min_vol_periods: int = 21,
    trading_days_per_year: int = 252,
    vol_floor: float = 1e-6,
) -> pd.Series:
    """Compute signed multi-horizon TSMOM score in [-1, 1] per ticker."""
    scores = pd.Series(0.0, index=px_daily.columns, dtype=float)
    if px_daily.shape[0] < 2 or px_daily.shape[1] == 0:
        return scores

    scale = float(tanh_scale)
    floor = float(vol_floor)

    for col in px_daily.columns:
        valid = _valid_positive_series(px_daily[col])
        if len(valid) < 2:
            continue

        sigma_ann = _annualized_ewma_vol(
            valid, vol_span, min_vol_periods, trading_days_per_year, floor
        )
        p_now = float(valid.iloc[-1])

        horizon_scores: list[float] = []
        for lb in lookbacks:
            lb_int = int(lb)
            if lb_int <= 0 or len(valid) < lb_int + 1:
                continue
            p_past = float(valid.iloc[-1 - lb_int])
            if p_past <= 0.0 or not np.isfinite(p_past):
                continue
            ret_n = float(np.log(p_now / p_past))
            horizon_vol = sigma_ann * float(np.sqrt(float(lb_int) / float(trading_days_per_year)))
            z_n = ret_n / max(horizon_vol, floor)
            horizon_scores.append(float(np.tanh(scale * z_n)))

        if horizon_scores:
            scores[col] = float(np.mean(horizon_scores))

    return scores


def ma_score(
    px_daily: pd.DataFrame,
    lookbacks: tuple[int, ...] = (50, 100, 200),
    tanh_scale: float = 1.5,
    vol_span: int = 63,
    min_vol_periods: int = 21,
    trading_days_per_year: int = 252,
    vol_floor: float = 1e-6,
) -> pd.Series:
    """Compute continuous vol-normalized moving-average trend score in [-1, 1] per ticker."""
    scores = pd.Series(0.0, index=px_daily.columns, dtype=float)
    if px_daily.shape[0] < 2 or px_daily.shape[1] == 0:
        return scores

    scale = float(tanh_scale)
    floor = float(vol_floor)

    for col in px_daily.columns:
        valid = _valid_positive_series(px_daily[col])
        if len(valid) < 2:
            continue

        sigma_ann = _annualized_ewma_vol(
            valid, vol_span, min_vol_periods, trading_days_per_year, floor
        )
        p_now = float(valid.iloc[-1])

        ma_votes: list[float] = []
        for lb in lookbacks:
            lb_int = int(lb)
            if lb_int <= 0 or len(valid) < lb_int:
                continue
            ma_val = float(valid.iloc[-lb_int:].mean())
            if ma_val <= 0.0 or not np.isfinite(ma_val):
                continue
            dist = float(np.log(p_now / ma_val))
            ma_vol = sigma_ann * float(
                np.sqrt(float(lb_int) / (3.0 * float(trading_days_per_year)))
            )
            z_ma = dist / max(ma_vol, floor)
            ma_votes.append(float(np.tanh(scale * z_ma)))

        if ma_votes:
            scores[col] = float(np.mean(ma_votes))

    return scores


def generate_macro_sleeve(
    px_daily: pd.DataFrame,
    cov_fast: pd.DataFrame,
    cov_slow: pd.DataFrame,
    cfg: PathBConfig,
) -> SleeveOutput:
    """Generate Concentrated Dual-Momentum Top-N positive-trend weights using T-1 closes."""
    tickers = list(cfg.macro_tickers)
    px = px_daily.reindex(columns=tickers)

    s_ts = tsmom_score(
        px,
        lookbacks=cfg.tsmom_lookbacks,
        tanh_scale=cfg.tsmom_tanh_scale,
        vol_span=cfg.ewma_slow_span,
        min_vol_periods=cfg.ewma_min_periods,
        trading_days_per_year=cfg.trading_days_per_year,
        vol_floor=cfg.vol_floor,
    )
    s_ma = ma_score(
        px,
        lookbacks=cfg.ma_lookbacks,
        tanh_scale=cfg.ma_tanh_scale,
        vol_span=cfg.ewma_slow_span,
        min_vol_periods=cfg.ewma_min_periods,
        trading_days_per_year=cfg.trading_days_per_year,
        vol_floor=cfg.vol_floor,
    )
    scores = float(cfg.tsmom_weight) * s_ts + float(cfg.ma_weight) * s_ma

    eq_vr = equity_vol_ratio(
        cov_fast,
        cov_slow,
        equity_tickers=cfg.equity_tickers,
        vol_floor=float(cfg.vol_floor),
    )
    eq_vr_f = 1.0 if (pd.isna(eq_vr) or not np.isfinite(float(eq_vr))) else float(eq_vr)

    # Absolute momentum gate: only positive-trend assets are eligible
    thresh = float(cfg.active_signal_threshold)
    eligible = [
        (float(scores[t]), t)
        for t in tickers
        if np.isfinite(float(scores[t])) and float(scores[t]) > thresh
    ]
    eligible.sort(key=lambda item: (-item[0], item[1]))

    top_n = max(1, int(cfg.macro_top_n))
    max_per_cls = max(1, int(cfg.macro_max_per_class))
    selected: list[str] = []
    cls_counts: dict[str, int] = {}
    for _, t in eligible:
        if len(selected) >= top_n:
            break
        cls_name = cfg.asset_class_by_ticker.get(t, t)
        if cls_counts.get(cls_name, 0) >= max_per_cls:
            continue
        selected.append(t)
        cls_counts[cls_name] = cls_counts.get(cls_name, 0) + 1

    weights: dict[str, float] = {t: 0.0 for t in tickers}
    gross = 0.0
    scale = 0.0
    ex_ante_vol = 0.0

    if selected:
        # Inverse-vol weighting across selected Top-N leaders; unfilled slots park in BIL
        inv_vols: dict[str, float] = {}
        for t in selected:
            vol_t = 0.10
            if t in cov_slow.index and t in cov_slow.columns:
                var_s = float(cov_slow.loc[t, t])
                var_f = float(cov_fast.loc[t, t]) if (t in cov_fast.index and t in cov_fast.columns) else var_s
                var_eff = max(var_s, var_f)
                if np.isfinite(var_eff) and var_eff > 0.0:
                    vol_t = max(float(np.sqrt(var_eff)), 0.04)
            inv_vols[t] = 1.0 / vol_t

        sum_iv = sum(inv_vols.values())
        slot_budget = min(1.0, float(len(selected)) / float(top_n)) * float(cfg.macro_max_gross)
        max_w = float(cfg.asset_max_weight)

        w_sel = {t: (inv_vols[t] / sum_iv) * slot_budget for t in selected}
        # Redistribute any excess above per-asset cap among uncapped leaders
        for _ in range(len(selected)):
            over = [t for t in selected if w_sel[t] > max_w + 1e-12]
            if not over:
                break
            excess = sum(w_sel[t] - max_w for t in over)
            for t in over:
                w_sel[t] = max_w
            under = [t for t in selected if t not in over and w_sel[t] < max_w - 1e-12]
            if not under:
                break
            u_sum = sum(w_sel[t] for t in under)
            if u_sum <= 1e-12:
                break
            for t in under:
                w_sel[t] = min(max_w, w_sel[t] + excess * (w_sel[t] / u_sum))

        # Apply portfolio-level vol cap without leveraging above slot_budget
        vol_fast = portfolio_vol(w_sel, cov_fast, selected, float(cfg.cov_min_diag))
        vol_slow = portfolio_vol(w_sel, cov_slow, selected, float(cfg.cov_min_diag))
        port_vol = max(vol_fast, vol_slow)
        scale = 1.0
        if port_vol > float(cfg.macro_target_vol) and float(cfg.macro_target_vol) > 0.0:
            scale = float(cfg.macro_target_vol) / port_vol

        for t in selected:
            weights[t] = float(w_sel[t] * scale)

        gross = sum(abs(v) for v in weights.values())
        ex_ante_vol = port_vol * scale

    diagnostics: dict[str, float] = {
        "eq_vol_ratio": eq_vr_f,
        "gross": gross,
        "scale": scale,
        "active_n": float(len(selected)),
        "ex_ante_vol": ex_ante_vol,
    }

    return SleeveOutput(
        name="macro",
        weights=weights,
        target_vol=float(cfg.macro_target_vol),
        diagnostics=diagnostics,
    )