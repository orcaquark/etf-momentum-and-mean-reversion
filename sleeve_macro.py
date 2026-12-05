from AlgorithmImports import *
import numpy as np
import pandas as pd

from config import PathBConfig
from risk import compute_signed_erc, portfolio_vol
from types_spec import SleeveOutput


def _valid_positive_series(raw_col: pd.Series) -> pd.Series:
    if len(raw_col) == 0 or pd.isna(raw_col.iloc[-1]):
        return pd.Series(dtype=float)
    last_px = float(raw_col.iloc[-1])
    if not np.isfinite(last_px) or last_px <= 0.0:
        return pd.Series(dtype=float)
    valid = raw_col.dropna().astype(float)
    return valid[np.isfinite(valid) & (valid > 0.0)]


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

    ann_factor = float(np.sqrt(float(trading_days_per_year)))
    scale = float(tanh_scale)
    floor = float(vol_floor)

    for col in px_daily.columns:
        valid = _valid_positive_series(px_daily[col])
        if len(valid) < 2:
            continue

        log_px = pd.Series(np.log(valid.to_numpy(dtype=float)), index=valid.index, dtype=float)
        daily_ret = log_px.diff().dropna()
        if len(daily_ret) < 2:
            sigma_daily = 0.0
        else:
            eff_min = max(1, min(int(min_vol_periods), len(daily_ret)))
            ewm_val = daily_ret.ewm(span=int(vol_span), min_periods=eff_min).std().iloc[-1]
            sigma_daily = 0.0 if pd.isna(ewm_val) else float(ewm_val)

        sigma_ann = max(sigma_daily * ann_factor, floor)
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
) -> pd.Series:
    """Compute signed moving-average trend score in [-1, 1] per ticker."""
    scores = pd.Series(0.0, index=px_daily.columns, dtype=float)
    if px_daily.shape[0] == 0 or px_daily.shape[1] == 0:
        return scores

    for col in px_daily.columns:
        valid = _valid_positive_series(px_daily[col])
        if len(valid) == 0:
            continue

        p_now = float(valid.iloc[-1])
        ma_votes: list[float] = []
        for lb in lookbacks:
            lb_int = int(lb)
            if lb_int <= 0 or len(valid) < lb_int:
                continue
            ma_val = float(valid.iloc[-lb_int:].mean())
            tol = 1e-12 * max(1.0, abs(ma_val))
            if p_now > ma_val + tol:
                ma_votes.append(1.0)
            elif p_now < ma_val - tol:
                ma_votes.append(-1.0)
            else:
                ma_votes.append(0.0)

        if ma_votes:
            scores[col] = float(np.mean(ma_votes))

    return scores


def apply_short_dampening(
    raw_signals: pd.Series,
    asset_class: dict[str, str],
    short_deadzones: dict[str, float],
    short_multipliers: dict[str, float],
) -> pd.Series:
    """Apply asymmetric class-specific deadzone and multiplier when s_raw < 0."""
    out = pd.Series(0.0, index=raw_signals.index, dtype=float)
    for ticker, raw_val in raw_signals.items():
        s = 0.0 if pd.isna(raw_val) else float(raw_val)
        if not np.isfinite(s):
            s = 0.0
        if s >= 0.0:
            out[ticker] = s
            continue

        cls_name = asset_class.get(str(ticker))
        dz = float(short_deadzones.get(cls_name, 0.0)) if cls_name is not None else 0.0
        mult = float(short_multipliers.get(cls_name, 1.0)) if cls_name is not None else 1.0
        out[ticker] = 0.0 if s > dz else s * mult
    return out


def relative_strength_tilt(
    px_daily: pd.DataFrame,
    lookback: int = 126,
    skip: int = 21,
    tilt_min: float = 0.75,
    tilt_max: float = 1.25,
) -> pd.Series:
    """Compute cross-sectional relative-strength tilt in [tilt_min, tilt_max]."""
    tilts = pd.Series(1.0, index=px_daily.columns, dtype=float)
    lb_int = int(lookback)
    skip_int = int(skip)
    if px_daily.shape[0] < lb_int + 1 or px_daily.shape[1] == 0 or lb_int <= skip_int or skip_int < 0:
        return tilts

    rs_rets: dict[object, float] = {}
    for col in px_daily.columns:
        valid = _valid_positive_series(px_daily[col])
        if len(valid) < lb_int + 1:
            continue
        p_end = float(valid.iloc[-1 - skip_int])
        p_start = float(valid.iloc[-1 - lb_int])
        if p_start > 0.0 and p_end > 0.0 and np.isfinite(p_start) and np.isfinite(p_end):
            rs_rets[col] = (p_end / p_start) - 1.0

    k = len(rs_rets)
    if k <= 1:
        return tilts

    ret_series = pd.Series(rs_rets, dtype=float)
    if float(ret_series.max()) - float(ret_series.min()) <= 1e-12:
        return tilts

    u = (ret_series.rank(method="average", ascending=True) - 1.0) / float(k - 1)
    lo, hi = float(tilt_min), float(tilt_max)
    for col, val in (lo + u * (hi - lo)).items():
        tilts[col] = float(val)
    return tilts


def apply_directional_tilt(signals: pd.Series, tilts: pd.Series) -> pd.Series:
    """Multiply long signals by tilt and short signals by (2.0 - tilt)."""
    out = pd.Series(0.0, index=signals.index, dtype=float)
    for ticker, raw_val in signals.items():
        s = 0.0 if pd.isna(raw_val) else float(raw_val)
        t = 1.0 if ticker not in tilts.index or pd.isna(tilts[ticker]) else float(tilts[ticker])
        if s > 0.0:
            out[ticker] = s * t
        elif s < 0.0:
            out[ticker] = s * (2.0 - t)
    return out


def generate_macro_sleeve(
    px_daily: pd.DataFrame,
    cov_fast: pd.DataFrame,
    cov_slow: pd.DataFrame,
    cfg: PathBConfig,
) -> SleeveOutput:
    """Generate signed macro trend target weights using strictly T-1 daily closes."""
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
    s_ma = ma_score(px, lookbacks=cfg.ma_lookbacks)
    s_raw = float(cfg.tsmom_weight) * s_ts + float(cfg.ma_weight) * s_ma

    s_damp = apply_short_dampening(
        s_raw,
        cfg.asset_class_by_ticker,
        cfg.short_deadzones,
        cfg.short_multipliers,
    )
    tilts = relative_strength_tilt(
        px,
        lookback=cfg.rs_lookback,
        skip=cfg.rs_skip,
        tilt_min=cfg.rs_tilt_min,
        tilt_max=cfg.rs_tilt_max,
    )
    signals = apply_directional_tilt(s_damp, tilts)

    w_ref, ref_vol, eq_vol_ratio = compute_signed_erc(
        cov_slow,
        cov_fast,
        signals,
        cfg.asset_class_by_ticker,
        cfg.base_budgets,
        cfg.max_budgets,
    )

    w_clean = w_ref.reindex(tickers).fillna(0.0).astype(float)
    w_raw = w_clean * signals.reindex(tickers).fillna(0.0).abs().astype(float)

    ref_vol_f = 0.0 if pd.isna(ref_vol) or not np.isfinite(float(ref_vol)) else float(ref_vol)
    eq_vol_ratio_f = (
        1.0
        if pd.isna(eq_vol_ratio) or not np.isfinite(float(eq_vol_ratio))
        else float(eq_vol_ratio)
    )

    raw_gross = float(w_raw.abs().sum())
    if raw_gross <= 1e-12:
        w_final = pd.Series(0.0, index=tickers, dtype=float)
        scale = 0.0
        gross = 0.0
        ex_ante_vol = 0.0
        conviction = 0.0
    else:
        u = w_raw / raw_gross
        unit_vol_fast = portfolio_vol(u, cov_fast, tickers, cfg.cov_min_diag)
        unit_vol_slow = portfolio_vol(u, cov_slow, tickers, cfg.cov_min_diag)
        unit_vol = max(unit_vol_fast, unit_vol_slow)
        conviction = min(1.0, raw_gross)

        if unit_vol <= 0.0 or conviction <= 0.0:
            w_final = pd.Series(0.0, index=tickers, dtype=float)
            scale = 0.0
            gross = 0.0
            ex_ante_vol = 0.0
        else:
            eff_unit_vol = max(unit_vol, float(cfg.min_port_vol))
            gross_target = min(
                (float(cfg.macro_target_vol) * conviction) / eff_unit_vol,
                float(cfg.macro_max_gross),
            )
            w_final = u * gross_target
            gross = float(w_final.abs().sum())
            scale = gross_target / raw_gross
            ex_ante_vol = unit_vol * gross

    weights: dict[str, float] = {}
    active_count = 0
    for t in tickers:
        val = float(w_final[t])
        if not np.isfinite(val) or abs(val) <= 1e-15:
            val = 0.0
        else:
            active_count += 1
        weights[t] = val

    diagnostics: dict[str, float] = {
        "eq_vol_ratio": eq_vol_ratio_f,
        "gross": gross,
        "scale": scale,
        "active_n": float(active_count),
        "ref_vol": ref_vol_f,
        "conviction": conviction,
        "ex_ante_vol": ex_ante_vol,
    }

    return SleeveOutput(
        name="macro",
        weights=weights,
        target_vol=float(cfg.macro_target_vol),
        diagnostics=diagnostics,
    )