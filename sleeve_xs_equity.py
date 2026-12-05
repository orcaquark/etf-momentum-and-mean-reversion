from AlgorithmImports import *
import math
from typing import Optional

import numpy as np
import pandas as pd

from config import PathBConfig
from types_spec import FundamentalSnapshot, SleeveOutput


def _winsorized_zscore(
    values: dict[str, float],
    clip: float = 3.0,
) -> dict[str, float]:
    """Compute cross-sectional robust z-score winsorized to [-clip, +clip]."""
    clean: dict[str, float] = {
        k: float(v)
        for k, v in values.items()
        if v is not None and math.isfinite(float(v))
    }
    if len(clean) < 3:
        return {k: 0.0 for k in values}

    arr = np.array(list(clean.values()), dtype=float)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    std = float(np.std(arr, ddof=1))
    scale = mad if mad > 1e-9 else std
    if scale <= 1e-12 or not math.isfinite(scale):
        return {k: 0.0 for k in values}

    c_lim = max(1.0, float(clip))
    return {
        k: float(min(c_lim, max(-c_lim, (clean[k] - med) / scale))) if k in clean else 0.0
        for k in values
    }


def _blended_zscore(
    raw_values: dict[str, float],
    sector_by_key: dict[str, int],
    min_sector_stocks: int,
    sector_blend: float,
    clip: float = 3.0,
) -> dict[str, float]:
    """Blend universe-wide and within-sector robust z-scores."""
    z_univ = _winsorized_zscore(raw_values, clip=clip)
    by_sector: dict[int, dict[str, float]] = {}
    for key, val in raw_values.items():
        if val is None or not math.isfinite(float(val)):
            continue
        sec = int(sector_by_key.get(key, -1))
        if sec <= 0:
            continue
        by_sector.setdefault(sec, {})[key] = float(val)

    z_sec: dict[str, float] = {}
    min_n = int(min_sector_stocks)
    for sec_vals in by_sector.values():
        if len(sec_vals) >= min_n:
            z_sec.update(_winsorized_zscore(sec_vals, clip=clip))

    b = min(1.0, max(0.0, float(sector_blend)))
    return {
        k: (1.0 - b) * z_univ.get(k, 0.0) + b * z_sec.get(k, z_univ.get(k, 0.0))
        for k in raw_values
    }


def _clean_returns(series: Optional[pd.Series]) -> pd.Series:
    if series is None or len(series) < 2:
        return pd.Series(dtype=float)
    arr = series.to_numpy(dtype=float, copy=False)
    valid = np.isfinite(arr) & (arr > 0.0)
    return pd.Series(arr[valid], index=series.index[valid], dtype=float).pct_change().dropna()


def _hedged_portfolio_vol(
    stock_weights: np.ndarray,
    w_spy: float,
    w_qqq: float,
    stock_ret_mat: np.ndarray,
    spy_ret_vec: np.ndarray,
    qqq_ret_vec: Optional[np.ndarray],
    shrinkage: float,
    trading_days: int,
    min_diag: float,
) -> float:
    """Compute annualized ex-ante vol of (long stocks + SPY/QQQ 2-factor hedge)."""
    if len(stock_weights) == 0 or stock_ret_mat.shape[0] < 15:
        return 0.0
    t_len = min(stock_ret_mat.shape[0], len(spy_ret_vec))
    r_s = np.where(np.isfinite(stock_ret_mat[-t_len:]), stock_ret_mat[-t_len:], 0.0)
    r_spy = np.where(np.isfinite(spy_ret_vec[-t_len:]), spy_ret_vec[-t_len:], 0.0)

    if qqq_ret_vec is not None and len(qqq_ret_vec) >= t_len and abs(w_qqq) > 1e-12:
        r_qqq = np.where(np.isfinite(qqq_ret_vec[-t_len:]), qqq_ret_vec[-t_len:], 0.0)
        all_r = np.column_stack([r_s, r_spy, r_qqq])
        all_w = np.concatenate([stock_weights, np.array([float(w_spy), float(w_qqq)], dtype=float)])
    else:
        all_r = np.column_stack([r_s, r_spy])
        all_w = np.append(stock_weights, float(w_spy))

    alpha = 2.0 / (63.0 + 1.0)
    ew_w = (1.0 - alpha) ** np.arange(t_len - 1, -1, -1, dtype=float)
    ew_w /= float(np.sum(ew_w))

    centered = all_r - (ew_w @ all_r)
    port_ts = centered @ all_w
    var_full = float(np.sum(ew_w * (port_ts * port_ts)))

    beta_resid = r_s - np.outer(r_spy, np.ones(r_s.shape[1]))
    resid_var = np.maximum(ew_w @ (beta_resid * beta_resid), float(min_diag))
    var_diag = float(np.sum((stock_weights * stock_weights) * resid_var))

    lam = min(1.0, max(0.0, float(shrinkage)))
    daily_var = (1.0 - lam) * var_full + lam * var_diag
    ann_var = max(0.0, daily_var * float(trading_days))
    return math.sqrt(ann_var) if math.isfinite(ann_var) else 0.0


def generate_xs_equity_sleeve(
    px_daily: pd.DataFrame,
    spy_daily: pd.Series,
    fundamentals: dict[str, FundamentalSnapshot],
    current_xs_keys: Optional[set[str]],
    cfg: PathBConfig,
    qqq_daily: Optional[pd.Series] = None,
) -> SleeveOutput:
    """Generate Quality-Momentum US Equity longs + 2-factor (SPY + QQQ) hedge."""
    empty_diag: dict[str, float] = {
        "gross": 0.0,
        "long_gross": 0.0,
        "hedge_spy": 0.0,
        "hedge_qqq": 0.0,
        "port_beta": 0.0,
        "tech_beta": 0.0,
        "net_beta": 0.0,
        "active_longs": 0.0,
        "eligible_n": 0.0,
        "ex_ante_vol": 0.0,
    }
    if (
        px_daily is None
        or px_daily.empty
        or not fundamentals
        or spy_daily is None
        or len(spy_daily) < int(cfg.xs_beta_lookback) + 1
    ):
        return SleeveOutput("xs_equity", {}, float(cfg.xs_target_vol), empty_diag)

    spy_ret = _clean_returns(spy_daily)
    if len(spy_ret) < int(cfg.xs_beta_lookback):
        return SleeveOutput("xs_equity", {}, float(cfg.xs_target_vol), empty_diag)
    qqq_ret = _clean_returns(qqq_daily)

    long_lb = int(cfg.xs_mom_long_lb)
    med_lb = int(cfg.xs_mom_med_lb)
    skip_lb = int(cfg.xs_mom_skip)
    fip_lb = int(cfg.xs_fip_lookback)
    sma_lb = int(cfg.xs_sma_period)
    vol_lb = int(cfg.xs_vol_lookback)
    beta_lb = int(cfg.xs_beta_lookback)
    min_beta_obs = min(60, max(30, beta_lb // 2))
    ann_sqrt = math.sqrt(float(cfg.trading_days_per_year))

    px_nodup = px_daily.loc[:, ~px_daily.columns.duplicated()]
    col_pos: dict[str, int] = {str(c): idx for idx, c in enumerate(px_nodup.columns)}
    px_mat = px_nodup.to_numpy(dtype=float, copy=False)
    px_idx = px_nodup.index

    ret_df = px_nodup.pct_change()
    ret_mat_all = ret_df.to_numpy(dtype=float, copy=False)
    spy_tail = spy_ret.tail(beta_lb)
    spy_var = float(np.var(spy_tail.to_numpy(dtype=float, copy=False), ddof=1)) if len(spy_tail) >= 2 else 0.0

    use_qqq = False
    beta_qs = 1.0
    spread_series = pd.Series(dtype=float)
    spread_var = 0.0
    if len(qqq_ret) >= beta_lb:
        qqq_tail = qqq_ret.tail(beta_lb)
        sq_idx = spy_tail.index.intersection(qqq_tail.index)
        if len(sq_idx) >= min_beta_obs:
            spy_sq = spy_tail.loc[sq_idx].to_numpy(dtype=float, copy=False)
            qqq_sq = qqq_tail.loc[sq_idx].to_numpy(dtype=float, copy=False)
            spy_var_sq = float(np.var(spy_sq, ddof=1))
            if math.isfinite(spy_var_sq) and spy_var_sq > 1e-10:
                beta_qs_raw = float(np.cov(qqq_sq, spy_sq, ddof=1)[0, 1]) / spy_var_sq
                if math.isfinite(beta_qs_raw) and 0.20 < beta_qs_raw <= 2.50:
                    spread_arr = qqq_sq - beta_qs_raw * spy_sq
                    s_var = float(np.var(spread_arr, ddof=1))
                    if math.isfinite(s_var) and s_var > 1e-10:
                        beta_qs = beta_qs_raw
                        spread_var = s_var
                        spread_series = pd.Series(spread_arr, index=sq_idx, dtype=float)
                        use_qqq = True

    held_set = set() if current_xs_keys is None else set(current_xs_keys)
    entry_sma_only = bool(cfg.xs_entry_sma_filter)

    raw_m12: dict[str, float] = {}
    raw_m6: dict[str, float] = {}
    raw_fip: dict[str, float] = {}
    raw_roe: dict[str, float] = {}
    raw_roa: dict[str, float] = {}
    raw_gm: dict[str, float] = {}
    raw_fcf: dict[str, float] = {}
    vol_by_key: dict[str, float] = {}
    beta_by_key: dict[str, float] = {}
    tech_beta_by_key: dict[str, float] = {}
    sector_by_key: dict[str, int] = {}

    for key, snap in fundamentals.items():
        if snap.sector_code <= 0 or key not in col_pos:
            continue
        roe = float(snap.roe) if (snap.roe is not None and math.isfinite(float(snap.roe))) else None
        roa = float(snap.roa) if (snap.roa is not None and math.isfinite(float(snap.roa))) else None
        ey = (
            float(snap.earning_yield)
            if (snap.earning_yield is not None and math.isfinite(float(snap.earning_yield)))
            else None
        )
        if (roe is not None and roe <= 0.0) or (ey is not None and ey <= 0.0):
            continue
        if not any(v is not None and v > 0.0 for v in (roe, roa, ey)):
            continue

        c_idx = col_pos[key]
        col_arr = px_mat[:, c_idx]
        if len(col_arr) < int(cfg.xs_min_history_days):
            continue
        last_px = float(col_arr[-1])
        if not math.isfinite(last_px) or last_px <= 0.0:
            continue

        valid_px = col_arr[np.isfinite(col_arr) & (col_arr > 0.0)]
        min_px_len = max(long_lb + 1, sma_lb) if entry_sma_only else (long_lb + 1)
        if len(valid_px) < min_px_len:
            continue

        if entry_sma_only and (key not in held_set):
            sma_200 = float(np.mean(valid_px[-sma_lb:]))
            if not math.isfinite(sma_200) or float(valid_px[-1]) <= sma_200:
                continue

        p_skip = float(valid_px[-1 - skip_lb])
        p_m12 = float(valid_px[-1 - long_lb])
        p_m6 = float(valid_px[-1 - med_lb])
        if not (p_skip > 0.0 and p_m12 > 0.0 and p_m6 > 0.0):
            continue

        r_raw = ret_mat_all[:, c_idx]
        r_mask = np.isfinite(r_raw)
        r_vals = r_raw[r_mask]
        if len(r_vals) < max(vol_lb, beta_lb, fip_lb):
            continue

        sigma_d = float(np.std(r_vals[-vol_lb:], ddof=1))
        if not math.isfinite(sigma_d) or sigma_d <= 1e-5:
            continue
        sigma_ann = max(sigma_d * ann_sqrt, 0.08)

        r_series = pd.Series(r_vals[-beta_lb:], index=px_idx[r_mask][-beta_lb:], dtype=float)
        common_idx = r_series.index.intersection(spy_tail.index)
        if len(common_idx) >= min_beta_obs and spy_var > 1e-10:
            r_stock_al = r_series.loc[common_idx].to_numpy(dtype=float, copy=False)
            r_spy_al = spy_tail.loc[common_idx].to_numpy(dtype=float, copy=False)
            raw_beta = float(np.cov(r_stock_al, r_spy_al, ddof=1)[0, 1]) / spy_var
            beta_shrunk = 0.80 * raw_beta + 0.20 * 1.0 if math.isfinite(raw_beta) else 1.0
            beta_val = min(2.2, max(0.3, beta_shrunk))
        else:
            beta_val = 1.0

        tech_beta_val = 0.0
        if use_qqq:
            common_sq = r_series.index.intersection(spread_series.index)
            if len(common_sq) >= min_beta_obs:
                r_stock_sq = r_series.loc[common_sq].to_numpy(dtype=float, copy=False)
                r_spr_sq = spread_series.loc[common_sq].to_numpy(dtype=float, copy=False)
                raw_tb = float(np.cov(r_stock_sq, r_spr_sq, ddof=1)[0, 1]) / spread_var
                if math.isfinite(raw_tb):
                    tech_beta_val = min(1.5, max(-1.0, raw_tb))

        sector_by_key[key] = int(snap.sector_code)
        vol_by_key[key] = sigma_ann
        beta_by_key[key] = beta_val
        tech_beta_by_key[key] = tech_beta_val
        raw_m12[key] = math.log(p_skip / p_m12) / sigma_ann
        raw_m6[key] = math.log(p_skip / p_m6) / sigma_ann
        raw_fip[key] = float(np.mean(r_vals[-fip_lb:] > 0.0))

        if roe is not None:
            raw_roe[key] = roe
        if roa is not None:
            raw_roa[key] = roa
        if snap.gross_margin is not None and math.isfinite(float(snap.gross_margin)):
            raw_gm[key] = float(snap.gross_margin)
        if snap.fcf_yield is not None and math.isfinite(float(snap.fcf_yield)):
            raw_fcf[key] = float(snap.fcf_yield)

    eligible_keys = sorted(sector_by_key.keys())
    if len(eligible_keys) < 10:
        return SleeveOutput("xs_equity", {}, float(cfg.xs_target_vol), empty_diag)

    min_sec = int(cfg.xs_min_sector_stocks)
    blend = float(cfg.xs_sector_blend)
    clip = float(cfg.xs_z_clip)

    z_m12 = _blended_zscore(raw_m12, sector_by_key, min_sec, blend, clip)
    z_m6 = _blended_zscore(raw_m6, sector_by_key, min_sec, blend, clip)
    z_fip = _blended_zscore(raw_fip, sector_by_key, min_sec, blend, clip)

    z_roe = _blended_zscore(raw_roe, sector_by_key, min_sec, blend, clip)
    z_roa = _blended_zscore(raw_roa, sector_by_key, min_sec, blend, clip)
    z_gm = _blended_zscore(raw_gm, sector_by_key, min_sec, blend, clip)
    z_fcf = _blended_zscore(raw_fcf, sector_by_key, min_sec, blend, clip)

    mom_comp: dict[str, float] = {
        k: 0.40 * z_m12[k] + 0.30 * z_m6[k] + 0.30 * z_fip[k]
        for k in eligible_keys
    }
    qual_raw: dict[str, float] = {}
    for k in eligible_keys:
        parts = [z_map[k] for z_map in (z_roe, z_roa, z_gm, z_fcf) if k in z_map]
        qual_raw[k] = float(np.mean(parts)) if parts else 0.0

    z_mom_p = _winsorized_zscore(mom_comp, clip=clip)
    z_qual_p = _winsorized_zscore(qual_raw, clip=clip)

    scores: dict[str, float] = {
        k: float(cfg.xs_w_mom) * z_mom_p[k] + float(cfg.xs_w_quality) * z_qual_p[k]
        for k in eligible_keys
    }
    ranked = sorted(eligible_keys, key=lambda k: (-scores[k], k))
    rank_pos: dict[str, int] = {k: i + 1 for i, k in enumerate(ranked)}

    target_n = min(int(cfg.xs_long_count), len(ranked))
    hold_buf = int(cfg.xs_hold_rank_buffer)
    max_sec = int(cfg.xs_max_per_sector)

    selected: list[str] = []
    sec_used: dict[int, int] = {}

    for k in ranked:
        if len(selected) >= target_n:
            break
        if k not in held_set or rank_pos[k] > hold_buf:
            continue
        sec = sector_by_key[k]
        if sec_used.get(sec, 0) >= max_sec:
            continue
        selected.append(k)
        sec_used[sec] = sec_used.get(sec, 0) + 1

    sel_set = set(selected)
    for k in ranked:
        if len(selected) >= target_n:
            break
        if k in sel_set:
            continue
        sec = sector_by_key[k]
        if sec_used.get(sec, 0) >= max_sec:
            continue
        selected.append(k)
        sel_set.add(k)
        sec_used[sec] = sec_used.get(sec, 0) + 1

    if not selected:
        return SleeveOutput("xs_equity", {}, float(cfg.xs_target_vol), empty_diag)

    vol_pow = float(cfg.xs_vol_weight_power)
    inv_vol_w = np.array([1.0 / (vol_by_key[k] ** vol_pow) for k in selected], dtype=float)
    w_long = inv_vol_w / float(np.sum(inv_vol_w)) * float(cfg.xs_long_gross)
    max_w = float(cfg.xs_max_stock_weight)
    for _ in range(10):
        over = w_long > max_w
        if not np.any(over):
            break
        excess = float(np.sum(w_long[over] - max_w))
        w_long[over] = max_w
        under = ~over
        if not np.any(under):
            break
        w_long[under] += excess * (w_long[under] / float(np.sum(w_long[under])))

    long_gross_raw = float(np.sum(w_long))
    betas_sel = np.array([beta_by_key[k] for k in selected], dtype=float)
    tech_betas_sel = np.array([tech_beta_by_key[k] for k in selected], dtype=float)

    # Single-stage shrinkage already applied at stock level; clamp portfolio beta only for safety.
    raw_mkt_beta = float(w_long @ betas_sel)
    mkt_beta = min(1.80 * long_gross_raw, max(0.30 * long_gross_raw, raw_mkt_beta))
    raw_tech_beta = float(w_long @ tech_betas_sel) if use_qqq else 0.0
    tech_beta = float(cfg.xs_tech_hedge_shrink) * raw_tech_beta

    hedge_ratio = float(cfg.xs_beta_hedge_ratio)
    min_q = float(cfg.xs_qqq_hedge_min_ratio) * long_gross_raw
    max_q = float(cfg.xs_qqq_hedge_max_ratio) * long_gross_raw
    w_qqq = min(max_q, max(min_q, -hedge_ratio * tech_beta)) if use_qqq else 0.0
    w_spy = min(0.0, -hedge_ratio * mkt_beta - (w_qqq * beta_qs if use_qqq else 0.0))

    common_idx = ret_df.tail(beta_lb).index.intersection(spy_ret.tail(beta_lb).index)
    if use_qqq:
        common_idx = common_idx.intersection(qqq_ret.tail(beta_lb).index)

    if len(common_idx) >= min_beta_obs:
        stock_ret_mat = ret_df.loc[common_idx, selected].to_numpy(dtype=float, copy=False)
        spy_ret_vec = spy_ret.loc[common_idx].to_numpy(dtype=float, copy=False)
        qqq_ret_vec = qqq_ret.loc[common_idx].to_numpy(dtype=float, copy=False) if use_qqq else None
        raw_vol = _hedged_portfolio_vol(
            w_long,
            w_spy,
            w_qqq,
            stock_ret_mat,
            spy_ret_vec,
            qqq_ret_vec,
            float(cfg.xs_cov_shrinkage),
            int(cfg.trading_days_per_year),
            float(cfg.cov_min_diag),
        )
    else:
        raw_vol = 0.0

    raw_gross = long_gross_raw + abs(w_spy) + abs(w_qqq)
    max_w_sel = float(np.max(w_long))
    max_stock_scale = (max_w / max_w_sel) if max_w_sel > 1e-12 else 1.0
    max_gross_scale = (float(cfg.xs_max_gross) / raw_gross) if raw_gross > 1e-9 else 1.0
    scale = min(max_stock_scale, max_gross_scale)
    if raw_vol > 1e-9:
        scale = min(scale, float(cfg.xs_target_vol) / raw_vol)
    else:
        scale = min(1.0, scale)

    w_long_final = w_long * scale
    w_spy_final = w_spy * scale
    w_qqq_final = w_qqq * scale
    ex_ante_vol = raw_vol * scale

    weights: dict[str, float] = {k: float(w_long_final[i]) for i, k in enumerate(selected)}
    if abs(w_spy_final) > 1e-6:
        weights[str(cfg.xs_hedge_ticker)] = w_spy_final
    if abs(w_qqq_final) > 1e-6:
        weights[str(cfg.xs_tech_hedge_ticker)] = w_qqq_final

    long_gross = float(np.sum(w_long_final))
    net_beta_est = mkt_beta * scale + w_spy_final + (w_qqq_final * beta_qs if use_qqq else 0.0)
    diagnostics: dict[str, float] = {
        "gross": long_gross + abs(w_spy_final) + abs(w_qqq_final),
        "long_gross": long_gross,
        "hedge_spy": w_spy_final,
        "hedge_qqq": w_qqq_final,
        "port_beta": mkt_beta * scale,
        "tech_beta": tech_beta * scale,
        "net_beta": net_beta_est,
        "active_longs": float(len(selected)),
        "eligible_n": float(len(eligible_keys)),
        "ex_ante_vol": ex_ante_vol,
    }

    return SleeveOutput("xs_equity", weights, float(cfg.xs_target_vol), diagnostics)