from AlgorithmImports import *
import math
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from config import PathBConfig
from risk import portfolio_vol
from types_spec import SleeveOutput


def _safe_float(value: object) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float, np.floating, np.integer)):
        out = float(value)
        return out if math.isfinite(out) else 0.0
    return 0.0


def compute_bil_weight(
    net_long: float,
    net_short: float,
    cfg: PathBConfig,
    total_risk_gross: Optional[float] = None,
) -> float:
    """Compute unencumbered cash weight swept into BIL after margin and cash buffer."""
    cash_bil = max(
        0.0,
        1.0
        - float(net_long)
        - float(cfg.short_collateral_rate) * float(net_short)
        - float(cfg.cash_buffer),
    )
    risk_gross = (
        float(net_long) + float(net_short)
        if total_risk_gross is None
        else float(total_risk_gross)
    )
    margin_cap = max(0.0, float(cfg.leverage) - 0.12 - risk_gross)
    return min(cash_bil, margin_cap)


def _net_and_gross(
    etf_weights: Mapping[str, float],
    xs_weights: Mapping[str, float],
) -> tuple[float, float, float]:
    """Return (net_long, net_short, gross) across ETF and XS stock dictionaries."""
    net_long = 0.0
    net_short = 0.0
    for v in etf_weights.values():
        if v > 0.0:
            net_long += v
        elif v < 0.0:
            net_short += -v
    for v in xs_weights.values():
        if v > 0.0:
            net_long += v
        elif v < 0.0:
            net_short += -v
    return net_long, net_short, net_long + net_short


def _is_mr_sleeve(sleeve: SleeveOutput) -> bool:
    norm = sleeve.name.strip().lower()
    return norm == "mr" or ("mr" in norm.split("_"))


def _is_xs_sleeve(sleeve: SleeveOutput) -> bool:
    norm = sleeve.name.strip().lower()
    return norm == "xs_equity" or norm.startswith("xs")


def _enforce_all_caps(
    etf_weights: dict[str, float],
    xs_weights: dict[str, float],
    etf_tickers: tuple[str, ...],
    xs_keys: list[str],
    mr_active_set: set[str],
    xs_hedges: dict[str, float],
    cfg: PathBConfig,
    xs_gross_cap_override: Optional[float] = None,
    mr_protected_longs: Optional[Mapping[str, float]] = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], bool]:
    """Enforce XS caps, per-ETF bounds, and Macro-first (MR-protected) portfolio net/gross caps."""
    w_etf: dict[str, float] = {t: _safe_float(etf_weights.get(t, 0.0)) for t in etf_tickers}
    w_xs: dict[str, float] = {k: _safe_float(xs_weights.get(k, 0.0)) for k in xs_keys}
    h_xs: dict[str, float] = {ht: _safe_float(xs_hedges.get(ht, 0.0)) for ht in cfg.xs_hedge_tickers}
    mr_floor: dict[str, float] = (
        {t: max(0.0, _safe_float(mr_protected_longs.get(t, 0.0))) for t in etf_tickers}
        if mr_protected_longs is not None
        else {t: 0.0 for t in etf_tickers}
    )
    capped = False

    xs_cap = float(cfg.xs_max_stock_weight)
    xs_max_abs = max((abs(v) for v in w_xs.values()), default=0.0)
    if xs_max_abs > xs_cap and xs_max_abs > 0.0:
        capped = True
        xs_s = xs_cap / xs_max_abs
        for k in xs_keys:
            w_xs[k] *= xs_s
        for ht, hv in list(h_xs.items()):
            if abs(hv) > 0.0:
                if ht in w_etf:
                    w_etf[ht] += hv * (xs_s - 1.0)
                h_xs[ht] = hv * xs_s

    xs_gross = sum(abs(v) for v in w_xs.values()) + sum(abs(v) for v in h_xs.values())
    xs_max_gross = float(cfg.xs_max_gross) if xs_gross_cap_override is None else float(xs_gross_cap_override)
    if xs_gross > xs_max_gross and xs_gross > 0.0:
        capped = True
        s_xs = xs_max_gross / xs_gross
        for k in xs_keys:
            w_xs[k] *= s_xs
        for ht, hv in list(h_xs.items()):
            if abs(hv) > 0.0:
                if ht in w_etf:
                    w_etf[ht] += hv * (s_xs - 1.0)
                h_xs[ht] = hv * s_xs

    min_w = float(cfg.asset_min_weight)
    base_max_w = float(cfg.asset_max_weight)
    mr_max_w = float(cfg.mr_asset_max_weight)
    for t in etf_tickers:
        raw_val = w_etf[t]
        h_val = h_xs.get(t, 0.0)
        lower_w = min_w + min(0.0, h_val)
        upper_w = (mr_max_w if t in mr_active_set else base_max_w) + max(0.0, h_val)
        clamped = min(upper_w, max(lower_w, raw_val))
        if clamped != raw_val:
            capped = True
        w_etf[t] = clamped

    net_long, net_short, _ = _net_and_gross(w_etf, w_xs)
    max_short = float(cfg.max_net_short)
    if net_short > max_short and net_short > 0.0:
        capped = True
        excess_short = net_short - max_short
        red_short_by_t = {
            t: max(0.0, min(0.0, h_xs.get(t, 0.0)) - w_etf[t])
            for t in etf_tickers
        }
        tot_red_short = sum(red_short_by_t.values())
        if tot_red_short > 1e-12:
            frac = min(1.0, excess_short / tot_red_short)
            for t, red in red_short_by_t.items():
                if red > 0.0:
                    w_etf[t] += red * frac

        net_long, net_short, _ = _net_and_gross(w_etf, w_xs)
        if net_short > max_short + 1e-9 and net_short > 0.0:
            s_short = max_short / net_short
            for t in etf_tickers:
                if w_etf[t] < 0.0:
                    w_etf[t] *= s_short
            for k in xs_keys:
                if w_xs[k] < 0.0:
                    w_xs[k] *= s_short
            for ht in h_xs:
                if h_xs[ht] < 0.0:
                    h_xs[ht] *= s_short

    net_long, net_short, _ = _net_and_gross(w_etf, w_xs)
    max_long = float(cfg.max_net_long)
    if net_long > max_long and net_long > 0.0:
        capped = True
        # Pass 1: Trim Macro ETF longs first so active MR pullbacks are not crowded out
        excess_long = net_long - max_long
        red_macro_long = {
            t: max(0.0, w_etf[t] - max(0.0, h_xs.get(t, 0.0)) - min(max(0.0, w_etf[t]), mr_floor[t]))
            for t in etf_tickers
        }
        tot_red_macro = sum(red_macro_long.values())
        if tot_red_macro > 1e-12:
            frac = min(1.0, excess_long / tot_red_macro)
            for t, red in red_macro_long.items():
                if red > 0.0:
                    w_etf[t] -= red * frac

        # Pass 2: If still above max_long, trim remaining ETF longs (including MR)
        net_long, net_short, _ = _net_and_gross(w_etf, w_xs)
        if net_long > max_long + 1e-9:
            excess_long = net_long - max_long
            red_long_by_t = {
                t: max(0.0, w_etf[t] - max(0.0, h_xs.get(t, 0.0)))
                for t in etf_tickers
            }
            tot_red_long = sum(red_long_by_t.values())
            if tot_red_long > 1e-12:
                frac = min(1.0, excess_long / tot_red_long)
                for t, red in red_long_by_t.items():
                    if red > 0.0:
                        w_etf[t] -= red * frac

        net_long, net_short, _ = _net_and_gross(w_etf, w_xs)
        if net_long > max_long + 1e-9 and net_long > 0.0:
            s_long = max_long / net_long
            for t in etf_tickers:
                if w_etf[t] > 0.0:
                    w_etf[t] *= s_long
            for k in xs_keys:
                if w_xs[k] > 0.0:
                    w_xs[k] *= s_long
            for ht in h_xs:
                if h_xs[ht] > 0.0:
                    h_xs[ht] *= s_long

    _, _, total_gross = _net_and_gross(w_etf, w_xs)
    max_gross = float(cfg.max_gross)
    if total_gross > max_gross and total_gross > 0.0:
        capped = True
        # Pass 1: Trim Macro ETF gross before touching active MR longs
        excess_gross = total_gross - max_gross
        red_macro_gross: dict[str, float] = {}
        for t in etf_tickers:
            v = w_etf[t]
            h = h_xs.get(t, 0.0)
            if v > max(0.0, h):
                prot_long = max(0.0, h) + min(v - max(0.0, h), mr_floor[t])
                red_macro_gross[t] = max(0.0, v - prot_long)
            elif v < min(0.0, h):
                red_macro_gross[t] = min(0.0, h) - v
            else:
                red_macro_gross[t] = 0.0
        tot_red_mg = sum(red_macro_gross.values())
        if tot_red_mg > 1e-12:
            frac = min(1.0, excess_gross / tot_red_mg)
            for t, red in red_macro_gross.items():
                if red > 0.0:
                    if w_etf[t] > 0.0:
                        w_etf[t] -= red * frac
                    else:
                        w_etf[t] += red * frac

        # Pass 2: Trim any remaining ETF gross if needed
        _, _, total_gross = _net_and_gross(w_etf, w_xs)
        if total_gross > max_gross + 1e-9:
            excess_gross = total_gross - max_gross
            red_gross_by_t: dict[str, float] = {}
            for t in etf_tickers:
                v = w_etf[t]
                h = h_xs.get(t, 0.0)
                if v > max(0.0, h):
                    red_gross_by_t[t] = v - max(0.0, h)
                elif v < min(0.0, h):
                    red_gross_by_t[t] = min(0.0, h) - v
                else:
                    red_gross_by_t[t] = 0.0
            tot_red_gross = sum(red_gross_by_t.values())
            if tot_red_gross > 1e-12:
                frac = min(1.0, excess_gross / tot_red_gross)
                for t, red in red_gross_by_t.items():
                    if red > 0.0:
                        if w_etf[t] > 0.0:
                            w_etf[t] -= red * frac
                        else:
                            w_etf[t] += red * frac

        _, _, total_gross = _net_and_gross(w_etf, w_xs)
        if total_gross > max_gross + 1e-9 and total_gross > 0.0:
            s_gross = max_gross / total_gross
            for t in etf_tickers:
                w_etf[t] *= s_gross
            for k in xs_keys:
                w_xs[k] *= s_gross
            for ht in h_xs:
                h_xs[ht] *= s_gross

    return w_etf, w_xs, h_xs, capped


def _has_cap_breach(
    etf_weights: dict[str, float],
    xs_weights: dict[str, float],
    etf_tickers: tuple[str, ...],
    xs_keys: list[str],
    mr_active_set: set[str],
    xs_hedges: dict[str, float],
    cfg: PathBConfig,
    tol: float = 1e-9,
) -> bool:
    min_w = float(cfg.asset_min_weight)
    base_max_w = float(cfg.asset_max_weight)
    mr_max_w = float(cfg.mr_asset_max_weight)
    xs_cap = float(cfg.xs_max_stock_weight) + tol

    for t in etf_tickers:
        val = _safe_float(etf_weights.get(t, 0.0))
        h_val = float(xs_hedges.get(t, 0.0))
        lower_w = (min_w + min(0.0, h_val)) - tol
        upper_w = ((mr_max_w if t in mr_active_set else base_max_w) + max(0.0, h_val)) + tol
        if val < lower_w or val > upper_w:
            return True

    for k in xs_keys:
        if abs(_safe_float(xs_weights.get(k, 0.0))) > xs_cap:
            return True

    net_long, net_short, gross = _net_and_gross(etf_weights, xs_weights)
    return (
        net_short > float(cfg.max_net_short) + tol
        or net_long > float(cfg.max_net_long) + tol
        or gross > float(cfg.max_gross) + tol
    )


def allocate_net_portfolio(
    sleeves: Sequence[SleeveOutput],
    cov_slow: pd.DataFrame,
    current_weights: dict[str, float],
    cfg: Optional[PathBConfig] = None,
    prev_mr_weights: Optional[dict[str, float]] = None,
    force_rebalance: bool = False,
    sync_xs_hedges: bool = False,
    allow_xs_rebalance: bool = True,
) -> tuple[dict[str, float], dict[str, float]]:
    """Net ETF sleeves + XS Equity, MR-protected vol/cap clamp, drift-tolerant deadband, fill BIL."""
    c = PathBConfig() if cfg is None else cfg
    etf_tickers = c.risk_tickers
    etf_set = set(etf_tickers)
    hedge_set = set(c.xs_hedge_tickers)
    zero_eps = 1e-12

    w_etf_dir: dict[str, float] = {t: 0.0 for t in etf_tickers}
    mr_weights: dict[str, float] = {t: 0.0 for t in etf_tickers}
    w_xs_stocks: dict[str, float] = {}
    xs_hedges: dict[str, float] = {t: 0.0 for t in c.xs_hedge_tickers}
    xs_ex_ante_vol = 0.0

    for sleeve in sleeves:
        is_mr = _is_mr_sleeve(sleeve)
        if _is_xs_sleeve(sleeve):
            xs_ex_ante_vol = max(
                xs_ex_ante_vol,
                _safe_float(sleeve.diagnostics.get("ex_ante_vol", 0.0)),
            )
            for k, raw_v in sleeve.weights.items():
                val = _safe_float(raw_v)
                if k in hedge_set:
                    xs_hedges[k] = xs_hedges.get(k, 0.0) + val
                elif k not in etf_set and k != c.cash_ticker and abs(val) > zero_eps:
                    w_xs_stocks[k] = w_xs_stocks.get(k, 0.0) + val
        else:
            for t in etf_tickers:
                val = _safe_float(sleeve.weights.get(t, 0.0))
                w_etf_dir[t] += val
                if is_mr:
                    mr_weights[t] += val

    xs_key_set: set[str] = set(w_xs_stocks.keys())
    for k, cur_v in current_weights.items():
        if k not in etf_set and k != c.cash_ticker and abs(_safe_float(cur_v)) > zero_eps:
            xs_key_set.add(k)
            w_xs_stocks.setdefault(k, 0.0)
    xs_keys = sorted(xs_key_set)

    mr_active_set: set[str] = {t for t in etf_tickers if abs(mr_weights[t]) > zero_eps}
    prev_mr_clean: dict[str, float] = (
        {t: _safe_float(prev_mr_weights.get(t, 0.0)) for t in etf_tickers}
        if prev_mr_weights is not None
        else {t: 0.0 for t in etf_tickers}
    )

    etf_dir_vol = portfolio_vol(w_etf_dir, cov_slow, etf_tickers, float(c.cov_min_diag))
    pre_scale_vol = math.sqrt(etf_dir_vol * etf_dir_vol + xs_ex_ante_vol * xs_ex_ante_vol)
    etf_vol_scale = 1.0
    xs_vol_scale = 1.0
    target_vol = float(c.portfolio_target_vol)
    if pre_scale_vol > target_vol and target_vol > 0.0:
        if xs_ex_ante_vol < target_vol and etf_dir_vol > 1e-12:
            etf_target_vol = math.sqrt(max(0.0, target_vol * target_vol - xs_ex_ante_vol * xs_ex_ante_vol))
            etf_vol_scale = min(1.0, etf_target_vol / etf_dir_vol)
        else:
            etf_vol_scale = target_vol / pre_scale_vol
            xs_vol_scale = etf_vol_scale

    w_etf_scaled = {
        t: w_etf_dir[t] * etf_vol_scale + xs_hedges.get(t, 0.0) * xs_vol_scale
        for t in etf_tickers
    }
    mr_protected = {t: max(0.0, mr_weights[t] * etf_vol_scale) for t in etf_tickers}
    w_xs_scaled = {k: w_xs_stocks[k] * xs_vol_scale for k in xs_keys}
    xs_hedges_scaled = {ht: hv * xs_vol_scale for ht, hv in xs_hedges.items()}

    w_etf_cap, w_xs_cap, xs_hedges_cap, step3_capped = _enforce_all_caps(
        w_etf_scaled,
        w_xs_scaled,
        etf_tickers,
        xs_keys,
        mr_active_set,
        xs_hedges_scaled,
        c,
        mr_protected_longs=mr_protected,
    )

    cur_etf = {t: _safe_float(current_weights.get(t, 0.0)) for t in etf_tickers}
    cur_xs = {k: _safe_float(current_weights.get(k, 0.0)) for k in xs_keys}
    drift_tol = float(c.cap_drift_tol)
    cur_breach = _has_cap_breach(
        cur_etf, cur_xs, etf_tickers, xs_keys, mr_active_set, xs_hedges_cap, c, tol=drift_tol
    )
    cur_nl, cur_ns, cur_g = _net_and_gross(cur_etf, cur_xs)
    nl_breach = cur_nl > float(c.max_net_long) + drift_tol
    ns_breach = cur_ns > float(c.max_net_short) + drift_tol
    g_breach = cur_g > float(c.max_gross) + drift_tol

    etf_band = float(c.band)
    xs_band = float(c.xs_stock_band)
    min_w = float(c.asset_min_weight)
    base_max_w = float(c.asset_max_weight)
    mr_max_w = float(c.mr_asset_max_weight)
    xs_cap = float(c.xs_max_stock_weight)

    w_etf_band: dict[str, float] = {}
    w_xs_band: dict[str, float] = {}
    band_bypass_count = 0
    band_held_count = 0

    for t in etf_tickers:
        target = w_etf_cap[t]
        cur = cur_etf[t]
        h_val = xs_hedges_cap.get(t, 0.0)
        lower_w = min_w + min(0.0, h_val)
        upper_w = (mr_max_w if t in mr_active_set else base_max_w) + max(0.0, h_val)
        mr_entry_exit = (abs(mr_weights[t]) > zero_eps) != (abs(prev_mr_clean[t]) > zero_eps)
        sign_change = (
            (abs(cur) <= zero_eps and abs(target) > zero_eps)
            or (abs(target) <= zero_eps and abs(cur) > zero_eps)
            or (cur > zero_eps and target < -zero_eps)
            or (cur < -zero_eps and target > zero_eps)
        )
        cur_asset_breach = cur < (lower_w - drift_tol) or cur > (upper_w + drift_tol)
        # Only bypass BAND on portfolio cap drift for positions that reduce the breaching side
        helps_breach = (
            (nl_breach and cur > zero_eps and target < cur)
            or (ns_breach and cur < -zero_eps and target > cur)
            or (g_breach and abs(target) < abs(cur))
        )
        xs_hedge_sync = sync_xs_hedges and (t in hedge_set)

        bypass = (
            force_rebalance
            or cur_asset_breach
            or helps_breach
            or mr_entry_exit
            or sign_change
            or xs_hedge_sync
        )
        if bypass or abs(target - cur) >= etf_band:
            w_etf_band[t] = target
            if abs(target - cur) < etf_band and bypass and abs(target - cur) > 0.0:
                band_bypass_count += 1
        else:
            w_etf_band[t] = cur
            band_held_count += 1

    for k in xs_keys:
        target = w_xs_cap[k]
        cur = cur_xs[k]
        sign_change = (
            (abs(cur) <= zero_eps and abs(target) > zero_eps)
            or (abs(target) <= zero_eps and abs(cur) > zero_eps)
            or (cur > zero_eps and target < -zero_eps)
            or (cur < -zero_eps and target > zero_eps)
        )
        if not allow_xs_rebalance:
            cur_stock_breach = abs(cur) > (xs_cap + 0.005)
            if sign_change or cur_stock_breach:
                w_xs_band[k] = target
                if abs(target - cur) < xs_band and abs(target - cur) > 0.0:
                    band_bypass_count += 1
            else:
                w_xs_band[k] = cur
                band_held_count += 1
        else:
            cur_stock_breach = abs(cur) > (xs_cap + 1e-9)
            bypass = force_rebalance or cur_stock_breach or sign_change
            if bypass or abs(target - cur) >= xs_band:
                w_xs_band[k] = target
                if abs(target - cur) < xs_band and bypass and abs(target - cur) > 0.0:
                    band_bypass_count += 1
            else:
                w_xs_band[k] = cur
                band_held_count += 1

    post_band_breach = _has_cap_breach(
        w_etf_band, w_xs_band, etf_tickers, xs_keys, mr_active_set, xs_hedges_cap, c, tol=drift_tol
    )
    hard_cap_breach = cur_breach or post_band_breach

    if post_band_breach or force_rebalance:
        post_xs_gross_cap = float(c.xs_max_gross) if allow_xs_rebalance else float(c.xs_max_gross) + 0.06
        final_etf, final_xs, final_xs_hedges, _ = _enforce_all_caps(
            w_etf_band,
            w_xs_band,
            etf_tickers,
            xs_keys,
            mr_active_set,
            xs_hedges_cap,
            c,
            xs_gross_cap_override=post_xs_gross_cap,
            mr_protected_longs=mr_protected,
        )
    else:
        final_etf, final_xs, final_xs_hedges = w_etf_band, w_xs_band, xs_hedges_cap

    final_net_long, final_net_short, final_gross = _net_and_gross(final_etf, final_xs)
    non_mr_etf = {
        t: (w_etf_dir[t] - mr_weights[t]) * etf_vol_scale + xs_hedges.get(t, 0.0) * xs_vol_scale
        for t in etf_tickers
    }
    non_mr_long, non_mr_short, _ = _net_and_gross(non_mr_etf, final_xs)
    w_bil = compute_bil_weight(non_mr_long, non_mr_short, c, total_risk_gross=final_gross)

    final_targets: dict[str, float] = {t: final_etf[t] for t in etf_tickers}
    for k in xs_keys:
        final_targets[k] = final_xs[k]
    final_targets[c.cash_ticker] = w_bil

    xs_gross_post = sum(abs(v) for v in final_xs.values()) + sum(abs(hv) for hv in final_xs_hedges.values())
    ex_ante_vol_post = math.sqrt(
        (etf_dir_vol * etf_vol_scale) ** 2 + (xs_ex_ante_vol * xs_vol_scale) ** 2
    )
    alloc_diag: dict[str, float] = {
        "gross": final_gross,
        "net_long": final_net_long,
        "net_short": final_net_short,
        "net_exposure": final_net_long - final_net_short,
        "xs_gross": xs_gross_post,
        "bil_weight": w_bil,
        "ex_ante_vol": ex_ante_vol_post,
        "pre_scale_vol": pre_scale_vol,
        "vol_scale": xs_vol_scale,
        "etf_vol_scale": etf_vol_scale,
        "hard_cap_breach": 1.0 if hard_cap_breach else 0.0,
        "step3_capped": 1.0 if step3_capped else 0.0,
        "band_bypass_count": float(band_bypass_count),
        "band_held_count": float(band_held_count),
    }

    return final_targets, alloc_diag