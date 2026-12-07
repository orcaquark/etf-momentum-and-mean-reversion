from AlgorithmImports import *
import math
from typing import Optional
import numpy as np
import pandas as pd

from config import PathBConfig
from types_spec import IntradayBar, SleeveOutput


def _clean_close_series(px_daily: pd.DataFrame, sym: str) -> pd.Series:
    """Return a clean float Series of T-1 adjusted daily closes for ``sym``."""
    if px_daily is None or px_daily.empty or sym not in px_daily.columns:
        return pd.Series(dtype=float)
    series = px_daily[sym].astype(float)
    return series.iloc[np.isfinite(series.to_numpy(dtype=float))]


def _is_valid_bar(bar: Optional[IntradayBar]) -> bool:
    """Validate that an intraday snapshot bar exists with finite, coherent prices."""
    if bar is None:
        return False
    high_px, low_px, close_px = float(bar.high_px), float(bar.low_px), float(bar.close_px)
    return (
        math.isfinite(high_px)
        and math.isfinite(low_px)
        and math.isfinite(close_px)
        and high_px >= low_px
        and close_px > 0.0
    )


def compute_ibs(
    high_px: float,
    low_px: float,
    close_px: float,
    range_floor: float,
) -> float:
    """Compute Internal Bar Strength: (close - low) / max(high - low, range_floor)."""
    bar_range = max(float(high_px) - float(low_px), float(range_floor))
    return (float(close_px) - float(low_px)) / bar_range


def compute_wilder_rsi(closes: pd.Series, period: int) -> Optional[float]:
    """Compute Wilder RSI over ``closes`` using SMA seeding over the first ``period`` diffs."""
    if period < 1 or len(closes) < period + 1:
        return None

    diffs = np.diff(closes.to_numpy(dtype=float))
    if len(diffs) < period:
        return None

    gains = np.where(diffs > 0.0, diffs, 0.0)
    losses = np.where(diffs < 0.0, -diffs, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))

    period_f = float(period)
    decay_f = float(period - 1)
    for idx in range(period, len(diffs)):
        avg_gain = (decay_f * avg_gain + float(gains[idx])) / period_f
        avg_loss = (decay_f * avg_loss + float(losses[idx])) / period_f

    if avg_loss == 0.0 and avg_gain == 0.0:
        return 50.0
    if avg_loss == 0.0:
        return 100.0
    if avg_gain == 0.0:
        return 0.0

    rel_strength = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rel_strength))


def compute_sma_latest(closes: pd.Series, period: int) -> Optional[float]:
    """Compute simple moving average of the trailing ``period`` closes."""
    if period < 1 or len(closes) < period:
        return None
    return float(np.mean(closes.iloc[-period:].to_numpy(dtype=float)))


def compute_annualized_vol(
    closes: pd.Series,
    lookback: int,
    trading_days_per_year: int,
    vol_floor: float,
    fallback_vol: float,
) -> float:
    """Compute trailing ``lookback``-day annualized return volatility from T-1 closes."""
    if len(closes) < 3:
        return float(fallback_vol)
    rets = closes.pct_change().dropna()
    if len(rets) < 2:
        return float(fallback_vol)
    daily_std = float(np.std(rets.iloc[-lookback:].to_numpy(dtype=float), ddof=1))
    if not math.isfinite(daily_std):
        return float(fallback_vol)
    return max(daily_std * math.sqrt(float(trading_days_per_year)), float(vol_floor))


def generate_mr_sleeve(
    px_daily: pd.DataFrame,
    today_bars: dict[str, IntradayBar],
    eq_vol_ratio: float,
    state_days: dict[str, int],
    cfg: PathBConfig,
    prev_highs: Optional[dict[str, float]] = None,
) -> tuple[SleeveOutput, dict[str, int]]:
    """Generate long-only short-horizon mean-reversion target weights (Equity + TLT/IAU)."""
    new_state_days: dict[str, int] = {k: int(v) for k, v in state_days.items()}
    eq_vr = float(eq_vol_ratio)
    eq_vr_valid = math.isfinite(eq_vr)
    non_eq_set = set(getattr(cfg, "mr_non_equity_tickers", ()))

    spy_sym = cfg.benchmark
    spy_bar = today_bars.get(spy_sym)
    spy_closes_t1 = _clean_close_series(px_daily, spy_sym)
    spy_sma200: Optional[float] = None
    eq_regime_ok = False

    if _is_valid_bar(spy_bar) and spy_bar is not None:
        spy_close_1550 = float(spy_bar.close_px)
        spy_combined = pd.concat(
            [spy_closes_t1, pd.Series([spy_close_1550], dtype=float)],
            ignore_index=True,
        )
        spy_sma200 = compute_sma_latest(spy_combined, cfg.spy_sma_period)
        if (
            spy_sma200 is not None
            and math.isfinite(spy_sma200)
            and eq_vr_valid
            and spy_close_1550 > spy_sma200
            and eq_vr <= float(cfg.entry_vol_ratio_max)
        ):
            eq_regime_ok = True

    active_tickers: list[str] = []
    closes_by_sym: dict[str, pd.Series] = {}
    diagnostics: dict[str, float] = {
        "regime_ok": 1.0 if eq_regime_ok else 0.0,
        "eq_vol_ratio": eq_vr if eq_vr_valid else 0.0,
    }
    if spy_sma200 is not None:
        diagnostics["spy_sma200"] = float(spy_sma200)

    for sym in cfg.mr_tickers:
        prev_hold = int(state_days.get(sym, 0))
        bar = today_bars.get(sym)
        sym_closes_t1 = _clean_close_series(px_daily, sym)
        closes_by_sym[sym] = sym_closes_t1
        is_non_eq = sym in non_eq_set

        if not _is_valid_bar(bar) or bar is None:
            if prev_hold > 0:
                new_state_days[sym] = prev_hold
                active_tickers.append(sym)
            else:
                new_state_days[sym] = 0
            continue

        high_px, low_px, close_1550 = float(bar.high_px), float(bar.low_px), float(bar.close_px)
        ibs_val = compute_ibs(high_px, low_px, close_1550, cfg.ibs_range_floor)
        combined_closes = pd.concat(
            [sym_closes_t1, pd.Series([close_1550], dtype=float)],
            ignore_index=True,
        )
        rsi2_val = compute_wilder_rsi(combined_closes, cfg.rsi2_period)

        diagnostics[f"{sym}_ibs"] = ibs_val
        if rsi2_val is not None:
            diagnostics[f"{sym}_rsi2"] = float(rsi2_val)

        prev_high: Optional[float] = None
        if prev_highs is not None and sym in prev_highs:
            cand_high = float(prev_highs[sym])
            if math.isfinite(cand_high) and cand_high > 0.0:
                prev_high = cand_high
        if prev_high is None and len(sym_closes_t1) > 0:
            cand_close = float(sym_closes_t1.to_numpy(dtype=float)[-1])
            if math.isfinite(cand_close) and cand_close > 0.0:
                prev_high = cand_close

        if prev_hold > 0:
            vol_exit = (not is_non_eq) and eq_vr_valid and eq_vr > float(cfg.exit_vol_ratio_max)
            should_exit = (
                (prev_high is not None and close_1550 > prev_high)
                or ibs_val > float(cfg.ibs_exit)
                or prev_hold >= int(cfg.max_hold_days)
                or vol_exit
            )
            if should_exit:
                new_state_days[sym] = 0
            else:
                new_state_days[sym] = prev_hold + 1
                active_tickers.append(sym)
        else:
            if is_non_eq:
                own_sma = compute_sma_latest(combined_closes, cfg.spy_sma_period)
                sym_regime_ok = own_sma is not None and math.isfinite(own_sma) and close_1550 > own_sma
            else:
                sym_regime_ok = eq_regime_ok

            entry_signal = (
                sym_regime_ok
                and rsi2_val is not None
                and ibs_val < float(cfg.ibs_entry)
                and rsi2_val < float(cfg.rsi2_entry)
            )
            new_state_days[sym] = 1 if entry_signal else 0
            if entry_signal:
                active_tickers.append(sym)

    weights: dict[str, float] = {sym: 0.0 for sym in cfg.mr_tickers}
    n_active = len(active_tickers)
    gross_scale = 1.0

    if n_active > 0:
        per_slot_target_vol = float(cfg.mr_target_vol) / float(n_active)
        for sym in active_tickers:
            vol_i = compute_annualized_vol(
                closes_by_sym[sym],
                cfg.mr_vol_lookback,
                cfg.trading_days_per_year,
                cfg.vol_floor,
                fallback_vol=float(cfg.mr_target_vol),
            )
            raw_w = per_slot_target_vol / max(vol_i, float(cfg.vol_floor))
            weights[sym] = min(raw_w, float(cfg.mr_max_ticker_weight))

        raw_gross = sum(abs(w) for w in weights.values())
        if raw_gross > float(cfg.mr_max_gross) and raw_gross > 0.0:
            gross_scale = float(cfg.mr_max_gross) / raw_gross
            for sym in active_tickers:
                weights[sym] *= gross_scale

    diagnostics["gross"] = sum(abs(w) for w in weights.values())
    diagnostics["scale"] = gross_scale
    diagnostics["active_n"] = float(n_active)

    return SleeveOutput(
        name="mr",
        weights=weights,
        target_vol=float(cfg.mr_target_vol),
        diagnostics=diagnostics,
    ), new_state_days