from AlgorithmImports import *
from datetime import date, timedelta
import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from allocator import compute_bil_weight
from config import PathBConfig
from types_spec import FundamentalSnapshot, IntradayBar


def clean_opt_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def resolve_key(
    raw_col: Any,
    sym_to_key: dict[Any, str],
    symbols: dict[str, Any],
) -> Optional[str]:
    if raw_col in sym_to_key:
        return sym_to_key[raw_col]
    key_str = str(raw_col)
    if key_str in sym_to_key:
        return sym_to_key[key_str]
    head = key_str.split(" ")[0]
    return head if head in symbols else None


def extract_wide_df(
    hist_df: pd.DataFrame,
    col_name: str,
    target_keys: list[str],
    sym_to_key: dict[Any, str],
    symbols: dict[str, Any],
) -> pd.DataFrame:
    if (
        hist_df is None
        or hist_df.empty
        or col_name not in hist_df.columns
        or not isinstance(hist_df.index, pd.MultiIndex)
    ):
        return pd.DataFrame(columns=target_keys, dtype=float)

    wide = hist_df[col_name].unstack(level=0)
    rename_map: dict[Any, str] = {}
    for col in wide.columns:
        resolved = resolve_key(col, sym_to_key, symbols)
        if resolved is not None:
            rename_map[col] = resolved
    wide = wide.rename(columns=rename_map)
    wide = wide.loc[:, ~wide.columns.duplicated()]
    wide.index = pd.DatetimeIndex(pd.to_datetime(wide.index).normalize())
    return wide.groupby(level=0).last().reindex(columns=target_keys).sort_index()


def _merge_px_cache(cache: Optional[pd.DataFrame], new_df: pd.DataFrame) -> Optional[pd.DataFrame]:
    if cache is None:
        return new_df
    if new_df.empty:
        return cache
    return pd.concat([cache, new_df]).groupby(level=0).last().sort_index()


def _assert_no_lookahead(algo: Any, df: pd.DataFrame, today: date, label: str) -> None:
    if not df.empty and df.index.max().date() >= today:
        algo.lookahead_violations += 1
        raise ValueError(f"Zero-lookahead violation ({label}): {df.index.max().date()} >= {today}")


def select_xs_universe(
    fundamental: Any,
    etf_set: set[str],
    cfg: PathBConfig,
) -> tuple[list[Any], dict[str, FundamentalSnapshot]]:
    candidates: list[tuple[float, Any, FundamentalSnapshot]] = []
    min_px = float(cfg.xs_min_price)
    min_dv = float(cfg.xs_min_dollar_volume)
    min_mc = float(cfg.xs_min_market_cap)

    for f in fundamental:
        if not f.has_fundamental_data:
            continue
        sym = f.symbol
        if sym.value in etf_set:
            continue
        px, dv, mc = float(f.price), float(f.dollar_volume), float(f.market_cap)
        if not (
            math.isfinite(px)
            and math.isfinite(dv)
            and math.isfinite(mc)
            and px >= min_px
            and dv >= min_dv
            and mc >= min_mc
        ):
            continue

        ac = f.asset_classification
        if ac is None or int(ac.morningstar_sector_code) <= 0:
            continue

        op = f.operation_ratios
        vr = f.valuation_ratios
        roe = clean_opt_float(op.roe.value) if (op is not None and op.roe is not None) else None
        roa = clean_opt_float(op.roa.value) if (op is not None and op.roa is not None) else None
        ey = clean_opt_float(vr.earning_yield) if vr is not None else None
        if (roe is not None and roe <= 0.0) or (ey is not None and ey <= 0.0):
            continue
        if not any(v is not None and v > 0.0 for v in (roe, roa, ey)):
            continue

        gm = (
            clean_opt_float(op.gross_margin.value)
            if (op is not None and op.gross_margin is not None)
            else None
        )
        fcf = clean_opt_float(vr.fcf_yield) if vr is not None else None

        snap = FundamentalSnapshot(
            sector_code=int(ac.morningstar_sector_code),
            market_cap=mc,
            dollar_volume=dv,
            roe=roe,
            roa=roa,
            gross_margin=gm,
            earning_yield=ey,
            fcf_yield=fcf,
        )
        candidates.append((dv, sym, snap))

    candidates.sort(key=lambda item: item[0], reverse=True)
    top_n = candidates[: int(cfg.xs_universe_size)]
    return [sym for _, sym, _ in top_n], {str(sym.id): snap for _, sym, snap in top_n}


def update_etf_history(algo: Any, today: date) -> tuple[pd.DataFrame, dict[str, float]]:
    if algo.cfg.use_macro or algo.cfg.use_mr:
        etf_keys = list(algo.cfg.risk_tickers)
    else:
        etf_keys = list(dict.fromkeys([algo.cfg.benchmark] + list(algo.cfg.xs_hedge_tickers)))
    etf_syms = [algo.symbols[t] for t in etf_keys]
    lookback = timedelta(days=450) if algo.px_close_cache is None else timedelta(days=40)
    hist_daily = algo.history(
        etf_syms,
        lookback,
        Resolution.DAILY,
        data_normalization_mode=DataNormalizationMode.ADJUSTED,
    )
    new_close = extract_wide_df(hist_daily, "close", etf_keys, algo.sym_to_key, algo.symbols)
    mr_keys = list(algo.cfg.mr_tickers) if algo.cfg.use_mr else []
    new_high = (
        extract_wide_df(hist_daily, "high", mr_keys, algo.sym_to_key, algo.symbols)
        if mr_keys
        else pd.DataFrame(dtype=float)
    )

    algo.px_close_cache = _merge_px_cache(algo.px_close_cache, new_close)
    if mr_keys:
        algo.px_high_cache = _merge_px_cache(algo.px_high_cache, new_high)

    if algo.px_close_cache is None or algo.px_close_cache.empty:
        return pd.DataFrame(columns=etf_keys, dtype=float), {}

    today_ts = pd.Timestamp(today)
    algo.px_close_cache = algo.px_close_cache.loc[algo.px_close_cache.index < today_ts].tail(450)
    if algo.px_close_cache.empty:
        return pd.DataFrame(columns=etf_keys, dtype=float), {}
    _assert_no_lookahead(algo, algo.px_close_cache, today, "ETF")

    prev_highs: dict[str, float] = {}
    if mr_keys and algo.px_high_cache is not None and not algo.px_high_cache.empty:
        algo.px_high_cache = algo.px_high_cache.loc[algo.px_high_cache.index < today_ts].tail(60)
        for mr_t in mr_keys:
            if mr_t in algo.px_high_cache.columns:
                h_arr = algo.px_high_cache[mr_t].to_numpy(dtype=float, copy=False)
                valid_h = h_arr[np.isfinite(h_arr) & (h_arr > 0.0)]
                if len(valid_h) > 0:
                    prev_highs[mr_t] = float(valid_h[-1])
    return algo.px_close_cache.astype(float), prev_highs


def update_xs_history(algo: Any, today: date) -> pd.DataFrame:
    active_keys = sorted(k for k in algo.xs_fundamentals if k in algo.key_to_symbol)
    if not active_keys:
        return pd.DataFrame(dtype=float)

    need_full: list[str] = []
    need_inc: list[str] = []
    min_rows = int(algo.cfg.xs_min_history_days)
    for k in active_keys:
        if algo.xs_px_cache is None or k not in algo.xs_px_cache.columns:
            need_full.append(k)
        elif int(np.isfinite(algo.xs_px_cache[k].to_numpy(dtype=float, copy=False)).sum()) < min_rows:
            need_full.append(k)
        else:
            need_inc.append(k)

    frames: list[pd.DataFrame] = []
    if algo.xs_px_cache is not None and not algo.xs_px_cache.empty:
        keep_cols = [k for k in active_keys if k in algo.xs_px_cache.columns]
        if keep_cols:
            frames.append(algo.xs_px_cache[keep_cols])

    for keys_subset, days_lb in ((need_full, 400), (need_inc, 40)):
        if not keys_subset:
            continue
        hist = algo.history(
            [algo.key_to_symbol[k] for k in keys_subset],
            timedelta(days=days_lb),
            Resolution.DAILY,
            data_normalization_mode=DataNormalizationMode.ADJUSTED,
        )
        df_sub = extract_wide_df(hist, "close", keys_subset, algo.sym_to_key, algo.symbols)
        if not df_sub.empty:
            frames.append(df_sub)

    if not frames:
        return pd.DataFrame(columns=active_keys, dtype=float)

    merged = pd.concat(frames).groupby(level=0).last().sort_index()
    merged = merged.loc[merged.index < pd.Timestamp(today)].reindex(columns=active_keys).tail(320)
    algo.xs_px_cache = merged
    _assert_no_lookahead(algo, merged, today, "XS")
    return merged.astype(float)


def update_daily_attribution(algo: Any) -> None:
    if not algo.prev_prices or algo.prev_tpv <= 0.0:
        return
    macro_ret, mr_ret, xs_ret = 0.0, 0.0, 0.0
    keys = set(algo.prev_w_macro.keys()) | set(algo.prev_w_mr.keys()) | set(algo.prev_w_xs.keys())
    for key in keys:
        sym = algo.key_to_symbol.get(key)
        if sym is None or sym not in algo.securities:
            continue
        p_cur = float(algo.securities[sym].price)
        p_prev = float(algo.prev_prices.get(key, 0.0))
        div = float(algo.dividends_today.get(key, 0.0))
        if math.isfinite(p_cur) and math.isfinite(p_prev) and p_cur > 0.0 and p_prev > 0.0:
            r_i = ((p_cur + div) / p_prev) - 1.0
            if abs(r_i) < 0.80:
                macro_ret += float(algo.prev_w_macro.get(key, 0.0)) * r_i
                mr_ret += float(algo.prev_w_mr.get(key, 0.0)) * r_i
                xs_ret += float(algo.prev_w_xs.get(key, 0.0)) * r_i

    bil_sym = algo.symbols[algo.cfg.cash_ticker]
    bil_cur = float(algo.securities[bil_sym].price)
    bil_prev = float(algo.prev_prices.get(algo.cfg.cash_ticker, 0.0))
    if math.isfinite(bil_cur) and math.isfinite(bil_prev) and bil_cur > 0.0 and bil_prev > 0.0:
        algo.bil_cum_pnl += algo.prev_tpv * algo.prev_w_bil * ((bil_cur / bil_prev) - 1.0)

    algo.macro_cum_pnl += algo.prev_tpv * macro_ret
    algo.mr_cum_pnl += algo.prev_tpv * mr_ret
    algo.xs_cum_pnl += algo.prev_tpv * xs_ret
    algo.macro_daily_rets.append(macro_ret)
    algo.mr_daily_rets.append(mr_ret)
    algo.xs_daily_rets.append(xs_ret)


def build_today_mr_bars(
    algo: Any,
    today: date,
    intraday_date: Optional[date],
    intraday_ohlc: dict[str, list[float]],
) -> dict[str, IntradayBar]:
    today_bars: dict[str, IntradayBar] = {}
    if intraday_date != today:
        return today_bars
    for ticker in algo.cfg.mr_tickers:
        if ticker not in intraday_ohlc or not algo.is_market_open(algo.symbols[ticker]):
            continue
        o_px, h_px, l_px, c_px = (float(x) for x in intraday_ohlc[ticker])
        if (
            math.isfinite(o_px)
            and math.isfinite(h_px)
            and math.isfinite(l_px)
            and math.isfinite(c_px)
            and h_px >= l_px
            and c_px > 0.0
        ):
            today_bars[ticker] = IntradayBar(
                open_px=o_px, high_px=h_px, low_px=l_px, close_px=c_px
            )
    return today_bars


def apply_pretrade_short_gate(
    algo: Any,
    final_targets: dict[str, float],
    current_weights: dict[str, float],
    tpv: float,
) -> int:
    """Clamp any new or expanded shorts to total IB shortable capacity and fee cap."""
    short_adjusted = False
    cap_events = 0
    qty_buf = float(algo.cfg.shortable_qty_buffer)
    max_fee = float(algo.cfg.max_borrow_fee_rate)
    cap_map = getattr(algo, "short_cap_by_key", None)
    if cap_map is None:
        cap_map = {}
        algo.short_cap_by_key = cap_map

    for key, target_raw in list(final_targets.items()):
        if key == algo.cfg.cash_ticker:
            continue
        target = float(target_raw)
        cur_w = float(current_weights.get(key, 0.0))
        if target < 0.0 and target < cur_w:
            sym = algo.key_to_symbol.get(key)
            if sym is None or sym not in algo.securities:
                final_targets[key] = min(0.0, cur_w)
                short_adjusted = True
                continue
            sec = algo.securities[sym]
            provider = sec.shortable_provider
            fee_rate = float(provider.fee_rate(sym, algo.time))
            shortable_qty = provider.shortable_quantity(sym, algo.time)
            sec_price = float(sec.price)

            htb = (not math.isfinite(fee_rate)) or (fee_rate > max_fee)
            if htb or (not math.isfinite(sec_price)) or sec_price <= 0.0:
                final_targets[key] = 0.0 if htb else min(0.0, cur_w)
                short_adjusted = True
                cap_events += 1
                cap_map[key] = cap_map.get(key, 0) + 1
                continue

            if shortable_qty is not None:
                max_total_short = float(shortable_qty) * qty_buf
                total_req_shares = (abs(target) * tpv) / sec_price
                cur_short_shares = max(0.0, -float(algo.portfolio[sym].quantity))
                if max_total_short <= 0.0 or cur_short_shares >= max_total_short:
                    final_targets[key] = min(0.0, cur_w)
                    short_adjusted = True
                    cap_events += 1
                    cap_map[key] = cap_map.get(key, 0) + 1
                elif total_req_shares > max_total_short:
                    max_short_w = (max_total_short * sec_price) / tpv
                    final_targets[key] = -min(abs(target), max_short_w)
                    short_adjusted = True
                    cap_events += 1
                    cap_map[key] = cap_map.get(key, 0) + 1

    if short_adjusted:
        adj_net_long = sum(
            float(v)
            for k, v in final_targets.items()
            if k != algo.cfg.cash_ticker and float(v) > 0.0
        )
        adj_net_short = sum(
            -float(v)
            for k, v in final_targets.items()
            if k != algo.cfg.cash_ticker and float(v) < 0.0
        )
        final_targets[algo.cfg.cash_ticker] = compute_bil_weight(
            adj_net_long, adj_net_short, algo.cfg
        )
    return cap_events


def decompose_sleeve_weights(
    executed_weights: dict[str, float],
    w_macro_cache: dict[str, float],
    w_mr_cache: dict[str, float],
    w_xs_cache: dict[str, float],
    etf_set: set[str],
    etf_vol_scale: float,
    xs_vol_scale: float,
    cfg: PathBConfig,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    w_macro_out: dict[str, float] = {}
    w_mr_out: dict[str, float] = {}
    w_xs_out: dict[str, float] = {}
    hedge_set = set(cfg.xs_hedge_tickers)

    for key, w_exec in executed_weights.items():
        if key == cfg.cash_ticker or abs(w_exec) <= 1e-12:
            continue
        if key not in etf_set:
            w_xs_out[key] = float(w_exec)
            continue

        w_m = float(w_macro_cache.get(key, 0.0)) if cfg.use_macro else 0.0
        w_r = float(w_mr_cache.get(key, 0.0)) if cfg.use_mr else 0.0
        w_x = float(w_xs_cache.get(key, 0.0)) if (cfg.use_xs and key in hedge_set) else 0.0

        if (not cfg.use_macro) and (not cfg.use_mr):
            w_xs_out[key] = float(w_exec)
            continue

        xs_part = w_x * xs_vol_scale
        if abs(xs_part) > 1e-12:
            w_xs_out[key] = xs_part
        etf_rem = float(w_exec) - xs_part

        if (not cfg.use_macro) or (key not in cfg.macro_tickers):
            w_mr_out[key] = etf_rem
        elif (not cfg.use_mr) or abs(w_r) <= 1e-12:
            w_macro_out[key] = etf_rem
        else:
            w_sum = w_m + w_r
            if abs(w_sum) > 1e-6 and abs(etf_rem / w_sum) <= 3.0:
                ratio = etf_rem / w_sum
                w_macro_out[key] = w_m * ratio
                w_mr_out[key] = w_r * ratio
            else:
                w_m_s = min(cfg.asset_max_weight, max(cfg.asset_min_weight, w_m * etf_vol_scale))
                w_macro_out[key] = w_m_s
                w_mr_out[key] = etf_rem - w_m_s
    return w_macro_out, w_mr_out, w_xs_out


def trim_xs_hedge_for_exits(algo: Any) -> None:
    """Proportionally scale SPY/QQQ hedges when XS longs are removed mid-month."""
    if not algo.w_xs_cache:
        return
    prev_long = float(algo.xs_diag_cache.get("long_gross", 0.0))
    if prev_long <= 1e-9:
        return
    cur_long = sum(
        max(0.0, float(v))
        for k, v in algo.w_xs_cache.items()
        if k not in algo.xs_hedge_set
    )
    if cur_long >= prev_long - 1e-6:
        return
    ratio = max(0.0, cur_long / prev_long)
    for ht in algo.cfg.xs_hedge_tickers:
        if ht in algo.w_xs_cache:
            algo.w_xs_cache[ht] = float(algo.w_xs_cache[ht]) * ratio
    for diag_k in (
        "long_gross",
        "gross",
        "hedge_spy",
        "hedge_qqq",
        "port_beta",
        "tech_beta",
        "net_beta",
        "ex_ante_vol",
    ):
        if diag_k in algo.xs_diag_cache:
            algo.xs_diag_cache[diag_k] = float(algo.xs_diag_cache[diag_k]) * ratio
    algo.xs_diag_cache["active_longs"] = float(
        sum(
            1
            for k, v in algo.w_xs_cache.items()
            if k not in algo.xs_hedge_set and abs(float(v)) > 1e-12
        )
    )


def block_xs_key(algo: Any, key: str) -> bool:
    """Permanently block a halted/canceled XS security ID and trim its hedge."""
    algo.xs_blocked_keys.add(key)
    algo.xs_pending_exits.discard(key)
    algo.xs_fundamentals.pop(key, None)
    if key in algo.w_xs_cache:
        algo.w_xs_cache.pop(key, None)
        trim_xs_hedge_for_exits(algo)
        return True
    return False


def current_risk_and_xs_gross(algo: Any, tpv: float) -> tuple[float, float]:
    cash_sym = algo.symbols[algo.cfg.cash_ticker]
    gross_val = 0.0
    xs_stock_val = 0.0
    for kvp in algo.portfolio:
        h = kvp.value
        if h.invested and h.symbol != cash_sym:
            abs_hv = abs(float(h.holdings_value))
            gross_val += abs_hv
            if h.symbol.value not in algo.etf_set:
                xs_stock_val += abs_hv
    if tpv <= 0.0:
        return 0.0, 0.0
    xs_hedge_w = sum(abs(float(algo.w_xs_cache.get(ht, 0.0))) for ht in algo.cfg.xs_hedge_tickers)
    return gross_val / tpv, (xs_stock_val / tpv) + xs_hedge_w


def collect_current_weights(
    algo: Any,
    tpv: float,
    liquidated_now: set[str],
) -> dict[str, float]:
    current_weights: dict[str, float] = {
        t: float(algo.portfolio[sym].holdings_value) / tpv for t, sym in algo.symbols.items()
    }
    for key in set(algo.w_xs_cache.keys()) | algo.xs_active_keys:
        if key in algo.etf_set or key in liquidated_now:
            continue
        sym = algo.key_to_symbol.get(key)
        if sym is not None and sym in algo.portfolio:
            w_cur = float(algo.portfolio[sym].holdings_value) / tpv
            if abs(w_cur) > 1e-12 or key in algo.w_xs_cache:
                current_weights[key] = w_cur
    for kvp in algo.portfolio:
        h = kvp.value
        if h.invested and h.symbol.value not in algo.etf_set:
            k = str(h.symbol.id)
            if k in liquidated_now:
                continue
            algo.key_to_symbol[k] = h.symbol
            current_weights[k] = float(h.holdings_value) / tpv
    return current_weights


def execute_trade_plan(
    algo: Any,
    final_targets: dict[str, float],
    current_weights: dict[str, float],
    tpv: float,
    liquidated_now: set[str],
    drift_breach: bool,
    xs_drift_breach: bool,
) -> dict[str, float]:
    trade_plan: list[tuple[float, str, float, float]] = [
        (
            abs(float(tw)) - abs(float(current_weights.get(k, 0.0))),
            k,
            float(tw),
            float(current_weights.get(k, 0.0)),
        )
        for k, tw in final_targets.items()
        if k in algo.key_to_symbol
    ]
    trade_plan.sort(key=lambda item: (item[0], item[1]))
    executed_weights: dict[str, float] = dict(current_weights)
    small_acct = tpv < 100_000.0
    xs_min_trade = float(algo.cfg.xs_min_trade_weight)
    etf_min_trade = 0.035 if small_acct else 0.005
    bil_min_trade = float(algo.cfg.band) if small_acct else 0.005
    tight_min_diff = 0.015 if small_acct else 0.0015

    proj_gross = 0.0
    for _, key, target_w, cur_w in trade_plan:
        if key in liquidated_now:
            continue
        if key in algo.xs_blocked_keys:
            proj_gross += abs(cur_w)
            continue
        is_etf = key in algo.etf_set
        is_bil = key == algo.cfg.cash_ticker
        min_diff = bil_min_trade if is_bil else (etf_min_trade if is_etf else xs_min_trade)
        bil_exit_floor = 0.03 if small_acct else 0.001
        exit_floor = bil_exit_floor if is_bil else (0.001 if is_etf else 0.0005)
        is_full_exit = abs(target_w) <= 1e-6 and abs(cur_w) > exit_floor
        eff_w = target_w if (is_full_exit or abs(target_w - cur_w) >= min_diff) else cur_w
        proj_gross += abs(eff_w)
    tight_reductions = bool(drift_breach or proj_gross > (float(algo.cfg.leverage) - 0.10))

    for _, key, target_w, cur_w in trade_plan:
        if key in liquidated_now:
            executed_weights[key] = 0.0
            continue
        if key in algo.xs_blocked_keys:
            continue
        is_etf = key in algo.etf_set
        is_bil = key == algo.cfg.cash_ticker
        base_min = bil_min_trade if is_bil else (etf_min_trade if is_etf else xs_min_trade)
        is_reduction = abs(target_w) < abs(cur_w)
        use_tight = tight_reductions and is_reduction and (is_etf or xs_drift_breach)
        min_diff = tight_min_diff if use_tight else base_min
        bil_exit_floor = 0.001 if tight_reductions else (0.03 if small_acct else 0.001)
        exit_floor = bil_exit_floor if is_bil else (0.001 if is_etf else 0.0005)
        is_full_exit = abs(target_w) <= 1e-6 and abs(cur_w) > exit_floor
        if (not is_full_exit) and abs(target_w - cur_w) < min_diff:
            continue
        sym = algo.key_to_symbol[key]
        if sym not in algo.securities:
            continue
        sec = algo.securities[sym]
        sec_px = float(sec.price)
        if (not sec.is_tradable) or sec_px <= 0.0 or (not algo.is_market_open(sym)):
            continue

        add_gross_w = abs(target_w) - abs(cur_w)
        if add_gross_w > 1e-6:
            margin_rem = float(algo.portfolio.margin_remaining)
            usable_margin = max(0.0, margin_rem - 0.01 * tpv)
            max_add_w = (usable_margin * float(algo.cfg.leverage)) / tpv
            if add_gross_w > max_add_w:
                capped_abs = abs(cur_w) + max_add_w
                if capped_abs <= 1e-6:
                    continue
                target_w = math.copysign(capped_abs, target_w)
                if abs(target_w - cur_w) < min_diff:
                    continue

        if (not is_full_exit) and (abs(target_w - cur_w) * tpv < sec_px):
            continue

        if abs(target_w) <= 1e-6:
            algo.liquidate(sym)
        else:
            algo.set_holdings(sym, target_w)
        executed_weights[key] = target_w
    return executed_weights


def snapshot_post_state(algo: Any, fallback_tpv: float) -> None:
    tpv_post = float(algo.portfolio.total_portfolio_value)
    algo.prev_tpv = tpv_post if (tpv_post > 0.0 and math.isfinite(tpv_post)) else fallback_tpv
    prices: dict[str, float] = {t: float(algo.securities[sym].price) for t, sym in algo.symbols.items()}
    for key in algo.prev_w_xs:
        sym = algo.key_to_symbol.get(key)
        if sym is not None and sym in algo.securities:
            prices[key] = float(algo.securities[sym].price)
    algo.prev_prices = prices


def charge_margin_interest(algo: Any) -> None:
    tpv = float(algo.portfolio.total_portfolio_value)
    if tpv <= 0.0 or not math.isfinite(tpv):
        return
    long_val, risk_gross_val = 0.0, 0.0
    cash_sym = algo.symbols[algo.cfg.cash_ticker]
    for kvp in algo.portfolio:
        h = kvp.value
        if not h.invested:
            continue
        hv = float(h.holdings_value)
        if hv > 0.0:
            long_val += hv
        if h.symbol != cash_sym:
            risk_gross_val += abs(hv)

    realized_gross = risk_gross_val / tpv
    if math.isfinite(realized_gross):
        algo.max_realized_gross = max(algo.max_realized_gross, realized_gross)

    if algo.live_mode:
        return

    excess_long = max(0.0, long_val - tpv)
    if excess_long <= 0.0:
        return
    year = int(algo.time.year)
    rates = algo.cfg.tbill_rate_by_year
    tbill_rate = float(
        rates[year]
        if year in rates
        else rates[max(rates.keys()) if year > max(rates.keys()) else min(rates.keys())]
    )
    debit = excess_long * (tbill_rate + float(algo.cfg.margin_spread_rate)) / float(algo.cfg.trading_days_per_year)
    if math.isfinite(debit) and debit > 0.0:
        algo.portfolio.cash_book["USD"].add_amount(-debit)
        algo.margin_interest_paid += debit


def log_quarter_status(
    algo: Any,
    tpv: float,
    alloc_diag: dict[str, float],
    final_targets: dict[str, float],
) -> None:
    cur_q = (int(algo.time.year), (int(algo.time.month) - 1) // 3 + 1)
    if algo.last_logged_quarter == cur_q:
        return
    algo.last_logged_quarter = cur_q
    algo.log(
        f"Q{cur_q[1]} {cur_q[0]} | TPV={tpv:.0f} "
        f"G={float(alloc_diag.get('gross', 0.0)):.2f} "
        f"XSG={float(alloc_diag.get('xs_gross', 0.0)):.2f} "
        f"NL={float(alloc_diag.get('net_long', 0.0)):.2f} "
        f"NS={float(alloc_diag.get('net_short', 0.0)):.2f} "
        f"BIL={float(final_targets.get(algo.cfg.cash_ticker, 0.0)):.2f} "
        f"XSN={int(algo.xs_diag_cache.get('active_longs', 0))} "
        f"HSPY={float(algo.xs_diag_cache.get('hedge_spy', 0.0)):.2f} "
        f"HQQQ={float(algo.xs_diag_cache.get('hedge_qqq', 0.0)):.2f} "
        f"Ord={algo.total_orders}"
    )


def pair_corr(a: list[float], b: list[float]) -> str:
    if len(a) < 2 or len(a) != len(b):
        return "NA"
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    if float(np.std(aa)) <= 1e-12 or float(np.std(bb)) <= 1e-12:
        return "NA"
    c = float(np.corrcoef(aa, bb)[0, 1])
    return f"{c:.4f}" if math.isfinite(c) else "NA"


def log_end_summary(algo: Any) -> None:
    tpv = float(algo.portfolio.total_portfolio_value)
    total_ret = (tpv / float(algo.cfg.starting_cash)) - 1.0
    cap_map = getattr(algo, "short_cap_by_key", {})
    cap_str = (
        ",".join(f"{k}:{v}" for k, v in sorted(cap_map.items(), key=lambda item: (-item[1], item[0])))
        if cap_map
        else "none"
    )
    algo.log(
        f"END | TPV={tpv:.2f} Ret={total_ret:.4f} "
        f"MacroAttr=${algo.macro_cum_pnl:.0f} MRAttr=${algo.mr_cum_pnl:.0f} "
        f"XSAttr=${algo.xs_cum_pnl:.0f} BILAttr=${algo.bil_cum_pnl:.0f} "
        f"Rho(M,MR)={pair_corr(algo.macro_daily_rets, algo.mr_daily_rets)} "
        f"Rho(M,XS)={pair_corr(algo.macro_daily_rets, algo.xs_daily_rets)} "
        f"Rho(MR,XS)={pair_corr(algo.mr_daily_rets, algo.xs_daily_rets)} "
        f"MarginInt=${algo.margin_interest_paid:.2f}"
    )
    algo.log(
        f"INV | Orders={algo.total_orders} Invalid={algo.invalid_orders} Canceled={algo.canceled_orders} "
        f"MaxGross={algo.max_realized_gross:.4f} FastCuts={algo.fast_cuts} "
        f"LookaheadErr={algo.lookahead_violations} ShortCaps={algo.short_cap_events} "
        f"ShortCapMap={cap_str}"
    )