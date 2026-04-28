"""
FX Options Event Volatility Analyzer
=====================================
Compares overnight implied vol on scheduled event days (e.g. FOMC) against a
rolling baseline of N prior trading days, and benchmarks implied vs realized.

For each event:
  - Event-priced ON vol  = ATM ON vol quoted at the close BEFORE the event day
                            (this is the vol that prices the event session)
  - Baseline             = mean (and stdev) of ON vol over the prior N trading
                            days, ending the day before the event-priced quote
  - Premium              = event_vol - baseline_vol      (simple)
                            sqrt(event_vol^2 - baseline_vol^2)  (variance-additive)
  - Breakeven (1-sigma)  = vol/100 * sqrt(1/365) * spot
  - Realized move        = log return from pre-event close to event-day close
  - Rich/cheap ratio     = |realized| / breakeven   (>1 = vol was underpriced)

Requirements: pip install blpapi pandas numpy matplotlib openpyxl
Bloomberg Terminal must be running locally (default localhost:8194).
"""

from __future__ import annotations
import warnings
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Optional

import blpapi
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIGURATION  — edit this block
# =============================================================================

@dataclass
class Config:
    pair: str = "EURUSD"
    vol_tenors: List[str] = field(default_factory=lambda: ["ON", "1W", "1M"])

    # Replace with your event list. Defaults = recent FOMC decision dates.
    event_dates: List[date] = field(default_factory=lambda: [
        date(2023, 2, 1),  date(2023, 3, 22), date(2023, 5, 3),  date(2023, 6, 14),
        date(2023, 7, 26), date(2023, 9, 20), date(2023, 11, 1), date(2023, 12, 13),
        date(2024, 1, 31), date(2024, 3, 20), date(2024, 5, 1),  date(2024, 6, 12),
        date(2024, 7, 31), date(2024, 9, 18), date(2024, 11, 7), date(2024, 12, 18),
        date(2025, 1, 29), date(2025, 3, 19), date(2025, 5, 7),  date(2025, 6, 18),
        date(2025, 7, 30), date(2025, 9, 17), date(2025, 10, 29),date(2025, 12, 10),
    ])

    baseline_window: int = 20            # rolling N prior trading days
    realized_vol_window: int = 20
    realized_vol_method: str = "close_to_close"  # close_to_close | parkinson | garman_klass
    history_lookback_days: int = 90

    save_excel: bool = True
    show_charts: bool = True
    output_path: str = "fx_event_vol_analysis.xlsx"


# =============================================================================
# BLOOMBERG SESSION
# =============================================================================

class BloombergSession:
    def __init__(self, host: str = "localhost", port: int = 8194):
        self.host, self.port = host, port
        self.session: Optional[blpapi.Session] = None

    def __enter__(self):
        opts = blpapi.SessionOptions()
        opts.setServerHost(self.host); opts.setServerPort(self.port)
        self.session = blpapi.Session(opts)
        if not self.session.start():
            raise ConnectionError("Failed to start Bloomberg session.")
        if not self.session.openService("//blp/refdata"):
            raise ConnectionError("Failed to open //blp/refdata service.")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.session is not None:
            self.session.stop()

    def historical(self, tickers, fields, start, end) -> pd.DataFrame:
        svc = self.session.getService("//blp/refdata")
        req = svc.createRequest("HistoricalDataRequest")
        for t in tickers: req.append("securities", t)
        for f in fields:  req.append("fields", f)
        req.set("startDate", start.strftime("%Y%m%d"))
        req.set("endDate",   end.strftime("%Y%m%d"))
        req.set("periodicitySelection", "DAILY")
        req.set("nonTradingDayFillOption", "NON_TRADING_WEEKDAYS")
        req.set("nonTradingDayFillMethod", "PREVIOUS_VALUE")
        self.session.sendRequest(req)

        out = {t: {} for t in tickers}
        while True:
            ev = self.session.nextEvent(500)
            for msg in ev:
                if msg.messageType() != blpapi.Name("HistoricalDataResponse"): continue
                sd = msg.getElement("securityData")
                sec = sd.getElementAsString("security")
                fd = sd.getElement("fieldData")
                for i in range(fd.numValues()):
                    row = fd.getValueAsElement(i)
                    d = row.getElementAsDatetime("date")
                    d = date(d.year, d.month, d.day)
                    for f in fields:
                        if row.hasElement(f):
                            out[sec].setdefault(f, {})[d] = row.getElementAsFloat(f)
            if ev.eventType() == blpapi.Event.RESPONSE: break

        frames = []
        for t in tickers:
            for f in fields:
                if f in out[t]:
                    s = pd.Series(out[t][f], name=f"{t}|{f}")
                    s.index = pd.to_datetime(s.index)
                    frames.append(s)
        return pd.concat(frames, axis=1).sort_index() if frames else pd.DataFrame()


# =============================================================================
# TICKERS & VOL UTILS
# =============================================================================

def vol_ticker(pair, tenor): return f"{pair}V{tenor} BGN Curncy"
def spot_ticker(pair):       return f"{pair} BGN Curncy"

def realized_vol_ccc(spot, window):
    r = np.log(spot / spot.shift(1))
    return r.rolling(window).std() * np.sqrt(252) * 100

def realized_vol_parkinson(h, l, window):
    rs = (1.0 / (4.0 * np.log(2.0))) * (np.log(h / l) ** 2)
    return np.sqrt(rs.rolling(window).mean() * 252) * 100

def realized_vol_gk(o, h, l, c, window):
    rs = 0.5 * np.log(h / l)**2 - (2*np.log(2) - 1) * np.log(c / o)**2
    return np.sqrt(rs.rolling(window).mean() * 252) * 100


# =============================================================================
# EVENT ANALYSIS
# =============================================================================

def _prev_idx(idx, target):
    valid = idx[idx <= pd.Timestamp(target)]
    return valid[-1] if len(valid) else None


def analyze_event(event_date, on_vol, spot, realized_vol, baseline_window, other_vols=None):
    pre  = _prev_idx(on_vol.index, event_date - timedelta(days=1))
    post = _prev_idx(on_vol.index, event_date)
    if pre is None or post is None or pre == post: return None

    event_vol = float(on_vol.loc[pre])

    pre_pos = on_vol.index.get_loc(pre)
    if pre_pos < baseline_window: return None
    base = on_vol.iloc[pre_pos - baseline_window: pre_pos]
    baseline_vol, baseline_std = float(base.mean()), float(base.std())

    vol_premium = event_vol - baseline_vol
    vol_zscore  = vol_premium / baseline_std if baseline_std > 0 else np.nan

    var_excess = event_vol**2 - baseline_vol**2
    event_only_vol = np.sign(var_excess) * np.sqrt(abs(var_excess))

    spot_pre, spot_post = float(spot.loc[pre]), float(spot.loc[post])
    breakeven_pct  = event_vol * np.sqrt(1.0 / 365.0)        # % of spot
    breakeven_price = spot_pre * breakeven_pct / 100.0

    realized_pct = (spot_post / spot_pre - 1.0) * 100.0
    rich_cheap   = abs(realized_pct) / breakeven_pct if breakeven_pct > 0 else np.nan

    rv_pre = float(realized_vol.loc[pre]) if pre in realized_vol.index else np.nan
    iv_rv  = event_vol - rv_pre if not np.isnan(rv_pre) else np.nan

    out = {
        "event_date": event_date, "pre_close": pre.date(), "post_close": post.date(),
        "event_vol": event_vol, "baseline_vol": baseline_vol, "baseline_std": baseline_std,
        "vol_premium": vol_premium, "vol_zscore": vol_zscore,
        "event_only_vol": event_only_vol,
        "spot_pre": spot_pre, "spot_post": spot_post,
        "realized_pct": realized_pct, "abs_realized_pct": abs(realized_pct),
        "breakeven_pct": breakeven_pct, "breakeven_price": breakeven_price,
        "rich_cheap_ratio": rich_cheap,
        "realized_vol_pre": rv_pre, "iv_rv_spread": iv_rv,
    }
    if other_vols:
        for tenor, s in other_vols.items():
            if pre in s.index:
                out[f"vol_{tenor}_pre"] = float(s.loc[pre])
    return out


# =============================================================================
# RUNNER
# =============================================================================

def run_analysis(cfg: Config) -> Dict:
    earliest, latest = min(cfg.event_dates), max(cfg.event_dates)
    start = earliest - timedelta(days=cfg.history_lookback_days + cfg.baseline_window
                                      + cfg.realized_vol_window + 30)
    end = latest + timedelta(days=5)

    spot_tkr = spot_ticker(cfg.pair)
    vol_tkrs = {t: vol_ticker(cfg.pair, t) for t in cfg.vol_tenors}
    tickers = [spot_tkr] + list(vol_tkrs.values())

    fields = ["PX_LAST"]
    if cfg.realized_vol_method in ("parkinson", "garman_klass"):
        fields = ["PX_OPEN", "PX_HIGH", "PX_LOW", "PX_LAST"]

    print(f"Fetching {cfg.pair} data {start} -> {end}...")
    with BloombergSession() as bbg:
        df = bbg.historical(tickers, fields, start, end)
    if df.empty: raise RuntimeError("No data from Bloomberg. Check tickers/entitlements.")

    spot = df[f"{spot_tkr}|PX_LAST"].dropna()
    on_key = "ON" if "ON" in vol_tkrs else cfg.vol_tenors[0]
    on_vol = df[f"{vol_tkrs[on_key]}|PX_LAST"].dropna()
    other_vols = {t: df[f"{vol_tkrs[t]}|PX_LAST"].dropna()
                  for t in cfg.vol_tenors if t != on_key}

    if cfg.realized_vol_method == "parkinson":
        rv = realized_vol_parkinson(df[f"{spot_tkr}|PX_HIGH"], df[f"{spot_tkr}|PX_LOW"], cfg.realized_vol_window)
    elif cfg.realized_vol_method == "garman_klass":
        rv = realized_vol_gk(df[f"{spot_tkr}|PX_OPEN"], df[f"{spot_tkr}|PX_HIGH"],
                             df[f"{spot_tkr}|PX_LOW"],  df[f"{spot_tkr}|PX_LAST"], cfg.realized_vol_window)
    else:
        rv = realized_vol_ccc(spot, cfg.realized_vol_window)

    rows = [r for r in (analyze_event(ed, on_vol, spot, rv, cfg.baseline_window, other_vols)
                        for ed in cfg.event_dates) if r is not None]
    events_df = pd.DataFrame(rows)

    summary = pd.DataFrame({
        "metric": [
            "Avg event ON vol (%)", "Avg baseline ON vol (%)",
            "Avg vol premium (vol pts)", "Avg z-score vs baseline",
            "Avg event-only vol (variance decomp)",
            "Avg implied breakeven (%)", "Avg |realized| move (%)",
            "Avg rich/cheap ratio (|RV|/BE)",
            "% events where |realized| > breakeven",
            "Avg IV-RV spread (event vol - prior RV)",
        ],
        "value": [
            events_df["event_vol"].mean(), events_df["baseline_vol"].mean(),
            events_df["vol_premium"].mean(), events_df["vol_zscore"].mean(),
            events_df["event_only_vol"].mean(),
            events_df["breakeven_pct"].mean(), events_df["abs_realized_pct"].mean(),
            events_df["rich_cheap_ratio"].mean(),
            (events_df["rich_cheap_ratio"] > 1).mean() * 100,
            events_df["iv_rv_spread"].mean(),
        ],
    })

    return {"events": events_df, "summary": summary, "spot": spot,
            "on_vol": on_vol, "other_vols": other_vols, "realized_vol": rv, "config": cfg}


def make_charts(out):
    df, cfg = out["events"], out["config"]
    if df.empty: return
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"{cfg.pair} - Event Vol ({len(df)} events, baseline = {cfg.baseline_window}d)",
                 fontsize=13, fontweight="bold")
    x = pd.to_datetime(df["event_date"])

    ax[0,0].bar(x, df["baseline_vol"], width=12, alpha=0.45,
                label=f"Baseline ON vol ({cfg.baseline_window}d avg)")
    ax[0,0].plot(x, df["event_vol"], "ro-", label="Event-priced ON vol", markersize=5)
    ax[0,0].set(title="Event vs Baseline ON Implied Vol", ylabel="Vol (%)")
    ax[0,0].legend(fontsize=9); ax[0,0].grid(alpha=0.3)

    cz = ["#2ca02c" if z > 0 else "#d62728" for z in df["vol_zscore"]]
    ax[0,1].bar(x, df["vol_zscore"], color=cz, width=12)
    for lvl in (-1, 0, 1):
        ax[0,1].axhline(lvl, color="k" if lvl == 0 else "gray",
                        linestyle="-" if lvl == 0 else "--", linewidth=0.8)
    ax[0,1].set(title="Vol Premium Z-score", ylabel="sigma above baseline"); ax[0,1].grid(alpha=0.3)

    ax[1,0].bar(x - pd.Timedelta(days=3), df["breakeven_pct"], width=6, alpha=0.7,
                label="Implied breakeven (1 sigma)")
    ax[1,0].bar(x + pd.Timedelta(days=3), df["abs_realized_pct"], width=6, alpha=0.7,
                label="|Realized| move")
    ax[1,0].set(title="Implied Breakeven vs Realized Move", ylabel="% of spot")
    ax[1,0].legend(fontsize=9); ax[1,0].grid(alpha=0.3)

    cr = ["#d62728" if r > 1 else "#2ca02c" for r in df["rich_cheap_ratio"]]
    ax[1,1].bar(x, df["rich_cheap_ratio"], color=cr, width=12)
    ax[1,1].axhline(1, color="k", linestyle="--", linewidth=0.8)
    ax[1,1].set(title="Realized / Implied  (>1 means vol underpriced)", ylabel="Ratio")
    ax[1,1].grid(alpha=0.3)

    plt.tight_layout(); plt.show()


if __name__ == "__main__":
    cfg = Config()
    out = run_analysis(cfg)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

    print("\n=== SUMMARY ===");                  print(out["summary"].to_string(index=False))
    print(f"\n=== EVENT-BY-EVENT ({len(out['events'])} events) ===")
    print(out["events"].to_string(index=False))

    if cfg.save_excel:
        with pd.ExcelWriter(cfg.output_path, engine="openpyxl") as w:
            out["events"].to_excel(w, sheet_name="Events", index=False)
            out["summary"].to_excel(w, sheet_name="Summary", index=False)
            out["on_vol"].to_frame("on_vol").to_excel(w, sheet_name="ON_vol_history")
            out["spot"].to_frame("spot").to_excel(w, sheet_name="Spot_history")
        print(f"\nSaved -> {cfg.output_path}")
    if cfg.show_charts: make_charts(out)