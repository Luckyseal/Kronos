"""Calendar-pinned research replay. Schedule CSV: date,known_at (local date;
known_at must be strictly before the anchor). Provide point-in-time schedules
with no retroactive rewrites; this tool cannot certify their provenance."""
import bisect
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.threshold_replay import OHLCV, compare, read_bars


def load_schedule(path):
    f = pd.read_csv(path, dtype=str)
    rows = [(date.fromisoformat(d), date.fromisoformat(k))
            for d, k in f[["date", "known_at"]].itertuples(index=False, name=None)]
    dates = [d for d, _ in rows]
    if not dates or dates != sorted(set(dates)) or any(k >= d for d, k in rows):
        raise ValueError("Schedule must be nonempty, unique, ascending and known before session")
    return rows


def run_cases(bars, schedule, level, lookback, horizon, path_fn=None):
    dates = [d for d, _ in schedule]
    b = bars.set_index(bars.date.dt.date)
    if not set(b.index) <= set(dates):
        raise ValueError("Bars outside schedule; check coverage and exchange")
    scored, exclusions = [], []
    for anchor in b.index:
        end = bisect.bisect_right(dates, anchor)
        history_days = dates[max(0, end-lookback):end]
        future_days = dates[end:end+horizon]
        rec = {"date": anchor.isoformat()}
        if float(b.loc[anchor, "close"]) <= level:
            continue
        if len(history_days) < lookback or any(d not in b.index for d in history_days):
            exclusions.append(rec | {"reason":"INCOMPLETE_HISTORY"})
            continue
        if len(future_days) < horizon or any(k >= anchor for _, k in schedule[end:end+horizon]):
            exclusions.append(rec | {"reason":"NO_ASOF_SCHEDULE"})
            continue
        history = b.loc[history_days].reset_index(drop=True)
        rec |= {"label_end":future_days[-1].isoformat(),
                "forecast_dates":[d.isoformat() for d in future_days]}
        close = float(history.close.iloc[-1])
        vol = max(float(np.diff(np.log(history.close.to_numpy())).std(ddof=1)), 1e-6)
        rec["baseline"] = -np.log(close/level) / vol
        if path_fn is not None:
            x, y = history.date, pd.Series(pd.to_datetime(future_days))
            lows = np.asarray(path_fn(history[OHLCV], x, y), dtype=float)
            if lows.ndim != 2 or not lows.shape[0] or lows.shape[1] != horizon or not np.isfinite(lows).all():
                raise ValueError("Expected finite [paths, horizon] forecast lows")
            rec["kronos"] = float((lows.min(axis=1) <= level).mean())
        missing = [d.isoformat() for d in future_days if d not in b.index]
        if missing:
            exclusions.append(rec | {"reason":"INCOMPLETE_OUTCOME","missing_dates":missing})
            continue
        hit = np.flatnonzero(b.loc[future_days, "low"].to_numpy() <= level)
        scored.append(rec | {"days_to_touch": int(hit[0]+1) if hit.size else None})
    return scored, exclusions


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bars", type=Path, required=True)
    p.add_argument("--schedule", type=Path, required=True)
    p.add_argument("--level", type=float, required=True)
    p.add_argument("--test-start", type=date.fromisoformat, required=True)
    p.add_argument("--lookback", type=int, default=20)
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--max-fpr", type=float, default=.15)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not (np.isfinite(a.level) and a.level > 0 and 3 <= a.lookback <= 512
            and 1 <= a.horizon <= 30 and 0 <= a.max_fpr < 1):
        p.error("Invalid parameters")
    scored, exclusions = run_cases(read_bars(a.bars), load_schedule(a.schedule),
                                    a.level, a.lookback, a.horizon)
    result = dict(method="CALENDAR_PINNED_BASELINE_ONLY",scored=scored,excluded=exclusions,
                  input_sha256={k:hashlib.sha256(getattr(a,k).read_bytes()).hexdigest()
                                for k in ("bars","schedule")},
                  evaluation=compare(scored,a.test_start.isoformat(),a.max_fpr))
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
