"""Offline threshold-touch research. No quotes, orders, accounts, or alerts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]


def read_bars(path):
    raw = pd.read_csv(path, dtype={"date": str})
    bars = raw[["date", *OHLCV]].copy()
    if not bars.date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(False).all():
        raise ValueError("date must be YYYY-MM-DD")
    bars["date"] = pd.to_datetime(bars.date, format="%Y-%m-%d", errors="raise")
    if not bars.date.is_monotonic_increasing or bars.date.duplicated().any() or bars.empty:
        raise ValueError("Use unique ascending completed trading sessions")
    bars[OHLCV] = bars[OHLCV].apply(pd.to_numeric)
    if not np.isfinite(bars[OHLCV].to_numpy()).all():
        raise ValueError("OHLCV contains non-finite values")
    if (bars[OHLCV[:-1]] <= 0).any().any() or (bars["volume"] < 0).any():
        raise ValueError("Prices must be positive and volume nonnegative")
    if (bars.high < bars[["open","low","close"]].max(axis=1)).any() or (
        bars.low > bars[["open","high","close"]].min(axis=1)).any():
        raise ValueError("Invalid OHLC range")
    return bars


def cases_from(bars, level, lookback, horizon, path_fn=None):
    cases = []
    for i in range(lookback - 1, len(bars) - horizon):
        history = bars.iloc[i + 1 - lookback:i + 1]
        close = float(history.close.iloc[-1])
        if close <= level:
            continue
        future = bars.iloc[i + 1:i + 1 + horizon]
        x = history.date.reset_index(drop=True)
        # Only the known session dates are passed to the model, never future prices.
        y = future.date.reset_index(drop=True)
        sd = max(float(np.diff(np.log(history.close.to_numpy())).std(ddof=1)), 1e-6)
        item = {"date": str(x.iloc[-1].date()), "label_end": str(y.iloc[-1].date()),
                "baseline": -math.log(close / level) / sd}
        if path_fn is not None:
            lows = np.asarray(path_fn(history[OHLCV].reset_index(drop=True), x, y), dtype=float)
            if lows.ndim != 2 or lows.shape[1] != horizon or not lows.shape[0] or not np.isfinite(lows).all():
                raise ValueError("Expected finite [paths, horizon] forecast lows")
            item.update(kronos=float((lows.min(axis=1) <= level).mean()),
                        mean_path_touch=bool(lows.mean(axis=0).min() <= level))
        hit = np.flatnonzero(future.low.to_numpy() <= level)
        item["days_to_touch"] = int(hit[0] + 1) if hit.size else None
        cases.append(item)
    return cases


def metrics(rows, key, cut):
    chosen = [r for r in rows if cut is not None and r[key] >= cut]
    leads = [r["days_to_touch"] for r in chosen if r["days_to_touch"] is not None]
    positives = sum(r["days_to_touch"] is not None for r in rows)
    return {"anchors": len(rows), "positives": positives, "tp": len(leads),
            "fp": len(chosen) - len(leads), "misses": positives - len(leads),
            "median_days_lead": float(np.median(leads)) if leads else None}


def fit_cut(rows, key, max_fpr):
    positives = sum(r["days_to_touch"] is not None for r in rows)
    negatives = len(rows) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Calibration must contain both touches and non-touches")
    limit = math.floor(negatives * max_fpr)
    options = [(0, 0, math.inf)]
    for cut in {r[key] for r in rows}:
        m = metrics(rows,key,cut)
        if m["fp"] <= limit:
            options.append((m["tp"], -m["fp"], cut))
    cut = max(options)[2]
    return cut if math.isfinite(cut) else None


def compare(cases, test_start, max_fpr):
    train = [r for r in cases if r["label_end"] < test_start]
    test = [r for r in cases if r["date"] >= test_start]
    out = {"calibration_n": len(train), "holdout_n": len(test),
           "embargoed_n": len(cases) - len(train) - len(test),
           "test_start": test_start, "max_calibration_fpr": max_fpr,
           "handling": "RESEARCH_ONLY"}
    if not train or not test or len({r["days_to_touch"] is None for r in train}) != 2:
        return {**out, "status": "INSUFFICIENT_EVIDENCE"}
    for key in ["baseline","kronos"]:
        if any(key not in r for r in cases):
            continue
        cut = fit_cut(train,key,max_fpr)
        out[key] = {"cut":cut, "calibration":metrics(train,key,cut), "holdout":metrics(test,key,cut)}
    if not out["baseline"]["holdout"]["positives"] or (
        out["baseline"]["holdout"]["positives"] == len(test)):
        out["status"] = "INSUFFICIENT_EVIDENCE"
    else:
        out["status"] = "BASELINE_ONLY" if "kronos" not in out else "HOLDOUT_SCORED"
    return out


def make_paths(model_dir, tokenizer_dir, samples, seed):
    import torch
    from model import Kronos, KronosPredictor, KronosTokenizer
    torch.set_num_threads(2)
    tokenizer = KronosTokenizer.from_pretrained(str(tokenizer_dir)).eval()
    model = Kronos.from_pretrained(str(model_dir)).eval()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)
    def paths(df, x, y):
        nonce = int(x.iloc[-1].strftime("%Y%m%d"))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + nonce)
            forecasts = predictor.predict_batch([df]*samples, [x]*samples, [y]*samples,
                                                len(y), sample_count=1, verbose=False)
        return [f.low.to_numpy() for f in forecasts]
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bars", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--test-start", required=True)
    p.add_argument("--lookback", type=int, default=20)
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--max-fpr", type=float, default=0.15)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--tokenizer-dir", type=Path)
    p.add_argument("--baseline-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not (math.isfinite(a.threshold) and a.threshold > 0 and 3 <= a.lookback <= 512
            and 1 <= a.horizon <= 30 and 0 <= a.max_fpr < 1 and 2 <= a.samples <= 64):
        p.error("invalid threshold, lookback, horizon, max-fpr or sample count")
    test_start = pd.Timestamp(a.test_start).date().isoformat()
    bars = read_bars(a.bars)
    if a.out.resolve() == a.bars.resolve():
        p.error("output must not overwrite input")
    metadata = {}
    if not a.baseline_only:
        for name, d in [("model",a.model_dir), ("tokenizer",a.tokenizer_dir)]:
            if not d or not (d/"model.safetensors").is_file() or not (d/"config.json").is_file():
                p.error("supply both local safetensors checkpoints or use --baseline-only")
            metadata[name] = {}
            for file in ("model.safetensors","config.json"):
                with (d/file).open("rb") as f:
                    metadata[name][file] = hashlib.file_digest(f,"sha256").hexdigest()
    paths = None if a.baseline_only else make_paths(a.model_dir,a.tokenizer_dir,a.samples,a.seed)
    cases = cases_from(bars,a.threshold,a.lookback,a.horizon,paths)
    out = {"settings":{"threshold":a.threshold,"lookback":a.lookback,"horizon":a.horizon,
                       "samples":None if a.baseline_only else a.samples,"seed":a.seed},
           "input_sha256":hashlib.sha256(a.bars.read_bytes()).hexdigest(),"weights_sha256":metadata,
           "bars":len(bars), "latest":str(bars.date.iloc[-1].date()),
           "evaluation":compare(cases,test_start,a.max_fpr),"cases":cases}
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
