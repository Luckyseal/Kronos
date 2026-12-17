# Offline price-threshold replay

A research-only replay for daily OHLCV. Keep the official quote and policy systems separate. Never interpret sampled path fractions as calibrated probabilities, buy signals, or backup quotes.

From repository root, with Python 3.11+ and Kronos requirements installed, provide an ascending CSV of **completed** trading sessions with columns `date,open,high,low,close,volume`. Use consistent market-session and corporate-action conventions. Only completed daily bars are accepted by contract; the caller must exclude live, holiday, partial, and stale data.

```bash
python -m research.threshold_replay --bars bars.csv --threshold 50 --test-start 2026-10-01 --baseline-only --out baseline.json
python -m research.threshold_replay --bars bars.csv --threshold 50 --test-start 2026-10-01 --model-dir ./weights/small --tokenizer-dir ./weights/tokenizer --out model.json
```

Choose the price boundary, holdout start, lookback, forecast horizon, and false-positive budget **before** looking at holdout outcomes. Each method fits its own alert score threshold on calibration data only. Calibration examples whose outcome crosses into holdout are embargoed; the holdout never sets a threshold. Consecutive windows still overlap: alert-anchor counts are not independent episodes, trading signals, or estimates of investment returns.

The baseline scores distance to the threshold relative to historical volatility. Kronos submits one sample per batch item to preserve per-path lows rather than averaging paths before checking a touch. Use only local compatible safetensors checkpoints. Output is an immutable-by-default JSON receipt with configuration, data/checkpoint digests, split counts, both methods' false alarms, missed anchors and observed lead times. The baseline can be run without torch, model weights, internet, broker credentials or a market-data subscription. No notifications or deployment.

## Train a small scorer without fine-tuning Kronos

```bash
python -m research.fusion_replay --receipt model.json --calibration-start 2026-08-03 --test-start 2026-10-01 --out scorer.json
```

Fit regularized logistic scorers on the first partition, choose score thresholds on the second, and score the third once. Compare the raw distance/volatility baseline, the same baseline after fitting, and the fitted baseline plus path score. Both split boundaries exclude overlapping labels; an underpopulated stage reports insufficient evidence. Brier scores are research diagnostics, not validated market probabilities. Train each market separately with local exchange sessions and prices. Do not amend the split after looking at the outcome or promote this model from retrospective evidence.
