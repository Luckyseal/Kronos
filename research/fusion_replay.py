"""Fit a small alert scorer on a replay receipt, then validate it on later labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.threshold_replay import fit_cut, metrics


def label(row):
    return row["days_to_touch"] is not None


def split(rows, calibration_start, test_start):
    if calibration_start >= test_start:
        raise ValueError("Calibration must precede test")
    dates = [r["date"] for r in rows]
    if dates != sorted(set(dates)) or any(r["label_end"] <= r["date"] for r in rows):
        raise ValueError("Require ordered unique points with forward labels")
    train = [r for r in rows if r["label_end"] < calibration_start]
    tune = [r for r in rows if r["date"] >= calibration_start and r["label_end"] < test_start]
    test = [r for r in rows if r["date"] >= test_start]
    return train, tune, test


def fit(rows, features, ridge=1.0):
    x = np.array([[r[k] for k in features] for r in rows], dtype=float)
    y = np.array([label(r) for r in rows], dtype=float)
    if not len(y) or len(set(y)) != 2 or not np.isfinite(x).all():
        raise ValueError("Fit requires finite scores and both label classes")
    center, width = x.mean(axis=0), x.std(axis=0)
    width = np.where(width > 1e-10, width, 1.0)
    x = np.column_stack((np.ones(len(x)), np.clip((x-center)/width,-12,12)))
    w = np.zeros(x.shape[1])
    reg = np.diag([0.0]+[ridge]*len(features))
    def loss(q):
        z=x@q
        return np.logaddexp(0,z).sum()-y@z+0.5*q@reg@q
    for _ in range(50):
        p = sigmoid(x @ w)
        step = np.linalg.solve(x.T @ ((p*(1-p))[:,None]*x)+reg,x.T@(p-y)+reg@w)
        if np.linalg.norm(step) < 1e-8:
            break
        for t in range(20):
            candidate=w-step/(2**t)
            if loss(candidate)<=loss(w):
                w=candidate
                break
        else:
            raise ValueError("Scorer fit did not descend")
    return {"features":list(features),"center":center.tolist(),"scale":width.tolist(),"coef":w.tolist()}


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-35,35)))


def prob(state,row):
    x=np.array([row[k] for k in state["features"]],dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite score")
    z=np.clip((x-state["center"])/state["scale"],-12,12)
    return float(sigmoid(np.r_[1,z] @ state["coef"]))


def run(rows, calibration_start, test_start, max_fpr, min_per_label=4):
    chunks=split(rows,calibration_start,test_start)
    counts=[{"n":len(q),"positives":sum(map(label,q))} for q in chunks]
    out={"partitions":dict(zip(["train","calibration","test"],counts)),
         "embargoed":len(rows)-sum(map(len,chunks)),
         "status":"INSUFFICIENT_EVIDENCE","max_fpr":max_fpr,
         "calibration_start":calibration_start,"test_start":test_start,
         "handling":"RESEARCH_ONLY"}
    if any(min(c["positives"],c["n"]-c["positives"]) < min_per_label for c in counts):
        return out
    train,tune,test=chunks
    if any("kronos" not in r for r in rows):
        raise ValueError("A Kronos replay receipt is required")
    for name, features in [("raw_baseline",None),("trained_baseline",["baseline"]),
                           ("trained_fusion",["baseline","kronos"])]:
        state=None if features is None else fit(train,features)
        def scored(seq):
            return [{**r,"score":r["baseline"] if state is None else prob(state,r)} for r in seq]
        c,t=scored(tune),scored(test)
        cut=fit_cut(c,"score",max_fpr)
        out[name]={"params":state,"cut":cut,"calibration":metrics(c,"score",cut),
                   "test":metrics(t,"score",cut),
                   "test_brier":None if state is None else float(np.mean(
                       [(r["score"]-label(r))**2 for r in t]))}
    out["status"]="TEST_SCORED_NO_AUTOMATIC_PROMOTION"
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--calibration-start",required=True)
    p.add_argument("--test-start",required=True)
    p.add_argument("--max-fpr",type=float,default=.15)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not 0 <= a.max_fpr < 1:
        p.error("max-fpr must be in [0, 1)")
    if a.out.resolve()==a.receipt.resolve():
        p.error("out cannot overwrite receipt")
    raw=a.receipt.read_bytes()
    dates=[pd.Timestamp(v).date().isoformat() for v in (a.calibration_start,a.test_start)]
    summary=run(json.loads(raw)["cases"],*dates,a.max_fpr)
    summary["receipt_sha256"]=hashlib.sha256(raw).hexdigest()
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
