import numpy as np
import pandas as pd
import pytest
from research.threshold_replay import cases_from, compare, read_bars


def bars():
    return pd.DataFrame({
        "date":pd.bdate_range("2026-01-05",periods=7),
        "open":[101]*7,"high":[103]*7,"low":[101,101,101,99,101,101,101],
        "close":[102]*7,"volume":[100]*7,
    })


def test_replay_does_not_average_away_touches():
    b=bars()
    def fake(history,x,y):
        assert list(history.columns) == ["open","high","low","close","volume"]
        assert x.iloc[-1] < y.iloc[0]
        assert len(history)==3
        return [[98,101],[104,101]]
    rows=cases_from(b,100,3,2,fake)
    assert rows[0]["kronos"]==0.5
    assert not rows[0]["mean_path_touch"]
    assert rows[0]["days_to_touch"]==1


def test_rejects_bad_model_output():
    with pytest.raises(ValueError,match="finite"):
        cases_from(bars(),100,3,2,lambda *args: [[np.nan,100]])


def row(date,end,score,touch):
    return {"date":date,"label_end":end,"baseline":score,"kronos":score,"days_to_touch":touch}


def test_threshold_is_frozen_and_boundary_labels_embargoed():
    rows=[row("2026-01-01","2026-01-02",0.8,1),row("2026-01-02","2026-01-03",0.1,None),
          row("2026-01-03","2026-01-05",0.99,1),row("2026-01-05","2026-01-06",0.9,None),
          row("2026-01-06","2026-01-07",0.7,1)]
    r=compare(rows,"2026-01-05",0)
    assert r["embargoed_n"]==1 and r["calibration_n"]==2 and r["holdout_n"]==2
    assert r["kronos"]["cut"]==0.8
    assert (r["kronos"]["holdout"]["tp"],r["kronos"]["holdout"]["fp"])==(0,1)
    rows[-1]["baseline"]=200
    assert compare(rows,"2026-01-05",0)["baseline"]["cut"]==0.8


def test_missing_calibration_labels_is_not_no_signal():
    rows=[row("2026-01-01","2026-01-02",0.1,None),row("2026-01-05","2026-01-06",0.8,1)]
    assert compare(rows,"2026-01-05",0.1)["status"]=="INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize("defect",["dupe","negative","bad-range"])
def test_csv_guards(tmp_path,defect):
    b=bars()
    if defect=="dupe": b.loc[1,"date"]=b.loc[0,"date"]
    if defect=="negative": b.loc[0,"volume"]=-1
    if defect=="bad-range": b.loc[0,"low"]=108
    f=tmp_path/"bars.csv"; b.to_csv(f,index=False)
    with pytest.raises(ValueError):
        read_bars(f)
