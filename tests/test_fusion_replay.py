import pandas as pd
import pytest
from research.fusion_replay import run, split


def rows():
    d=pd.bdate_range("2026-01-05",periods=40)
    return [{"date":d[i].date().isoformat(),"label_end":d[i+1].date().isoformat(),
             "days_to_touch":1 if i%2 else None,"baseline":float(i%4),
             "kronos":.9 if i%2 else .1} for i in range(39)]


def test_frozen_fit_and_threshold_do_not_use_test():
    rr=rows()
    a=run(rr,"2026-01-22","2026-02-09",.25)
    assert a["status"]=="TEST_SCORED_NO_AUTOMATIC_PROMOTION" and a["embargoed"]==2
    assert a["trained_fusion"]["test"]["tp"]>0 and a["trained_fusion"]["test"]["fp"]==0
    for r in rr:
        if r["date"] >= "2026-02-09":
            r["days_to_touch"]=None if r["days_to_touch"] else 1
    b=run(rr,"2026-01-22","2026-02-09",.25)
    assert a["trained_fusion"]["params"]==b["trained_fusion"]["params"]
    assert a["trained_fusion"]["cut"]==b["trained_fusion"]["cut"]


def test_too_few_events_does_not_fit():
    assert run(rows()[:8],"2026-01-22","2026-02-09",.25)["status"]=="INSUFFICIENT_EVIDENCE"


def test_refuses_reversed_boundaries():
    with pytest.raises(ValueError):
        split(rows(),"2026-02-09","2026-01-22")
