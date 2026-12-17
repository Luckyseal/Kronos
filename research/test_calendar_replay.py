import unittest
from datetime import date
import pandas as pd
from research.threshold_replay import cases_from
from research.calendar_replay import run_cases, load_schedule
from pathlib import Path
from tempfile import TemporaryDirectory

def fixture():
    dates = pd.to_datetime([f"2026-12-{d:02}" for d in (14,15,16,17,18,21,22)])
    bars = pd.DataFrame(dict(date=dates,open=110,high=112,low=[109]*6+[95],
                             close=110,volume=100))
    schedule = [(d.date(), date(2026,1,1)) for d in dates]
    return bars, schedule

class CalendarTests(unittest.TestCase):
    def test_prefix_and_labels(self):
        full, schedule = fixture()
        gap = full[full.date.dt.day != 17]
        paths = []
        def probe(history, x, y):
            if x.iloc[-1].day == 16:
                paths.append(tuple(v.day for v in y))
            return [[110]*len(y)]
        def at(rows):
            return next(s for s in rows if s["date"] == "2026-12-16")
        self.assertIsNone(at(cases_from(full,100,3,3,probe))["days_to_touch"])
        self.assertEqual(at(cases_from(gap,100,3,3,probe))["days_to_touch"], 3)
        self.assertEqual(paths, [(17,18,21),(18,21,22)])
        paths.clear()
        clean, _ = run_cases(full,schedule,100,3,3,probe)
        fewer, excluded = run_cases(gap,schedule,100,3,3,probe)
        self.assertEqual(paths, [(17,18,21),(17,18,21)])
        self.assertIsNone(at(clean)["days_to_touch"])
        self.assertFalse(any(r["date"]=="2026-12-16" for r in fewer))
        self.assertEqual(at(excluded)["missing_dates"], ["2026-12-17"])
        self.assertEqual(at(excluded)["label_end"], "2026-12-21")
        self.assertTrue(any(r["reason"] == "INCOMPLETE_HISTORY" for r in excluded))

    def test_schedule_not_yet_known(self):
        full, schedule = fixture()
        schedule[3]=(schedule[3][0],date(2026,12,16))
        scored, skipped = run_cases(full,schedule,100,3,3)
        self.assertFalse(any(r["date"]=="2026-12-16" for r in scored))
        self.assertTrue(any(r["date"]=="2026-12-16" and r["reason"]=="NO_ASOF_SCHEDULE"
                            for r in skipped))

    def test_refuse_outside_schedule_and_duplicate(self):
        full, schedule = fixture()
        with self.assertRaisesRegex(ValueError,"Bars outside"):
            run_cases(full,schedule[:-1],100,3,3)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"cal.csv"
            p.write_text("date,known_at\n2026-12-17,2026-01-01\n2026-12-17,2026-01-02\n")
            with self.assertRaisesRegex(ValueError,"unique"):
                load_schedule(p)

if __name__ == "__main__":
    unittest.main()
