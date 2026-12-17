# Calendar-pinned replay (experimental)
The horizon is the next scheduled exchange sessions known as of the anchor, not the next available CSV rows. Use a local-date schedule CSV (date,known_at) pinned and checked independently of the bars. The conservative rule requires known_at before the anchor date. This format is not a revision ledger: it cannot establish source authenticity, confirm cancellations, or reconstruct as-of calendars from a current export. Record exchange, calendar source/version, publication provenance and timezone outside the CSV. Do not use a calendar generated from the prices CSV.

```sh
python3 -m unittest -v research.test_calendar_replay
python3 -m research.calendar_replay --bars FILE.csv --schedule CALENDAR.csv --level 100 --test-start YYYY-MM-DD --out fresh-receipt.json
```

The additive CLI is baseline-only. The test probes forecast timestamps with an injected path function; real weights not run. Missing outcome bars censor the whole anchor, including partial observations, and never create a false negative or borrow another session. This can still introduce complete-case selection bias when gaps track market conditions; report the exclusion rate by asset and split before interpreting metrics. The fixture verifies that removing the first bar does not allow a touch on the fourth session to become a three-session hit. No production or current replay path changes.
