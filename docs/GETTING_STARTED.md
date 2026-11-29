# Getting started

## What this tool is (and is not)

This is a personal planning and record-keeping aid for paper and demo
practice. It does not place orders or give trade signals. It is not a promise
of results.

The journal screen is started with `streamlit run src/app/journal_page.py`.
A separate chart viewer is available with `streamlit run src/app/main.py`;
it shows development data only.

## Where things stand

Four mechanical candidate strategies were evaluated on EUR/USD with rules
fixed in advance. Candidate A and Candidate B were INCONCLUSIVE at the count
gate: they did not reach the required number of plans, so neither got a
backtest. Candidate C and Candidate D were REJECTED on development data. None
has shown an edge after costs.

The sealed holdout period (2024-11-01 onward) has not been used for any
strategy backtest, statistic or rule decision. Two early process slips are
logged in `docs/strategy_rules.md`. Structural checks of candle counts, candle
timing alignment, and volume totals briefly included the full data file.
Those checks computed no returns or performance statistics. The data-quality
report describes the full file by design. The chart viewer also briefly
displayed holdout-period charts: the default showed recent days, including
October 2026 screenshots and one sweep-marker hover check. That viewing led to
no statistics, backtests, or rule decisions; Candidates A and B were dropped
before results existed. A guard now limits the chart viewer to development
data.

Development data is the part used to check an idea before any holdout check.
“No edge” is a normal, useful result for simple strategies. There is no
strategy here to use with real money. Practice is for building habits:
position sizing, limits, written reasons, and review. New ideas need fixed
rules in advance and one development-data test; the sealed holdout may be
used at most once, only after the development test passes.
Four ideas have already been tried on the same development data, so a future
idea that passes there deserves extra suspicion and a higher bar than the
first one did.

## One-time setup check

Open PowerShell in the project folder. Activate the existing environment:

```powershell
.venv\Scripts\Activate.ps1
```

Run the tests:

```powershell
python -m pytest
```

This takes a few minutes. Expect every test to pass. Do not rely on an old test count; it can change.
Fetch the news calendar as described in Every day.

## Every day

1. Fetch the news calendar at most once a day:
   `python -m scripts.fetch_news_calendar`. The script refuses another fetch
   within 6 hours (`MIN_INTERVAL_HOURS`). The feed is unofficial and may
   refuse a request. If it refuses, use the manual route in `docs/NEWS.md`:
   `python -m scripts.fetch_news_calendar --from-file data/news/manual.json`.
   The feed shows one trading week at a time. It is not confirmed exactly when
   it switches to the new week; the one week we looked at started on Sunday
   evening New York time. If the briefing says the calendar is unavailable,
   or still shows last week, try the fetch again later, and check
   forexfactory.com by hand in the meantime.
2. In PowerShell, from the project folder, start the journal screen:
   `streamlit run src/app/journal_page.py`. If Streamlit asks for an email,
   press Enter. Stop the screen with Ctrl+C.
3. Read the News section and its warnings. They are advice only and never
   block saving. If the calendar is unavailable, check forexfactory.com by
   hand; do not assume there is no news.
4. In Today, check the balance, trades today, realized result, and open
   positions.
5. In Plan a trade, enter the side, entry, stop, risk percentage, a written
   reason, and paper or demo mode. The screen starts at 1% risk. It caps risk
   at 2%. Read the size, the cost-aware risk estimate, and “Can save today?”.
6. Save only if “Can save today?” says Yes.
7. When a trade ends in your paper or demo account, use Close a trade and
   enter the realized result from your account statement.
8. The Review section updates by itself.

Paper means you record the trade yourself without any account. Demo means a
practice account at a broker. For a paper trade there is no account statement:
use the gross estimate shown on the screen and subtract the costs yourself,
roughly the cost assumption in pips times 0.0001 times the number of units
(for 8,000 units and 1.4 pips that is about 1.12 USD). For a demo trade use
the result from the broker's statement.

The daily limits are at most 2 trades per day, a daily loss limit of 2% of the start-of-day balance, and at most 1 open position. The maximum risk per trade is 2%. The estimated cost assumption is 1.4 pips.
The screen rounds position size down in 1,000-unit steps.

A trading day starts at 17:00 New York time. That is 06:00 Manila time the
next day in the northern winter, and 05:00 the next day in the northern
summer. Journal times are shown in Manila time, with UTC alongside.

The starting-balance box is NOT stored. Enter the same number every time.
The journal is saved in `data/journal.sqlite3`; the calendar is under
`data/news/`. Both locations are ignored by Git, so their contents are not on
GitHub. Copy `data/journal.sqlite3` somewhere safe now and then.

## Every week

- Read Review. Average R is the mean result per trade divided by its planned
  risk. Drawdown is the largest fall from a previous high in the running R
  total. A losing streak is consecutive losing trades.
- The range is shown only from 30 closed trades. Below that, a few trades are
  mostly luck; do not treat the range as a reliable conclusion.
- Look at trades whose written reason was weak.
- Check that every trade respected the limits.
- Decide nothing about using real money.

## If something looks wrong

If the journal looks empty or its numbers look like a test, check
`$env:FOREX_JOURNAL_PATH` and `$env:FOREX_NEWS_DIR` in that PowerShell window.
They select alternate journal and calendar locations. Clear a variable with
`Remove-Item Env:FOREX_JOURNAL_PATH` or `Remove-Item Env:FOREX_NEWS_DIR`, or
open a new PowerShell window. Setting these variables on purpose can give
you throwaway locations for experiments.

“News calendar unavailable (...)” lists problems:

- `calendar_not_found`: the saved calendar file is missing.
- `calendar_file_invalid`: the file could not be read or validated.
- `empty_calendar`: the calendar has no events.
- `fetched_in_future`: its saved time is later than the current time.
- `calendar_too_old`: it is more than 36 hours old.
- `now_outside_calendar_week`: the current time is outside the event range,
  with the calendar's 24-hour margin.

If “Can save today?” is No, the warning says why: maximum trades reached,
daily loss limit reached, a position is already open, or the account is too
small for the risk limit. If you see red error text, copy it exactly and ask
for help.

## Safety rules

- Practice on paper or demo only. There is no real-money mode on purpose.
- Do not use real money on an idea that has not been validated.
- Never buy trading courses.
- A plan you cannot explain in one written sentence is not a plan.
- The tool cannot know the current price. You type prices yourself.
- Position sizing is a planning aid. Gaps and wide spreads can make real
  losses larger than its estimate.
- Keep risk small.

Planning aid only, not financial advice.
