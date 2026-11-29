# Strategy Rules v0.3 (APPROVED, UNPROVEN HYPOTHESIS)

Status: approved by the owner on 2026-11-23. Strategy code may be written only
after the groundwork (data, ET-aligned candles, session levels, new detectors)
is done and tested.

IMPORTANT: These are OUR mechanical interpretations of ideas from YouTube
videos and a free checklist. They are not the creators' strategies. The
creators describe discretionary methods and show no verified results. A pass
or fail here says nothing about their discretionary methods, only about OUR
rules. Rules marked [VIDEO] come from a video or the SLC blueprint; rules
marked [OURS] are our own choices.

## Pre-declared tests (fixed before any results)
Exactly two candidates, built in this order: A, then B.
- Candidate A, primary config: A-2R.   Exploratory variant: A-LIQ.
- Candidate B, primary config: B-2R.   Exploratory variant: B-RETEST.
Only the PRIMARY configs can be accepted. A variant that passes while its
primary fails is NOT accepted (it needs new data to confirm, which we will
not have). No new candidates or variants are added without recording them in
the changelog at the bottom.

## Data and splits [OURS]
- EUR/USD, 15-minute bid candles, about 10 years (2016-11 to 2026-10;
  availability to be verified when downloading).
- Development set: everything before 2024-11-01.
- Holdout set: 2024-11-01 to the end of data (sealed). Nobody looks at
  holdout results until a candidate has passed on the development set. Each
  candidate's primary config touches the holdout exactly once.
- Any rule change after seeing development results is logged in the
  changelog as a new variant. The holdout stays sealed.

## Time conventions [OURS]
- All session logic uses America/New_York (DST-aware).
- A trading day runs 17:00 ET to 17:00 ET. Daily candles and 4h candles are
  aligned to 17:00 ET (4h boundaries: 17, 21, 01, 05, 09, 13 ET). Weekend
  gaps are not filled.
- A higher-timeframe candle may be used only after it has fully closed.
- Previous trading day = the preceding trading day that has data.

## Shared mechanics [OURS]
- Results in R multiples (1R = initial risk). No compounding.
- Spread: constant 1.0 pip, modeled as ask = bid + 1.0 pip. Longs enter at
  ask and exit at bid; shorts enter at bid and exit at ask (their stops and
  targets trigger on the ask side).
- Slippage: 0.2 pip against us on market entries, stop exits and time exits.
  None on limit fills or target fills.
- If stop and target are both reachable within the same candle, the STOP is
  assumed hit first.
- Report-only sensitivity check: rerun with 2.0 pip spread. Not used for
  acceptance.
- One open position at a time. Every setup uses information available at the
  close of each candle only (no lookahead).

## Candidate A: New York morning day trade (15m)
Inspired by video 1 (liquidity sweep, then confirmation, then continuation).
- [VIDEO] Concepts: liquidity sweep, break of structure, fair value gap,
  New York time. Examples there used S&P 500 / NASDAQ, not EUR/USD.
- [OURS] Everything below, including all numbers.

Window: setups start at 09:30 ET and must be complete by 11:30 ET. Unfilled
orders are cancelled and open trades closed at the 12:00 ET candle close.
(Window start 08:00 ET may be reported as a sensitivity check only.)

Reference levels: overnight high/low (17:00 ET to 09:30 ET) and previous
trading day high/low (17:00 ET basis).

Long setup (short is the exact mirror):
1. SWEEP inside the window: a candle's low is below a reference low and its
   close is back above it.
2. CONFIRMATION within 8 candles after the sweep candle: a bullish structure
   break (close above a confirmed swing high; swings left=right=3).
3. ENTRY ZONE: a bullish fair value gap, size >= 2 pips, formed after the
   sweep candle and no later than the break candle.
4. ENTRY: limit order at the gap's upper edge, placed once the gap is formed,
   valid for 8 candles. Fills if a later candle's low <= that price.
5. STOP: 1 pip below the sweep candle's low. Skip if the stop distance is
   under 5 or over 25 pips.
6. CANCEL before fill if a candle closes below the sweep low.
7. Maximum 1 trade per trading day; only the first valid setup counts.

A-2R (primary): target = 2 x the entry-to-stop distance.
A-LIQ (variant): target = the nearest opposite reference level; skip the
trade if that is less than 1.5R away.

## Candidate B: SLC day trade (4h structure, 15m entries)
Inspired by video 3 and the free "SLC Execution Blueprint" checklist.
- [VIDEO] Trade only in the direction of a non-ranging 4h structure; supply
  and demand levels from aggressive moves; a level broken more than once is
  invalid; the stochastic (5,3,3) moves into an extreme zone then crosses
  back inside while price is at the level; stop beyond the level; target at
  least 2R; market order at the candle close.
- [OURS] All numbers and definitions below. The video's break-and-retest
  scenario is a logged variant, not part of the primary. Examples used
  NASDAQ futures on 5m; we use EUR/USD on 15m.

Structure: 4h candles aligned to 17:00 ET, confirmed swings left=right=3. The
last two swing highs AND the last two swing lows both rising = uptrend (longs
only); both falling = downtrend (shorts only); anything else = no trade. Only
swings confirmed at or before the current candle count.

Zones (15m): a supply zone is the full range (wicks included) of a base
candle, where within the next 3 candles a candle closes at least 2 x ATR(14)
below the base candle's low (ATR measured at the base candle's close). The
zone is known at the close of that candle. Demand is the mirror. A zone
expires after 192 candles (2 days) or when a candle closes through its far
side. Primary: only zones that have never been closed through.

Confirmation (short; long is the mirror): first touch s = the first candle
after the zone is known whose high reaches the zone's lower edge. Stochastic
(5,3,3, slow) levels 80/20. Confirmation candle t = the first candle in
[s, s+6] where %K[t-1] >= 80 and %K[t] < 80, provided the zone has not been
closed through before t. The trade direction must match the 4h structure at
t.

Entry: market order at the open of the candle after t (the conservative
version of "at the candle close", which cannot be acted on at its own close
price). Stop: 2 pips beyond the zone's far side. Skip if the stop distance is
under 5 or over 30 pips. Target: 2R, fixed.

Session: entries only 09:30-12:00 ET; any open trade is closed at the 16:00
ET candle close; maximum 1 trade per trading day.

B-2R (primary): as above.
B-RETEST (exploratory variant): also allows a zone that was closed through
exactly once, entered only after price retests it from the other side.

## Acceptance test (primary configs only; defined before any results)
Development set:
- At least 100 trades, otherwise the result is INCONCLUSIVE (not accepted).
- Expectancy after costs > 0R.
- Expectancy stays > 0R after removing the 5 best trades.
- Profit factor > 1.2.
Holdout (only if the development test passed):
- At least 30 trades, otherwise INCONCLUSIVE (not accepted, and the
  strategy stays on paper only).
- Expectancy > 0.1R and profit factor > 1.2 after costs.
Outcomes:
- ACCEPTED: all tests passed. Next step is paper trading, not real money.
- REJECTED: development or holdout test failed.
- INCONCLUSIVE: too few trades. More data or a longer wait is needed.
Never report a variant, a different window, or a different parameter as an
accepted result.

## Process rules
- Build and test A first. Build B afterwards, reusing the backtester.
- Parameters above are fixed starting points. No optimization.
- Daily bias, inverse FVGs, equilibrium filters, news filters, and weekly
  momentum are NOT part of this version. Each may be added later as a single
  logged variant.

## Changelog
- v0.2: Declared candidates A and B (swing version), acceptance rules, data
  splits.
- v0.3: Replaced the swing Candidate B with the SLC day-trading Candidate B,
  before any backtest or result existed. Added the SLC blueprint as a source
  (stochastic 5,3,3 and market-order entry taken from it). Slippage now also
  applies to market entries.
  - Protocol log (2026-11-23): during groundwork step 2, structural checks
  (candle counts, bin alignment, volume totals) briefly ran over the full file
  including the holdout period. No returns or performance statistics were
  computed. Corrected so real-data tests use development_set() only. The data
  quality report (counts, gaps, largest candle ranges) also describes the whole
  file by design.

  - Clarification (2026-11-23, before any results): in the backtest engine a
  long limit order fills when the ASK reaches the limit (bid low + 1 pip <=
  limit), consistent with "longs enter at ask"; a short limit fills when the
  bid high >= limit. Candidate A rule 6 (cancel if a candle closes below the
  sweep low) can never trigger before a fill, because price must trade
  through the limit first; a failed setup simply fills and stops out.

  - Clarifications for Candidate A implementation (2026-11-23, before any
  results): (1) sweep = a candle in the window whose low is below a known
  reference low and whose close is >= that level (mirror for highs); levels
  are not consumed by earlier breaches. (2) Only the first matching break
  within 8 candles after a sweep candle is considered. (3) Entry zone = the
  most recently formed qualifying FVG (size >= 2 pips, formed after the sweep
  candle and no later than the break candle). (4) The limit order is placed at
  the close of the break candle, never before. (5) "Complete by 11:30 ET": the
  break candle must close by 11:30 ET. (6) "Open trades closed at 12:00 ET":
  exit at the close of the candle that closes at 12:00 ET (the 11:45 ET
  candle). (7) "Only the first valid setup counts": at most one plan per
  trading day, chosen by earliest order placement; setups failing the
  stop-size filter are not valid; a plan that never fills produces no trade
  that day. (8) The 8-candle limit never binds inside the window but is
  implemented. (9) A-LIQ and the 08:00 window sensitivity check are deferred.

  - Pre-registered plan-count test (2026-11-23, BEFORE any Candidate A backtest
  and before counts at the settings below were seen): v0.3 Candidate A yields
  68 plans on development data (about 8 per year), too few for the 100-trade
  minimum. Settings ladder, each rung cumulative:
  R0 = v0.3 as written.
  R1 = R0 with min_fvg_pips 1.0.
  R2 = R1 with window start 08:00 ET.
  R3 = R2 with setup deadline 12:30 ET, time exit at the 12:45 ET candle open
       (13:00 ET close), confirm_candles 12.
  Selection rule: using development data and counts only (never returns), the
  lowest rung whose estimated FILLED development trades is at least 150
  becomes v0.4's Candidate A primary (A-2R at those settings). If no rung
  reaches 150, Candidate A is dropped as INCONCLUSIVE and nothing further is
  loosened. No other settings are tried. Candidate A at v0.4 settings is a
  different strategy from v0.3 and is described as such; the acceptance test,
  costs and sealed holdout are unchanged.

  - Candidate A result (2026-11-23): the count-only ladder on development data
  gave 19, 22, 51 and 80 estimated filled plans for R0-R3 (68, 78, 139 and
  206 plans). No rung reached the pre-registered 150, so Candidate A is
  INCONCLUSIVE and is dropped. No Candidate A backtest was run and no returns
  were seen. No further rungs will be tried. The setup-finder code stays in
  the repository as a tested, unused module.
- Candidate B gate and clarifications (2026-11-23, before any Candidate B
  results): (1) Count gate: after the B setup finder is built, count plans on
  development data (no backtest). B uses market entries, so plans = trades.
  Require at least 130 development plans (the holdout is about a quarter of
  the development length, leaving about 30 for it). If fewer, B is
  INCONCLUSIVE and nothing is loosened. (2) ATR(14) uses Wilder smoothing:
  TR = max(H-L, |H-prevC|, |L-prevC|), first candle TR = H-L, first ATR = mean
  of the first 14 TRs, then ATR = (prev*13 + TR)/14. (3) Stochastic (5,3,3):
  raw K = 100*(C - lowest low of the last 5 candles including the current one)
  / (highest high - lowest low), NaN when the range is zero; %K = SMA(3) of
  raw K; %D = SMA(3) of %K. Rules use %K with levels 80/20. (4) The 4h trend
  state at 4h candle c uses only swings (left=right=3) confirmed at or before
  c, and is usable on 15m candles only from the first open at or after c's
  close_time.

  - Candidate B setup-finder clarifications (2026-11-23, before any Candidate B
  results): (1) Direction: a 4h state of "up" allows demand zones (longs), a
  state of "down" allows supply zones (shorts); anything else, including no
  state yet, means no trade. The state used is the one aligned to the open of
  the confirmation candle t (conservative, via close_time). (2) A candle at
  position c can be the first touch or the confirmation candle only if the
  zone is already known (c > the position of known_at) and not yet expired (c
  < the position of expires_at, when it exists). (3) First touch s = the first
  such candle whose high reaches the supply zone_low (demand: whose low
  reaches zone_high). (4) Confirmation t = the FIRST candle in [s, s+6] with
  %K[t-1] >= 80 and %K[t] < 80 (demand: %K[t-1] <= 20 and %K[t] > 20), both
  values defined. Only that first crossing is considered. (5) The zone must
  not have closed_through_at at or before t. (6) The market order is placed
  at the open of the candle after t, which must exist and open between 09:30
  and 11:45 ET inclusive. (7) Stop = 2 pips beyond the zone's far side. The
  5-30 pip filter is applied to the cost-adjusted risk, computed exactly as
  the backtest engine fills (long: open + 1.0 + 0.2 pips; short: open - 0.2
  pips), so plans equal trades. (8) Time exit: the open of the 15:45 ET
  candle (it closes at 16:00 ET). (9) At most one plan per ET calendar date:
  the earliest entry time; ties go to the zone with the most recent known_at,
  then the most recent base_time. (10) Known property: a zone can be created
  even if a candle closed beyond it between its base and its qualifying
  candle, because closed_through_at only looks at candles after known_at.

  - Candidate B result (2026-11-23): the count gate was NOT MET. The finder
  produced 107 plans (53 long, 54 short) on development data against the
  pre-registered minimum of 130. Candidate B is INCONCLUSIVE and is dropped.
  No Candidate B backtest was run and no returns were seen. The sealed holdout
  was never used for either candidate. No settings were loosened.

  - Round 2 selection rules (2026-11-23, before any new source was reviewed):
  (1) Candidates A and B are dropped; no results were seen for either, and the
  holdout (2024-11-01 onward) has never been used. (2) At most TWO new sources
  are reviewed. One is chosen by the codability scorecard below, before any
  plan counts are computed; never by claimed results. (3) The strategy must
  trade across the whole day or at least several sessions, on a chart
  timeframe of 15m, 30m, 1h or 4h (all resampled from our 15m data). Tick, 1m
  and 5m strategies are excluded. (4) It must be EUR/USD or described as
  pair-agnostic. Other pairs would need a new data download and a new
  pre-registration. (5) Missing parameters are set to textbook defaults and
  logged BEFORE counts are computed. No tuning afterwards. (6) Count gate: at
  least 130 development plans (counts only, no backtest). If not met, the
  candidate is INCONCLUSIVE and nothing is loosened. (7) The acceptance test,
  cost model, and sealed holdout are unchanged. (8) Codability scorecard,
  scored 0-2 per item: entry rule fully objective; stop rule fully objective;
  target rule fully objective; no discretionary filter ("clean level",
  "strong candle"); all indicator settings stated; trade frequency of at
  least one setup per week. A source scoring below 9 of 12 is not used.

  - Protocol log (2026-11-23): the chart viewer loaded the 3-year file, which
  includes holdout-period candles (2024-11-01 onward), and its default view
  showed the latest days. Holdout-period charts were therefore viewed visually
  (screenshots of October 2026, one sweep-marker hover check). No statistics,
  backtests, or rule decisions used them; both candidates A and B were dropped
  before any results existed. A guard is being added so the viewer can only
  show development data.

  - v0.4 (2026-11-24, before any counts or results): Candidates A and B are
  dropped (inconclusive, see above). Candidate C replaces them as the round 2
  primary. Pre-registered test: Candidate C, single configuration, no
  variants. The Asian-range breakout (backup) is reviewed only if C is
  INCONCLUSIVE or REJECTED at the count gate.

  ## Candidate C: Donchian breakout, 4h, EUR/USD (Turtle System 1 adaptation)
  - [SOURCE] Entry on a 20-period channel breakout, exit on the opposite
    10-period breakout, initial stop 2N where N = 20-period average true range.
    The original is daily-bar futures with a skip rule, pyramiding and position
    sizing.
  - [OURS] Everything below. Daily timeframe, skip rule, pyramiding and position
    sizing are NOT used. A daily version is a different strategy and is not
    tested.
  Candles: 4h aligned to 17:00 ET (existing resampler). N = Wilder ATR(20) on
  4h candles, measured at the signal candle's close.
  Signal at candle c: LONG if close[c] > max(high[c-20..c-1]); SHORT if
  close[c] < min(low[c-20..c-1]); both strict, the current candle excluded.
  Entry: market order at the open of candle c+1 (cost rules unchanged).
  Stop: open[c+1] -/+ 2N (long/short), fixed after entry (never trailed).
  Exit: the first candle e after entry with close[e] < min(low[e-10..e-1])
  (long) or close[e] > max(high[e-10..e-1]) (short), strict; exit at the open
  of e+1. The stop is checked on every candle before the channel exit.
  No profit target. One position at a time; signals while a position is open are
  ignored. Positions open at the end of the data are closed at the last candle
  (exit reason "data_end").
  No session, day-of-week or risk-size filters.
  Count gate: at least 130 development ENTRIES, counted with a state machine
  that applies the stop and channel exit rules to price only (no R multiples,
  no returns). The state machine must reproduce the backtest engine's busy-rule
  behavior exactly (verified on synthetic data). If the gate is not met:
  INCONCLUSIVE, nothing loosened.
  Acceptance test, costs and sealed holdout: unchanged.

  - Candidate C clarifications (2026-11-24, before any backtest or outcome was
  seen): (1) the exit signal can occur at the entry candle's own close
  (e >= c+1). (2) A 4h candle that has not closed within the data is never used
  for a signal or exit. (3) A plan whose entry candle is the last candle of
  the data is dropped. (4) Entries and exits that fall after a weekend or
  holiday gap use the first 15m candle of the next 4h bin. (5) The count gate
  counts entries from a price-only state machine that mirrors the engine's busy
  rule and reports counts only. (6) Development count result (counts only):
  1445 plans, 416 entries (213 long, 203 short); the gate of 130 is MET once
  the counter-equals-engine check on seeded data passes.

    - Round 2 reconciliation (2026-11-25, before any Candidate D rules, counts or
  results existed): earlier notes of the round 2 source decisions did not reach
  this file and are recorded now. (1) A paid-course EUR/USD video was reviewed
  with the codability scorecard, scored 3 of 12, and was rejected; no paid
  material is used. (2) The second round 2 source is the Asian-range breakout at
  the London open on 15m (scorecard 11 of 12). This replaces the v0.4 wording
  that made it a backup reviewed only after C failed the count gate. (3) Round 2
  contains exactly two candidates, C and D, and no further sources. (4) D must
  have every parameter fixed and logged here BEFORE its counts are computed, and
  uses the same count gate (at least 130 development plans, counts only), the
  same acceptance test, the same cost model and the same sealed holdout as C.
  Candidate C's rules and status are unchanged.

    - Candidate C result (2026-11-25): the single pre-registered development
  backtest was run once, at default costs. Plans 1445 and executed trades 416
  (213 long, 203 short) matched the pre-registered counts exactly. Results: win
  rate 29.6%, expectancy -0.114R, expectancy without the 5 best trades -0.192R,
  profit factor 0.80, maximum drawdown 51.6R. Three of four criteria failed
  (expectancy, expectancy ex-top5, profit factor). Outcome: REJECTED. The
  report-only 2.0 pip spread rerun gave expectancy -0.137R and profit factor
  0.76 (419 trades) and played no part in the outcome. No holdout evaluation
  will be run for Candidate C, and the sealed holdout (2024-11-01 onward) has
  never been used. No rule, parameter or cost assumption was changed after the
  result, and no variants will be tested. The code stays in the repository as
  a tested, unused module.

    - Candidate D pre-registration (2026-11-25, before any Candidate D counts or
  results): Asian-range breakout at the London open, EUR/USD, 15m bid candles.
  [SOURCE] the commonly published London-breakout recipe (range, range-width
  filter, close outside the range, H1 50 EMA agreement, stop at the opposite
  side). [OURS] every number and definition below. Published win rates and
  profit claims were not used.
  (1) Time zone: Europe/London local time (DST-aware). Only dates with data.
  (2) Asian range: the highest high and lowest low of the 28 candles opening
  01:00 to 07:45 London time (the range ends at the 08:00 London open). All 28
  candles must exist, otherwise no trade that date.
  (3) Range filter: width = high minus low in pips. Trade only if 20.0 <=
  width <= 60.0.
  (4) Breakout: the first candle opening between 08:00 and 09:15 London time
  (inclusive) whose close is above the range high (long) or below the range low
  (short), strict. Only that first breakout candle is considered; if it fails
  rule (5), there is no trade that date.
  (5) Trend filter: H1 candles built from the 15m data in UTC hours (existing
  resampler). Use the last H1 candle that closed at or before the breakout
  candle's close. EMA(50) of H1 closes (smoothing 2/51, started at the first H1
  candle, defined only from the 50th H1 candle). Long needs H1 close > EMA;
  short needs H1 close < EMA, strict.
  (6) Entry: market order at the open of the candle after the breakout candle
  (cost rules unchanged).
  (7) Stop: long = range low, short = range high. Fixed, no buffer, never moved.
  (8) Target: 1.5R, fixed. No partial exits, no break-even move, no trailing.
  (9) Time exit: an open position is closed at the close of the 16:45 London
  candle (17:00 London time).
  (10) At most one plan per London date. No news filter and no spread filter
  (not codable with our data).
  (11) Count gate: at least 130 development plans, counted with the finder
  only (no backtest, no returns). Plans equal trades because a position always
  closes the same day. If fewer than 130: INCONCLUSIVE, nothing loosened.
  (12) Acceptance test, cost model and sealed holdout unchanged. One
  development backtest only, no variants. Report-only 2.0 pip spread rerun.

    - Candidate D clarifications and count (2026-11-25, counts only, no outcome
  seen). Clarified before the count was reviewed: (a) a London date whose entry
  candle is missing produces no plan; (b) the H1 candle used for the trend
  filter is the complete UTC-hour candle (all four 15m candles present) whose
  close time equals the breakout candle's close floored to the whole hour; (c)
  range width is rounded to 6 decimals before comparing with 20.0 and 60.0
  pips; (d) time_exit_at is the open time of the 16:45 London candle and the
  engine exits at that candle's close (17:00 London time); (e) a London local
  time that does not exist makes that date's check fail. Two hand fixtures
  (S2 and S3) were corrected because of a spec error of mine, not a rule
  change: the 07:00-08:00 UTC H1 candle was flat and could not pass the strict
  trend filter, which rule 5 correctly implies. Count on development data
  (2016-11-01 to 2024-10-31): 2,502 dates with data, 2,083 complete ranges,
  1,403 within 20-60 pips, 844 with a breakout in the window, 513 passing the
  H1 EMA filter = 513 plans (283 long, 230 short). Per year: 2016: 10, 2017:
  77, 2018: 89, 2019: 29, 2020: 69, 2021: 71, 2022: 69, 2023: 73, 2024: 26
  (ten months). The 2019 and 2024 dips come from fewer Asian ranges reaching
  20 pips (range filter passes 91 of 260 complete ranges in 2019). Stop
  distance median 34.0 pips (10th to 90th percentile 24.0 to 50.7). The count
  gate (at least 130 plans) is MET. Rules unchanged; the one development
  backtest is still to come.

    - Candidate D result (2026-11-25): the single pre-registered development
  backtest was run once, at default costs. Plans 513 and executed trades 513
  (283 long, 230 short) matched the pre-registered count exactly and every plan
  filled. Results: win rate 48.5%, expectancy -0.0016R, expectancy without the
  5 best trades -0.0164R, profit factor 0.996, maximum drawdown 23.6R. Exit
  reasons (report only): time 264, stop 171, target 78. Three of four criteria
  failed (expectancy, expectancy ex-top5, profit factor). Outcome: REJECTED.
  The report-only 2.0 pip spread rerun gave expectancy -0.0295R and profit
  factor 0.927 and played no part in the outcome. No holdout evaluation will be
  run for Candidate D, and the sealed holdout (2024-11-01 onward) has never been
  used. No rule, parameter or cost assumption was changed after the result, and
  no variants will be tested. Round 2 is complete: C and D both REJECTED (A and
  B INCONCLUSIVE in round 1). The code stays in the repository as tested,
  unused modules. Any future candidate must be pre-registered as a new round,
  and the number of candidates already tried on the same development data must
  be taken into account when judging a future pass.

  - Wording clarification (2026-11-29): the Candidate C and Candidate D result
  entries above, and a roadmap line, describe the sealed holdout as never used
  or untouched. To be exact: no strategy backtest, performance statistic or
  rule decision has ever used the holdout period (2024-11-01 onward). Contact
  with it is limited to what the two earlier protocol-log entries record:
  structural and data-quality checks (candle counts, bin alignment, volume
  totals) that covered the full data file, and chart displays of that period
  before the viewer guard was added. Those entries are not edited; this note
  refines their wording.

    - Round 3 pre-registration (2026-11-29, before any Round 3 code, counts or
  results): a confluence study built from our own tested detectors. No
  external sources, so no scorecard. [OURS] every rule and number below.
  Purpose: test whether combining the detectors adds an edge. Exactly three
  recipes (R3-SWEEP, R3-FVG, R3-ZONE). No recipe may be added, replaced or
  edited in Round 3 after any count or result is seen. Choosing a pattern
  because it appears often or looks good on a chart is not allowed. Chart
  overlays of these recipes may be built only to check detector behaviour and
  may not change any rule.
  COMMON RULES. Data: EUR/USD 15m BID candles, development set only (before
  2024-11-01). Trend: the 4h structure state of Candidate B (4h candles
  aligned to 17:00 ET, swings left=right=3, last two swing highs and last two
  swing lows both rising = up, both falling = down, otherwise none), used on
  15m only through the close_time alignment, taken at the confirmation candle
  t. Longs only in an up state, shorts only in a down state. Detector settings
  are those already registered: swings left=right=3; FVG minimum size 2 pips;
  supply/demand zones as Candidate B (base candle, a close at least 2 x
  ATR(14) beyond it within 3 candles, expiry 192 candles). Entry: market order
  at the open of the candle after t; that candle must open between 09:30 and
  11:45 ET inclusive. Stop: 2 pips beyond the structure named in each recipe.
  Risk filter: cost-adjusted risk of 5 to 30 pips, computed as the engine
  fills (long open + 1.0 + 0.2 pips, short open - 0.2 pips), as in Candidate
  B. Target: 2R, fixed. Time exit: as Candidate B (time_exit_at is the open
  of the 15:45 ET candle; the engine exits at that candle's close, 16:00 ET).
  At most one plan per ET trading day: among the plans that pass every
  filter, the earliest entry time wins (tie rules per recipe). A setup
  rejected by a filter produces no plan and is never retried.
  R3-SWEEP (trend + liquidity sweep + structure break). Reference levels:
  overnight high/low (17:00 to 09:30 ET) and previous trading day high/low as
  in Candidate A, each used only once known. Long (up state): a sweep candle
  opening between 09:30 and 11:15 ET inclusive whose low is below a known
  reference low and whose close is at or above that level (levels are not
  consumed). For each sweep candle only the first bullish structure break
  (close strictly above a confirmed swing high, swings 3/3) that is after the
  sweep candle and within 8 candles of it is considered; t = the break
  candle. Stop: 2 pips below the sweep candle's low. Short: mirror (sweep
  above a known reference high with a close at or below it, bearish break,
  stop 2 pips above the sweep candle's high). Ties on entry time: the most
  recent sweep candle.
  R3-FVG (trend + fair value gap pullback). Long (up state): a bullish FVG
  (candle 3's low strictly above candle 1's high, size at least 2 pips),
  known at the close of candle 3. The pullback candle p = the first candle
  after candle 3 whose low is at or below the gap's upper edge (candle 3's
  low); p must come within 16 candles after candle 3, and p's close must be
  at or above the gap's lower edge (candle 1's high), otherwise the gap
  produces no setup. t = p. Stop: 2 pips below the gap's lower edge. Short:
  mirror (bearish FVG with candle 3's high strictly below candle 1's low; p =
  the first candle whose high is at or above the gap's lower edge, candle 3's
  high; p's close at or below the gap's upper edge, candle 1's low; stop 2
  pips above the gap's upper edge). Ties: the most recently formed gap.
  R3-ZONE (trend + zone rejection; Candidate B without the stochastic). Long
  (up state): a demand zone as Candidate B, usable from the open after its
  known_at candle and before expiry. First touch s = the first usable candle
  whose low reaches the zone's upper edge. t = the first candle in [s, s+3]
  whose close is strictly above the zone's upper edge, valid only if the zone
  has not been closed through at or before t; if there is no such candle the
  zone produces no setup. Stop: 2 pips below the zone's low. Short: supply
  zone, s = the first usable candle whose high reaches the zone's lower edge,
  t = the first candle in [s, s+3] whose close is strictly below the zone's
  lower edge, stop 2 pips above the zone's high. Ties: the zone with the most
  recent known_at, then the most recent base_time (as Candidate B).
  COUNT GATE (counts only, no outcomes): at least 130 development plans per
  recipe. Fewer means INCONCLUSIVE for that recipe, nothing is loosened and no
  replacement recipe is added. Each recipe is built, counted and tested
  separately with the Candidate C and D test discipline (hand-derived
  fixtures, independent reference, no-lookahead test, microsecond-index test,
  mutation checks).
  ACCEPTANCE (stricter than Rounds 1 and 2; per recipe, development set, one
  backtest at default costs): at least 100 trades, else INCONCLUSIVE;
  expectancy above 0R; expectancy above 0R after removing the 5 best trades;
  profit factor above 1.2; AND mean R minus 2.5 x its standard error above 0
  (standard error = sample standard deviation with n - 1 divided by the
  square root of n). Report-only: a 2.0 pip spread rerun. Reason for the
  higher bar: Candidates C and D already used the development data for
  outcome tests (A and B produced none), and a pass among three more tries is
  more likely to be luck. Rough estimate, assuming bell-shaped outcomes and
  independent tests: 2.5 standard errors is about a 1-in-160 chance of a
  fluke per test and about 2 percent for at least one of the three. With
  about 150 trades the average R must be roughly 0.3 or better.
  HOLDOUT (2024-11-01 onward): if one or more recipes pass development, only
  the one with the larger value of (mean R - 2.5 x standard error) is
  evaluated on the holdout, once, with the existing criteria (at least 30
  trades, else INCONCLUSIVE; expectancy above 0.1R; profit factor above 1.2).
  Other passing recipes are not evaluated on the holdout in Round 3 and cannot
  be ACCEPTED. ACCEPTED means paper trading only, never real money.

    - R3-SWEEP result and clarifications (2026-11-29, counts only, no outcome
  seen). Clarifications made during the build, none changing a rule: (1) the
  5-30 pip risk filter is exactly Candidate B's (unrounded risk in pips, 1e-9
  tolerance); (2) a reference level is usable when its known_at is at or before
  the sweep candle's open, equality accepted, as in Candidate A; (3) the
  funnel's dates_with_data counts trading-day labels (a day starts at 17:00
  ET); (4) setups of opposite sides cannot share an entry time, because the
  trend state at the break candle is a single value, so no side tie-break
  exists; (5) the count function accepts optional detector inputs for tests,
  the real count uses the defaults; (6) the synthetic test frames (200
  weekdays per seed, volatility 0.0004) only serve the independent-reference
  comparison and say nothing about real data. Development count (2016-11-01 to
  2024-10-31): 2,088 trading days, 2,735 sweep setups, 536 with a break within
  8 candles, 159 passing the 4h trend, 89 with a valid entry time, 41 passing
  the risk filter, 29 plans (11 long, 18 short). Per year: 2016: 0, 2017: 1,
  2018: 5, 2019: 5, 2020: 4, 2021: 1, 2022: 4, 2023: 2, 2024: 7. Stop distance
  from the entry open, before costs: median 22.1 pips (10th to 90th percentile
  14.2 to 28.3). The count gate (at least 130 plans) is NOT MET. R3-SWEEP is
  INCONCLUSIVE, nothing is loosened, no backtest is run for it and no
  replacement recipe is added. R3-FVG and R3-ZONE continue unchanged.