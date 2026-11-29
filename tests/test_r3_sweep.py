from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import run_backtest
from src.data.resample_et import align_htf_to_ltf, resample_ohlcv_et
from src.data.splits import HOLDOUT_START
from src.detectors.session_levels import detect_session_levels
from src.detectors.structure import OUTPUT_COLUMNS as BREAK_COLUMNS
from src.detectors.structure import detect_structure_breaks
from src.detectors.trend import htf_trend_state
from src.strategies.candidate_a import LEVEL_COLUMNS
from src.strategies.candidate_b import PLAN_COLUMNS
from src.strategies.round3_sweep import (
    count_r3_sweep,
    find_r3_sweep_plans,
    r3_sweep_funnel,
)


UTC = timezone.utc
ET = ZoneInfo("America/New_York")
DAY = "2026-01-14"
PIP = 0.0001


def et_utc(day: str, clock: str) -> datetime:
    local = datetime.fromisoformat(f"{day}T{clock}").replace(tzinfo=ET)
    return local.astimezone(UTC)


def flat_day(day: str) -> pd.DataFrame:
    index = pd.date_range(
        f"{day} 00:00",
        f"{day} 21:00",
        freq="15min",
        inclusive="left",
        tz="UTC",
    ).as_unit("us")
    return pd.DataFrame(
        {
            "open": np.full(len(index), 1.10000),
            "high": np.full(len(index), 1.10000),
            "low": np.full(len(index), 1.10000),
            "close": np.full(len(index), 1.10000),
            "volume": np.ones(len(index)),
        },
        index=index,
    )


def set_candle(
    df: pd.DataFrame,
    day: str,
    clock: str,
    o: float,
    h: float,
    l: float,
    c: float,
) -> None:
    timestamp = pd.Timestamp(et_utc(day, clock))
    df.loc[timestamp, ["open", "high", "low", "close"]] = [
        round(o, 5),
        round(h, 5),
        round(l, 5),
        round(c, 5),
    ]


def level_frame(
    days: list[str],
    *,
    low: float | None = 1.09900,
    high: float | None = 1.10100,
    source: str = "both",
    known_at: str = "09:00",
    low_known_at: str | None = None,
    high_known_at: str | None = None,
) -> pd.DataFrame:
    if source not in ("both", "previous", "overnight"):
        raise ValueError("source must be both, previous, or overnight")
    rows = []
    for day in days:
        has_previous = source in ("both", "previous")
        has_overnight = source in ("both", "overnight")
        low_known = et_utc(day, low_known_at or known_at) if low is not None else pd.NaT
        high_known = (
            et_utc(day, high_known_at or known_at) if high is not None else pd.NaT
        )
        rows.append(
            {
                "trading_day": pd.Timestamp(day),
                "prev_day_high": (
                    high if has_previous and high is not None else np.nan
                ),
                "prev_day_high_set_at": high_known if has_previous else pd.NaT,
                "prev_day_low": low if has_previous and low is not None else np.nan,
                "prev_day_low_set_at": low_known if has_previous else pd.NaT,
                "prev_day_known_at": (
                    low_known if low is not None else high_known
                ) if has_previous else pd.NaT,
                "overnight_high": (
                    high if has_overnight and high is not None else np.nan
                ),
                "overnight_high_set_at": high_known if has_overnight else pd.NaT,
                "overnight_low": (
                    low if has_overnight and low is not None else np.nan
                ),
                "overnight_low_set_at": low_known if has_overnight else pd.NaT,
                "overnight_known_at": (
                    low_known if low is not None else high_known
                ) if has_overnight else pd.NaT,
            }
        )
    return pd.DataFrame(rows, columns=LEVEL_COLUMNS)


def break_frame(df: pd.DataFrame, facts: list[tuple[str, str, str]]) -> pd.DataFrame:
    rows = []
    for direction, day, clock in facts:
        broke_at = pd.Timestamp(et_utc(day, clock))
        rows.append(
            {
                "direction": direction,
                "level": 1.09900 if direction == "bullish" else 1.10100,
                "swing_time": broke_at - pd.Timedelta(minutes=60),
                "swing_confirmed_at": broke_at - pd.Timedelta(minutes=15),
                "broke_at": broke_at,
                "kind": "first",
            }
        )
    return pd.DataFrame(rows, columns=BREAK_COLUMNS)


def trend_series(df: pd.DataFrame, state: str = "up") -> pd.Series:
    return pd.Series(state, index=df.index, dtype="object")


def long_fixture(
    *,
    day: str = DAY,
    sweep_clock: str = "10:00",
    breaks: list[str] | None = None,
    entry_prices: dict[str, float] | None = None,
    sweep_values: tuple[float, float, float, float] = (
        1.09950,
        1.09960,
        1.09880,
        1.09950,
    ),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    df = flat_day(day)
    set_candle(df, day, sweep_clock, *sweep_values)
    break_clocks = breaks or ["10:30"]
    entry_prices = entry_prices or {}
    break_facts = []
    for clock in break_clocks:
        if clock != sweep_clock:
            set_candle(df, day, clock, 1.09950, 1.10000, 1.09950, 1.09990)
        break_facts.append(("bullish", day, clock))
        entry_clock = (
            datetime.combine(date.fromisoformat(day), time.fromisoformat(clock), tzinfo=ET)
            + timedelta(minutes=15)
        ).time().strftime("%H:%M")
        entry_price = entry_prices.get(entry_clock, 1.09990)
        if entry_clock != sweep_clock:
            set_candle(
                df,
                day,
                entry_clock,
                entry_price,
                entry_price,
                entry_price,
                entry_price,
            )
    levels = level_frame([day])
    breaks_frame = break_frame(df, break_facts)
    return df, levels, breaks_frame, trend_series(df)


def plan_for(
    df: pd.DataFrame,
    levels: pd.DataFrame,
    breaks: pd.DataFrame,
    trend: pd.Series,
    **kwargs: object,
) -> pd.DataFrame:
    return find_r3_sweep_plans(
        df,
        levels=levels,
        breaks=breaks,
        trend=trend,
        **kwargs,
    )


def assert_long_plan(
    plans: pd.DataFrame,
    *,
    start: str,
    stop: float,
    plan_id: str = "R3S-2026-01-14",
) -> None:
    assert len(plans) == 1
    plan = plans.iloc[0]
    assert plan["side"] == "long"
    assert plan["order_type"] == "market"
    assert plan["start_time"] == pd.Timestamp(start, tz="UTC")
    assert pd.isna(plan["entry_price"])
    assert plan["stop_price"] == pytest.approx(stop, abs=1e-12)
    assert plan["target_r"] == 2.0
    assert pd.isna(plan["target_price"])
    assert plan["valid_candles"] == 1
    assert plan["time_exit_at"] == pd.Timestamp("2026-01-14 20:45", tz="UTC")
    assert plan["plan_id"] == plan_id
    assert plan["min_risk_pips"] == 5.0
    assert plan["max_risk_pips"] == 30.0
    assert plan["zone_base_time"] is pd.NaT or pd.isna(plan["zone_base_time"])
    assert plan["zone_known_at"] is pd.NaT or pd.isna(plan["zone_known_at"])
    assert pd.isna(plan["zone_low"])
    assert pd.isna(plan["zone_high"])
    assert pd.isna(plan["touch_time"])
    assert plan["htf_state"] == "up"


def assert_empty(plans: pd.DataFrame) -> None:
    assert plans.empty
    assert list(plans.columns) == list(PLAN_COLUMNS)


def test_h1_hand_computed_long_plan_and_funnel() -> None:
    df, levels, breaks, trend = long_fixture()
    plans = plan_for(df, levels, breaks, trend)

    assert list(plans.columns) == list(PLAN_COLUMNS)
    assert_long_plan(
        plans,
        start="2026-01-14 15:45",
        stop=1.09860,
    )
    assert plans.iloc[0]["risk_pips"] == pytest.approx(14.2, abs=1e-9)
    assert plans.iloc[0]["confirm_time"] == pd.Timestamp("2026-01-14 15:30", tz="UTC")
    assert r3_sweep_funnel(df, levels=levels, breaks=breaks, trend=trend) == {
        "dates_with_data": 1,
        "sweeps": 1,
        "with_break": 1,
        "trend_ok": 1,
        "entry_ok": 1,
        "risk_ok": 1,
        "plans": 1,
    }


@pytest.mark.parametrize(
    ("sweep_clock", "break_clock", "expected_start", "expected_sweeps", "entry_ok"),
    [
        ("09:30", "09:45", "15:00", 1, 1),
        ("09:15", "09:30", None, 0, 0),
        ("11:15", "11:30", "16:45", 1, 1),
        ("11:30", "11:45", None, 0, 0),
        ("11:15", "11:45", None, 1, 0),
    ],
)
def test_h2_sweep_and_entry_window_edges(
    sweep_clock: str,
    break_clock: str,
    expected_start: str | None,
    expected_sweeps: int,
    entry_ok: int,
) -> None:
    df, levels, _, trend = long_fixture(
        sweep_clock=sweep_clock,
        breaks=[break_clock],
    )
    breaks = break_frame(df, [("bullish", DAY, break_clock)])
    plans = plan_for(df, levels, breaks, trend)
    funnel = r3_sweep_funnel(df, levels=levels, breaks=breaks, trend=trend)

    if expected_start is None:
        assert_empty(plans)
    else:
        assert_long_plan(
            plans,
            start=f"2026-01-14 {expected_start}",
            stop=1.09860,
        )
    assert funnel["sweeps"] == expected_sweeps
    assert funnel["entry_ok"] == entry_ok
    if sweep_clock == "11:15" and break_clock == "11:45":
        assert funnel["with_break"] == 1
        assert funnel["trend_ok"] == 1


@pytest.mark.parametrize(
    ("sweep_values", "expected"),
    [
        ((1.09950, 1.09960, 1.09880, 1.09890), False),
        ((1.09950, 1.09960, 1.09880, 1.09900), True),
        ((1.09950, 1.09960, 1.09900, 1.09950), False),
        ((1.09950, 1.09960, 1.09899, 1.09900), True),
    ],
)
def test_h3_sweep_strict_low_and_close_back(
    sweep_values: tuple[float, float, float, float],
    expected: bool,
) -> None:
    df, levels, breaks, trend = long_fixture(sweep_values=sweep_values)

    plans = plan_for(df, levels, breaks, trend)

    if expected:
        assert len(plans) == 1
    else:
        assert_empty(plans)


@pytest.mark.parametrize(
    ("sweep_clock", "break_clock", "max_break_candles", "expected", "with_break"),
    [
        ("10:00", "10:00", 8, False, 0),
        ("10:00", "09:45", 8, False, 0),
        ("10:00", "10:30", 2, True, 1),
        ("10:00", "10:30", 1, False, 0),
        ("10:00", "11:00", 8, True, 1),
        ("10:00", "12:15", 8, False, 0),
    ],
)
def test_h4_first_break_position_and_limit(
    sweep_clock: str,
    break_clock: str,
    max_break_candles: int,
    expected: bool,
    with_break: int,
) -> None:
    df, levels, _, trend = long_fixture(sweep_clock=sweep_clock, breaks=[break_clock])
    breaks = break_frame(df, [("bullish", DAY, break_clock)])

    arguments = (
        {"max_break_candles": max_break_candles}
        if max_break_candles != 8
        else {}
    )
    plans = plan_for(df, levels, breaks, trend, **arguments)
    funnel = r3_sweep_funnel(df, levels=levels, breaks=breaks, trend=trend, **arguments)
    assert funnel["with_break"] == with_break
    if expected:
        assert len(plans) == 1
    else:
        assert_empty(plans)


def test_h5_only_first_break_is_considered_after_risk_rejection() -> None:
    df, levels, _, trend = long_fixture(
        breaks=["10:30", "11:00"],
        entry_prices={"10:45": 1.10200, "11:15": 1.09990},
    )
    breaks = break_frame(
        df,
        [("bullish", DAY, "10:30"), ("bullish", DAY, "11:00")],
    )

    plans = plan_for(df, levels, breaks, trend)
    funnel = r3_sweep_funnel(df, levels=levels, breaks=breaks, trend=trend)

    assert_empty(plans)
    assert funnel["with_break"] == 1
    assert funnel["risk_ok"] == 0


def test_h6_rejected_sweep_does_not_block_later_setup() -> None:
    df = flat_day(DAY)
    set_candle(df, DAY, "09:45", 1.09950, 1.09960, 1.09880, 1.09950)
    set_candle(df, DAY, "10:00", 1.09950, 1.10000, 1.09950, 1.09990)
    set_candle(df, DAY, "10:15", 1.10200, 1.10200, 1.10200, 1.10200)
    set_candle(df, DAY, "10:30", 1.09950, 1.09960, 1.09880, 1.09950)
    set_candle(df, DAY, "10:45", 1.09950, 1.10000, 1.09950, 1.09990)
    set_candle(df, DAY, "11:00", 1.09990, 1.09990, 1.09990, 1.09990)
    levels = level_frame([DAY])
    breaks = break_frame(
        df,
        [("bullish", DAY, "10:00"), ("bullish", DAY, "10:45")],
    )
    trend = trend_series(df)

    plans = plan_for(df, levels, breaks, trend)
    funnel = r3_sweep_funnel(df, levels=levels, breaks=breaks, trend=trend)

    assert_long_plan(plans, start="2026-01-14 16:00", stop=1.09860)
    assert funnel["risk_ok"] == 1
    assert funnel["plans"] == 1


def test_h7_earliest_valid_entry_wins() -> None:
    df = flat_day(DAY)
    for clock, entry_clock in (("09:45", "10:15"), ("10:45", "11:15")):
        set_candle(df, DAY, clock, 1.09950, 1.09960, 1.09880, 1.09950)
        break_clock = (
            datetime.combine(date.fromisoformat(DAY), time.fromisoformat(clock), tzinfo=ET)
            + timedelta(minutes=15)
        ).time().strftime("%H:%M")
        set_candle(df, DAY, break_clock, 1.09950, 1.10000, 1.09950, 1.09990)
        set_candle(df, DAY, entry_clock, 1.09990, 1.09990, 1.09990, 1.09990)
    levels = level_frame([DAY])
    breaks = break_frame(
        df,
        [("bullish", DAY, "10:00"), ("bullish", DAY, "11:00")],
    )
    trend = trend_series(df)

    plans = plan_for(df, levels, breaks, trend)
    funnel = r3_sweep_funnel(df, levels=levels, breaks=breaks, trend=trend)

    assert_long_plan(plans, start="2026-01-14 15:15", stop=1.09860)
    assert funnel["risk_ok"] == 2
    assert funnel["plans"] == 1


def test_h8_equal_entry_uses_most_recent_sweep() -> None:
    df = flat_day(DAY)
    set_candle(df, DAY, "10:00", 1.09950, 1.09960, 1.09880, 1.09950)
    set_candle(df, DAY, "10:15", 1.09950, 1.09960, 1.09870, 1.09950)
    set_candle(df, DAY, "10:30", 1.09950, 1.10000, 1.09950, 1.09990)
    set_candle(df, DAY, "10:45", 1.09990, 1.09990, 1.09990, 1.09990)
    levels = level_frame([DAY])
    breaks = break_frame(df, [("bullish", DAY, "10:30")])
    trend = trend_series(df)

    plans = plan_for(df, levels, breaks, trend)
    funnel = r3_sweep_funnel(df, levels=levels, breaks=breaks, trend=trend)

    assert_long_plan(plans, start="2026-01-14 15:45", stop=1.09850)
    assert plans.iloc[0]["risk_pips"] == pytest.approx(15.2, abs=1e-9)
    assert funnel["risk_ok"] == 2


@pytest.mark.parametrize(
    ("entry_open", "expected"),
    [
        (1.09898, True),
        (1.09897, False),
        (1.10148, True),
        (1.10149, False),
    ],
)
def test_h9_unrounded_cost_adjusted_risk_boundaries(
    entry_open: float,
    expected: bool,
) -> None:
    df, levels, breaks, trend = long_fixture(
        entry_prices={"10:45": entry_open},
    )

    plans = plan_for(df, levels, breaks, trend)

    expected_risk = (entry_open + 0.00012 - 1.09860) / PIP
    if expected:
        assert len(plans) == 1
        assert plans.iloc[0]["risk_pips"] == pytest.approx(expected_risk, abs=1e-9)
    else:
        assert_empty(plans)


@pytest.mark.parametrize(
    ("sweep_state", "break_state", "expected"),
    [
        ("none", "none", False),
        ("down", "down", False),
        ("up", "down", False),
        ("down", "up", True),
    ],
)
def test_h10_trend_is_checked_at_break_candle(
    sweep_state: str,
    break_state: str,
    expected: bool,
) -> None:
    df, levels, breaks, trend = long_fixture()
    if sweep_state == "none":
        trend[:] = "none"
    elif sweep_state == "down":
        trend[:] = "down"
    if sweep_state in ("up", "down"):
        break_pos = df.index.get_loc(pd.Timestamp(et_utc(DAY, "10:30")))
        trend.iloc[break_pos:] = break_state

    plans = plan_for(df, levels, breaks, trend)
    funnel = r3_sweep_funnel(df, levels=levels, breaks=breaks, trend=trend)

    if expected:
        assert len(plans) == 1
    else:
        assert_empty(plans)
    if not expected:
        assert funnel["trend_ok"] == 0


def short_fixture(
    *,
    sweep_values: tuple[float, float, float, float] = (
        1.10050,
        1.10120,
        1.10040,
        1.10050,
    ),
    close: float | None = None,
    high: float | None = None,
    break_direction: str = "bearish",
    trend_state: str = "down",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    df = flat_day(DAY)
    values = list(sweep_values)
    if close is not None:
        values[3] = close
    if high is not None:
        values[1] = high
    set_candle(df, DAY, "10:00", *values)
    set_candle(df, DAY, "10:30", 1.10050, 1.10080, 1.10020, 1.10030)
    set_candle(df, DAY, "10:45", 1.10010, 1.10010, 1.10010, 1.10010)
    levels = level_frame([DAY])
    breaks = break_frame(df, [(break_direction, DAY, "10:30")])
    return df, levels, breaks, trend_series(df, trend_state)


@pytest.mark.parametrize(
    ("close", "high", "direction", "trend_state", "expected"),
    [
        (None, None, "bearish", "down", True),
        (None, None, "bearish", "up", False),
        (None, None, "bullish", "down", False),
        (1.10100, None, "bearish", "down", True),
        (1.10110, None, "bearish", "down", False),
        (None, 1.10100, "bearish", "down", False),
        (1.10100, 1.10101, "bearish", "down", True),
    ],
)
def test_h11_short_mirror(
    close: float | None,
    high: float | None,
    direction: str,
    trend_state: str,
    expected: bool,
) -> None:
    df, levels, breaks, trend = short_fixture(
        close=close,
        high=high,
        break_direction=direction,
        trend_state=trend_state,
    )

    plans = plan_for(df, levels, breaks, trend)

    if expected:
        assert len(plans) == 1
        plan = plans.iloc[0]
        assert plan["side"] == "short"
        assert plan["order_type"] == "market"
        assert plan["start_time"] == pd.Timestamp("2026-01-14 15:45", tz="UTC")
        assert pd.isna(plan["entry_price"])
        expected_stop = (high if high is not None else 1.10120) + 0.0002
        assert plan["stop_price"] == pytest.approx(expected_stop, abs=1e-12)
        assert plan["target_r"] == 2.0
        assert plan["time_exit_at"] == pd.Timestamp("2026-01-14 20:45", tz="UTC")
        assert plan["plan_id"] == "R3S-2026-01-14"
        expected_risk = (
            expected_stop - (1.10010 - 0.00002)
        ) / PIP
        assert plan["risk_pips"] == pytest.approx(expected_risk, abs=1e-9)
    else:
        assert_empty(plans)


@pytest.mark.parametrize(
    ("known_at", "expected"),
    [
        ("10:15", False),
        ("09:30", True),
        ("10:00", True),
    ],
)
def test_h12_level_known_at_and_equality(
    known_at: str,
    expected: bool,
) -> None:
    df, _, breaks, trend = long_fixture()
    levels = level_frame([DAY], known_at=known_at)

    plans = plan_for(df, levels, breaks, trend)

    if expected:
        assert len(plans) == 1
    else:
        assert_empty(plans)


@pytest.mark.parametrize("source", ["previous", "overnight"])
def test_h13_previous_day_or_overnight_level_is_enough(
    source: str,
) -> None:
    df, _, breaks, trend = long_fixture()
    levels = level_frame([DAY], source=source)

    plans = plan_for(df, levels, breaks, trend)

    assert len(plans) == 1


def fixture_days(
    days: list[str],
    *,
    with_plans: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    df = pd.concat([flat_day(day) for day in days]).sort_index()
    facts: list[tuple[str, str, str]] = []
    for day in with_plans:
        set_candle(df, day, "10:00", 1.09950, 1.09960, 1.09880, 1.09950)
        set_candle(df, day, "10:30", 1.09950, 1.10000, 1.09950, 1.09990)
        set_candle(df, day, "10:45", 1.09990, 1.09990, 1.09990, 1.09990)
        facts.append(("bullish", day, "10:30"))
    levels = level_frame(days)
    breaks = break_frame(df, facts)
    return df, levels, breaks, trend_series(df)


def independent_counts(df: pd.DataFrame, plans: pd.DataFrame) -> dict[str, object]:
    if len(df):
        first_year = df.index[0].tz_convert("UTC").year
        last_year = df.index[-1].tz_convert("UTC").year
        per_year = {year: 0 for year in range(first_year, last_year + 1)}
    else:
        per_year = {}
    long_count = 0
    short_count = 0
    for plan in plans.to_dict(orient="records"):
        per_year[plan["start_time"].year] += 1
        if plan["side"] == "long":
            long_count += 1
        else:
            short_count += 1
    return {
        "plans": len(plans),
        "long": long_count,
        "short": short_count,
        "per_year": per_year,
    }


def test_h14_two_days_and_year_counts_use_injected_inputs() -> None:
    df, levels, breaks, trend = fixture_days(
        ["2026-01-14", "2026-01-15"],
        with_plans={"2026-01-14", "2026-01-15"},
    )
    injected = {"levels": levels, "breaks": breaks, "trend": trend}

    plans = find_r3_sweep_plans(df, **injected)
    counts = count_r3_sweep(df, **injected)

    assert list(plans["plan_id"]) == ["R3S-2026-01-14", "R3S-2026-01-15"]
    assert counts == {"plans": 2, "long": 2, "short": 0, "per_year": {2026: 2}}
    assert counts == independent_counts(
        df,
        find_r3_sweep_plans(df, **injected),
    )

    spanning, span_levels, span_breaks, span_trend = fixture_days(
        ["2025-12-31", "2026-01-14"],
        with_plans={"2026-01-14"},
    )
    span_inputs = {
        "levels": span_levels,
        "breaks": span_breaks,
        "trend": span_trend,
    }
    span_plans = find_r3_sweep_plans(spanning, **span_inputs)
    span_counts = count_r3_sweep(spanning, **span_inputs)
    assert span_counts == {
        "plans": 1,
        "long": 1,
        "short": 0,
        "per_year": {2025: 0, 2026: 1},
    }
    assert span_counts == independent_counts(spanning, span_plans)


def test_h15_timezone_precision_immutability_and_empty_output() -> None:
    df, levels, breaks, trend = long_fixture()
    assert str(df.index.dtype) == "datetime64[us, UTC]"
    original = df.copy(deep=True)
    baseline = plan_for(df, levels, breaks, trend)

    local_df = df.copy()
    local_df.index = local_df.index.tz_convert(ET)
    local_plans = plan_for(local_df, levels, breaks, trend)
    ns_df = df.copy()
    ns_df.index = ns_df.index.as_unit("ns")
    ns_trend = trend.copy()
    ns_trend.index = ns_trend.index.as_unit("ns")
    ns_plans = plan_for(ns_df, levels, breaks, ns_trend)

    pd.testing.assert_frame_equal(baseline, local_plans)
    pd.testing.assert_frame_equal(baseline, ns_plans)
    pd.testing.assert_frame_equal(df, original)

    naive = df.copy()
    naive.index = naive.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        find_r3_sweep_plans(naive)

    empty = pd.DataFrame(
        {
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
        },
        index=pd.DatetimeIndex([], tz="UTC").as_unit("us"),
    )
    assert_empty(find_r3_sweep_plans(empty))


def test_h16_summer_dst_uses_new_york_wall_times() -> None:
    day = "2026-07-15"
    df, levels, breaks, trend = long_fixture(day=day)

    plans = plan_for(df, levels, breaks, trend)

    assert len(plans) == 1
    plan = plans.iloc[0]
    assert plan["start_time"] == pd.Timestamp("2026-07-15 14:45", tz="UTC")
    assert plan["time_exit_at"] == pd.Timestamp("2026-07-15 19:45", tz="UTC")
    assert plan["plan_id"] == "R3S-2026-07-15"
    assert r3_sweep_funnel(df, levels=levels, breaks=breaks, trend=trend)[
        "dates_with_data"
    ] == 1


def detector_inputs(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    source = df.copy(deep=True)
    source.index = source.index.tz_convert("UTC").as_unit("ns")
    levels = detect_session_levels(source)
    breaks = detect_structure_breaks(source, left=3, right=3)
    higher = resample_ohlcv_et(source, "4h")
    higher["state"] = htf_trend_state(higher, left=3, right=3)["state"]
    trend = align_htf_to_ltf(source.index, higher, columns=["state"])["state"]
    return levels, breaks, trend


def seeded_frames(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days: list[date] = []
    current_day = date(2023, 1, 2)
    while len(days) < 200:
        if current_day.weekday() < 5:
            days.append(current_day)
        current_day += timedelta(days=1)

    rows: list[tuple[datetime, float, float, float, float]] = []
    close = 1.10
    for day in days:
        day_start = datetime.combine(day, time(), tzinfo=UTC)
        for position in range(96):
            timestamp = day_start + timedelta(minutes=15 * position)
            log_return = float(rng.normal(0.0, 0.0004))
            next_close = close * math.exp(log_return)
            open_price = round(close, 5)
            high = round(max(close, next_close) + abs(rng.normal(0.0, 0.00005)), 5)
            low = round(min(close, next_close) - abs(rng.normal(0.0, 0.00005)), 5)
            close = round(next_close, 5)
            rows.append((timestamp, open_price, high, low, close))

    removal_rng = np.random.default_rng(seed + 100)
    keep = removal_rng.random(len(rows)) >= 0.005
    rows = [row for row, keep_row in zip(rows, keep) if keep_row]
    index = pd.DatetimeIndex([row[0] for row in rows], tz="UTC").as_unit("us")
    return pd.DataFrame(
        {
            "open": [row[1] for row in rows],
            "high": [row[2] for row in rows],
            "low": [row[3] for row in rows],
            "close": [row[4] for row in rows],
            "volume": np.ones(len(rows)),
        },
        index=index,
    )


def _python_utc(value: object) -> datetime | None:
    if pd.isna(value):
        return None
    timestamp = pd.Timestamp(value)
    if timestamp.tz is None:
        return None
    return timestamp.to_pydatetime().astimezone(UTC)


def reference_find(
    df: pd.DataFrame,
    levels: pd.DataFrame,
    breaks: pd.DataFrame,
    trend: pd.Series,
    *,
    max_break_candles: int = 8,
    target_r: float = 2.0,
    stop_pips: float = 2.0,
    pip_size: float = PIP,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    index = [timestamp.to_pydatetime().astimezone(UTC) for timestamp in df.index]
    bars: list[dict[str, float]] = []
    for _, row in df.iterrows():
        bars.append(
            {
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            }
        )
    local = [timestamp.astimezone(ET) for timestamp in index]
    trading_labels = [
        (timestamp.replace(tzinfo=None) + timedelta(hours=7)).date()
        for timestamp in local
    ]
    positions = {timestamp: position for position, timestamp in enumerate(index)}
    day_levels: dict[date, dict[str, list[tuple[float, datetime | None]]]] = {}
    for row in levels.to_dict(orient="records"):
        day = pd.Timestamp(row["trading_day"]).date()
        day_levels[day] = {"low": [], "high": []}
        for side, value_name, known_name in (
            ("low", "overnight_low", "overnight_known_at"),
            ("low", "prev_day_low", "prev_day_known_at"),
            ("high", "overnight_high", "overnight_known_at"),
            ("high", "prev_day_high", "prev_day_known_at"),
        ):
            value = row[value_name]
            if pd.isna(value):
                continue
            day_levels[day][side].append(
                (float(value), _python_utc(row[known_name]))
            )

    break_positions: dict[str, list[int]] = {"bullish": [], "bearish": []}
    for row in breaks.to_dict(orient="records"):
        direction = row["direction"]
        broke_at = _python_utc(row["broke_at"])
        if direction in break_positions and broke_at in positions:
            break_positions[direction].append(positions[broke_at])
    for values in break_positions.values():
        values.sort()
    states = trend.to_list()

    funnel = {
        "dates_with_data": len(set(trading_labels)),
        "sweeps": 0,
        "with_break": 0,
        "trend_ok": 0,
        "entry_ok": 0,
        "risk_ok": 0,
        "plans": 0,
    }
    chosen: dict[date, tuple[tuple[int, int], dict[str, object]]] = {}
    for sweep_position, local_sweep in enumerate(local):
        if not time(9, 30) <= local_sweep.time() <= time(11, 15):
            continue
        candidates = day_levels.get(local_sweep.date())
        if candidates is None:
            continue
        for side in ("long", "short"):
            side_levels = candidates["low" if side == "long" else "high"]
            crossed = False
            for value, known_at in side_levels:
                if known_at is None or known_at > index[sweep_position]:
                    continue
                bar = bars[sweep_position]
                if side == "long":
                    crossed = bar["low"] < value and bar["close"] >= value
                else:
                    crossed = bar["high"] > value and bar["close"] <= value
                if crossed:
                    break
            if not crossed:
                continue
            funnel["sweeps"] += 1

            expected_direction = "bullish" if side == "long" else "bearish"
            break_position = None
            for possible in break_positions[expected_direction]:
                if possible > sweep_position:
                    if possible <= sweep_position + max_break_candles:
                        break_position = possible
                    break
            if break_position is None:
                continue
            funnel["with_break"] += 1

            expected_state = "up" if side == "long" else "down"
            if states[break_position] != expected_state:
                continue
            funnel["trend_ok"] += 1

            entry_time = index[break_position] + timedelta(minutes=15)
            entry_position = positions.get(entry_time)
            if entry_position is None:
                continue
            local_entry = local[entry_position]
            if not time(9, 30) <= local_entry.time() <= time(11, 45):
                continue
            funnel["entry_ok"] += 1

            sweep = bars[sweep_position]
            entry = bars[entry_position]
            if side == "long":
                stop = sweep["low"] - stop_pips * pip_size
                fill = entry["open"] + 1.0 * pip_size + 0.2 * pip_size
                risk = fill - stop
            else:
                stop = sweep["high"] + stop_pips * pip_size
                fill = entry["open"] - 0.2 * pip_size
                risk = stop - fill
            risk_pips = risk / pip_size
            if risk <= 0 or risk_pips < 5.0 - 1e-9 or risk_pips > 30.0 + 1e-9:
                continue
            funnel["risk_ok"] += 1

            entry_day = trading_labels[entry_position]
            exit_time = datetime.combine(entry_day, time(15, 45), tzinfo=ET).astimezone(UTC)
            plan = {
                "side": side,
                "start_time": index[entry_position],
                "entry_price": np.nan,
                "stop_price": stop,
                "target_r": target_r,
                "time_exit_at": exit_time,
                "plan_id": f"R3S-{entry_day.isoformat()}",
            }
            selection_key = (entry_position, -sweep_position)
            if entry_day not in chosen or selection_key < chosen[entry_day][0]:
                chosen[entry_day] = (selection_key, plan)

    plans = [
        selected[1]
        for selected in sorted(chosen.values(), key=lambda item: item[0][0])
    ]
    funnel["plans"] = len(plans)
    return plans, funnel


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_h17_h19_seeded_detector_injection_and_independent_reference(seed: int) -> None:
    df = seeded_frames(seed)
    levels, breaks, trend = detector_inputs(df)

    default_plans = find_r3_sweep_plans(df)
    injected_plans = find_r3_sweep_plans(
        df,
        levels=levels,
        breaks=breaks,
        trend=trend,
    )
    pd.testing.assert_frame_equal(default_plans, injected_plans)

    reference, reference_funnel = reference_find(df, levels, breaks, trend)
    assert len(default_plans) == len(reference)
    for actual, expected in zip(default_plans.to_dict(orient="records"), reference):
        assert actual["side"] == expected["side"]
        assert actual["start_time"].to_pydatetime().astimezone(UTC) == expected["start_time"]
        assert pd.isna(actual["entry_price"])
        assert pd.isna(expected["entry_price"])
        assert actual["stop_price"] == pytest.approx(expected["stop_price"], abs=1e-12)
        assert actual["target_r"] == pytest.approx(expected["target_r"], abs=1e-12)
        assert actual["time_exit_at"].to_pydatetime().astimezone(UTC) == expected["time_exit_at"]
        assert actual["plan_id"] == expected["plan_id"]
    assert r3_sweep_funnel(df) == reference_funnel


def test_h19_seeded_plan_total_and_h20_funnel_count_invariants() -> None:
    frames = [seeded_frames(seed) for seed in range(1, 6)]
    plan_frames = [find_r3_sweep_plans(df) for df in frames]
    total = sum(len(plans) for plans in plan_frames)
    long_count = sum(int((plans["side"] == "long").sum()) for plans in plan_frames)
    short_count = sum(int((plans["side"] == "short").sum()) for plans in plan_frames)
    assert total >= 20
    assert long_count >= 3
    assert short_count >= 3

    for df, plans in zip(frames, plan_frames):
        funnel = r3_sweep_funnel(df)
        assert funnel["plans"] == len(plans)
        stages = [
            "sweeps",
            "with_break",
            "trend_ok",
            "entry_ok",
            "risk_ok",
            "plans",
        ]
        assert all(
            funnel[current] <= funnel[previous]
            for previous, current in zip(stages, stages[1:])
        )
        counts = count_r3_sweep(df)
        assert sum(counts["per_year"].values()) == counts["plans"]
        assert counts["long"] + counts["short"] == counts["plans"]

    zero_years = pd.concat(
        [
            flat_day("2023-01-02").iloc[[0]],
            flat_day("2025-01-02").iloc[[0]],
        ]
    )
    zero_counts = count_r3_sweep(zero_years)
    assert zero_counts["per_year"] == {2023: 0, 2024: 0, 2025: 0}
    assert zero_counts["plans"] == 0


def test_h21_engine_fills_all_seeded_plans_without_holdout() -> None:
    for seed in range(1, 6):
        df = seeded_frames(seed)
        assert df.index.max() < HOLDOUT_START
        plans = find_r3_sweep_plans(df)
        trades = run_backtest(df, plans, allow_holdout=False)

        assert len(trades) == len(plans)
        assert (trades["status"] == "filled").all()
        assert not trades["status"].str.startswith("skipped").any()
        assert not (trades["status"] == "unfilled_expired").any()
        for plan in plans.to_dict(orient="records"):
            trade = trades.loc[trades["plan_id"] == plan["plan_id"]].iloc[0]
            assert trade["fill_time"] == plan["start_time"]
            assert trade["exit_time"] <= plan["time_exit_at"] + pd.Timedelta(minutes=15)
            assert not pd.isna(trade["exit_price"])


def test_h22_no_lookahead_and_entry_truncation() -> None:
    compare_columns = (
        "plan_id",
        "side",
        "start_time",
        "entry_price",
        "stop_price",
        "target_r",
        "time_exit_at",
    )
    price_and_volume = ["open", "high", "low", "close", "volume"]

    tested = 0
    tested_longs = 0
    tested_shorts = 0
    for seed in (1, 2, 3, 4, 5):
        df = seeded_frames(seed)
        plans = find_r3_sweep_plans(df)
        for plan in plans.iloc[:25].to_dict(orient="records"):
            tested += 1
            if plan["side"] == "long":
                tested_longs += 1
            else:
                tested_shorts += 1
            entry_time = plan["start_time"]
            entry_position = int(df.index.get_loc(entry_time))
            altered = df.copy(deep=True)
            altered.iloc[
                entry_position,
                altered.columns.get_indexer(["high", "low", "close"]),
            ] = -999.0
            altered.iloc[
                entry_position + 1 :,
                altered.columns.get_indexer(price_and_volume),
            ] = -999.0

            changed_plans = find_r3_sweep_plans(altered)
            matching = changed_plans.loc[
                changed_plans["plan_id"] == plan["plan_id"]
            ]
            assert len(matching) == 1
            for column in compare_columns:
                if pd.isna(plan[column]):
                    assert pd.isna(matching.iloc[0][column])
                else:
                    assert matching.iloc[0][column] == plan[column]

            truncated = df.loc[:entry_time]
            truncated_plans = find_r3_sweep_plans(truncated)
            truncated_match = truncated_plans.loc[
                truncated_plans["plan_id"] == plan["plan_id"]
            ]
            assert len(truncated_match) == 1
            for column in compare_columns:
                if pd.isna(plan[column]):
                    assert pd.isna(truncated_match.iloc[0][column])
                else:
                    assert truncated_match.iloc[0][column] == plan[column]
    assert tested >= 10
    assert tested_longs >= 2
    assert tested_shorts >= 2


def wide_sweep_fixture(
    *,
    trend_changes: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    df = flat_day(DAY)
    set_candle(df, DAY, "10:00", 1.10000, 1.10120, 1.09880, 1.10000)
    set_candle(df, DAY, "10:30", 1.09950, 1.10000, 1.09950, 1.09990)
    set_candle(df, DAY, "10:45", 1.10000, 1.10000, 1.10000, 1.10000)
    set_candle(df, DAY, "11:00", 1.10050, 1.10080, 1.10020, 1.10030)
    set_candle(df, DAY, "11:15", 1.10000, 1.10000, 1.10000, 1.10000)
    levels = level_frame([DAY])
    facts = [("bullish", DAY, "10:30")]
    if trend_changes:
        facts.append(("bearish", DAY, "11:00"))
    breaks = break_frame(df, facts)
    trend = trend_series(df, "up")
    if trend_changes:
        trend.iloc[df.index.get_loc(pd.Timestamp(et_utc(DAY, "11:00"))) :] = "down"
    return df, levels, breaks, trend


def test_w1_same_candle_both_sweeps_only_up_trend_plan() -> None:
    df, levels, breaks, trend = wide_sweep_fixture()

    plans = plan_for(df, levels, breaks, trend)
    funnel = r3_sweep_funnel(df, levels=levels, breaks=breaks, trend=trend)

    assert funnel == {
        "dates_with_data": 1,
        "sweeps": 2,
        "with_break": 1,
        "trend_ok": 1,
        "entry_ok": 1,
        "risk_ok": 1,
        "plans": 1,
    }
    assert_long_plan(plans, start="2026-01-14 15:45", stop=1.09860)
    assert plans.iloc[0]["risk_pips"] == pytest.approx(15.2, abs=1e-9)


def test_w2_opposite_sides_with_different_break_times_select_earliest() -> None:
    df, levels, breaks, trend = wide_sweep_fixture(trend_changes=True)

    plans = plan_for(df, levels, breaks, trend)
    funnel = r3_sweep_funnel(df, levels=levels, breaks=breaks, trend=trend)

    assert funnel == {
        "dates_with_data": 1,
        "sweeps": 2,
        "with_break": 2,
        "trend_ok": 2,
        "entry_ok": 2,
        "risk_ok": 2,
        "plans": 1,
    }
    assert_long_plan(plans, start="2026-01-14 15:45", stop=1.09860)


def test_h23_fixture_index_uses_microseconds() -> None:
    df, _, _, _ = long_fixture()
    assert df.index.dtype == pd.DatetimeTZDtype(unit="us", tz="UTC")


def test_h24_count_report_gate_and_script_scope() -> None:
    funnel = {
        "dates_with_data": 4,
        "sweeps": 3,
        "with_break": 2,
        "trend_ok": 2,
        "entry_ok": 2,
        "risk_ok": 1,
        "plans": 1,
    }
    counts = {"plans": 130, "long": 70, "short": 60, "per_year": {2023: 130}}

    from scripts.count_r3_sweep_dev import format_count_report

    report130 = format_count_report(funnel, counts, np.array([14.2]))
    report129 = format_count_report(
        funnel,
        {"plans": 129, "long": 70, "short": 59, "per_year": {2023: 129}},
        np.array([14.2]),
    )
    for key in funnel:
        assert f"{key}: " in report130
    assert "COUNT GATE (>= 130 development plans): MET" in report130
    assert "COUNT GATE (>= 130 development plans): NOT MET" in report129

    source = Path("scripts/count_r3_sweep_dev.py").read_text(encoding="utf-8")
    assert "run_backtest" not in source
    assert "summarize_trades" not in source
