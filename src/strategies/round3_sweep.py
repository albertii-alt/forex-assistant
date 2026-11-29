"""R3-SWEEP setup discovery; emits plans without simulating trades."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from numbers import Integral, Real
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.data.resample_et import align_htf_to_ltf, resample_ohlcv_et, trading_day
from src.detectors.session_levels import detect_session_levels
from src.detectors.structure import OUTPUT_COLUMNS as BREAK_COLUMNS
from src.detectors.structure import detect_structure_breaks
from src.detectors.trend import htf_trend_state
from src.strategies.candidate_a import LEVEL_COLUMNS
from src.strategies.candidate_b import PLAN_COLUMNS


ET = ZoneInfo("America/New_York")
SWEEP_START_ET = time(9, 30)
SWEEP_END_ET = time(11, 15)
ENTRY_START_ET = time(9, 30)
ENTRY_END_ET = time(11, 45)
TIME_EXIT_ET = time(15, 45)
CANDLE_DURATION = pd.Timedelta(minutes=15)
MIN_RISK_PIPS = 5.0
MAX_RISK_PIPS = 30.0
SPREAD_PIPS = 1.0
SLIPPAGE_PIPS = 0.2

UTC_COLUMNS = (
    "start_time",
    "time_exit_at",
    "zone_base_time",
    "zone_known_at",
    "touch_time",
    "confirm_time",
)
FLOAT_COLUMNS = (
    "entry_price",
    "stop_price",
    "target_r",
    "target_price",
    "min_risk_pips",
    "max_risk_pips",
    "risk_pips",
    "zone_low",
    "zone_high",
)


def _finite_number(
    name: str,
    value: object,
    *,
    minimum: float,
    strict: bool = False,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or (value <= minimum if strict else value < minimum)
    ):
        relation = "greater than" if strict else "greater than or equal to"
        raise ValueError(f"{name} must be finite and {relation} {minimum}")
    return float(value)


def _validate_df(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("df index must be a DatetimeIndex")
    if df.index.tz is None:
        raise ValueError("df index must be timezone-aware")
    missing = [column for column in ("open", "high", "low", "close") if column not in df]
    if missing:
        raise ValueError(f"df is missing required columns: {', '.join(missing)}")

    index = df.index.tz_convert("UTC").as_unit("ns")
    if not index.is_monotonic_increasing:
        raise ValueError("df index must be sorted")
    if index.has_duplicates:
        raise ValueError("df index must not contain duplicate candle opens")

    result = df.copy(deep=True)
    result.index = index
    try:
        prices = [
            result[column].to_numpy(dtype=np.float64, copy=True)
            for column in ("open", "high", "low", "close")
        ]
    except (TypeError, ValueError) as error:
        raise ValueError("df OHLC columns must contain numeric prices") from error
    if not all(np.isfinite(values).all() for values in prices):
        raise ValueError("df OHLC prices must be finite")
    if "volume" not in result.columns:
        result["volume"] = 1.0
    else:
        try:
            volume = result["volume"].to_numpy(dtype=np.float64, copy=True)
        except (TypeError, ValueError) as error:
            raise ValueError("df volume must contain numeric values") from error
        if not np.isfinite(volume).all():
            raise ValueError("df volume must be finite")
    return result


def _empty_plans() -> pd.DataFrame:
    result = pd.DataFrame(columns=PLAN_COLUMNS)
    result["trading_day"] = pd.Series(dtype="datetime64[ns]")
    result["plan_id"] = pd.Series(dtype="object")
    result["side"] = pd.Series(dtype="object")
    result["order_type"] = pd.Series(dtype="object")
    for column in UTC_COLUMNS:
        result[column] = pd.Series(dtype="datetime64[ns, UTC]")
    for column in FLOAT_COLUMNS:
        result[column] = pd.Series(dtype="float64")
    result["valid_candles"] = pd.Series(dtype="int64")
    result["htf_state"] = pd.Series(dtype="object")
    return result.loc[:, list(PLAN_COLUMNS)]


def _build_plans(rows: list[dict[str, object]]) -> pd.DataFrame:
    if not rows:
        return _empty_plans()
    result = pd.DataFrame(rows, columns=PLAN_COLUMNS)
    result["trading_day"] = pd.to_datetime(result["trading_day"]).astype(
        "datetime64[ns]"
    )
    for column in UTC_COLUMNS:
        result[column] = pd.to_datetime(result[column], utc=True).astype(
            "datetime64[ns, UTC]"
        )
    for column in FLOAT_COLUMNS:
        result[column] = result[column].astype("float64")
    result["valid_candles"] = result["valid_candles"].astype("int64")
    for column in ("plan_id", "side", "order_type", "htf_state"):
        result[column] = result[column].astype("object")
    return result.loc[:, list(PLAN_COLUMNS)].reset_index(drop=True)


def _as_utc(value: object) -> pd.Timestamp | None:
    if pd.isna(value):
        return None
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if timestamp.tz is None or str(timestamp.tz).upper() != "UTC":
        return None
    return timestamp.tz_convert("UTC").as_unit("ns")


def _validate_frame(
    frame: pd.DataFrame,
    required: tuple[str, ...] | list[str],
    name: str,
) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{name} must be a pandas DataFrame")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def _levels_by_day(
    levels: pd.DataFrame,
) -> dict[date, dict[str, list[tuple[float, pd.Timestamp | None]]]]:
    _validate_frame(levels, LEVEL_COLUMNS, "levels")
    result: dict[date, dict[str, list[tuple[float, pd.Timestamp | None]]]] = {}
    for row in levels.to_dict(orient="records"):
        day_value = row["trading_day"]
        if pd.isna(day_value):
            continue
        day = pd.Timestamp(day_value).date()
        if day in result:
            raise ValueError(f"levels contains duplicate trading_day {day.isoformat()}")

        day_levels: dict[str, list[tuple[float, pd.Timestamp | None]]] = {
            "low": [],
            "high": [],
        }
        for side, value_column, known_column in (
            ("low", "overnight_low", "overnight_known_at"),
            ("low", "prev_day_low", "prev_day_known_at"),
            ("high", "overnight_high", "overnight_known_at"),
            ("high", "prev_day_high", "prev_day_known_at"),
        ):
            try:
                level = np.nan if pd.isna(row[value_column]) else float(row[value_column])
            except (TypeError, ValueError) as error:
                raise ValueError(f"levels {value_column} must be numeric or NaN") from error
            known_at = _as_utc(row[known_column])
            day_levels[side].append((level, known_at))
        result[day] = day_levels
    return result


def _breaks_by_direction(
    breaks: pd.DataFrame,
    positions: dict[int, int],
) -> dict[str, list[int]]:
    _validate_frame(breaks, BREAK_COLUMNS, "breaks")
    rows: dict[str, list[tuple[int, int]]] = {"bullish": [], "bearish": []}
    for row_order, row in enumerate(breaks.to_dict(orient="records")):
        direction = row["direction"]
        if direction not in rows:
            continue
        broke_at = _as_utc(row["broke_at"])
        if broke_at is None:
            continue
        break_position = positions.get(broke_at.value)
        if break_position is not None:
            rows[direction].append((break_position, row_order))
    return {
        direction: [
            position
            for position, _ in sorted(entries, key=lambda entry: (entry[0], entry[1]))
        ]
        for direction, entries in rows.items()
    }


def _aligned_trend(
    df: pd.DataFrame,
    trend: pd.Series | None,
) -> pd.Series:
    index = df.index
    if trend is None:
        higher = resample_ohlcv_et(df, "4h")
        higher["state"] = htf_trend_state(
            higher,
            left=3,
            right=3,
        )["state"]
        return align_htf_to_ltf(index, higher, columns=["state"])["state"]

    if not isinstance(trend, pd.Series):
        raise ValueError("trend must be a pandas Series")
    if not isinstance(trend.index, pd.DatetimeIndex):
        raise ValueError("trend must have a UTC DatetimeIndex")
    if trend.index.tz is None or str(trend.index.tz).upper() != "UTC":
        raise ValueError("trend index must be timezone-aware UTC")
    if not trend.index.as_unit("ns").equals(index):
        raise ValueError("trend index must equal df.index")
    values = trend.to_numpy(dtype=object, copy=True)
    if any(
        not pd.isna(value) and value not in ("up", "down", "none")
        for value in values
    ):
        raise ValueError("trend values must be 'up', 'down', 'none', or NaN")
    return trend


def _is_sweep(
    side: str,
    sweep_position: int,
    sweep_time: pd.Timestamp,
    day_levels: dict[str, list[tuple[float, pd.Timestamp | None]]],
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
) -> bool:
    level_side = "low" if side == "long" else "high"
    for level, known_at in day_levels[level_side]:
        if not np.isfinite(level):
            continue
        if known_at is None or known_at > sweep_time:
            continue
        if side == "long" and lows[sweep_position] < level and closes[sweep_position] >= level:
            return True
        if side == "short" and highs[sweep_position] > level and closes[sweep_position] <= level:
            return True
    return False


def _find_r3_sweep(
    df: pd.DataFrame,
    *,
    levels: pd.DataFrame | None,
    breaks: pd.DataFrame | None,
    trend: pd.Series | None,
    max_break_candles: int,
    target_r: float,
    stop_pips: float,
    pip_size: float,
) -> tuple[pd.DataFrame, dict[str, int]]:
    work = _validate_df(df)
    if (
        isinstance(max_break_candles, bool)
        or not isinstance(max_break_candles, Integral)
        or max_break_candles < 1
    ):
        raise ValueError("max_break_candles must be an integer >= 1")
    max_break_candles = int(max_break_candles)
    target_r = _finite_number("target_r", target_r, minimum=0.0, strict=True)
    stop_pips = _finite_number("stop_pips", stop_pips, minimum=0.0)
    pip_size = _finite_number("pip_size", pip_size, minimum=0.0, strict=True)

    funnel = {
        "dates_with_data": 0,
        "sweeps": 0,
        "with_break": 0,
        "trend_ok": 0,
        "entry_ok": 0,
        "risk_ok": 0,
        "plans": 0,
    }
    if work.empty:
        return _empty_plans(), funnel

    if levels is None:
        levels = detect_session_levels(work)
    if breaks is None:
        breaks = detect_structure_breaks(work, left=3, right=3)

    index = work.index
    positions = {timestamp: position for position, timestamp in enumerate(index.asi8)}
    levels_for_day = _levels_by_day(levels)
    breaks_for_direction = _breaks_by_direction(breaks, positions)
    aligned_states = _aligned_trend(work, trend).to_numpy(dtype=object, copy=True)

    try:
        opens, highs, lows, closes = (
            work[column].to_numpy(dtype=np.float64, copy=True)
            for column in ("open", "high", "low", "close")
        )
    except (TypeError, ValueError) as error:
        raise ValueError("df OHLC columns must contain numeric prices") from error

    local_index = index.tz_convert(ET)
    local_times = [timestamp.to_pydatetime() for timestamp in local_index]
    trading_days = trading_day(index)
    funnel["dates_with_data"] = len(set(trading_days.date))
    chosen: dict[date, tuple[tuple[int, int], dict[str, object]]] = {}
    index_positions = {timestamp: position for position, timestamp in enumerate(index.asi8)}

    for sweep_position, local_sweep in enumerate(local_times):
        if not SWEEP_START_ET <= local_sweep.time() <= SWEEP_END_ET:
            continue
        day = local_sweep.date()
        day_levels = levels_for_day.get(day)
        if day_levels is None:
            continue
        sweep_time = index[sweep_position]
        for side in ("long", "short"):
            if not _is_sweep(
                side,
                sweep_position,
                sweep_time,
                day_levels,
                highs,
                lows,
                closes,
            ):
                continue
            funnel["sweeps"] += 1

            expected_direction = "bullish" if side == "long" else "bearish"
            break_position: int | None = None
            for candidate_position in breaks_for_direction[expected_direction]:
                if candidate_position <= sweep_position:
                    continue
                if candidate_position > sweep_position + max_break_candles:
                    break
                break_position = candidate_position
                break
            if break_position is None:
                continue
            funnel["with_break"] += 1

            expected_state = "up" if side == "long" else "down"
            if aligned_states[break_position] != expected_state:
                continue
            funnel["trend_ok"] += 1

            entry_time = index[break_position] + CANDLE_DURATION
            entry_position = index_positions.get(entry_time.value)
            if entry_position is None:
                continue
            local_entry = local_times[entry_position]
            if not ENTRY_START_ET <= local_entry.time() <= ENTRY_END_ET:
                continue
            funnel["entry_ok"] += 1

            stop_price = (
                lows[sweep_position] - stop_pips * pip_size
                if side == "long"
                else highs[sweep_position] + stop_pips * pip_size
            )
            fill_price = (
                opens[entry_position] + SPREAD_PIPS * pip_size + SLIPPAGE_PIPS * pip_size
                if side == "long"
                else opens[entry_position] - SLIPPAGE_PIPS * pip_size
            )
            risk = (
                fill_price - stop_price
                if side == "long"
                else stop_price - fill_price
            )
            risk_pips = risk / pip_size
            if (
                risk <= 0
                or risk_pips < MIN_RISK_PIPS - 1e-9
                or risk_pips > MAX_RISK_PIPS + 1e-9
            ):
                continue
            funnel["risk_ok"] += 1

            entry_day = trading_days[entry_position].date()
            exit_local = datetime.combine(entry_day, TIME_EXIT_ET, tzinfo=ET)
            exit_utc = pd.Timestamp(exit_local.astimezone(timezone.utc)).as_unit("ns")
            candidate = {
                "trading_day": pd.Timestamp(entry_day),
                "plan_id": f"R3S-{entry_day.isoformat()}",
                "side": side,
                "order_type": "market",
                "start_time": index[entry_position],
                "entry_price": np.nan,
                "stop_price": stop_price,
                "target_r": target_r,
                "target_price": np.nan,
                "valid_candles": 1,
                "time_exit_at": exit_utc,
                "min_risk_pips": MIN_RISK_PIPS,
                "max_risk_pips": MAX_RISK_PIPS,
                "risk_pips": risk_pips,
                "zone_base_time": pd.NaT,
                "zone_known_at": pd.NaT,
                "zone_low": np.nan,
                "zone_high": np.nan,
                "touch_time": pd.NaT,
                "confirm_time": index[break_position],
                "htf_state": expected_state,
            }
            selection_key = (entry_position, -sweep_position)
            # Opposite-side ties cannot pass: both use this break candle's single aligned trend state.
            if entry_day not in chosen or selection_key < chosen[entry_day][0]:
                chosen[entry_day] = (selection_key, candidate)

    rows = [
        selection[1]
        for selection in sorted(chosen.values(), key=lambda item: item[0][0])
    ]
    funnel["plans"] = len(rows)
    return _build_plans(rows), funnel


def find_r3_sweep_plans(
    df: pd.DataFrame,
    *,
    levels: pd.DataFrame | None = None,
    breaks: pd.DataFrame | None = None,
    trend: pd.Series | None = None,
    max_break_candles: int = 8,
    target_r: float = 2.0,
    stop_pips: float = 2.0,
    pip_size: float = 0.0001,
) -> pd.DataFrame:
    """Find at most one first-valid R3-SWEEP market plan per ET date."""
    plans, _ = _find_r3_sweep(
        df,
        levels=levels,
        breaks=breaks,
        trend=trend,
        max_break_candles=max_break_candles,
        target_r=target_r,
        stop_pips=stop_pips,
        pip_size=pip_size,
    )
    return plans


def r3_sweep_funnel(
    df: pd.DataFrame,
    *,
    levels: pd.DataFrame | None = None,
    breaks: pd.DataFrame | None = None,
    trend: pd.Series | None = None,
    max_break_candles: int = 8,
    target_r: float = 2.0,
    stop_pips: float = 2.0,
    pip_size: float = 0.0001,
) -> dict[str, int]:
    """Return cumulative R3-SWEEP setup counts from the plan-finder routine."""
    _, funnel = _find_r3_sweep(
        df,
        levels=levels,
        breaks=breaks,
        trend=trend,
        max_break_candles=max_break_candles,
        target_r=target_r,
        stop_pips=stop_pips,
        pip_size=pip_size,
    )
    return funnel


def count_r3_sweep(
    df: pd.DataFrame,
    *,
    levels: pd.DataFrame | None = None,
    breaks: pd.DataFrame | None = None,
    trend: pd.Series | None = None,
    max_break_candles: int = 8,
    target_r: float = 2.0,
    stop_pips: float = 2.0,
    pip_size: float = 0.0001,
) -> dict[str, object]:
    """Count plans by side and UTC start year, including zero years."""
    plans = find_r3_sweep_plans(
        df,
        levels=levels,
        breaks=breaks,
        trend=trend,
        max_break_candles=max_break_candles,
        target_r=target_r,
        stop_pips=stop_pips,
        pip_size=pip_size,
    )
    if len(df):
        utc_index = df.index.tz_convert("UTC")
        per_year = {year: 0 for year in range(utc_index[0].year, utc_index[-1].year + 1)}
    else:
        per_year = {}

    for row in plans.to_dict(orient="records"):
        per_year[row["start_time"].year] = per_year.get(row["start_time"].year, 0) + 1
    return {
        "plans": len(plans),
        "long": int((plans["side"] == "long").sum()),
        "short": int((plans["side"] == "short").sum()),
        "per_year": per_year,
    }
