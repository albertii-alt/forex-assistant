from __future__ import annotations

import inspect
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from src.journal.review import MIN_TRADES_FOR_RANGE
from src.risk.limits import evaluate_daily_limits
from src.risk.sizing import position_size


DOC_PATH = "docs/GETTING_STARTED.md"


def _guide() -> str:
    return Path(DOC_PATH).read_text(encoding="utf-8")


def test_d1_file_and_headings() -> None:
    guide_path = Path(DOC_PATH)
    assert guide_path.is_file()
    headings = [
        line for line in guide_path.read_text(encoding="utf-8").splitlines()
        if line.startswith("## ")
    ]
    assert headings == [
        "## What this tool is (and is not)",
        "## Where things stand",
        "## One-time setup check",
        "## Every day",
        "## Every week",
        "## If something looks wrong",
        "## Safety rules",
    ]


def test_d2_length_and_final_disclaimer() -> None:
    guide = _guide()
    lines = guide.splitlines()
    assert len(lines) <= 170
    assert next(line for line in reversed(lines) if line.strip()) == (
        "Planning aid only, not financial advice."
    )
    assert guide.count("Planning aid only, not financial advice.") == 1


def test_d3_script_commands_exist() -> None:
    guide = _guide()
    names = re.findall(r"python -m scripts\.([A-Za-z0-9_]+)", guide)
    assert names
    assert set(names) == {"fetch_news_calendar"}
    assert all(Path("scripts", f"{name}.py").is_file() for name in names)


def test_d4_streamlit_commands_exist() -> None:
    guide = _guide()
    paths = re.findall(r"streamlit run ([^\s`]+)", guide)
    assert paths
    assert all(Path(path).is_file() for path in paths)
    assert "src/app/journal_page.py" in paths


def test_d5_backticked_repository_paths_exist() -> None:
    guide = _guide()
    for token in re.findall(r"`([^`\n]+)`", guide):
        if (
            token.startswith(("docs/", "src/", "scripts/", "tests/"))
            and " " not in token
        ):
            assert Path(token).is_file(), token


def test_d6_environment_variables_are_source_backed() -> None:
    guide = _guide()
    journal_view = Path("src/app/journal_view.py").read_text(encoding="utf-8")
    news_service = Path("src/news/service.py").read_text(encoding="utf-8")
    assert "FOREX_JOURNAL_PATH" in guide
    assert "FOREX_JOURNAL_PATH" in journal_view
    assert "FOREX_NEWS_DIR" in guide
    assert "FOREX_NEWS_DIR" in news_service


def test_d7_numbers_match_code_defaults() -> None:
    guide = _guide()
    sizing_parameters = inspect.signature(position_size).parameters
    max_risk_pct = sizing_parameters["max_risk_pct"].default
    cost_pips = sizing_parameters["cost_pips"].default
    limit_parameters = inspect.signature(evaluate_daily_limits).parameters
    max_trades_per_day = limit_parameters["max_trades_per_day"].default
    daily_loss_limit_pct = limit_parameters["daily_loss_limit_pct"].default
    max_open_positions = limit_parameters["max_open_positions"].default
    page_source = Path("src/app/journal_page.py").read_text(encoding="utf-8")
    risk_default_match = re.search(
        r'risk_pct\s*=\s*st\.number_input\([\s\S]*?\bvalue=(\d+(?:\.\d+)?)',
        page_source,
    )
    assert risk_default_match is not None
    screen_risk_default = float(risk_default_match.group(1))

    assert f"The maximum risk per trade is {max_risk_pct:g}%." in guide
    assert f"The screen starts at {screen_risk_default:g}% risk." in guide
    assert f"estimated cost assumption is {cost_pips:g} pips" in guide
    assert f"at most {max_trades_per_day} trades per day" in guide
    assert f"daily loss limit of {daily_loss_limit_pct:g}%" in guide
    assert f"at most {max_open_positions} open position" in guide
    assert (
        f"range is shown only from {MIN_TRADES_FOR_RANGE} closed trades"
    ) in guide

    fetch_script = Path("scripts/fetch_news_calendar.py").read_text(
        encoding="utf-8"
    )
    interval_match = re.search(
        r"MIN_INTERVAL_HOURS\s*=\s*(\d+)",
        fetch_script,
    )
    assert interval_match is not None
    assert (
        f"within {interval_match.group(1)} hours" in guide
    )


def test_d8_news_problem_words_are_source_backed() -> None:
    guide = _guide()
    event_source = Path("src/news/events.py").read_text(encoding="utf-8")
    service_source = Path("src/news/service.py").read_text(encoding="utf-8")
    problem_words = (
        "calendar_not_found",
        "calendar_file_invalid",
        "empty_calendar",
        "fetched_in_future",
        "calendar_too_old",
        "now_outside_calendar_week",
    )
    for problem in problem_words:
        assert problem in guide
        assert problem in event_source or problem in service_source


def test_d9_required_content_and_disallowed_phrases() -> None:
    guide = _guide()
    for phrase in (
        "17:00 New York",
        "Manila",
        "paper",
        "demo",
        "forexfactory.com",
        "data/journal.sqlite3",
        "data/news/",
    ):
        assert phrase in guide

    lowered = guide.casefold()
    for phrase in ("live trading", "guaranteed", "risk-free", "easy money"):
        assert phrase not in lowered


def test_d10_no_pytest_count() -> None:
    assert re.search(r"\b\d+ passed\b", _guide()) is None


def test_d11_new_york_to_manila_times() -> None:
    new_york = ZoneInfo("America/New_York")
    manila = ZoneInfo("Asia/Manila")
    winter = datetime(2026, 1, 14, 17, tzinfo=new_york).astimezone(manila)
    summer = datetime(2026, 7, 15, 17, tzinfo=new_york).astimezone(manila)
    assert winter.strftime("%H:%M %Y-%m-%d") == "06:00 2026-01-15"
    assert summer.strftime("%H:%M %Y-%m-%d") == "05:00 2026-07-16"
    guide = _guide()
    assert "06:00" in guide
    assert "05:00" in guide


def test_d12_candidate_outcomes_have_changelog_sources() -> None:
    guide = _guide()
    changelog = Path("docs/strategy_rules.md").read_text(encoding="utf-8")
    for phrase in (
        "Candidate A",
        "Candidate B",
        "Candidate C",
        "Candidate D",
        "INCONCLUSIVE",
        "REJECTED",
    ):
        assert phrase in guide
    assert "Candidate C result" in changelog
    assert "Candidate D result" in changelog


def test_d13_holdout_history_avoids_overstatement() -> None:
    guide = _guide()
    assert "backtest, statistic or rule decision" in guide
    assert "docs/strategy_rules.md" in guide
    lowered = guide.casefold()
    for phrase in ("never been used", "untouched", "never used"):
        assert phrase not in lowered


def test_d14_daily_steps_fetch_before_starting_screen() -> None:
    guide = _guide()
    start = guide.index("## Every day")
    end = guide.index("\n## ", start + len("## Every day"))
    daily_steps = guide[start:end]
    assert daily_steps.index("python -m scripts.fetch_news_calendar") < (
        daily_steps.index("streamlit run src/app/journal_page.py")
    )


def test_d15_weekly_feed_timing_is_cautiously_worded() -> None:
    guide = _guide()
    assert "try the fetch again later" in guide
    assert "It is not confirmed exactly when" in guide
    assert "starts after sunday evening" not in guide.casefold()


def test_d16_paper_and_demo_result_guidance() -> None:
    guide = _guide()
    assert "Paper means" in guide
    assert "Demo means" in guide
    assert "gross estimate" in guide
    cost_pips = inspect.signature(position_size).parameters["cost_pips"].default
    paper_demo = guide[
        guide.index("Paper means"):guide.index("\n\nThe daily limits")
    ]
    assert f"{cost_pips:g} pips" in paper_demo
    amount = (
        f"{inspect.signature(position_size).parameters['cost_pips'].default * 0.0001 * 8000:.2f}"
    )
    assert amount == "1.12"
    assert f"{amount} USD" in guide


def test_d17_setup_duration_and_higher_bar() -> None:
    guide = _guide()
    assert "This takes a few minutes." in guide
    assert "extra suspicion" in guide
