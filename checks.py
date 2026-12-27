"""Automated verification suite for Amazon Bestselling Books Analysis (2009-2019).

Run with: python checks.py
Prints PASS or FAIL for each check and exits non-zero if any check fails.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Callable, List, Tuple

import pandas as pd
from streamlit.testing.v1 import AppTest

from data_utils import (
    REQUIRED_COLUMNS,
    VALID_GENRES,
    apply_filters,
    build_insights,
    clean_data,
    find_local_csv,
    kpis,
    load_data,
    to_csv_bytes,
    top_authors,
    yearly_trends,
)


def _run_check(name: str, fn: Callable[[], str]) -> bool:
    """Execute one verification check and print PASS/FAIL with details."""
    try:
        detail = fn()
        print(f"PASS - {name}" + (f" ({detail})" if detail else ""))
        return True
    except AssertionError as exc:
        print(f"FAIL - {name}: {exc}")
        return False
    except Exception as exc:
        print(f"FAIL - {name}: unexpected {type(exc).__name__}: {exc}")
        return False


def main() -> int:
    """Run all automated checks and return exit code 0 if all pass."""
    root = Path(__file__).resolve().parent
    csv_path = find_local_csv(root)
    if csv_path is None:
        print("FAIL - Locate CSV: Could not find 'bestsellers with categories.csv' in workspace root.")
        return 1

    raw_df = load_data(csv_path)
    clean_df, stats = clean_data(raw_df)

    def check_required_columns() -> str:
        stripped = [str(c).strip() for c in raw_df.columns]
        missing = [c for c in REQUIRED_COLUMNS if c not in stripped]
        assert not missing, f"Missing columns: {missing}"
        return f"loaded {len(raw_df)} rows from {csv_path.name}"

    def check_clean_integrity() -> str:
        assert clean_df.isna().sum().sum() == 0, "Found null values after cleaning"
        assert pd.api.types.is_integer_dtype(clean_df["Year"]), f"Year dtype is {clean_df['Year'].dtype}"
        assert pd.api.types.is_integer_dtype(clean_df["Price"]), f"Price dtype is {clean_df['Price'].dtype}"
        assert pd.api.types.is_integer_dtype(clean_df["Reviews"]), f"Reviews dtype is {clean_df['Reviews'].dtype}"
        assert pd.api.types.is_float_dtype(clean_df["User Rating"]), f"User Rating dtype is {clean_df['User Rating'].dtype}"
        assert int(clean_df["Year"].min()) == 2009, f"Expected min year 2009, got {clean_df['Year'].min()}"
        assert int(clean_df["Year"].max()) == 2019, f"Expected max year 2019, got {clean_df['Year'].max()}"
        return f"stats={stats}"

    def check_genre_values() -> str:
        unique_genres = set(clean_df["Genre"].unique())
        assert unique_genres == set(VALID_GENRES), f"Unexpected genres: {unique_genres}"
        return f"genres={sorted(unique_genres)}"

    def check_default_filters() -> str:
        filtered = apply_filters(
            clean_df,
            genres=VALID_GENRES,
            year_range=(int(clean_df["Year"].min()), int(clean_df["Year"].max())),
            min_rating=3.0,
            query="",
        )
        assert len(filtered) == len(clean_df), f"Expected {len(clean_df)} rows, got {len(filtered)}"
        return f"{len(filtered)} rows"

    def check_genre_year_rating_filters() -> str:
        fiction_only = apply_filters(clean_df, genres=["Fiction"])
        assert not fiction_only.empty and set(fiction_only["Genre"].unique()) == {"Fiction"}, (
            f"Fiction filter returned genres: {fiction_only['Genre'].unique()}"
        )
        y2015 = apply_filters(clean_df, year_range=(2015, 2015))
        assert not y2015.empty and set(y2015["Year"].unique()) == {2015}, (
            f"Year 2015 filter returned years: {y2015['Year'].unique()}"
        )
        high_rating = apply_filters(clean_df, min_rating=4.8)
        assert not high_rating.empty and (high_rating["User Rating"] >= 4.8).all(), (
            "Min rating 4.8 filter included rows below 4.8"
        )
        return f"Fiction={len(fiction_only)}, 2015={len(y2015)}, rating>=4.8={len(high_rating)}"

    def check_case_insensitive_search() -> str:
        lower = apply_filters(clean_df, query="kinney")
        upper = apply_filters(clean_df, query="KINNEY")
        assert not lower.empty, "Search for 'kinney' returned no rows"
        assert len(lower) == len(upper), f"Case mismatch: {len(lower)} vs {len(upper)}"
        assert lower["Author"].str.contains("Kinney", case=False).all(), "Unexpected author in search results"
        return f"{len(lower)} matching rows for 'kinney'"

    def check_top_authors() -> str:
        top = top_authors(clean_df, n=10)
        assert 1 <= len(top) <= 10, f"Expected 1..10 rows, got {len(top)}"
        counts = top["Appearances"].tolist()
        assert counts == sorted(counts, reverse=True), f"Not sorted descending: {counts}"
        return f"top={top.loc[0, 'Author']} ({top.loc[0, 'Appearances']})"

    def check_empty_filter_safety() -> str:
        empty_df = apply_filters(clean_df, query="zzzzzzzz_no_such_book_xyz")
        assert empty_df.empty, "Expected empty DataFrame for impossible query"
        m = kpis(empty_df)
        assert m["total_records"] == 0 and m["avg_price"] is None and m["avg_rating"] is None
        ins = build_insights(empty_df)
        assert isinstance(ins, list) and len(ins) >= 1
        tr = yearly_trends(empty_df)
        assert tr.empty
        return "kpis, build_insights, yearly_trends handled empty DataFrame safely"

    def check_csv_export_roundtrip() -> str:
        filtered = apply_filters(clean_df, genres=["Fiction"], year_range=(2012, 2016), min_rating=4.5)
        raw_bytes = to_csv_bytes(filtered)
        reloaded = pd.read_csv(io.BytesIO(raw_bytes))
        pd.testing.assert_frame_equal(reloaded, filtered, check_dtype=True)
        return f"round-tripped {len(filtered)} filtered rows identically"

    def check_validation_error_on_bad_csv() -> str:
        bad_df = pd.DataFrame({"Title": ["Book A"], "Cost": [10]})
        try:
            clean_data(bad_df)
        except ValueError as exc:
            assert "Author" in str(exc) and "Genre" in str(exc), f"Error message missing column names: {exc}"
            return "ValueError raised naming missing columns"
        raise AssertionError("Expected ValueError for invalid CSV schema")

    def check_streamlit_apptest() -> str:
        at = AppTest.from_file(str(root / "app.py"), default_timeout=20).run()
        assert not at.exception, f"App raised exceptions on default load: {[str(e.value) for e in at.exception]}"
        # 4 main KPI metrics + 4 metrics inside the collapsed Data quality report expander
        kpi_labels = [m.label for m in at.metric[:4]]
        expected_labels = ["Total Records", "Unique Authors", "Average Price", "Average User Rating"]
        assert kpi_labels == expected_labels, f"Expected first 4 KPI metrics {expected_labels}, got {kpi_labels}"
        default_total = at.metric[0].value

        # Change genre multiselect to Fiction only
        genre_ms = at.multiselect(key="filter_genres")
        genre_ms.set_value(["Fiction"]).run()
        assert not at.exception, f"App raised exceptions after Fiction filter: {[str(e.value) for e in at.exception]}"
        fiction_total = at.metric[0].value
        assert fiction_total != default_total, (
            f"Total Records did not change after filtering to Fiction (still {fiction_total})"
        )
        return f"default={default_total}, Fiction={fiction_total}, 4 KPI cards verified"

    checks: List[Tuple[str, Callable[[], str]]] = [
        ("CSV loads with 7 required columns", check_required_columns),
        ("Cleaning integrity (no nulls, dtypes, years 2009-2019)", check_clean_integrity),
        ("Genre values only Fiction and Non Fiction", check_genre_values),
        ("apply_filters defaults return every cleaned row", check_default_filters),
        ("Genre, year, and rating filters work accurately", check_genre_year_rating_filters),
        ("Search is case-insensitive", check_case_insensitive_search),
        ("top_authors <= 10 sorted descending", check_top_authors),
        ("Empty filter handled safely by analytics helpers", check_empty_filter_safety),
        ("CSV export round-trip equals filtered DataFrame", check_csv_export_roundtrip),
        ("Invalid CSV raises descriptive ValueError", check_validation_error_on_bad_csv),
        ("Streamlit AppTest headless smoke & filter check", check_streamlit_apptest),
    ]

    results = [_run_check(name, fn) for name, fn in checks]
    passed = sum(results)
    total = len(results)
    print(f"\nSummary: {passed}/{total} checks passed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
