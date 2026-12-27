"""Pure data-loading, cleaning, filtering, and aggregation utilities.

Contains no Streamlit calls so it can be imported cleanly by analysis.py and checks.py.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Optional, Tuple, Union

import pandas as pd

REQUIRED_COLUMNS: List[str] = [
    "Name",
    "Author",
    "User Rating",
    "Reviews",
    "Price",
    "Year",
    "Genre",
]

VALID_GENRES: List[str] = ["Fiction", "Non Fiction"]

DEFAULT_CSV_NAME = "bestsellers with categories.csv"

PathOrBuffer = Union[str, Path, BinaryIO, io.BytesIO, io.StringIO]


def _read_csv_with_fallback(path_or_buffer: PathOrBuffer) -> pd.DataFrame:
    """Read a CSV trying UTF-8 first and falling back to latin-1."""
    if isinstance(path_or_buffer, (str, Path)):
        try:
            return pd.read_csv(path_or_buffer, encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(path_or_buffer, encoding="latin-1")

    raw_bytes = path_or_buffer.read()
    if hasattr(path_or_buffer, "seek"):
        path_or_buffer.seek(0)

    if isinstance(raw_bytes, str):
        return pd.read_csv(io.StringIO(raw_bytes))

    try:
        return pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")


def load_data(path_or_buffer: PathOrBuffer) -> pd.DataFrame:
    """Load the raw bestsellers CSV from a file path or uploaded buffer."""
    return _read_csv_with_fallback(path_or_buffer)


def _normalize_genre(value: Any) -> Any:
    """Normalize genre labels to 'Fiction' or 'Non Fiction' where recognizable."""
    if pd.isna(value):
        return value
    cleaned = str(value).strip().lower().replace("-", " ").replace("_", " ")
    cleaned = " ".join(cleaned.split())
    if cleaned == "fiction":
        return "Fiction"
    if cleaned in {"non fiction", "nonfiction"}:
        return "Non Fiction"
    return str(value).strip()


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean and validate the raw DataFrame, returning (clean_df, stats)."""
    cleaned = df.copy()
    rows_loaded = int(len(cleaned))

    # a) Strip whitespace from column headers and every text value.
    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    for col in cleaned.columns:
        if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].apply(lambda v: v.strip() if isinstance(v, str) else v)

    # b) Validate all 7 required columns exist.
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in cleaned.columns]
    if missing_cols:
        missing_str = ", ".join(missing_cols)
        raise ValueError(
            f"Missing required column(s): {missing_str}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    cleaned = cleaned[REQUIRED_COLUMNS].copy()

    # c) Drop exact duplicate rows and record count.
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    duplicates_dropped = int(before_dedup - len(cleaned))

    # d) Cast numeric columns with errors='coerce'.
    for int_col in ("Year", "Price", "Reviews"):
        cleaned[int_col] = pd.to_numeric(cleaned[int_col], errors="coerce")
    cleaned["User Rating"] = pd.to_numeric(cleaned["User Rating"], errors="coerce")

    # Treat empty strings in text columns as missing before dropping nulls.
    for text_col in ("Name", "Author", "Genre"):
        cleaned[text_col] = cleaned[text_col].replace("", pd.NA)

    # e) Count and drop rows with any missing value after casting.
    before_dropna = len(cleaned)
    cleaned = cleaned.dropna(subset=REQUIRED_COLUMNS)
    missing_dropped = int(before_dropna - len(cleaned))

    # Convert numeric columns to strict int/float types now that nulls are gone.
    for int_col in ("Year", "Price", "Reviews"):
        cleaned[int_col] = cleaned[int_col].astype(int)
    cleaned["User Rating"] = cleaned["User Rating"].astype(float)

    # f) Normalise Genre text.
    cleaned["Genre"] = cleaned["Genre"].apply(_normalize_genre)

    # Keep consistent string types for text columns and reset index.
    cleaned["Name"] = cleaned["Name"].astype(str)
    cleaned["Author"] = cleaned["Author"].astype(str)
    cleaned["Genre"] = cleaned["Genre"].astype(str)
    cleaned = cleaned.reset_index(drop=True)

    # g) Return cleaned DataFrame plus stats dictionary.
    stats: Dict[str, int] = {
        "rows_loaded": rows_loaded,
        "duplicates_dropped": duplicates_dropped,
        "missing_dropped": missing_dropped,
        "rows_final": int(len(cleaned)),
    }
    return cleaned, stats


def apply_filters(
    df: pd.DataFrame,
    genres: Optional[Iterable[str]] = None,
    year_range: Optional[Tuple[int, int]] = None,
    min_rating: Optional[float] = None,
    query: str = "",
) -> pd.DataFrame:
    """Filter the cleaned dataset by genre, year range, minimum rating, and search text."""
    filtered = df.copy()
    if filtered.empty:
        return filtered

    if genres is not None:
        genre_list = list(genres)
        filtered = filtered[filtered["Genre"].isin(genre_list)]

    if year_range is not None:
        start_year, end_year = int(year_range[0]), int(year_range[1])
        filtered = filtered[(filtered["Year"] >= start_year) & (filtered["Year"] <= end_year)]

    if min_rating is not None:
        filtered = filtered[filtered["User Rating"] >= float(min_rating)]

    search_text = (query or "").strip()
    if search_text:
        name_match = filtered["Name"].str.contains(search_text, case=False, na=False, regex=False)
        author_match = filtered["Author"].str.contains(search_text, case=False, na=False, regex=False)
        filtered = filtered[name_match | author_match]

    return filtered.reset_index(drop=True)


def kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute top-level KPI metrics for the filtered dataset."""
    if df.empty:
        return {
            "total_records": 0,
            "unique_titles": 0,
            "unique_authors": 0,
            "avg_price": None,
            "avg_rating": None,
            "free_titles": 0,
        }

    return {
        "total_records": int(len(df)),
        "unique_titles": int(df["Name"].nunique()),
        "unique_authors": int(df["Author"].nunique()),
        "avg_price": float(df["Price"].mean()),
        "avg_rating": float(df["User Rating"].mean()),
        "free_titles": int((df["Price"] == 0).sum()),
    }


def top_authors(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the top n authors ranked by bestseller appearances and average rating."""
    columns = ["Author", "Appearances", "Avg Rating"]
    if df.empty:
        return pd.DataFrame(columns=columns)

    grouped = (
        df.groupby("Author", as_index=False)
        .agg(
            Appearances=("Name", "count"),
            **{"Avg Rating": ("User Rating", "mean")},
        )
        .sort_values(
            by=["Appearances", "Avg Rating", "Author"],
            ascending=[False, False, True],
        )
        .head(n)
        .reset_index(drop=True)
    )
    grouped["Appearances"] = grouped["Appearances"].astype(int)
    grouped["Avg Rating"] = grouped["Avg Rating"].round(2)
    return grouped


def genre_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize record counts, average price, rating, and reviews by genre."""
    columns = ["Genre", "Records", "Avg Price", "Avg Rating", "Avg Reviews"]
    if df.empty:
        return pd.DataFrame(columns=columns)

    grouped = (
        df.groupby("Genre", as_index=False)
        .agg(
            Records=("Name", "count"),
            **{
                "Avg Price": ("Price", "mean"),
                "Avg Rating": ("User Rating", "mean"),
                "Avg Reviews": ("Reviews", "mean"),
            },
        )
        .sort_values(by=["Records", "Genre"], ascending=[False, True])
        .reset_index(drop=True)
    )
    grouped["Records"] = grouped["Records"].astype(int)
    grouped["Avg Price"] = grouped["Avg Price"].round(2)
    grouped["Avg Rating"] = grouped["Avg Rating"].round(2)
    grouped["Avg Reviews"] = grouped["Avg Reviews"].round(0).astype(int)
    return grouped


def yearly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Compute average price, average rating, and count per year sorted ascending."""
    columns = ["Year", "Avg Price", "Avg Rating", "Records"]
    if df.empty:
        return pd.DataFrame(columns=columns)

    grouped = (
        df.groupby("Year", as_index=False)
        .agg(
            **{
                "Avg Price": ("Price", "mean"),
                "Avg Rating": ("User Rating", "mean"),
                "Records": ("Name", "count"),
            }
        )
        .sort_values(by="Year", ascending=True)
        .reset_index(drop=True)
    )
    grouped["Year"] = grouped["Year"].astype(int)
    grouped["Avg Price"] = grouped["Avg Price"].round(2)
    grouped["Avg Rating"] = grouped["Avg Rating"].round(2)
    grouped["Records"] = grouped["Records"].astype(int)
    return grouped


def build_insights(df: pd.DataFrame) -> List[str]:
    """Build 3-4 concise, data-driven insight bullets from the filtered DataFrame."""
    if df.empty:
        return ["No data matches the current filters. Try broadening your selection."]

    insights: List[str] = []

    # 1. Dominant genre and share
    genre_counts = df["Genre"].value_counts()
    top_genre = str(genre_counts.index[0])
    top_genre_count = int(genre_counts.iloc[0])
    top_genre_share = (top_genre_count / len(df)) * 100
    insights.append(
        f"{top_genre} is the dominant genre with {top_genre_count} appearances "
        f"({top_genre_share:.1f}% of the {len(df)} filtered records)."
    )

    # 2. Top author and count
    authors_df = top_authors(df, n=1)
    if not authors_df.empty:
        best_author = str(authors_df.loc[0, "Author"])
        best_count = int(authors_df.loc[0, "Appearances"])
        best_rating = float(authors_df.loc[0, "Avg Rating"])
        label = "appearance" if best_count == 1 else "appearances"
        insights.append(
            f"{best_author} leads with {best_count} bestseller {label} "
            f"(average rating {best_rating:.2f} / 5.0)."
        )

    # 3. Price change from first to last year in the filter
    trends = yearly_trends(df)
    if len(trends) >= 2:
        first_year = int(trends["Year"].iloc[0])
        last_year = int(trends["Year"].iloc[-1])
        first_price = float(trends["Avg Price"].iloc[0])
        last_price = float(trends["Avg Price"].iloc[-1])
        diff = last_price - first_price
        if abs(diff) < 0.005:
            direction_text = f"stayed flat at ${first_price:.2f}"
        elif diff > 0:
            direction_text = f"increased by ${diff:.2f} (from ${first_price:.2f} to ${last_price:.2f})"
        else:
            direction_text = f"decreased by ${abs(diff):.2f} (from ${first_price:.2f} to ${last_price:.2f})"
        insights.append(f"Average price {direction_text} between {first_year} and {last_year}.")
    else:
        only_year = int(trends["Year"].iloc[0])
        insights.append(
            f"Only {only_year} is selected — select at least two years to compare price changes over time."
        )

    # 4. Min-to-max range of yearly average ratings
    min_yr_rating = float(trends["Avg Rating"].min())
    max_yr_rating = float(trends["Avg Rating"].max())
    if len(trends) >= 2:
        insights.append(
            f"Yearly average user ratings range from {min_yr_rating:.2f} to {max_yr_rating:.2f} out of 5.0."
        )
    else:
        only_year = int(trends["Year"].iloc[0])
        insights.append(
            f"The average user rating in {only_year} is {min_yr_rating:.2f} out of 5.0."
        )

    return insights


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes without the index."""
    return df.to_csv(index=False).encode("utf-8")


def find_local_csv(base_dir: Path) -> Optional[Path]:
    """Locate the default CSV in base_dir, or fall back to any CSV with the 7 required columns."""
    preferred = base_dir / DEFAULT_CSV_NAME
    if preferred.is_file():
        return preferred

    for candidate in sorted(base_dir.glob("*.csv")):
        try:
            header_df = load_data(candidate)
            cols = {str(c).strip() for c in header_df.columns}
            if all(req in cols for req in REQUIRED_COLUMNS):
                return candidate
        except Exception:
            continue
    return None
