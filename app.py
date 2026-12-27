"""Interactive Streamlit dashboard for Amazon Top 50 Bestselling Books (2009-2019)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_utils import (
    DEFAULT_CSV_NAME,
    REQUIRED_COLUMNS,
    VALID_GENRES,
    apply_filters,
    build_insights,
    clean_data,
    find_local_csv,
    genre_summary,
    kpis,
    load_data,
    to_csv_bytes,
    top_authors,
    yearly_trends,
)

# Color & typography tokens matching Section 4 of the spec
BG_COLOR = "#F8FAFC"
CARD_BG = "#FFFFFF"
BORDER_COLOR = "#E2E8F0"
TEXT_COLOR = "#0F172A"
MUTED_COLOR = "#64748B"
COLOR_FICTION = "#3B82F6"
COLOR_NON_FICTION = "#10B981"
COLOR_ACCENT = "#F59E0B"
COLOR_INDIGO = "#6366F1"
FONT_STACK = "Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"
GENRE_COLOR_MAP = {
    "Fiction": COLOR_FICTION,
    "Non Fiction": COLOR_NON_FICTION,
}
GITHUB_REPO_URL = "https://github.com/khushi-yadav28041/amazon-bookseller"

st.set_page_config(
    page_title="Amazon Bestselling Books Analysis (2009-2019)",
    page_icon="📚",
    layout="wide",
)


def _inject_custom_css() -> None:
    """Inject light-theme card, header, typography, and responsive styles."""
    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {BG_COLOR};
                color: {TEXT_COLOR};
                font-family: {FONT_STACK};
            }}
            html, body, [class*="css"] {{
                font-family: {FONT_STACK};
            }}
            .block-container {{
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                max-width: 1400px;
            }}
            .amber-bar {{
                width: 64px;
                height: 5px;
                background-color: {COLOR_ACCENT};
                border-radius: 999px;
                margin-bottom: 0.75rem;
            }}
            .hero-title {{
                font-size: 2rem;
                font-weight: 800;
                letter-spacing: -0.025em;
                color: {TEXT_COLOR};
                margin: 0 0 0.25rem 0;
                line-height: 1.2;
            }}
            .hero-subtitle {{
                font-size: 1rem;
                color: {MUTED_COLOR};
                margin: 0 0 1.25rem 0;
            }}
            /* Style bordered containers as white rounded cards */
            [data-testid="stVerticalBlockBorderWrapper"] {{
                background-color: {CARD_BG};
                border: 1px solid {BORDER_COLOR};
                border-radius: 12px;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
                padding: 1rem 1.15rem;
            }}
            /* Style st.metric widgets cleanly inside KPI cards */
            [data-testid="stMetric"] {{
                background: transparent;
                border: none;
                padding: 0;
            }}
            [data-testid="stMetricLabel"] p {{
                font-size: 0.75rem !important;
                font-weight: 700 !important;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: {MUTED_COLOR} !important;
                margin-bottom: 0.2rem;
            }}
            [data-testid="stMetricValue"] {{
                font-size: 2rem !important;
                font-weight: 800 !important;
                color: {TEXT_COLOR} !important;
                line-height: 1.15 !important;
            }}
            .kpi-subtext {{
                font-size: 0.82rem;
                color: {MUTED_COLOR};
                margin-top: 0.2rem;
                min-height: 1.2rem;
            }}
            .card-title {{
                font-size: 1.05rem;
                font-weight: 700;
                color: {TEXT_COLOR};
                margin: 0 0 0.15rem 0;
            }}
            .card-caption {{
                font-size: 0.84rem;
                color: {MUTED_COLOR};
                margin: 0 0 0.75rem 0;
            }}
            .source-pill {{
                display: inline-block;
                background-color: #FEF3C7;
                color: #92400E;
                border: 1px solid #FDE68A;
                border-radius: 999px;
                padding: 0.2rem 0.65rem;
                font-size: 0.78rem;
                font-weight: 600;
                margin-bottom: 0.5rem;
            }}
            .insight-list {{
                margin: 0.35rem 0 0 0;
                padding-left: 1.2rem;
                color: {TEXT_COLOR};
                line-height: 1.65;
            }}
            .insight-list li {{
                margin-bottom: 0.35rem;
                font-size: 0.95rem;
            }}
            .app-footer {{
                margin-top: 1.75rem;
                padding-top: 1rem;
                border-top: 1px solid {BORDER_COLOR};
                text-align: center;
                font-size: 0.86rem;
                color: {MUTED_COLOR};
            }}
            .app-footer a {{
                color: #B45309;
                font-weight: 600;
                text-decoration: none;
            }}
            .app-footer a:hover {{
                text-decoration: underline;
            }}
            section[data-testid="stSidebar"] {{
                background-color: {CARD_BG};
                border-right: 1px solid {BORDER_COLOR};
            }}
            @media (max-width: 768px) {{
                .block-container {{
                    padding-left: 0.85rem;
                    padding-right: 0.85rem;
                    padding-top: 1rem;
                }}
                .hero-title {{
                    font-size: 1.45rem;
                }}
                [data-testid="stMetricValue"] {{
                    font-size: 1.55rem !important;
                }}
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_and_clean_local(csv_path_str: str) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load and clean a local CSV path with caching."""
    raw_df = load_data(Path(csv_path_str))
    return clean_data(raw_df)


@st.cache_data(show_spinner=False)
def _load_and_clean_bytes(file_bytes: bytes) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load and clean uploaded CSV bytes with caching."""
    import io

    raw_df = load_data(io.BytesIO(file_bytes))
    return clean_data(raw_df)


def _reset_filters(default_genres: List[str], default_years: Tuple[int, int]) -> None:
    """Restore all sidebar filter widgets to their defaults via session state."""
    st.session_state["filter_genres"] = default_genres
    st.session_state["filter_year_range"] = default_years
    st.session_state["filter_min_rating"] = 3.0
    st.session_state["filter_search"] = ""


def _base_plotly_layout(height: int = 360) -> Dict[str, Any]:
    """Return shared Plotly layout styling options."""
    return {
        "template": "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": FONT_STACK, "color": TEXT_COLOR},
        "height": height,
        "margin": {"l": 20, "r": 20, "t": 16, "b": 28},
    }


def _render_top_authors_chart(df: pd.DataFrame) -> None:
    """Render horizontal bar chart of the top 10 authors."""
    with st.container(border=True):
        st.markdown('<p class="card-title">Top 10 Authors by Bestseller Appearances</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="card-caption">Total appearances in the filtered dataset, ranked with the highest author on top.</p>',
            unsafe_allow_html=True,
        )
        if df.empty:
            st.info("No data matches the current filters.")
            return

        authors_df = top_authors(df, n=10)
        fig = px.bar(
            authors_df,
            x="Appearances",
            y="Author",
            orientation="h",
            color_discrete_sequence=[COLOR_ACCENT],
            custom_data=["Avg Rating"],
        )
        fig.update_traces(
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Appearances: %{x}<br>"
                "Avg Rating: %{customdata[0]:.2f} / 5.0<extra></extra>"
            )
        )
        fig.update_layout(
            **_base_plotly_layout(360),
            yaxis={"categoryorder": "total ascending", "title": ""},
            xaxis={"title": "Appearances", "dtick": 1 if int(authors_df["Appearances"].max()) <= 15 else None},
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _render_genre_comparison_chart(df: pd.DataFrame) -> None:
    """Render donut chart and summary table comparing Fiction vs Non Fiction."""
    with st.container(border=True):
        st.markdown('<p class="card-title">Genre Comparison</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="card-caption">Share of filtered records by genre alongside average price, rating, and reviews.</p>',
            unsafe_allow_html=True,
        )
        if df.empty:
            st.info("No data matches the current filters.")
            return

        summary = genre_summary(df)
        fig = px.pie(
            summary,
            names="Genre",
            values="Records",
            hole=0.52,
            color="Genre",
            color_discrete_map=GENRE_COLOR_MAP,
        )
        fig.update_traces(
            textinfo="percent",
            textposition="inside",
            hovertemplate="<b>%{label}</b><br>Records: %{value}<br>Share: %{percent}<extra></extra>",
        )
        fig.update_layout(
            **_base_plotly_layout(240),
            legend={"orientation": "h", "yanchor": "bottom", "y": -0.15, "xanchor": "center", "x": 0.5},
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        st.dataframe(
            summary,
            width="stretch",
            hide_index=True,
            column_config={
                "Genre": st.column_config.TextColumn("Genre"),
                "Records": st.column_config.NumberColumn("Records", format="%d"),
                "Avg Price": st.column_config.NumberColumn("Avg Price", format="$%.2f"),
                "Avg Rating": st.column_config.NumberColumn("Avg Rating", format="%.2f"),
                "Avg Reviews": st.column_config.NumberColumn("Avg Reviews", format="%d"),
            },
        )


def _render_yearly_trends_chart(df: pd.DataFrame) -> None:
    """Render dual-axis line chart tracking yearly average price and rating."""
    with st.container(border=True):
        st.markdown('<p class="card-title">Yearly Trends: Price vs. User Rating</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="card-caption">Annual average price in USD (left axis, amber) and average rating (right axis, indigo).</p>',
            unsafe_allow_html=True,
        )
        if df.empty:
            st.info("No data matches the current filters.")
            return

        trends = yearly_trends(df)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(
                x=trends["Year"],
                y=trends["Avg Price"],
                name="Avg Price ($)",
                mode="lines+markers",
                line={"color": COLOR_ACCENT, "width": 2.5},
                marker={"size": 7, "color": COLOR_ACCENT},
                hovertemplate="Avg Price: $%{y:.2f}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=trends["Year"],
                y=trends["Avg Rating"],
                name="Avg Rating",
                mode="lines+markers",
                line={"color": COLOR_INDIGO, "width": 2.5},
                marker={"size": 7, "color": COLOR_INDIGO},
                hovertemplate="Avg Rating: %{y:.2f} / 5.0<extra></extra>",
            ),
            secondary_y=True,
        )

        years = sorted(trends["Year"].astype(int).unique().tolist())
        fig.update_layout(
            **_base_plotly_layout(360),
            hovermode="x unified",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
            xaxis={
                "title": "Year",
                "tickmode": "array",
                "tickvals": years,
                "ticktext": [str(y) for y in years],
            },
        )
        fig.update_yaxes(
            title_text="Average Price (USD)",
            title_font={"color": COLOR_ACCENT},
            tickfont={"color": COLOR_ACCENT},
            tickprefix="$",
            secondary_y=False,
        )
        fig.update_yaxes(
            title_text="Average User Rating",
            title_font={"color": COLOR_INDIGO},
            tickfont={"color": COLOR_INDIGO},
            tickformat=".2f",
            secondary_y=True,
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _render_scatter_chart(df: pd.DataFrame) -> None:
    """Render scatter plot comparing Price against Reviews or User Rating."""
    with st.container(border=True):
        st.markdown('<p class="card-title">Price vs. Reader Engagement</p>', unsafe_allow_html=True)
        y_metric = st.radio(
            "Y-axis metric",
            options=["Reviews", "User Rating"],
            index=0,
            horizontal=True,
            key="scatter_y_axis",
            label_visibility="collapsed",
        )
        st.markdown(
            f'<p class="card-caption">Each point represents one book entry plotted by price (USD) and {y_metric.lower()}, coloured by genre.</p>',
            unsafe_allow_html=True,
        )
        if df.empty:
            st.info("No data matches the current filters.")
            return

        fig = px.scatter(
            df,
            x="Price",
            y=y_metric,
            color="Genre",
            color_discrete_map=GENRE_COLOR_MAP,
            custom_data=["Name", "Author", "Year", "User Rating", "Reviews"],
        )
        fig.update_traces(
            marker={"size": 8, "opacity": 0.78, "line": {"width": 0.5, "color": "#FFFFFF"}},
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Author: %{customdata[1]}<br>"
                "Year: %{customdata[2]}<br>"
                "Price: $%{x}<br>"
                "Rating: %{customdata[3]:.1f} / 5.0<br>"
                "Reviews: %{customdata[4]:,}<extra></extra>"
            ),
        )
        fig.update_layout(
            **_base_plotly_layout(324),
            xaxis={"title": "Price (USD)", "tickprefix": "$"},
            yaxis={"title": y_metric},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1, "title": ""},
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _render_kpis(metrics: Dict[str, Any]) -> None:
    """Render the four KPI cards at the top of the dashboard."""
    is_empty = metrics["total_records"] == 0
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        with st.container(border=True):
            st.metric(
                label="Total Records",
                value="-" if is_empty else f"{metrics['total_records']:,}",
            )
            sub = "No matching records" if is_empty else f"{metrics['unique_titles']:,} unique titles"
            st.markdown(f'<div class="kpi-subtext">{sub}</div>', unsafe_allow_html=True)

    with col2:
        with st.container(border=True):
            st.metric(
                label="Unique Authors",
                value="-" if is_empty else f"{metrics['unique_authors']:,}",
            )
            sub = "Try adjusting filters" if is_empty else "Distinct authors in view"
            st.markdown(f'<div class="kpi-subtext">{sub}</div>', unsafe_allow_html=True)

    with col3:
        with st.container(border=True):
            st.metric(
                label="Average Price",
                value="-" if is_empty else f"${metrics['avg_price']:.2f}",
            )
            if is_empty:
                sub = "USD per entry"
            elif metrics["free_titles"] > 0:
                noun = "title" if metrics["free_titles"] == 1 else "titles"
                sub = f"Includes {metrics['free_titles']} free {noun} ($0)"
            else:
                sub = "USD per entry"
            st.markdown(f'<div class="kpi-subtext">{sub}</div>', unsafe_allow_html=True)

    with col4:
        with st.container(border=True):
            st.metric(
                label="Average User Rating",
                value="-" if is_empty else f"{metrics['avg_rating']:.2f} / 5.0",
            )
            sub = "Amazon reader score" if not is_empty else "No matching records"
            st.markdown(f'<div class="kpi-subtext">{sub}</div>', unsafe_allow_html=True)


def main() -> None:
    """Run the Streamlit application."""
    _inject_custom_css()

    # A. Header
    st.markdown('<div class="amber-bar"></div>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">Amazon Bestselling Books Analysis (2009-2019)</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Interactive exploratory data analysis of Kaggle\'s Top 50 Bestselling Books dataset.</p>',
        unsafe_allow_html=True,
    )

    try:
        # B. Sidebar upload & data loading
        with st.sidebar:
            st.markdown("### Use your own CSV")
            uploaded_file = st.file_uploader(
                "Upload a CSV file",
                type=["csv"],
                key="csv_uploader",
                help=f"Required columns: {', '.join(REQUIRED_COLUMNS)}",
            )

        app_dir = Path(__file__).resolve().parent
        local_csv = find_local_csv(app_dir)

        source_label: str
        clean_df: pd.DataFrame
        clean_stats: Dict[str, int]

        if uploaded_file is not None:
            try:
                clean_df, clean_stats = _load_and_clean_bytes(uploaded_file.getvalue())
                source_label = uploaded_file.name
            except ValueError as exc:
                st.error(f"Uploaded file could not be used. {exc}")
                st.info(
                    "Please upload a CSV containing all 7 required columns: "
                    + ", ".join(REQUIRED_COLUMNS)
                    + "."
                )
                st.stop()
            except Exception:
                st.error("Could not read the uploaded CSV file. Please verify it is a valid, non-empty CSV.")
                st.stop()
        elif local_csv is not None:
            try:
                clean_df, clean_stats = _load_and_clean_local(str(local_csv))
                source_label = local_csv.name
            except ValueError as exc:
                st.error(f"The local dataset failed validation. {exc}")
                st.stop()
            except Exception:
                st.error(
                    f"Could not read '{local_csv.name}'. Please check the file encoding and format, "
                    "or upload a valid CSV in the sidebar."
                )
                st.stop()
        else:
            st.info(
                f"No dataset found in the project folder. Place `{DEFAULT_CSV_NAME}` in the workspace root "
                "or upload a CSV file using the **Use your own CSV** uploader in the sidebar."
            )
            st.stop()

        if clean_df.empty:
            st.warning("The dataset contains no valid rows after cleaning. Please check the CSV file.")
            st.stop()

        st.markdown(f'<span class="source-pill">Source: {source_label}</span>', unsafe_allow_html=True)

        # Compute dynamic defaults from the loaded dataset
        data_genres = [g for g in VALID_GENRES if g in set(clean_df["Genre"].unique())]
        for g in sorted(clean_df["Genre"].unique()):
            if g not in data_genres:
                data_genres.append(g)

        min_year = int(clean_df["Year"].min())
        max_year = int(clean_df["Year"].max())
        default_years = (min_year, max_year)

        # Initialize or clamp widget session state when dataset changes (e.g. new CSV upload)
        if "filter_genres" not in st.session_state:
            st.session_state["filter_genres"] = list(data_genres)
        else:
            kept = [g for g in st.session_state["filter_genres"] if g in data_genres]
            if not kept and uploaded_file is not None and st.session_state.get("_last_source") != source_label:
                st.session_state["filter_genres"] = list(data_genres)

        if "filter_year_range" not in st.session_state or st.session_state.get("_last_source") != source_label:
            st.session_state["filter_year_range"] = default_years
        else:
            cur_start, cur_end = st.session_state["filter_year_range"]
            clamped_start = max(min_year, min(max_year, int(cur_start)))
            clamped_end = max(clamped_start, min(max_year, int(cur_end)))
            st.session_state["filter_year_range"] = (clamped_start, clamped_end)

        st.session_state.setdefault("filter_min_rating", 3.0)
        st.session_state.setdefault("filter_search", "")
        st.session_state["_last_source"] = source_label

        # C. Sidebar filters
        with st.sidebar:
            st.divider()
            st.markdown("### Filters")

            selected_genres = st.multiselect(
                "Genre",
                options=data_genres,
                key="filter_genres",
            )

            if min_year < max_year:
                selected_years = st.slider(
                    "Year range",
                    min_value=min_year,
                    max_value=max_year,
                    key="filter_year_range",
                )
            else:
                st.caption(f"Year: {min_year} (only one year in dataset)")
                selected_years = (min_year, max_year)

            selected_rating = st.slider(
                "Minimum rating",
                min_value=3.0,
                max_value=4.9,
                step=0.1,
                key="filter_min_rating",
            )

            search_query = st.text_input(
                "Search title or author",
                placeholder="e.g. Kinney, Habits, Gatsby",
                key="filter_search",
            )

            st.button(
                "Reset filters",
                on_click=_reset_filters,
                args=(list(data_genres), default_years),
                key="reset_filters_btn",
                width="stretch",
            )

        filtered_df = apply_filters(
            clean_df,
            genres=selected_genres,
            year_range=selected_years,
            min_rating=selected_rating,
            query=search_query,
        )

        with st.sidebar:
            st.markdown(f"**Showing {len(filtered_df):,} of {len(clean_df):,} records**")

        # D. KPI Row
        _render_kpis(kpis(filtered_df))
        st.write("")

        # E. 2x2 Charts Grid
        row1_left, row1_right = st.columns(2)
        with row1_left:
            _render_top_authors_chart(filtered_df)
        with row1_right:
            _render_genre_comparison_chart(filtered_df)

        st.write("")

        row2_left, row2_right = st.columns(2)
        with row2_left:
            _render_yearly_trends_chart(filtered_df)
        with row2_right:
            _render_scatter_chart(filtered_df)

        st.write("")

        # F. Key Insights
        with st.container(border=True):
            st.markdown('<p class="card-title">Key Insights</p>', unsafe_allow_html=True)
            insights = build_insights(filtered_df)
            bullet_html = "".join(f"<li>{item}</li>" for item in insights)
            st.markdown(f'<ul class="insight-list">{bullet_html}</ul>', unsafe_allow_html=True)

        st.write("")

        # G. Data Table & CSV Download
        with st.container(border=True):
            st.markdown('<p class="card-title">Filtered Bestsellers Data</p>', unsafe_allow_html=True)
            st.markdown(
                '<p class="card-caption">Click any column header to sort. Export downloads the exact rows currently shown.</p>',
                unsafe_allow_html=True,
            )
            display_cols = ["Name", "Author", "Genre", "Year", "Price", "User Rating", "Reviews"]
            table_df = filtered_df[display_cols] if not filtered_df.empty else pd.DataFrame(columns=display_cols)

            if filtered_df.empty:
                st.info("No data matches the current filters.")
            else:
                st.dataframe(
                    table_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Name": st.column_config.TextColumn("Name", width="large"),
                        "Author": st.column_config.TextColumn("Author", width="medium"),
                        "Genre": st.column_config.TextColumn("Genre", width="small"),
                        "Year": st.column_config.NumberColumn("Year", format="%d"),
                        "Price": st.column_config.NumberColumn("Price", format="$%d"),
                        "User Rating": st.column_config.NumberColumn("User Rating", format="%.1f"),
                        "Reviews": st.column_config.NumberColumn("Reviews", format="%d"),
                    },
                )

            st.download_button(
                label="Download filtered CSV",
                data=to_csv_bytes(table_df),
                file_name="filtered_bestsellers.csv",
                mime="text/csv",
                key="download_filtered_csv",
                disabled=filtered_df.empty,
            )

        st.write("")

        # Collapsed Data quality report
        with st.expander("Data quality report", expanded=False):
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Rows loaded", f"{clean_stats['rows_loaded']:,}")
            q2.metric("Duplicates dropped", f"{clean_stats['duplicates_dropped']:,}")
            q3.metric("Missing rows dropped", f"{clean_stats['missing_dropped']:,}")
            q4.metric("Final clean rows", f"{clean_stats['rows_final']:,}")
            st.caption(
                "Cleaning steps: trim whitespace, verify 7 required columns, drop exact duplicates, "
                "coerce numeric types, drop rows with missing values (no silent imputation), and normalize genre labels."
            )

        # H. Footer
        st.markdown(
            f"""
            <div class="app-footer">
                Built with Python, Pandas, Plotly and Streamlit using Kaggle's Amazon Top 50 Bestselling Books (2009-2019) dataset.
                &nbsp;·&nbsp;
                <a href="{GITHUB_REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub Repository</a>
            </div>
            """,
            unsafe_allow_html=True,
        )

    except Exception:
        st.error(
            "An unexpected issue occurred while rendering the dashboard. "
            "Please refresh the page or verify the CSV format."
        )


if __name__ == "__main__":
    main()
