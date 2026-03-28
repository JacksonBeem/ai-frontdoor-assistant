from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st


EVENT_COLORS: dict[str, str] = {
    "visitor_detected": "#D7F3D8",
    "package_delivered": "#D9EBFF",
    "visitor_lingering": "#FFE4CC",
    "package_removed": "#F7D9D9",
}


def get_db_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "events.db"


def query_events(
    db_path: Path,
    selected_event_types: list[str],
    selected_date: Optional[date],
    limit: int = 50,
) -> pd.DataFrame:
    where_clauses: list[str] = []
    params: list[object] = []

    if selected_event_types:
        placeholders = ",".join(["?"] * len(selected_event_types))
        where_clauses.append(f"event_type IN ({placeholders})")
        params.extend(selected_event_types)

    if selected_date is not None:
        start = datetime.combine(selected_date, datetime.min.time())
        end = start + timedelta(days=1)
        where_clauses.append("timestamp >= ? AND timestamp < ?")
        params.extend([start.isoformat(), end.isoformat()])

    where_sql = ""
    if where_clauses:
        where_sql = "WHERE " + " AND ".join(where_clauses)

    sql = f"""
    SELECT id, timestamp, event_type, track_id, duration_seconds, package_present, ai_response, details
    FROM events
    {where_sql}
    ORDER BY timestamp DESC
    LIMIT ?
    """
    params.append(limit)

    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def query_total_events_today(db_path: Path) -> int:
    start = datetime.combine(date.today(), datetime.min.time()).isoformat()
    end = (datetime.combine(date.today(), datetime.min.time()) + timedelta(days=1)).isoformat()
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM events WHERE timestamp >= ? AND timestamp < ?",
            (start, end),
        ).fetchone()
    return int(row[0]) if row else 0


def query_last_event_time(db_path: Path) -> Optional[datetime]:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT timestamp FROM events ORDER BY timestamp DESC LIMIT 1").fetchone()
    if not row:
        return None
    return datetime.fromisoformat(row[0])


def render_status_cards(db_path: Path) -> None:
    last_event_dt = query_last_event_time(db_path)
    total_today = query_total_events_today(db_path)
    now = datetime.now()
    camera_active = bool(last_event_dt and (now - last_event_dt) <= timedelta(minutes=2))

    col1, col2, col3 = st.columns(3)
    col1.metric("Camera Active (Inferred)", "Yes" if camera_active else "No")
    col2.metric("Last Event Time", last_event_dt.strftime("%Y-%m-%d %H:%M:%S") if last_event_dt else "None")
    col3.metric("Total Events Today", str(total_today))


def render_timeline(events_df: pd.DataFrame) -> None:
    st.subheader("Event Timeline")
    if events_df.empty:
        st.info("No events found for current filters.")
        return

    display_df = events_df[["timestamp", "event_type", "duration_seconds", "ai_response"]].copy()

    def row_style(row: pd.Series) -> list[str]:
        color = EVENT_COLORS.get(str(row["event_type"]), "#F0F0F0")
        styles: list[str] = []
        for column_name in display_df.columns:
            if column_name == "event_type":
                styles.append(f"background-color: {color}; color: #1f1f1f;")
            else:
                styles.append("")
        return styles

    styled = display_df.style.apply(row_style, axis=1)
    st.dataframe(styled, use_container_width=True, hide_index=True)


def render_sidebar(db_path: Path) -> tuple[list[str], Optional[date], bool]:
    st.sidebar.header("Filters")
    all_event_types = ["visitor_detected", "package_delivered", "visitor_lingering", "package_removed"]
    selected_types: list[str] = []
    for event_type in all_event_types:
        if st.sidebar.checkbox(event_type, value=True):
            selected_types.append(event_type)

    use_date_filter = st.sidebar.checkbox("Filter by date", value=False)
    selected_date: Optional[date] = None
    if use_date_filter:
        selected_date = st.sidebar.date_input("Event date", value=date.today())

    auto_refresh = st.sidebar.checkbox("Auto-refresh (5s)", value=True)
    if auto_refresh:
        try:
            from streamlit_autorefresh import st_autorefresh

            st_autorefresh(interval=5000, key="dashboard-refresh")
        except Exception:
            st.sidebar.caption("Install streamlit-autorefresh to enable timed refresh.")

    st.sidebar.caption(f"DB: {db_path}")
    return selected_types, selected_date, auto_refresh


def main() -> None:
    st.set_page_config(page_title="Frontdoor AI Dashboard", layout="wide")
    st.title("Frontdoor AI Doorman Dashboard")

    db_path = get_db_path()
    if not db_path.exists():
        st.warning("events.db not found yet. Start the main app and trigger events first.")
        return

    selected_types, selected_date, _ = render_sidebar(db_path)
    render_status_cards(db_path)
    events_df = query_events(db_path, selected_types, selected_date, limit=50)
    render_timeline(events_df)


if __name__ == "__main__":
    main()
