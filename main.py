"""
Expense Tracker App - Interactive Streamlit Dashboard

Entry point for the personal finance data science application.
Launch with:
    streamlit run main.py
"""

from __future__ import annotations

import datetime
import io
import pandas as pd
import streamlit as st

from src.data_generator import generate_synthetic_expenses
from src.data_cleaning import clean_transactions, validate_schema, check_data_quality
from src.feature_engineering import enrich_features, prepare_ml_features
from src.analytics import (
    calculate_kpis,
    category_analysis,
    monthly_analysis,
    monthly_trend_analysis,
    compare_periods,
    compare_periods_by_category,
    payment_mode_analysis,
    generate_spending_insights,
)
from src.budget_analysis import compare_budget, get_budget_summary, DEFAULT_MONTHLY_BUDGET
from src.anomaly_detection import detect_anomalies_iqr, summarize_anomalies
from src.database import load_transactions, save_transactions, DEFAULT_DB_PATH
from src.sentiment import (
    DEFAULT_SENTIMENT_DB_PATH,
    clear_sentiment_events,
    compute_sentiment_distribution,
    compute_sentiment_trends,
    extract_top_keywords,
    find_recurring_negative_feedback,
    generate_sentiment_insights,
    generate_stream_batch,
    ingest_text_event,
    list_sentiment_sources,
    load_gemini_api_key,
    load_sentiment_events,
)
from src.youtube_ingestion import (
    YouTubeAPIError,
    extract_video_id,
    ingest_youtube_comments,
    load_youtube_api_key,
)

# 1. Page Configuration
st.set_page_config(
    page_title="Expense Tracker App",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main():
    # 2. Header and Project Overview
    st.title("💰 Expense Tracker App")
    st.markdown(
        """
        Welcome to the **Expense Tracker App**, a Data Science & Machine Learning platform for intelligent
        personal finance management. Automate transaction cleaning, track budgets, detect anomalies,
        and gain actionable insights into your spending habits.
        """
    )

    # 3. Sidebar: Data Ingestion Controls
    st.sidebar.header("📁 Data Source Selection")
    data_source = st.sidebar.radio(
        "Choose transaction source:",
        options=["Synthetic Dataset (Demo)", "Upload CSV Statement", "Local SQLite Database"],
        index=0,
    )

    raw_df = pd.DataFrame()

    if data_source == "Synthetic Dataset (Demo)":
        st.sidebar.subheader("Synthetic Generator Parameters")
        n_samples = st.sidebar.slider("Number of transactions:", min_value=50, max_value=500, value=200, step=25)
        random_seed = st.sidebar.number_input("Random Seed:", min_value=1, max_value=9999, value=42)

        if st.sidebar.button("Generate Fresh Transactions", key="gen_btn") or "df_synthetic" not in st.session_state:
            st.session_state["df_synthetic"] = generate_synthetic_expenses(n_records=n_samples, seed=random_seed)

        raw_df = st.session_state.get("df_synthetic", pd.DataFrame())

    elif data_source == "Upload CSV Statement":
        uploaded_file = st.sidebar.file_uploader("Upload Bank Statement (CSV):", type=["csv"])
        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                st.sidebar.success(f"Uploaded {len(raw_df)} rows successfully.")
            except Exception as e:
                st.sidebar.error(f"Error reading CSV: {e}")
        else:
            st.info("👆 Please upload a transaction CSV file from the sidebar, or select 'Synthetic Dataset (Demo)'.")
            st.stop()

    elif data_source == "Local SQLite Database":
        raw_df = load_transactions(DEFAULT_DB_PATH)
        if raw_df.empty:
            st.sidebar.warning("No records found in local SQLite database.")
            st.info("Local database is empty. Generate synthetic transactions or upload a CSV to populate it.")
            if st.button("Initialize & Seed SQLite DB with Sample Data"):
                sample = generate_synthetic_expenses(n_records=150, seed=42)
                save_transactions(sample, DEFAULT_DB_PATH, if_exists="replace")
                st.success("Seeded SQLite database. Please re-select Local SQLite Database.")
                st.rerun()
            st.stop()

    if raw_df.empty:
        st.warning("No data available to display.")
        st.stop()

    # 4. Pipeline Execution: Validation, Cleaning & Feature Engineering
    is_valid, missing = validate_schema(raw_df)
    if not is_valid:
        st.error(f"Input data does not conform to required schema. Missing columns: {missing}")
        st.stop()

    clean_df = clean_transactions(raw_df)
    if clean_df.empty:
        st.warning("⚠️ No valid transactions remained after cleaning and normalization.")
        st.stop()
    enriched_df = enrich_features(clean_df)

    # 4b. Sidebar Filters for Dynamic Dashboard View
    st.sidebar.markdown("---")
    st.sidebar.header("🔍 Filter Transactions")

    all_categories = sorted(enriched_df["category"].dropna().unique().tolist())
    selected_categories = st.sidebar.multiselect(
        "Filter by Category:",
        options=all_categories,
        default=all_categories,
    )

    all_types = sorted(enriched_df["transaction_type"].dropna().unique().tolist()) if "transaction_type" in enriched_df.columns else ["Debit", "Credit"]
    selected_types = st.sidebar.multiselect(
        "Filter by Transaction Type:",
        options=all_types,
        default=all_types,
    )

    valid_dates = pd.to_datetime(enriched_df["date"], errors="coerce").dropna().sort_values()
    if not valid_dates.empty:
        dataset_min_date = valid_dates.iloc[0].date()
        dataset_max_date = valid_dates.iloc[-1].date()
        selected_date_range = st.sidebar.date_input(
            "Filter by Date Range:",
            value=(dataset_min_date, dataset_max_date),
            min_value=dataset_min_date,
            max_value=dataset_max_date,
        )
    else:
        dataset_min_date = datetime.date(2026, 1, 1)
        dataset_max_date = datetime.date(2026, 12, 31)
        selected_date_range = (dataset_min_date, dataset_max_date)

    # Filtered view without mutating the base enriched_df
    filtered_df = enriched_df.copy()
    if selected_categories:
        filtered_df = filtered_df[filtered_df["category"].isin(selected_categories)]
    else:
        filtered_df = filtered_df.iloc[0:0]

    if selected_types and "transaction_type" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["transaction_type"].isin(selected_types)]
    elif not selected_types:
        filtered_df = filtered_df.iloc[0:0]

    if isinstance(selected_date_range, (tuple, list)) and len(selected_date_range) == 2:
        start_d, end_d = selected_date_range
        filtered_df = filtered_df[
            (filtered_df["date"].astype(str) >= str(start_d)) &
            (filtered_df["date"].astype(str) <= str(end_d))
        ]

    if len(filtered_df) < len(enriched_df):
        st.sidebar.info(f"Showing {len(filtered_df)} of {len(enriched_df)} transactions.")

    if filtered_df.empty:
        st.warning("⚠️ No transactions match the current filter selection. Please broaden your filter criteria in the sidebar.")

    # 5. Top-line KPI Cards
    kpis = calculate_kpis(filtered_df)
    st.markdown("### 📌 Financial Overview")
    kpi_cols = st.columns(5)
    kpi_cols[0].metric("Total Expenses", f"${kpis['total_expenses']:,.2f}")
    kpi_cols[1].metric("Total Income", f"${kpis['total_income']:,.2f}")
    kpi_cols[2].metric("Net Savings", f"${kpis['net_savings']:,.2f}")
    kpi_cols[3].metric("Savings Rate", f"{kpis['savings_rate_pct']:.1f}%")
    kpi_cols[4].metric("Transactions", f"{kpis['total_transactions']}")

    # 5b. Actionable Data-Driven Insights Banner
    with st.expander("💡 Key Spending Insights & Observations", expanded=True):
        insights = generate_spending_insights(filtered_df, DEFAULT_MONTHLY_BUDGET)
        for s in insights:
            st.markdown(f"- {s}")

    st.markdown("---")

    # 6. Interactive Multi-Tab Interface
    tab_analytics, tab_budget, tab_anomalies, tab_data, tab_sentiment = st.tabs([
        "📊 Spending Analytics & Trends",
        "🎯 Budget Tracking",
        "⚠️ Statistical Anomaly Detection",
        "📋 Data Explorer & ML Prep",
        "💬 Real-Time Sentiment",
    ])

    # TAB 1: Spending Analytics
    with tab_analytics:
        col_cat, col_month = st.columns([1, 1])

        with col_cat:
            st.subheader("Spending by Category")
            cat_df = category_analysis(filtered_df)
            if not cat_df.empty:
                st.dataframe(
                    cat_df.style.format({"total_amount": "${:,.2f}", "percentage": "{:.1f}%"}),
                    use_container_width=True,
                )
                st.bar_chart(
                    data=cat_df.set_index("category")["total_amount"],
                    x_label="Expense Category",
                    y_label="Total Spending ($)",
                )
            else:
                st.info("No expense data available for category analysis under current filters.")

        with col_month:
            st.subheader("Monthly Cashflow Trajectory")
            month_df = monthly_analysis(filtered_df)
            if not month_df.empty:
                st.dataframe(
                    month_df.style.format({"expenses": "${:,.2f}", "income": "${:,.2f}", "net_savings": "${:,.2f}"}),
                    use_container_width=True,
                )
                chart_data = month_df.set_index("year_month")[["expenses", "income"]]
                st.line_chart(
                    chart_data,
                    x_label="Month (YYYY-MM)",
                    y_label="Cashflow ($)",
                )
            else:
                st.info("No monthly time-series data available under current filters.")

        # Month-over-Month (MoM) Growth Analysis
        st.subheader("📈 Month-over-Month (MoM) Trend Analysis")
        mom_df = monthly_trend_analysis(filtered_df)
        if not mom_df.empty:
            st.dataframe(
                mom_df.style.format({
                    "expenses": "${:,.2f}",
                    "income": "${:,.2f}",
                    "net_savings": "${:,.2f}",
                    "mom_expense_change": "${:,.2f}",
                    "mom_expense_growth_pct": "{:.1f}%",
                }),
                use_container_width=True,
            )
        else:
            st.info("Insufficient monthly data to compute MoM trends.")

        # Period-over-Period Spending Comparison
        st.subheader("🔄 Period-over-Period Spending Comparison")
        st.markdown("Compare total and category spending across two customized date ranges.")
        
        f_dates = pd.to_datetime(filtered_df["date"], errors="coerce").dropna().sort_values()
        if not f_dates.empty:
            min_date = f_dates.iloc[0].date()
            max_date = f_dates.iloc[-1].date()
            mid_date = min_date + (max_date - min_date) // 2
        else:
            min_date = dataset_min_date
            max_date = dataset_max_date
            mid_date = dataset_min_date

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown("**Period A (Baseline):**")
            p_a_start = st.date_input("Period A Start:", value=min_date, key="pa_start")
            p_a_end = st.date_input("Period A End:", value=mid_date, key="pa_end")

        with col_p2:
            st.markdown("**Period B (Comparison):**")
            p_b_start = st.date_input("Period B Start:", value=mid_date, key="pb_start")
            p_b_end = st.date_input("Period B End:", value=max_date, key="pb_end")

        comp_res = compare_periods(
            filtered_df,
            str(p_a_start),
            str(p_a_end),
            str(p_b_start),
            str(p_b_end),
        )

        col_res1, col_res2, col_res3, col_res4 = st.columns(4)
        col_res1.metric("Period A Spending", f"${comp_res['period_a_spending']:,.2f}")
        col_res2.metric("Period B Spending", f"${comp_res['period_b_spending']:,.2f}")
        col_res3.metric("Absolute Difference", f"${comp_res['absolute_change']:,.2f}")
        delta_str = f"{comp_res['percentage_change']:+.1f}% ({comp_res['direction']})"
        col_res4.metric("Change Rate", delta_str)

        st.markdown("**Category Breakdown: Period A vs. Period B:**")
        comp_cat_df = compare_periods_by_category(
            filtered_df,
            str(p_a_start),
            str(p_a_end),
            str(p_b_start),
            str(p_b_end),
        )
        if not comp_cat_df.empty:
            st.dataframe(
                comp_cat_df.style.format({
                    "period_a_spent": "${:,.2f}",
                    "period_b_spent": "${:,.2f}",
                    "absolute_change": "${:,.2f}",
                    "percentage_change": "{:.1f}%",
                }),
                use_container_width=True,
            )
        else:
            st.caption("No category spending data for selected periods.")

        st.subheader("💳 Payment Mode Breakdown")
        pm_df = payment_mode_analysis(filtered_df)
        if not pm_df.empty:
            st.dataframe(
                pm_df.style.format({"total_amount": "${:,.2f}"}),
                use_container_width=True,
            )
        else:
            st.info("No payment mode data available.")

    # TAB 2: Budget Tracking
    with tab_budget:
        st.subheader("Category Budget vs. Actual Spending")
        st.markdown("Compare actual expenses against defined budget thresholds.")

        budget_df = compare_budget(filtered_df, DEFAULT_MONTHLY_BUDGET)
        summary = get_budget_summary(budget_df)

        b_kpis = st.columns(4)
        b_kpis[0].metric("Total Budget", f"${summary['total_budget']:,.2f}")
        b_kpis[1].metric("Total Spent", f"${summary['total_spent']:,.2f}")
        b_kpis[2].metric("Total Variance", f"${summary['total_variance']:,.2f}")
        b_kpis[3].metric("Overall Utilization", f"{summary['overall_utilization_pct']:.1f}%")

        st.dataframe(
            budget_df.style.format({
                "budget": "${:,.2f}",
                "actual_spent": "${:,.2f}",
                "variance": "${:,.2f}",
                "utilization_pct": "{:.1f}%",
            }),
            use_container_width=True,
        )

        if summary["has_overrun"]:
            st.warning(f"⚠️ Budget Alert: The following categories exceeded their allocations: {', '.join(summary['exceeded_categories'])}")
        if summary["near_limit_categories"]:
            st.info(f"ℹ️ Warning: Approaching limits in: {', '.join(summary['near_limit_categories'])}")
        if summary["unbudgeted_categories"]:
            st.caption(f"Note: Unbudgeted spending recorded in: {', '.join(summary['unbudgeted_categories'])}")

    # TAB 3: Anomaly Detection
    with tab_anomalies:
        st.subheader("Statistical Outlier Transactions (IQR Method)")
        st.markdown(
            "Identifies transactions whose amounts significantly exceed typical bounds for their category. "
            "*Note: Statistical flags highlight unusual spending patterns for review; they do not imply fraud.*"
        )

        multiplier = st.slider("Anomaly Sensitivity Multiplier (IQR Fence):", 1.0, 3.0, 1.5, 0.25)
        anomaly_results = detect_anomalies_iqr(filtered_df, multiplier=multiplier, by_category=True)
        anom_summary = summarize_anomalies(anomaly_results)

        anom_cols = st.columns(4)
        anom_cols[0].metric("Transactions Audited", anom_summary["total_transactions"])
        anom_cols[1].metric("Flagged Outliers", anom_summary["anomaly_count"])
        anom_cols[2].metric("Anomaly Rate", f"{anom_summary['anomaly_rate_pct']:.1f}%")
        anom_cols[3].metric("Flagged Spending", f"${anom_summary['anomalous_total_amount']:,.2f}")

        anomalies_only = anomaly_results[anomaly_results["is_anomaly"] == True]

        if not anomalies_only.empty:
            st.error(f"Found {len(anomalies_only)} outlier transactions requiring review.")
            st.dataframe(
                anomalies_only[["date", "description", "amount", "category", "payment_mode", "anomaly_reason"]],
                use_container_width=True,
            )
        else:
            st.success("No anomalous transactions detected with current sensitivity settings.")

    # TAB 4: Data Explorer & Quality & ML Prep
    with tab_data:
        st.subheader("Dataset Quality & Schema Audit")
        quality = check_data_quality(raw_df)
        q_cols = st.columns(3)
        q_cols[0].metric("Total Raw Rows", quality["total_records"])
        q_cols[1].metric("Duplicate IDs Found", quality["duplicate_ids"])
        q_cols[2].metric("Date Range", f"{quality.get('date_min')} to {quality.get('date_max')}")

        st.subheader("Filtered & Cleaned Transaction Records")
        st.caption(f"Displaying {len(filtered_df)} of {len(enriched_df)} total cleaned transactions.")
        st.dataframe(filtered_df, use_container_width=True)

        csv_buffer = io.StringIO()
        filtered_df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Download Active Dataset (CSV)",
            data=csv_buffer.getvalue(),
            file_name="cleaned_expenses.csv",
            mime="text/csv",
        )

        # ML Feature Matrix Preview
        with st.expander("🔬 Machine Learning Feature Matrix Preview (ML Preparation)", expanded=False):
            st.markdown(
                "This numerical matrix transforms transaction records into standardized features "
                "ready for machine learning models (e.g., log-transformed amounts, cyclical sine/cosine "
                "temporal representations, and one-hot categorical encodings)."
            )
            ml_matrix = prepare_ml_features(filtered_df)
            if not ml_matrix.empty:
                st.dataframe(ml_matrix.head(10), use_container_width=True)
                st.caption(f"Feature matrix shape: {ml_matrix.shape[0]} samples × {ml_matrix.shape[1]} numerical features.")
            else:
                st.info("No data available to construct ML feature matrix under current filters.")

    # TAB 5: Real-Time Social Listening & Sentiment Analysis
    with tab_sentiment:
        st.subheader("💬 Social Listening & Near-Real-Time Sentiment Analysis")
        st.markdown(
            "Analyze public YouTube video comments (via **YouTube Data API v3**) or manual feedback, "
            "classify each entry as **Positive**, **Negative**, or **Neutral**, monitor trends, surface "
            "keywords and recurring negative themes, and generate evidence-backed recommendations."
        )

        gemini_key_present = load_gemini_api_key() is not None
        use_gemini_ai = st.checkbox(
            "✨ Use Gemini AI (reads GEMINI_API_KEY from .env / environment; auto-fallbacks offline)",
            value=gemini_key_present,
            disabled=not gemini_key_present,
            help="Create a local .env file from .env.example with GEMINI_API_KEY=... to enable Gemini classification.",
        )

        # --- Section A: Particular YouTube Video & Near-Real-Time Monitoring ---
        yt_key_present = load_youtube_api_key() is not None
        with st.expander("📺 Particular YouTube Video & Near-Real-Time Monitoring (YouTube Data API v3)", expanded=True):
            if not yt_key_present:
                st.info("Set `YOUTUBE_API_KEY=...` in your local `.env` file to enable live YouTube comment monitoring.")

            yt_col1, yt_col2, yt_col3, yt_col4 = st.columns([3, 1, 1, 1])
            yt_target = yt_col1.text_input(
                "Particular YouTube Video URL or ID (analyzes ONLY this video's comments):",
                value=st.session_state.get("yt_monitor_target", ""),
                placeholder="https://www.youtube.com/watch?v=... or 11-char ID",
                key="yt_url_input",
            )
            yt_poll_sec = yt_col2.selectbox(
                "Polling Interval (s):",
                options=[15, 30, 60, 120],
                index=1,
                help="Controls how often YouTube Data API v3 is polled when monitoring is active.",
            )
            yt_max_comments = yt_col3.number_input("Max Comments:", min_value=5, max_value=200, value=30, step=5)
            yt_max_pages = yt_col4.number_input("Max Pages:", min_value=1, max_value=5, value=2, step=1)

            btn_c1, btn_c2, btn_c3 = st.columns(3)
            if btn_c1.button("🎯 Fetch & Analyze Only This Video", disabled=not yt_key_present, use_container_width=True):
                try:
                    res = ingest_youtube_comments(
                        video_url_or_id=yt_target,
                        max_comments=int(yt_max_comments),
                        max_pages=int(yt_max_pages),
                        db_path=DEFAULT_SENTIMENT_DB_PATH,
                        use_gemini=use_gemini_ai,
                    )
                    vid = res["video_id"]
                    st.session_state["yt_monitor_target"] = yt_target
                    st.session_state["yt_monitor_video_id"] = vid
                    st.session_state["sentiment_scope_select"] = f"YouTube ({vid})"
                    st.session_state["yt_last_error"] = None
                    st.session_state["yt_last_poll_status"] = (
                        f"Isolated view set to `YouTube ({vid})` — fetched {res['fetched_count']} comment(s) "
                        f"({res['pages_fetched']} page(s)): **{res['inserted_count']} new** saved, "
                        f"**{res['duplicate_count']} duplicate(s)** skipped."
                        + (" (Stopped early at known comments.)" if res.get("stopped_early") else "")
                    )
                except (ValueError, YouTubeAPIError) as exc:
                    st.session_state["yt_last_error"] = str(exc)

            if btn_c2.button("▶ Start Monitoring", disabled=not yt_key_present, use_container_width=True):
                try:
                    vid = extract_video_id(yt_target)
                    st.session_state["yt_monitor_target"] = yt_target
                    st.session_state["yt_monitor_video_id"] = vid
                    st.session_state["yt_monitoring_active"] = True
                    st.session_state["yt_poll_count"] = 0
                    st.session_state["sentiment_scope_select"] = f"YouTube ({vid})"
                    st.session_state["yt_last_error"] = None
                    st.session_state["sentiment_sim_toggle"] = False
                except ValueError as exc:
                    st.session_state["yt_monitoring_active"] = False
                    st.session_state["yt_last_error"] = str(exc)

            if btn_c3.button("⏹ Stop Monitoring", use_container_width=True):
                st.session_state["yt_monitoring_active"] = False
                st.session_state["yt_last_poll_status"] = "Monitoring stopped by user."

            if st.session_state.get("yt_last_error"):
                st.error(st.session_state["yt_last_error"])
            elif st.session_state.get("yt_monitoring_active"):
                st.success(
                    f"🟢 Near-real-time YouTube monitoring ACTIVE for `YouTube ({st.session_state.get('yt_monitor_video_id')})` "
                    f"(polling every {yt_poll_sec}s; early-stop enabled to conserve API quota)."
                )
            elif st.session_state.get("yt_last_poll_status"):
                st.info(st.session_state["yt_last_poll_status"])

        # --- Section B: Manual Input & Simulated Demo Stream (Explicitly Labeled) ---
        ctrl_col1, ctrl_col2 = st.columns([2, 1])
        with ctrl_col1:
            with st.form("sentiment_manual_form", clear_on_submit=True):
                f_col1, f_col2 = st.columns([3, 1])
                new_text = f_col1.text_input("Submit manual feedback / comment:", placeholder="e.g., CSV upload failed with date error")
                new_source = f_col2.selectbox("Source:", ["Web Feedback", "App Store", "Support Chat", "Mobile App", "Billing Support"])
                submitted = st.form_submit_button("Ingest & Classify")
                if submitted:
                    if new_text.strip():
                        ev = ingest_text_event(
                            new_text,
                            source=new_source,
                            db_path=DEFAULT_SENTIMENT_DB_PATH,
                            use_gemini=use_gemini_ai,
                        )
                        st.session_state["sentiment_scope_select"] = new_source
                        st.success(
                            f"Classified as **{ev['sentiment']}** "
                            f"(score: {ev['score']:+.2f}, confidence: {ev['confidence']:.2f}, engine: {ev['engine']})."
                        )
                    else:
                        st.warning("Please enter non-empty text before submitting.")

        with ctrl_col2:
            sim_stream_on = st.toggle(
                "🧪 Simulated Demo Stream (synthetic, not live data)",
                value=False,
                key="sentiment_sim_toggle",
                disabled=bool(st.session_state.get("yt_monitoring_active", False)),
            )
            if sim_stream_on:
                st.session_state["sentiment_scope_select"] = "All Sources"
            b1, b2 = st.columns(2)
            if b1.button("Seed 10 Synthetic", use_container_width=True):
                generate_stream_batch(n_events=10, db_path=DEFAULT_SENTIMENT_DB_PATH)
                st.session_state["sentiment_scope_select"] = "All Sources"
                st.rerun()
            if b2.button("Clear Stored Events", use_container_width=True):
                clear_sentiment_events(DEFAULT_SENTIMENT_DB_PATH)
                st.session_state["yt_last_poll_status"] = None
                st.session_state["sentiment_scope_select"] = "All Sources"
                st.rerun()

        # --- Section C: Isolated Source Scope Selector ---
        available_sources = list_sentiment_sources(DEFAULT_SENTIMENT_DB_PATH)
        active_yt_vid = st.session_state.get("yt_monitor_video_id")
        if active_yt_vid:
            active_yt_src = f"YouTube ({active_yt_vid})"
            if active_yt_src not in available_sources:
                available_sources.insert(0, active_yt_src)
        scope_options = ["All Sources"] + available_sources
        if st.session_state.get("sentiment_scope_select") not in scope_options:
            st.session_state["sentiment_scope_select"] = "All Sources"

        scope_col1, scope_col2 = st.columns([2, 1])
        selected_scope = scope_col1.selectbox(
            "🎯 Dashboard Scope (isolate a specific YouTube video or view all sources):",
            options=scope_options,
            key="sentiment_scope_select",
        )
        trend_bucket_choice = scope_col2.selectbox(
            "Trend Time Granularity:",
            options=["Auto", "Minute", "Hour", "Day"],
            index=0,
        )

        def _render_social_listening_panel() -> None:
            now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S UTC")

            if st.session_state.get("yt_monitoring_active", False):
                target_vid = st.session_state.get("yt_monitor_video_id") or yt_target
                try:
                    poll_res = ingest_youtube_comments(
                        video_url_or_id=target_vid,
                        max_comments=int(yt_max_comments),
                        max_pages=int(yt_max_pages),
                        db_path=DEFAULT_SENTIMENT_DB_PATH,
                        use_gemini=use_gemini_ai,
                    )
                    st.session_state["yt_poll_count"] = int(st.session_state.get("yt_poll_count", 0)) + 1
                    st.caption(
                        f"🔴 Live Poll #{st.session_state['yt_poll_count']} at {now_utc} for `YouTube ({poll_res['video_id']})`: "
                        f"{poll_res['inserted_count']} new saved, {poll_res['duplicate_count']} already stored."
                    )
                except (ValueError, YouTubeAPIError) as exc:
                    st.session_state["yt_monitoring_active"] = False
                    st.session_state["yt_last_error"] = f"Monitoring stopped: {exc}"
                    st.error(st.session_state["yt_last_error"])
            elif st.session_state.get("sentiment_sim_toggle", False):
                generate_stream_batch(n_events=1, db_path=DEFAULT_SENTIMENT_DB_PATH)
                st.session_state["sim_tick_count"] = int(st.session_state.get("sim_tick_count", 0)) + 1
                st.caption(
                    f"🧪 Simulated Tick #{st.session_state['sim_tick_count']} at {now_utc} "
                    "(synthetic demo data, not live external monitoring)."
                )

            source_filter = None if selected_scope == "All Sources" else selected_scope
            events_df = load_sentiment_events(DEFAULT_SENTIMENT_DB_PATH, limit=5000, source=source_filter)
            dist = compute_sentiment_distribution(events_df)
            rec_df = find_recurring_negative_feedback(events_df, min_count=2, top_n=10)
            kw_df = extract_top_keywords(events_df, top_n=12, min_count=1)
            insights = generate_sentiment_insights(events_df, dist, rec_df)

            st.caption(f"Active Scope: **{selected_scope}** | Last rendered: `{now_utc}`")

            # 1. Social Listening KPIs
            s_cols = st.columns(5)
            s_cols[0].metric("Total Analysed", dist["total_events"])
            s_cols[1].metric("Positive", f"{dist['counts']['Positive']} ({dist['percentages']['Positive']:.1f}%)")
            s_cols[2].metric("Negative", f"{dist['counts']['Negative']} ({dist['percentages']['Negative']:.1f}%)")
            s_cols[3].metric("Neutral", f"{dist['counts']['Neutral']} ({dist['percentages']['Neutral']:.1f}%)")
            s_cols[4].metric("Avg Score", f"{dist['avg_score']:+.2f}")

            if events_df.empty:
                st.info(
                    f"No comments or events found for **{selected_scope}**. "
                    "Click **🎯 Fetch & Analyze Only This Video**, **▶ Start Monitoring**, or switch scope."
                )
                return

            # 2. Sentiment Distribution & Trends Over Time
            viz_col1, viz_col2 = st.columns(2)
            with viz_col1:
                st.markdown("**Sentiment Distribution**")
                dist_chart_df = pd.DataFrame({
                    "Sentiment": ["Positive", "Negative", "Neutral"],
                    "Count": [dist["counts"]["Positive"], dist["counts"]["Negative"], dist["counts"]["Neutral"]],
                })
                st.bar_chart(
                    dist_chart_df,
                    x="Sentiment",
                    y="Count",
                    color="Sentiment",
                    x_label="Sentiment",
                    y_label="Comment Count",
                )

            with viz_col2:
                st.markdown("**Sentiment Trends Over Time**")
                if trend_bucket_choice == "Minute":
                    freq = "min"
                elif trend_bucket_choice == "Hour":
                    freq = "h"
                elif trend_bucket_choice == "Day":
                    freq = "D"
                else:
                    dts = pd.to_datetime(events_df["created_at"], errors="coerce").dropna()
                    span_hours = ((dts.max() - dts.min()).total_seconds() / 3600.0) if len(dts) >= 2 else 0.0
                    freq = "min" if span_hours <= 2.0 else ("h" if span_hours <= 168.0 else "D")

                trend_df = compute_sentiment_trends(events_df, freq=freq)
                if not trend_df.empty:
                    st.line_chart(
                        trend_df.set_index("time_bucket")[["Positive", "Negative", "Neutral"]],
                        x_label=f"Time Bucket (UTC, freq={freq})",
                        y_label="Comment Count",
                    )

            # 3. Frequently Mentioned Keywords & Recurring Negative Themes
            kw_col, neg_col = st.columns(2)
            with kw_col:
                st.markdown("**Frequently Mentioned Keywords**")
                if not kw_df.empty:
                    st.dataframe(
                        kw_df.style.format({"share_pct": "{:.1f}%"}),
                        use_container_width=True,
                    )
                else:
                    st.info("No recurring keywords found yet.")

            with neg_col:
                st.markdown("**Recurring Negative Feedback Themes**")
                if not rec_df.empty:
                    st.dataframe(rec_df, use_container_width=True)
                else:
                    st.info("No recurring negative themes detected yet (threshold: >= 2 occurrences).")

            # 4. Actionable Insights & Recommendations (with supporting examples)
            st.markdown("**Actionable Insights & Recommendations**")
            for item in insights:
                examples = item.get("examples", [])
                ex_lines = ""
                if examples:
                    ex_lines = "\n" + "\n".join([f"> *\"{ex}\"*" for ex in examples])
                msg = f"**Observation:** {item['observation']}  \n**Recommendation:** {item['recommendation']}{ex_lines}"
                if item["severity"] == "warning":
                    st.warning(msg)
                elif item["severity"] == "success":
                    st.success(msg)
                else:
                    st.info(msg)

            # 5. Latest Classified Comments / Events
            st.markdown("**Latest Classified Entries (with Score & Confidence)**")
            display_cols = [c for c in ["created_at", "source", "sentiment", "score", "confidence", "raw_text"] if c in events_df.columns]
            st.dataframe(
                events_df[display_cols].head(50).style.format({"score": "{:+.2f}", "confidence": "{:.2f}"}),
                use_container_width=True,
            )

        if st.session_state.get("yt_monitoring_active", False):
            st.fragment(run_every=int(yt_poll_sec))(_render_social_listening_panel)()
        elif sim_stream_on:
            st.fragment(run_every=3)(_render_social_listening_panel)()
        else:
            _render_social_listening_panel()


if __name__ == "__main__":
    main()

