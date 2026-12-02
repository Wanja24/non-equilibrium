# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "pandas==2.3.3",
#     "pybliometrics==4.4.1",
#     "tqdm==4.68.3",
#     "xlsxwriter==3.2.9",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import pybliometrics
    import re
    from pybliometrics.scopus import ScopusSearch, AbstractRetrieval

    pybliometrics.scopus.init()

    mo.md("""
    <div style="
        padding: 36px;
        border-radius: 30px;
        background: rgba(255, 255, 255, 0.58);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(255,255,255,0.45);
        box-shadow: 0 20px 60px rgba(15, 23, 42, 0.16);
        margin-bottom: 28px;
    ">
        <div style="font-size: 13px; letter-spacing: 0.12em; color: #2563eb; font-weight: 800;">
            SCOPUS SYSTEMATIC REVIEW PIPELINE
        </div>

        <h1 style="font-size: 44px; font-weight: 850; margin: 10px 0; color:#0f172a;">
            📚 Literature Review Screening App
        </h1>

        <p style="font-size: 17px; color:#475569; max-width: 900px; line-height: 1.6;">
            Check Scopus result size, download records, reduce API calls with pre-filters,
            retrieve metadata, select final columns, and export a polished Excel screening table.
        </p>

        <div style="display:flex; gap:12px; flex-wrap:wrap; margin-top:22px;">
            <div style="background:rgba(255,255,255,0.65); padding:12px 18px; border-radius:16px;">🔑 Scopus API key</div>
            <div style="background:rgba(255,255,255,0.65); padding:12px 18px; border-radius:16px;">🌐 University VPN/network</div>
            <div style="background:rgba(255,255,255,0.65); padding:12px 18px; border-radius:16px;">💻 Local marimo app</div>
        </div>
    </div>
    """)
    return AbstractRetrieval, ScopusSearch, mo, pd, pybliometrics, re


@app.cell
def _(pybliometrics):
    pybliometrics.init()
    print(pybliometrics.utils.constants.CONFIG_FILE)
    return


@app.cell
def _(get_result_size):
    sample_n = get_result_size('TITLE-ABS-KEY("rangelands")', refresh=True)
    return


@app.cell
def _(AbstractRetrieval, ScopusSearch, mo, pd, re):
    COLUMN_DESCRIPTIONS = {
        "eid": "Scopus electronic identifier for the record.",
        "doi": "Digital Object Identifier.",
        "subtypeDescription": "Scopus document type, such as Article, Review, Book Chapter, etc.",
        "publicationName": "Journal or publication name.",
        "author_names": "Names of the authors.",
        "coverDate": "Publication date provided by Scopus.",
        "year": "Publication year derived from coverDate.",
        "month": "Publication month derived from coverDate.",
        "authkeywords": "Author-provided keywords.",
        "index_keywords": "Index keywords retrieved from Scopus article details.",
        "title": "Article title.",
        "description": "Abstract or description from Scopus.",
        "language": "Language retrieved from Scopus article details.",
    }


    def get_result_size(query, refresh):
        results = ScopusSearch(query, download=False, refresh=refresh, verbose=True)
        return results.get_results_size()


    def download_scopus_results(query, refresh):
        results = ScopusSearch(query, download=True, refresh=refresh, verbose=True)
        total_size = results.get_results_size()
        df = pd.DataFrame(results.results)
        return total_size, df

    def add_year_month(df):
        if df.empty or "coverDate" not in df.columns:
            return df.copy()

        out = df.copy()
        out["date"] = pd.to_datetime(out["coverDate"], errors="coerce")
        out["year"] = out["date"].dt.year
        out["month"] = out["date"].dt.month
        return out


    def retrieve_article_details(eids):
        articles = []

        for eid in mo.status.progress_bar(eids, title="Retrieving article details..."):
            articles.append(AbstractRetrieval(eid, view="FULL"))

        return articles


    def enrich_with_details(df, articles):
        out = df.copy()

        if articles:
            out["language"] = [a.language if a.language else "" for a in articles]
            out["index_keywords"] = [
                "; ".join(a.idxterms) if a.idxterms else "" for a in articles
            ]

        return out


    def extract_highlight_terms(user_terms, search_string):
        manual_terms = [t.strip() for t in user_terms.split(",") if t.strip()]

        if manual_terms:
            return manual_terms

        quoted = re.findall(r'"([^"]+)"', search_string)
        words = re.findall(r"\b[a-zA-Z][a-zA-Z\-\*]+\b", search_string)
        stopwords = {"TITLE", "ABS", "KEY", "AND", "OR", "NOT"}
        words = [w.replace("*", "") for w in words if w.upper() not in stopwords]

        return list(dict.fromkeys(quoted + words))


    def export_highlighted_excel(df, columns, highlight_terms, highlight_color, output_file):
        selected_df = df[columns].copy() if columns else df.copy()

        writer = pd.ExcelWriter(output_file, engine="xlsxwriter")
        workbook = writer.book
        worksheet = workbook.add_worksheet("screening")
        writer.sheets["screening"] = worksheet

        color_map = {
            "Red": "#DC2626",
            "Blue": "#2563EB",
            "Green": "#16A34A",
            "Orange": "#EA580C",
            "Purple": "#9333EA",
            "Pink": "#DB2777",
        }

        highlight_format = workbook.add_format({
            "font_color": color_map.get(highlight_color, "#DC2626"),
            "bold": True,
            "text_wrap": True,
            "valign": "top",
        })

        normal_format = workbook.add_format({
            "font_color": "black",
            "text_wrap": True,
            "valign": "top",
        })

        header_format = workbook.add_format({
            "bold": True,
            "font_color": "white",
            "bg_color": "#111827",
            "border": 1,
            "align": "center",
            "valign": "vcenter",
        })

        pattern = None
        if highlight_terms:
            escaped = [re.escape(term) for term in highlight_terms if term.strip()]
            if escaped:
                pattern = re.compile("|".join(escaped), re.IGNORECASE)

        for col_idx, col in enumerate(selected_df.columns):
            worksheet.write(0, col_idx, col, header_format)

        for row_idx, (_, row) in enumerate(selected_df.iterrows(), start=1):
            max_text_len = 0

            for col_idx, col in enumerate(selected_df.columns):
                value = "" if pd.isna(row[col]) else str(row[col])
                max_text_len = max(max_text_len, len(value))

                if col in ["title", "description", "abstract"] and pattern:
                    parts = []
                    last = 0

                    for match in pattern.finditer(value):
                        if match.start() > last:
                            before = value[last:match.start()]
                            if before:
                                parts.extend([normal_format, before])

                        matched = value[match.start():match.end()]
                        if matched:
                            parts.extend([highlight_format, matched])

                        last = match.end()

                    if last < len(value):
                        after = value[last:]
                        if after:
                            parts.extend([normal_format, after])

                    if len(parts) >= 4:
                        worksheet.write_rich_string(row_idx, col_idx, *parts)
                    elif len(parts) == 2:
                        worksheet.write(row_idx, col_idx, value, highlight_format)
                    else:
                        worksheet.write(row_idx, col_idx, value, normal_format)
                else:
                    worksheet.write(row_idx, col_idx, value, normal_format)

            estimated_lines = max(1, max_text_len // 85)
            worksheet.set_row(row_idx, min(estimated_lines * 18, 240))

        worksheet.freeze_panes(1, 0)
        worksheet.autofilter(0, 0, len(selected_df), max(len(selected_df.columns) - 1, 0))
        worksheet.set_column(0, len(selected_df.columns) - 1, 28)
        workbook.close()

        return output_file

    return (
        COLUMN_DESCRIPTIONS,
        add_year_month,
        download_scopus_results,
        enrich_with_details,
        get_result_size,
        retrieve_article_details,
    )


@app.cell
def _(mo):
    search_input = mo.ui.text_area(
        label="Scopus search string",
        value='TITLE-ABS-KEY("machine learning")',
        full_width=True,
    )

    refresh_toggle = mo.ui.checkbox(label="Refresh search", value=False)
    check_size_btn = mo.ui.run_button(label="🔍 Check sample size")
    download_btn = mo.ui.run_button(label="⬇️ Download results")

    mo.vstack([
        mo.md("""
    <div style="
        padding: 24px;
        border-radius: 22px;
        background: rgba(255,255,255,0.72);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255,255,255,0.45);
        box-shadow: 0 12px 32px rgba(15,23,42,0.08);
    ">
        <div style="font-size:13px; color:#2563eb; font-weight:800; letter-spacing:0.08em;">STEP 1</div>
        <h2 style="margin:4px 0 8px 0;">🔎 Search and sample size</h2>
        <p style="color:#64748b; margin:0;">
            First check how many records the search string returns. Download only after the result size looks appropriate.
        </p>
    </div>
    """),
        search_input,
        mo.hstack([refresh_toggle, check_size_btn, download_btn]),
    ])
    return check_size_btn, download_btn, refresh_toggle, search_input


@app.cell
def _(
    add_year_month,
    check_size_btn,
    download_btn,
    download_scopus_results,
    get_result_size,
    mo,
    pd,
    refresh_toggle,
    search_input,
):
    search_string = search_input.value.strip()

    # =========================================================
    # SEARCH SIZE CHECK
    # =========================================================

    if check_size_btn.value:
        try:
            sample_size = get_result_size(
                search_string,
                refresh_toggle.value
            )
            search_status = (
                f"✅ Search size checked. "
                f"Result contains **{sample_size:,}** records."
            )
        except Exception as e:
            sample_size = None
            search_status = f"❌ Size check failed: `{e}`"
    else:
        sample_size = None
        search_status = "Click **Check sample size** before downloading."


    # =========================================================
    # DOWNLOAD RESULTS
    # =========================================================

    if download_btn.value:
        try:
            downloaded_size, search_df = download_scopus_results(
                search_string,
                refresh_toggle.value,
            )

            download_status = (
                f"✅ Download completed. "
                f"Downloaded metadata for **{len(search_df):,}** records."
            )

        except Exception as e:
            search_df = pd.DataFrame()
            download_status = f"❌ Download failed: `{e}`"
    else:
        search_df = pd.DataFrame()
        download_status = "Click **Download results** after deciding on the search string."


    # =========================================================
    # PREP DATA
    # =========================================================

    df_pre = add_year_month(search_df)

    show_downloaded_df = mo.ui.checkbox(
        label="Show downloaded dataframe preview",
        value=False,
    )


    # =========================================================
    # DOCUMENT TYPE FILTER
    # =========================================================

    available_subtypes = (
        sorted(
            df_pre["subtypeDescription"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        if not df_pre.empty
        and "subtypeDescription" in df_pre.columns
        else []
    )

    subtype_selector = mo.ui.multiselect(
        options=available_subtypes,
        value=available_subtypes,
        label="Document types",
    )


    # =========================================================
    # MONTH-YEAR FILTER
    # =========================================================

    if (
        not df_pre.empty
        and "year" in df_pre.columns
        and df_pre["year"].notna().any()
    ):
        years = df_pre["year"].dropna().astype(int)
        min_year = int(years.min())
        max_year = int(years.max())
    else:
        min_year = 1990
        max_year = 2025

    year_options = list(range(min_year, max_year + 1))

    month_options = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]

    start_month_selector = mo.ui.dropdown(
        options=month_options,
        value="January",
        label="Start month",
    )

    start_year_selector = mo.ui.dropdown(
        options=year_options,
        value=min_year,
        label="Start year",
    )

    end_month_selector = mo.ui.dropdown(
        options=month_options,
        value="December",
        label="End month",
    )

    end_year_selector = mo.ui.dropdown(
        options=year_options,
        value=max_year,
        label="End year",
    )


    # =========================================================
    # RETRIEVE BUTTON
    # =========================================================

    retrieve_btn = mo.ui.run_button(
        label="📥 Retrieve article details"
    )


    # =========================================================
    # UI STYLE
    # =========================================================

    ui_style = mo.md("""
    <style>
    * {
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    /* Bigger input-like widgets */
    select,
    input,
    textarea {
        font-size: 18px !important;
        border-radius: 14px !important;
    }

    /* Dropdown / combobox style */
    [role="combobox"],
    [aria-haspopup="listbox"] {
        font-size: 18px !important;
        min-height: 48px !important;
        border-radius: 14px !important;
    }
    </style>
    """)


    # =========================================================
    # FINAL CLEAN UI
    # =========================================================

    mo.vstack([

        ui_style,

        # -----------------------------------------------------
        # STATUS ROW
        # -----------------------------------------------------

        mo.md(f"""
    <div style="
        display:grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap:18px;
        margin-bottom:30px;
    ">
        <div style="
            padding:22px;
            border-radius:22px;
            background:#eff6ff;
            border:1px solid #bfdbfe;
        ">
            <div style="
                color:#1d4ed8;
                font-weight:900;
                font-size:17px;
                margin-bottom:8px;
            ">
                Sample size
            </div>
            <div style="font-size:17px; line-height:1.6;">
                {search_status}
            </div>
        </div>

        <div style="
            padding:22px;
            border-radius:22px;
            background:#f0fdf4;
            border:1px solid #bbf7d0;
        ">
            <div style="
                color:#166534;
                font-weight:900;
                font-size:17px;
                margin-bottom:8px;
            ">
                Download
            </div>
            <div style="font-size:17px; line-height:1.6;">
                {download_status}
            </div>
        </div>
    </div>
    """),

        # -----------------------------------------------------
        # STEP HEADER
        # -----------------------------------------------------

        mo.md("""
    <div style="
        padding:34px;
        border-radius:30px;
        background:linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        border:1px solid #e2e8f0;
        box-shadow:0 20px 55px rgba(15,23,42,0.08);
        margin-bottom:28px;
    ">
        <div style="
            font-size:14px;
            color:#0ea5e9;
            font-weight:900;
            letter-spacing:0.12em;
        ">
            STEP 2
        </div>

        <div style="
            font-size:42px;
            font-weight:950;
            color:#0f172a;
            margin-top:10px;
            line-height:1.15;
        ">
            🧪 Pre-retrieval filters
        </div>

        <div style="
            font-size:20px;
            color:#64748b;
            margin-top:14px;
            line-height:1.7;
        ">
            Narrow downloaded Scopus records before retrieving article details.
            Use document type and month-year filters to control the metadata retrieval step.
        </div>
    </div>
    """),

        # -----------------------------------------------------
        # SETTINGS PANEL
        # -----------------------------------------------------

        mo.md("""
    <div style="
        padding:30px;
        border-radius:28px;
        background:white;
        border:1px solid #e5e7eb;
        box-shadow:0 18px 50px rgba(15,23,42,0.06);
        margin-bottom:18px;
    ">
        <div style="
            font-size:30px;
            font-weight:950;
            color:#0f172a;
            margin-bottom:8px;
        ">
            Filter settings
        </div>

        <div style="
            font-size:18px;
            color:#64748b;
            line-height:1.7;
        ">
            Decide which records should continue to article-detail retrieval.
        </div>
    </div>
    """),

        # -----------------------------------------------------
        # DOCUMENT TYPE ROW
        # -----------------------------------------------------

        mo.hstack([
            mo.md("""
    <div style="
        min-width:320px;
        padding:22px;
        border-radius:22px;
        background:#f8fafc;
        border:1px solid #e2e8f0;
    ">
        <div style="font-size:24px; font-weight:900; color:#0f172a;">
            📄 Document types
        </div>
        <div style="font-size:16px; color:#64748b; margin-top:8px; line-height:1.6;">
            Select the publication categories to include.
        </div>
    </div>
    """),
            subtype_selector,
        ], widths=[1, 2], align="center", gap=3),

        mo.md("<div style='height:26px;'></div>"),

        # -----------------------------------------------------
        # MONTH-YEAR RANGE ROW
        # -----------------------------------------------------

        mo.hstack([
            mo.md(f"""
    <div style="
        min-width:320px;
        padding:22px;
        border-radius:22px;
        background:#f8fafc;
        border:1px solid #e2e8f0;
    ">
        <div style="font-size:24px; font-weight:900; color:#0f172a;">
            📅 Publication period
        </div>
        <div style="font-size:16px; color:#64748b; margin-top:8px; line-height:1.6;">
            Select a start month/year and end month/year.
        </div>
        <div style="
            margin-top:14px;
            display:inline-block;
            padding:8px 16px;
            border-radius:999px;
            background:#eff6ff;
            color:#1d4ed8;
            font-size:18px;
            font-weight:900;
        ">
            {min_year} → {max_year}
        </div>
    </div>
    """),

            mo.hstack([
                mo.vstack([
                    mo.md("""
    <div style="
        font-size:20px;
        font-weight:900;
        color:#0f172a;
        margin-bottom:8px;
    ">
        From
    </div>
    """),
                    start_month_selector,
                    start_year_selector,
                ]),

                mo.vstack([
                    mo.md("""
    <div style="
        font-size:20px;
        font-weight:900;
        color:#0f172a;
        margin-bottom:8px;
    ">
        To
    </div>
    """),
                    end_month_selector,
                    end_year_selector,
                ]),
            ], gap=4),

        ], widths=[1, 2], align="center", gap=3),

        mo.md("<div style='height:38px;'></div>"),

        # -----------------------------------------------------
        # RETRIEVE BUTTON
        # -----------------------------------------------------

        mo.hstack(
            [retrieve_btn],
            justify="center"
        ),
    ])
    return (
        available_subtypes,
        df_pre,
        end_month_selector,
        end_year_selector,
        retrieve_btn,
        search_string,
        show_downloaded_df,
        start_month_selector,
        start_year_selector,
        subtype_selector,
    )


@app.cell
def _(df_pre, mo, show_downloaded_df):
    mo.vstack([
        mo.md("### Downloaded dataframe preview"),
        df_pre.head(20) if show_downloaded_df.value else mo.md("Preview hidden.")
    ])
    return


@app.cell
def _(
    available_subtypes,
    df_pre,
    end_month_selector,
    end_year_selector,
    enrich_with_details,
    mo,
    pd,
    retrieve_article_details,
    retrieve_btn,
    start_month_selector,
    start_year_selector,
    subtype_selector,
):
    # =========================================================
    # PREPARE DATA FOR ARTICLE DETAIL RETRIEVAL
    # =========================================================

    df_retrieval = df_pre.copy()

    # ---------------------------------------------------------
    # 1. Filter by document type
    # ---------------------------------------------------------

    if not df_retrieval.empty:
        if available_subtypes and subtype_selector.value:
            df_retrieval = df_retrieval[
                df_retrieval["subtypeDescription"]
                .astype(str)
                .isin(subtype_selector.value)
            ]


    # ---------------------------------------------------------
    # 2. Filter by selected month-year period
    # ---------------------------------------------------------

    month_map = {
        "January": 1,
        "February": 2,
        "March": 3,
        "April": 4,
        "May": 5,
        "June": 6,
        "July": 7,
        "August": 8,
        "September": 9,
        "October": 10,
        "November": 11,
        "December": 12,
    }

    if (
        not df_retrieval.empty
        and "year" in df_retrieval.columns
        and "month" in df_retrieval.columns
    ):
        start_year = int(start_year_selector.value)
        start_month = month_map[start_month_selector.value]

        end_year = int(end_year_selector.value)
        end_month = month_map[end_month_selector.value]

        start_period = pd.Period(
            year=start_year,
            month=start_month,
            freq="M",
        )

        end_period = pd.Period(
            year=end_year,
            month=end_month,
            freq="M",
        )

        df_retrieval = df_retrieval.copy()

        df_retrieval["publication_period"] = df_retrieval.apply(
            lambda row: pd.Period(
                year=int(row["year"]),
                month=int(row["month"]),
                freq="M",
            )
            if pd.notna(row["year"]) and pd.notna(row["month"])
            else pd.NaT,
            axis=1,
        )

        df_retrieval = df_retrieval[
            (df_retrieval["publication_period"] >= start_period)
            & (df_retrieval["publication_period"] <= end_period)
        ]


    # ---------------------------------------------------------
    # 3. Extract EIDs for AbstractRetrieval
    # ---------------------------------------------------------

    eids = (
        df_retrieval["eid"].dropna().tolist()
        if not df_retrieval.empty and "eid" in df_retrieval.columns
        else []
    )


    # =========================================================
    # RETRIEVE ARTICLE DETAILS
    # =========================================================

    if retrieve_btn.value and eids:
        try:
            retrieved_articles = retrieve_article_details(eids)
            retrieval_status = (
                f"✅ Retrieved details for **{len(retrieved_articles):,}** articles."
            )

        except Exception as e:
            retrieved_articles = []
            retrieval_status = f"❌ Detail retrieval failed: `{e}`"

    else:
        retrieved_articles = []
        retrieval_status = (
            "Click **Retrieve article details** after choosing filters."
        )


    # =========================================================
    # ENRICH DATAFRAME WITH ARTICLE DETAILS
    # =========================================================

    df_enriched = enrich_with_details(
        df_retrieval,
        retrieved_articles,
    )


    # =========================================================
    # LANGUAGE FILTER
    # =========================================================

    available_languages = (
        sorted(
            df_enriched["language"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        if not df_enriched.empty and "language" in df_enriched.columns
        else []
    )

    language_selector = mo.ui.multiselect(
        options=available_languages,
        value=available_languages,
        label="Languages",
    )


    # =========================================================
    # COLUMN SELECTION
    # =========================================================

    available_columns = list(df_enriched.columns)

    default_columns = [
        col
        for col in [
            "eid",
            "doi",
            "subtypeDescription",
            "publicationName",
            "author_names",
            "year",
            "month",
            "authkeywords",
            "index_keywords",
            "title",
            "description",
            "language",
        ]
        if col in available_columns
    ]

    column_selector = mo.ui.multiselect(
        options=available_columns,
        value=default_columns if default_columns else available_columns,
        label="Columns to keep in Excel",
    )

    column_info_selector = mo.ui.dropdown(
        options=available_columns if available_columns else ["No columns available"],
        value=available_columns[0] if available_columns else "No columns available",
        label="Column description lookup",
    )


    # =========================================================
    # FINAL UI
    # =========================================================

    mo.vstack([

        mo.md(f"""
    <div style="
        display:grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap:18px;
        margin-bottom:30px;
    ">

    <div style="
        padding:22px;
        border-radius:22px;
        background:#f8fafc;
        border:1px solid #e2e8f0;
    ">
        <div style="
            color:#64748b;
            font-weight:900;
            font-size:17px;
            margin-bottom:8px;
        ">
            Records selected for retrieval
        </div>

        <div style="
            font-size:34px;
            font-weight:950;
            color:#0f172a;
        ">
            {len(df_retrieval):,}
        </div>
    </div>

    <div style="
        padding:22px;
        border-radius:22px;
        background:#eff6ff;
        border:1px solid #bfdbfe;
    ">
        <div style="
            color:#1d4ed8;
            font-weight:900;
            font-size:17px;
            margin-bottom:8px;
        ">
            Available languages
        </div>

        <div style="
            font-size:34px;
            font-weight:950;
            color:#0f172a;
        ">
            {len(available_languages):,}
        </div>
    </div>

    </div>

    <div style="
        padding:34px;
        border-radius:30px;
        background:linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        border:1px solid #e2e8f0;
        box-shadow:0 20px 55px rgba(15,23,42,0.08);
        margin-bottom:28px;
    ">
        <div style="
            font-size:14px;
            color:#16a34a;
            font-weight:900;
            letter-spacing:0.12em;
        ">
            STEP 3
        </div>

        <div style="
            font-size:42px;
            font-weight:950;
            color:#0f172a;
            margin-top:10px;
            line-height:1.15;
        ">
            🧾 Article details and column decisions
        </div>

        <div style="
            font-size:20px;
            color:#64748b;
            margin-top:14px;
            line-height:1.7;
        ">
            Filter by retrieved language and choose which columns should appear in the Excel file.
        </div>

        <div style="
            margin-top:20px;
            padding:18px;
            border-radius:18px;
            background:#f3f4f6;
            color:#374151;
            font-size:17px;
        ">
            <b>Detail retrieval status:</b> {retrieval_status}
        </div>
    </div>
    """),

        language_selector,
        column_selector,
        column_info_selector,
    ])
    return (
        available_languages,
        column_info_selector,
        column_selector,
        df_enriched,
        language_selector,
    )


@app.cell
def _(
    COLUMN_DESCRIPTIONS,
    available_languages,
    column_info_selector,
    column_selector,
    df_enriched,
    language_selector,
    mo,
):
    # =========================================================
    # CELL 6: EXCEL CUSTOMIZATION UI
    # =========================================================
    df_final = df_enriched.copy()
    if (
        not df_final.empty
        and available_languages
        and language_selector.value
        and "language" in df_final.columns
    ):
        df_final = df_final[
            df_final["language"].astype(str).isin(language_selector.value)
        ]
    # =========================================================
    # COLUMN DESCRIPTION DISPLAY
    # =========================================================
    selected_column = column_info_selector.value
    selected_column_description = COLUMN_DESCRIPTIONS.get(
        selected_column,
        "No description available for this column.",
    )
    # =========================================================
    # EXCEL CUSTOMIZATION CONTROLS
    # =========================================================
    highlight_input = mo.ui.text_area(
        label=(
            "Keywords to highlight in title and abstract/description. "
            "Leave empty to use terms from the search string."
        ),
        value="",
        full_width=True,
    )
    highlight_color = mo.ui.dropdown(
        options=[
            "Yellow",
            "Orange",
            "Red",
            "Blue",
            "Green",
            "Purple",
            "Pink",
        ],
        value="Yellow",
        label="Highlight color (applied to matched text)",
    )
    output_filename = mo.ui.text(
        label="Excel filename",
        value="slr_screening.xlsx",
    )
    # =========================================================
    # UI
    # =========================================================
    mo.vstack([
        mo.md(f"""
    <div style="
        padding:24px;
        border-radius:24px;
        background:#faf5ff;
        border:1px solid #e9d5ff;
        margin-bottom:24px;
    ">
        <div style="
            font-size:18px;
            font-weight:900;
            color:#581c87;
        ">
            Column selected: {selected_column}
        </div>
        <div style="
            font-size:16px;
            color:#6b7280;
            margin-top:8px;
            line-height:1.6;
        ">
            {selected_column_description}
        </div>
    </div>
    <div style="
        padding:34px;
        border-radius:30px;
        background:linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        border:1px solid #e2e8f0;
        box-shadow:0 20px 55px rgba(15,23,42,0.08);
        margin-bottom:28px;
    ">
        <div style="
            font-size:14px;
            color:#db2777;
            font-weight:900;
            letter-spacing:0.12em;
        ">
            STEP 4
        </div>
        <div style="
            font-size:42px;
            font-weight:950;
            color:#0f172a;
            margin-top:10px;
            line-height:1.15;
        ">
            ✨ Excel customization
        </div>
        <div style="
            font-size:20px;
            color:#64748b;
            margin-top:14px;
            line-height:1.7;
        ">
            Once the final dataframe is decided, choose keywords and export the screening table.
            Matched keywords will be bolded and colored in the title and abstract/description cells.
        </div>
    </div>
    """),
        mo.md(f"### Final rows selected: **{len(df_final):,}**"),
        (
            df_final[column_selector.value].head(20)
            if not df_final.empty and column_selector.value
            else mo.md("No final data available yet.")
        ),
        highlight_input,
        mo.hstack([
            highlight_color,
            output_filename,
        ]),
    ])
    return df_final, highlight_color, highlight_input, output_filename


@app.cell
def _(
    column_selector,
    df_final,
    highlight_color,
    highlight_input,
    mo,
    output_filename,
    pd,
    search_string,
):
    # =========================================================
    # CELL 7: FINAL EXCEL DOWNLOAD (TEXT COLOR HIGHLIGHTING)
    # =========================================================

    def extract_terms_for_excel_cell7(highlight_text, fallback_search_string):
        """
        If the user enters keywords, use those.
        Otherwise, extract all terms from the Scopus search string,
        including quoted phrases and bare/wildcard terms.
        """
        regex = __import__("re")

        if highlight_text and highlight_text.strip():
            raw_terms = regex.split(r"[,;\n]+", highlight_text)
            return [term.strip() for term in raw_terms if term.strip()]

        # Extract quoted multi-word terms first (e.g. "artificial intelligence")
        quoted_terms = regex.findall(r'"([^"]+)"', fallback_search_string)

        # Remove quoted sections so we don't double-process them
        cleaned = regex.sub(r'"[^"]+"', " ", fallback_search_string)

        # Remove Scopus operators and field codes
        cleaned = regex.sub(r"\b(TITLE-ABS-KEY|TITLE|ABS|KEY|AND|OR|NOT|W/\d+|PRE/\d+)\b", " ", cleaned, flags=regex.IGNORECASE)
        cleaned = regex.sub(r"[\(\)]", " ", cleaned)

        # Keep wildcard terms as-is; drop only truly empty or very short ones
        bare_terms = [t.strip() for t in cleaned.split() if len(t.strip()) >= 3]

        return quoted_terms + bare_terms


    def generate_highlighted_excel_bytes_cell7(
        df,
        columns,
        highlight_terms,
        highlight_color="Yellow",
    ):
        """
        Creates an Excel file in memory.

        Matched keywords are bolded and colored in the chosen text color.
        No cell background highlighting is applied.
        """

        regex = __import__("re")
        BytesIO = __import__("io").BytesIO

        selected_df = df[columns].copy() if columns else df.copy()

        output = BytesIO()

        writer = pd.ExcelWriter(output, engine="xlsxwriter")
        workbook = writer.book
        worksheet = workbook.add_worksheet("screening")
        writer.sheets["screening"] = worksheet

        # Text color map for matched keywords
        color_map = {
            "Yellow": "#B45309",  # dark amber — yellow text is unreadable on white
            "Orange": "#C2410C",
            "Red":    "#B91C1C",
            "Blue":   "#1D4ED8",
            "Green":  "#15803D",
            "Purple": "#7E22CE",
            "Pink":   "#BE185D",
        }

        matched_font_color = color_map.get(highlight_color, "#B45309")

        header_format = workbook.add_format({
            "bold": True,
            "font_color": "white",
            "bg_color": "#111827",
            "border": 1,
            "align": "center",
            "valign": "vcenter",
            "text_wrap": True,
        })

        normal_cell_format = workbook.add_format({
            "font_color": "#111827",
            "text_wrap": True,
            "valign": "top",
        })

        # Plain text fragment inside a rich string (no background)
        normal_text_format = workbook.add_format({
            "font_color": "#111827",
        })

        # Matched keyword: bold + chosen text color, no background
        matched_word_format = workbook.add_format({
            "bold": True,
            "font_color": matched_font_color,
        })

        clean_terms = [
            str(term).strip()
            for term in highlight_terms
            if str(term).strip()
        ]

        pattern = None

        if clean_terms:
            escaped_parts = []
            for term in clean_terms:
                if term.endswith("*"):
                    # Wildcard: match the prefix followed by any word characters
                    prefix = regex.escape(term[:-1])
                    escaped_parts.append(prefix + r"\w*")
                else:
                    escaped_parts.append(regex.escape(term))

            pattern = regex.compile(
                "(" + "|".join(escaped_parts) + ")",
                regex.IGNORECASE,
            )

        highlight_columns = {
            "title",
            "description",
            "abstract",
        }

        # -----------------------------------------------------
        # Write header
        # -----------------------------------------------------

        for col_idx, col in enumerate(selected_df.columns):
            worksheet.write(0, col_idx, col, header_format)

        # -----------------------------------------------------
        # Write body
        # -----------------------------------------------------

        for row_idx, (_, row) in enumerate(selected_df.iterrows(), start=1):
            max_row_height = 24

            for col_idx, col in enumerate(selected_df.columns):
                value = "" if pd.isna(row[col]) else str(row[col])
                col_lower = col.lower()

                # Adjust row height for long text cells
                if col_lower in highlight_columns:
                    estimated_lines = max(1, len(value) // 75 + 1)
                    max_row_height = max(
                        max_row_height,
                        min(estimated_lines * 18, 260),
                    )

                has_match = (
                    pattern is not None
                    and col_lower in highlight_columns
                    and value.strip() != ""
                    and pattern.search(value) is not None
                )

                if has_match:
                    parts = []
                    last_index = 0

                    for match in pattern.finditer(value):

                        if match.start() > last_index:
                            before = value[last_index:match.start()]
                            if before:
                                parts.extend([normal_text_format, before])

                        matched_text = value[match.start():match.end()]
                        if matched_text:
                            parts.extend([matched_word_format, matched_text])

                        last_index = match.end()

                    if last_index < len(value):
                        after = value[last_index:]
                        if after:
                            parts.extend([normal_text_format, after])

                    if len(parts) >= 4:
                        # No background format passed — cell stays plain white
                        worksheet.write_rich_string(
                            row_idx,
                            col_idx,
                            *parts,
                            normal_cell_format,  # <-- was highlighted_cell_format
                        )
                    else:
                        worksheet.write(
                            row_idx,
                            col_idx,
                            value,
                            normal_cell_format,
                        )

                else:
                    worksheet.write(
                        row_idx,
                        col_idx,
                        value,
                        normal_cell_format,
                    )

            worksheet.set_row(row_idx, max_row_height)

        # -----------------------------------------------------
        # Column widths
        # -----------------------------------------------------

        for col_idx, col in enumerate(selected_df.columns):
            col_lower = col.lower()

            if col_lower == "title":
                worksheet.set_column(col_idx, col_idx, 48)

            elif col_lower in ["description", "abstract"]:
                worksheet.set_column(col_idx, col_idx, 85)

            elif col_lower in [
                "author_names",
                "authkeywords",
                "index_keywords",
            ]:
                worksheet.set_column(col_idx, col_idx, 42)

            else:
                worksheet.set_column(col_idx, col_idx, 24)

        worksheet.freeze_panes(1, 0)

        if len(selected_df.columns) > 0:
            worksheet.autofilter(
                0,
                0,
                len(selected_df),
                len(selected_df.columns) - 1,
            )

        writer.close()
        output.seek(0)

        return output.getvalue()


    def build_excel_for_download_cell7():
        if df_final.empty:
            return b"No data available to export."

        selected_columns = (
            column_selector.value
            if column_selector.value
            else list(df_final.columns)
        )

        terms = extract_terms_for_excel_cell7(
            highlight_input.value,
            search_string,
        )

        return generate_highlighted_excel_bytes_cell7(
            df=df_final,
            columns=selected_columns,
            highlight_terms=terms,
            highlight_color=highlight_color.value,
        )


    safe_filename = (
        output_filename.value
        if output_filename.value.endswith(".xlsx")
        else output_filename.value + ".xlsx"
    )

    download_excel = mo.download(
        data=build_excel_for_download_cell7,
        filename=safe_filename,
        mimetype=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        label="⬇️ Download Excel file",
        disabled=df_final.empty,
    )


    mo.vstack([

        mo.md("""
    <div style="
        padding:34px;
        border-radius:30px;
        background:#f0fdf4;
        border:1px solid #bbf7d0;
        box-shadow:0 20px 55px rgba(15,23,42,0.06);
        margin-bottom:24px;
    ">
        <div style="
            font-size:32px;
            font-weight:950;
            color:#14532d;
        ">
            📦 Export ready
        </div>

        <div style="
            font-size:18px;
            color:#166534;
            margin-top:10px;
            line-height:1.7;
        ">
            Use this button for the final Excel export.
            Matched keywords are bolded and colored — no cell background is changed.
        </div>
    </div>
    """),

        download_excel,
    ])
    return


if __name__ == "__main__":
    app.run()
