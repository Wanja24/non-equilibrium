import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(text="# Non-equilibrium dynamics over time")
    return


@app.cell
def _():
    import marimo as mo
    import polars as pl
    import altair as alt
    import numpy as np

    return alt, mo, pl


@app.cell
def _(alt):
    alt.data_transformers.enable("vegafusion")
    return


@app.cell
def _(mo):
    mo.md(text="## Data")
    return


@app.cell
def _(pl):
    df = pl.read_parquet("/Users/Wanja/Documents/non-equilibrium_data/tables_wgs84_allyears/table_wgs84_2002-2023_train_50000px_seed42.parquet")
    return (df,)


@app.cell
def _(df):
    df
    return


@app.cell
def _(mo):
    mo.md(text="## Temporal plots")
    return


@app.cell
def _(alt, pl):
    def make_pair_scatter(df: pl.DataFrame, response_col: str, predictor_col: str, chart_title: str, sample_size: int = 20000, percentage_to_viz: float = 0.99, color_by_year: bool = False) -> alt.Chart:
        """Build a scatterplot of a response variable against a predictor, using a sample.
        Extreme outliers in both the response and predictor are excluded first via
        `percentage_to_viz` (computed on the full dataset, so the cutoff reflects the
        true population rather than a sample), then a random sample is drawn from
        the filtered data for plotting — since a scatter embeds raw points
        rather than aggregating, unlike the binned histogram/boxplot
        functions.
        Args:
            df: Source dataframe containing `response_col` and `predictor_col`.
                Can be the full, unsampled dataset — filtering and sampling
                both happen inside this function.
            response_col: Numeric column shown on the y-axis.
            predictor_col: Numeric column shown on the x-axis.
            chart_title: Title displayed above the chart.
            sample_size: Number of rows to randomly sample (with a fixed seed
                of 42 for reproducibility) after filtering. If fewer rows
                remain after filtering than `sample_size`, all remaining rows
                are used instead. Defaults to 20,000.
            percentage_to_viz: Quantile cutoff (0-1) applied to both `predictor_col`
                and `response_col` before sampling, used to exclude extreme outliers
                from the visualized range. Defaults to 0.99 (top 1% excluded on each).
            color_by_year: If True, colors points by `year` using a continuous
                viridis scale. `year` must be present in `df`. Defaults to False.
        Returns:
            An Altair scatter chart, ready to be combined with other charts
            (e.g. via `|` or `&`) or passed to `mo.ui.altair_chart`.
        """
        cols = [response_col, predictor_col] + (["year"] if color_by_year else [])
        filtered_df = (
            df.select(cols)
            .drop_nulls()
            .filter(pl.col(predictor_col) <= pl.col(predictor_col).quantile(percentage_to_viz))
            .filter(pl.col(response_col) <= pl.col(response_col).quantile(percentage_to_viz))
        )
        local_df = filtered_df.sample(n=min(sample_size, filtered_df.height), seed=42).to_pandas()

        encode_kwargs = dict(
            x=alt.X(f"{predictor_col}:Q", title=predictor_col),
            y=alt.Y(f"{response_col}:Q", title=response_col),
        )
        if color_by_year:
            encode_kwargs["color"] = alt.Color("year:O", scale=alt.Scale(scheme="viridis"), title="Year")

        return (
            alt.Chart(local_df)
            .mark_circle(size=10, opacity=0.25)
            .encode(**encode_kwargs)
            .properties(width=280, height=280, title=chart_title)
        )

    return (make_pair_scatter,)


@app.cell
def _(alt, pl):
    # ---------- Boxplot (binned showing bin starts, full data, 0.99 of predictor var) ----------
    def make_pair_boxplot(full_df: pl.DataFrame, response_col: str, predictor_col: str, chart_title: str, percentage_to_viz: float = 0.99, bin_count : int = 16, px_per_bin: int = 20) -> alt.Chart:
        """Build a binned boxplot of a response variable against a predictor.

        The predictor is bucketed into evenly-spaced bins (computed in polars
        so this scales to full datasets without embedding raw rows in the
        chart), and each bin's box is drawn from the response variable's
        quartiles within that bin. Whiskers follow the standard Tukey
        convention (1.5x IQR), clipped to the bin's observed min/max so they
        never extend past real data. Extreme predictor outliers are excluded
        via `percentage_to_viz` so a long tail doesn't compress the bins that
        contain most of the data.

        Args:
            full_df: Source dataframe containing at least `response_col` and
                `predictor_col`. Can be the full, unsampled dataset.
            response_col: Name of the numeric column shown on the y-axis
                (box quartiles, median, and whiskers are computed on this).
            predictor_col: Name of the numeric column to bin along the x-axis.
            chart_title: Title displayed above the chart.
            percentage_to_viz: Quantile cutoff (0-1) applied to `predictor_col`
                before binning, used to exclude extreme outliers from the
                visualized range. Defaults to 0.99 (top 1% excluded).
            bin_count: Number of bins to divide the (filtered) predictor range
                into. Defaults to 16.
            px_per_bin: Bin width defined as number of pixels per bin. Defaults to 22.

        Returns:
            An Altair chart layering whiskers, IQR box, and median tick per
            bin, ready to be combined with other charts (e.g. via `|` or `&`)
            or passed to `mo.ui.altair_chart`.
        """

        filtered_df = full_df.select([response_col, predictor_col]).drop_nulls().filter(pl.col(predictor_col) <= pl.col(predictor_col).quantile(percentage_to_viz))
        x_min, x_max = float(filtered_df[predictor_col].min()), float(filtered_df[predictor_col].max())
        x_step = (x_max - x_min) / bin_count if x_max > x_min else 1.0

        summary = (
            filtered_df.select([response_col, predictor_col])
            .drop_nulls()
            .with_columns(
                (((pl.col(predictor_col) - x_min) / x_step).floor() * x_step + x_min)
                .round(1)
                .alias("pair_bin_start")
            )
            .group_by("pair_bin_start")
            .agg([
                pl.col(response_col).quantile(0.25).alias("pair_q1"),
                pl.col(response_col).quantile(0.50).alias("pair_median"),
                pl.col(response_col).quantile(0.75).alias("pair_q3"),
                pl.col(response_col).min().alias("pair_data_min"),
                pl.col(response_col).max().alias("pair_data_max"),
            ])
            .with_columns((pl.col("pair_q3") - pl.col("pair_q1")).alias("pair_iqr"))
            .with_columns([
                pl.max_horizontal(pl.col("pair_data_min"), pl.col("pair_q1") - 1.5 * pl.col("pair_iqr")).alias("pair_whisker_low"),
                pl.min_horizontal(pl.col("pair_data_max"), pl.col("pair_q3") + 1.5 * pl.col("pair_iqr")).alias("pair_whisker_high"),
            ])
            .sort("pair_bin_start")
            .to_pandas()
        )

        chart_width = max(280, bin_count * px_per_bin)

        base = alt.Chart(summary).encode(x=alt.X("pair_bin_start:O", title=predictor_col, axis=alt.Axis(labelAngle=-45)))
        whiskers = base.mark_rule().encode(y=alt.Y("pair_whisker_low:Q", title=response_col), y2="pair_whisker_high:Q")
        iqr_bar = base.mark_bar(size=min(14, px_per_bin * 0.6)).encode(y="pair_q1:Q", y2="pair_q3:Q")
        median_tick = base.mark_tick(color="white", size=min(14, px_per_bin * 0.6), thickness=2).encode(y="pair_median:Q")

        return (whiskers + iqr_bar + median_tick).properties(width=chart_width, height=280, title=chart_title)

    return (make_pair_boxplot,)


@app.cell
def _(df, pl):
    # Aggregate: median, Q1, Q3 per year, per metric
    df_yearly = df.group_by("year").agg([
        pl.col("Npp").median().alias("Npp_median"),
        pl.col("Npp").quantile(0.25).alias("Npp_q1"),
        pl.col("Npp").quantile(0.75).alias("Npp_q3"),
        pl.col("pr_sum").median().alias("pr_sum_median"),
        pl.col("pr_sum").quantile(0.25).alias("pr_sum_q1"),
        pl.col("pr_sum").quantile(0.75).alias("pr_sum_q3"),
        pl.col("veg_pr_sum").median().alias("veg_pr_sum_median"),
        pl.col("veg_pr_sum").quantile(0.25).alias("veg_pr_sum_q1"),
        pl.col("veg_pr_sum").quantile(0.75).alias("veg_pr_sum_q3"),
        pl.col("rue").median().alias("rue_median"),
        pl.col("rue").quantile(0.25).alias("rue_q1"),
        pl.col("rue").quantile(0.75).alias("rue_q3"),
    ]).sort("year")

    # Reshape to long format, one row per year x metric, with median/Q1/Q3
    metrics = ["Npp", "pr_sum", "veg_pr_sum", "rue"]
    df_long = pl.concat([
        df_yearly.select([
            "year",
            pl.lit(m).alias("metric"),
            pl.col(f"{m}_median").alias("median"),
            pl.col(f"{m}_q1").alias("lower"),
            pl.col(f"{m}_q3").alias("upper"),
        ])
        for m in metrics
    ])
    return (df_long,)


@app.cell
def _(alt, df_long, pl):
    raw_metrics_dual = ["Npp", "pr_sum", "veg_pr_sum"]
    rue_metrics_dual = ["rue"]

    df_long_raw = df_long.filter(pl.col("metric").is_in(raw_metrics_dual))
    df_long_rue = df_long.filter(pl.col("metric").is_in(rue_metrics_dual))

    color_scale_dual = alt.Scale(
        domain=["Npp", "pr_sum", "veg_pr_sum", "rue"],
        range=["#009E73", "#0072B2", "#56B4E9", "#E69F00"]
    )

    # --- Left-axis group: Npp, pr_sum, veg_pr_sum ---
    band_raw_dual = alt.Chart(df_long_raw).mark_errorband(opacity=0.1).encode(
        x=alt.X("year:O", title="Year"),
        y=alt.Y("lower:Q", title="Npp / Precipitation"),
        y2="upper:Q",
        color=alt.Color("metric:N", scale=color_scale_dual, title="Metric"),
        tooltip=["year", "metric", "median", "lower", "upper"]
    )

    line_raw_dual = alt.Chart(df_long_raw).mark_line().encode(
        x=alt.X("year:O"),
        y=alt.Y("median:Q", title="Npp / Precipitation"),
        color=alt.Color("metric:N", scale=color_scale_dual),
        tooltip=["year", "metric", "median", "lower", "upper"]
    )

    layer_raw_dual = alt.layer(band_raw_dual, line_raw_dual)

    # --- Right-axis group: rue, veg_rue ---
    band_rue_dual = alt.Chart(df_long_rue).mark_errorband(opacity=0.1).encode(
        x=alt.X("year:O"),
        y=alt.Y("lower:Q", title="RUE", axis=alt.Axis(orient="right")),
        y2="upper:Q",
        color=alt.Color("metric:N", scale=color_scale_dual),
        tooltip=["year", "metric", "median", "lower", "upper"]
    )

    line_rue_dual = alt.Chart(df_long_rue).mark_line().encode(
        x=alt.X("year:O"),
        y=alt.Y("median:Q", title="RUE", axis=alt.Axis(orient="right")),
        color=alt.Color("metric:N", scale=color_scale_dual),
        tooltip=["year", "metric", "median", "lower", "upper"]
    )

    layer_rue_dual = alt.layer(band_rue_dual, line_rue_dual)

    # --- Combine with independent scales at the TOP level only ---
    chart_dual_axis = alt.layer(
        layer_raw_dual, layer_rue_dual
    ).resolve_scale(
        y="independent"
    ).properties(
        width=700,
        height=400,
        title="NPP, Precipitation, and Rain Use Efficiency over Time (median, IQR band)"
    )

    chart_dual_axis
    return


@app.cell
def _(mo):
    lat_input = mo.ui.number(start=-90, stop=90, value=45.0, label="Latitude")
    lon_input = mo.ui.number(start=-180, stop=180, value=10.0, label="Longitude")
    mo.hstack([lat_input, lon_input])
    return lat_input, lon_input


@app.cell
def _(alt, df, lat_input, lon_input, pl):
    # Find the nearest available pixel to the requested lat/lon
    target_lat = lat_input.value
    target_lon = lon_input.value

    nearest_location = (
        df.select(["latitude", "longitude"])
        .unique()
        .with_columns(
            (
                (pl.col("latitude") - target_lat) ** 2
                + (pl.col("longitude") - target_lon) ** 2
            ).sqrt().alias("dist")
        )
        .sort("dist")
        .head(1)
    )
    nearest_lat = nearest_location["latitude"][0]
    nearest_lon = nearest_location["longitude"][0]

    df_single_loc = (
        df.filter(
            (pl.col("latitude") == nearest_lat) & (pl.col("longitude") == nearest_lon)
        )
        .sort("year")
    )

    # Reshape to long format
    metrics_loc = ["Npp", "pr_sum", "veg_pr_sum", "rue"]
    df_long_loc = df_single_loc.select(["year"] + metrics_loc).unpivot(
        index="year", variable_name="metric", value_name="value"
    )

    raw_metrics_loc = ["Npp", "pr_sum", "veg_pr_sum"]
    rue_metrics_loc = ["rue"]

    df_long_loc_raw = df_long_loc.filter(pl.col("metric").is_in(raw_metrics_loc))
    df_long_loc_rue = df_long_loc.filter(pl.col("metric").is_in(rue_metrics_loc))

    color_scale_loc = alt.Scale(
        domain=["Npp", "pr_sum", "veg_pr_sum", "rue"],
        range=["#009E73", "#0072B2", "#56B4E9", "#E69F00"]
    )

    # --- Left axis: Npp, pr_sum, veg_pr_sum ---
    line_loc_raw = alt.Chart(df_long_loc_raw).mark_line(point=True).encode(
        x=alt.X("year:O", title="Year"),
        y=alt.Y("value:Q", title="Npp / Precipitation"),
        color=alt.Color("metric:N", scale=color_scale_loc, title="Metric"),
        tooltip=["year", "metric", "value"]
    )

    # --- Right axis: rue, veg_rue ---
    line_loc_rue = alt.Chart(df_long_loc_rue).mark_line(point=True).encode(
        x=alt.X("year:O"),
        y=alt.Y("value:Q", title="RUE", axis=alt.Axis(orient="right")),
        color=alt.Color("metric:N", scale=color_scale_loc),
        tooltip=["year", "metric", "value"]
    )

    chart_single_location = alt.layer(
        line_loc_raw, line_loc_rue
    ).resolve_scale(
        y="independent"
    ).properties(
        width=700,
        height=400,
        title=f"NPP, Precipitation, and RUE over Time (lat={nearest_lat:.2f}, lon={nearest_lon:.2f})"
    )

    chart_single_location
    return


@app.cell
def _(df, make_pair_scatter):
    make_pair_scatter(df, "rue", "pr_sum_cv", "RUE vs Precipitation CV", color_by_year=True)
    return


@app.cell
def _(df, make_pair_boxplot, mo):
    rue_pr_cv_plot = make_pair_boxplot(df, "rue", "pr_sum_cv", "RUE vs Precipitation CV")
    rue_veg_pr_cv_plot = make_pair_boxplot(df, "rue", "veg_pr_sum_cv", "RUE vs Precipitation CV")
    rue_cv_plots = rue_pr_cv_plot | rue_veg_pr_cv_plot
    mo.ui.altair_chart(rue_cv_plots)
    return


if __name__ == "__main__":
    app.run()
