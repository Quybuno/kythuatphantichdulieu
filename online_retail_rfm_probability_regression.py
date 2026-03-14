"""
Online Retail analysis in a single Python script.

Pipeline:
1) Load and inspect data
2) Clean transactions and compute RFM
3) Probability distribution analysis (RFM)
4) Build and compare 4 OLS regression models
5) Validate assumptions for best model
6) Build a prediction function for new customers
7) Print business insights report
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from scipy.stats import probplot
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, linear_rainbow
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson


DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
DATA_SOURCES = [
    DATA_URL,
    "Online Retail.xlsx",
    "data/Online Retail.xlsx",
]
REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]


@dataclass
class ModelingArtifacts:
    rfm_model: pd.DataFrame
    country_dummy_cols: List[str]
    top5_countries: List[str]
    x4_cols: List[str]
    x4_const: pd.DataFrame
    model1: RegressionResultsWrapper
    model2: RegressionResultsWrapper
    model3: RegressionResultsWrapper
    model4: RegressionResultsWrapper
    model_comparison: pd.DataFrame
    coef_df: pd.DataFrame
    scaler: StandardScaler
    x4_train_columns: List[str]
    test_metrics: Dict[str, float]
    feature_importance_df: pd.DataFrame


def setup_environment() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("default", category=FutureWarning)
    warnings.filterwarnings("default", category=DeprecationWarning)
    plt.style.use("seaborn-v0_8-darkgrid")
    sns.set_theme(style="darkgrid")
    pd.set_option("display.max_columns", 120)
    pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
    print("[OK] Environment ready.")


def _read_source(source: str) -> pd.DataFrame:
    if source.startswith("http://") or source.startswith("https://"):
        return pd.read_excel(source)
    return pd.read_excel(Path(source))


def load_data(url: str = DATA_URL) -> pd.DataFrame:
    tried_sources = [url] + [src for src in DATA_SOURCES if src != url]
    last_error: Exception | None = None

    df: pd.DataFrame | None = None
    used_source = ""
    for source in tried_sources:
        try:
            df = _read_source(source)
            used_source = source
            break
        except Exception as exc:  # pragma: no cover - runtime IO fallback
            last_error = exc

    if df is None:
        raise RuntimeError(
            f"Could not load data from any source: {tried_sources}. Last error: {last_error}"
        )

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    print(f"[OK] Loaded data from: {used_source}")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("\nInfo:")
    df.info()
    print("\nNumeric describe:")
    print(df.describe().T)
    print("\nFull describe:")
    print(df.describe(include="all").T)
    return df


def analyze_missing(df: pd.DataFrame) -> pd.DataFrame:
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df)) * 100
    missing_df = (
        pd.DataFrame({"missing_count": missing_count, "missing_pct": missing_pct})
        .sort_values("missing_pct", ascending=False)
    )
    print("\nMissing values:")
    print(missing_df)
    print(f"Columns with missing > 0: {(missing_df['missing_count'] > 0).sum()}")
    return missing_df


def clean_transactions(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    rows_before = len(df)

    invoice_series = df["InvoiceNo"].astype(str).str.upper().str.strip()
    mask_cancelled = invoice_series.str.startswith("C", na=False)
    removed_cancelled = int(mask_cancelled.sum())
    df = df[~mask_cancelled].copy()

    mask_positive = (df["Quantity"] > 0) & (df["UnitPrice"] > 0)
    removed_non_positive = int((~mask_positive).sum())
    df = df[mask_positive].copy()

    removed_missing_customer = int(df["CustomerID"].isna().sum())
    df = df.dropna(subset=["CustomerID"]).copy()
    df["CustomerID"] = df["CustomerID"].astype(int)

    # Parse date and remove invalid rows before modeling.
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    removed_bad_date = int(df["InvoiceDate"].isna().sum())
    df = df.dropna(subset=["InvoiceDate"]).copy()

    # IQR-based transactional outlier filtering for Quantity and UnitPrice.
    def filter_iqr(
        data: pd.DataFrame, col: str, whisker: float = 3.0, non_negative: bool = True
    ) -> Tuple[pd.DataFrame, int]:
        s = data[col].astype(float)
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            return data, 0
        lower = q1 - whisker * iqr
        upper = q3 + whisker * iqr
        if non_negative:
            lower = max(lower, 0)
        keep_mask = (s >= lower) & (s <= upper)
        removed = int((~keep_mask).sum())
        return data[keep_mask].copy(), removed

    df, removed_qty_outlier = filter_iqr(df, "Quantity", whisker=3.0, non_negative=True)
    df, removed_price_outlier = filter_iqr(df, "UnitPrice", whisker=3.0, non_negative=True)

    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    rows_after = len(df)
    rows_removed = rows_before - rows_after

    print("\nCleaning summary:")
    print(f"- Initial rows: {rows_before:,}")
    print(f"- Removed cancelled invoices: {removed_cancelled:,}")
    print(f"- Removed non-positive Quantity/UnitPrice: {removed_non_positive:,}")
    print(f"- Removed missing CustomerID: {removed_missing_customer:,}")
    print(f"- Removed invalid InvoiceDate: {removed_bad_date:,}")
    print(f"- Removed Quantity outliers (IQR): {removed_qty_outlier:,}")
    print(f"- Removed UnitPrice outliers (IQR): {removed_price_outlier:,}")
    print(f"- Total removed: {rows_removed:,}")
    print(f"- Remaining rows: {rows_after:,}")
    print("\nHead after cleaning:")
    print(df[["InvoiceNo", "CustomerID", "InvoiceDate", "Quantity", "UnitPrice", "Revenue"]].head())
    return df


def prepare_transactions(df_clean: pd.DataFrame) -> pd.DataFrame:
    # Backward-compatible no-op: clean_transactions already performs this step.
    return df_clean.copy()


def compute_rfm(df_clean: pd.DataFrame) -> pd.DataFrame:
    snapshot_date = df_clean["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (
        df_clean.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
        )
        .reset_index()
    )
    before = len(rfm)
    rfm = rfm[rfm["Monetary"] > 0].copy()
    after = len(rfm)
    print("\nRFM summary:")
    print(f"- Snapshot date: {snapshot_date.date()}")
    print(f"- Customers before Monetary filter: {before:,}")
    print(f"- Customers after Monetary > 0: {after:,}")
    print(rfm.head())
    return rfm


def cap_rfm_outliers(rfm: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    out = rfm.copy()

    def cap_outliers_iqr(
        series: pd.Series,
        whisker: float = 1.5,
        cap_lower: bool = True,
        cap_upper: bool = True,
    ) -> Tuple[pd.Series, float, float, float, float]:
        s = series.dropna().astype(float)
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            return series, q1, q3, q1, q3

        lower = q1 - whisker * iqr
        upper = q3 + whisker * iqr
        capped = series.copy()
        if cap_lower:
            capped = capped.clip(lower=lower)
        if cap_upper:
            capped = capped.clip(upper=upper)
        return capped, q1, q3, lower, upper

    outlier_rows: List[Dict[str, Any]] = []
    config = [
        ("Recency", 1.5, True, True),
        ("Frequency", 1.5, True, True),
        ("Monetary", 3.0, False, True),
    ]

    for col, whisker, cap_lower, cap_upper in config:
        original = out[col].copy()
        capped, q1, q3, lower, upper = cap_outliers_iqr(
            original, whisker=whisker, cap_lower=cap_lower, cap_upper=cap_upper
        )

        # Keep variables inside natural domain.
        if col == "Recency":
            lower = max(lower, 0)
            capped = capped.clip(lower=0)
        elif col == "Frequency":
            lower = max(lower, 1)
            capped = capped.clip(lower=1)
        elif col == "Monetary":
            capped = capped.clip(lower=0)

        n_capped = int((capped != original).sum())

        out[f"{col}_raw"] = original
        out[col] = capped

        outlier_rows.append(
            {
                "variable": col,
                "Q1": q1,
                "Q3": q3,
                "lower_cap": lower,
                "upper_cap": upper,
                "n_capped": n_capped,
                "pct_capped": n_capped / len(out) if len(out) > 0 else 0.0,
            }
        )

    summary = pd.DataFrame(outlier_rows)
    print("\nRFM outlier capping summary:")
    print(summary)
    return out, summary


def add_country_info(rfm: pd.DataFrame, df_clean: pd.DataFrame) -> pd.DataFrame:
    country_nunique = df_clean.groupby("CustomerID")["Country"].nunique()
    multi_country_customers = int((country_nunique > 1).sum())
    if multi_country_customers > 0:
        print(f"[WARN] Customers with multiple countries: {multi_country_customers:,}")
        country_map = (
            df_clean.groupby("CustomerID")["Country"]
            .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else x.iloc[0])
            .reset_index()
        )
    else:
        country_map = df_clean.groupby("CustomerID", as_index=False)["Country"].first()
    out = rfm.merge(country_map, on="CustomerID", how="left")
    top_10 = out["Country"].value_counts().head(10).to_frame("customer_count")
    print("\nTop 10 countries by customer count:")
    print(top_10)
    return out


def distribution_analysis(rfm: pd.DataFrame) -> None:
    print("\nRFM descriptive stats:")
    print(rfm[["Recency", "Frequency", "Monetary"]].describe().T)

    rows = []
    for col in ["Recency", "Frequency", "Monetary"]:
        s = rfm[col].dropna()
        sk = stats.skew(s)
        kt = stats.kurtosis(s, fisher=True)
        if abs(sk) < 0.5:
            shape = "approximately symmetric"
        elif sk > 0:
            shape = "right-skewed"
        else:
            shape = "left-skewed"
        rows.append(
            {
                "Variable": col,
                "Skewness": sk,
                "Kurtosis": kt,
                "Conclusion": shape,
            }
        )
    dist_df = pd.DataFrame(rows)
    print("\nSkewness and kurtosis:")
    print(dist_df)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(26, 11),
        gridspec_kw={"width_ratios": [1.2, 1.1, 1.5]},
    )
    cols = ["Recency", "Frequency", "Monetary"]
    for idx, col in enumerate(cols):
        sns.histplot(rfm[col], bins=40, kde=True, ax=axes[0, idx], color="royalblue")
        axes[0, idx].set_title(f"Histogram - {col}")
        axes[0, idx].set_xlabel(col)
        axes[0, idx].set_ylabel("Absolute Frequency")

        sns.boxplot(x=rfm[col], ax=axes[1, idx], color="lightcoral")
        axes[1, idx].set_title(f"Boxplot - {col}")
        axes[1, idx].set_xlabel(col)
        axes[1, idx].set_ylabel("Value")
    plt.tight_layout()
    plt.show()

    # Use raw columns for distribution diagnostics if available.
    freq_col = "Frequency_raw" if "Frequency_raw" in rfm.columns else "Frequency"
    mon_col = "Monetary_raw" if "Monetary_raw" in rfm.columns else "Monetary"
    rec_col = "Recency_raw" if "Recency_raw" in rfm.columns else "Recency"
    print(f"\nDistribution columns used: Recency={rec_col}, Frequency={freq_col}, Monetary={mon_col}")

    # Poisson check for Frequency
    freq = rfm[freq_col].astype(int)
    mu_freq = freq.mean()
    x_vals = np.arange(0, min(int(freq.max()), 20) + 1)
    poisson_pmf = stats.poisson.pmf(x_vals, mu=mu_freq)
    poisson_expected_counts = poisson_pmf * len(freq)  # absolute expected counts
    observed_counts = freq.value_counts().sort_index().reindex(x_vals, fill_value=0)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(24, 8),
        gridspec_kw={"width_ratios": [1.1, 1.5]},
    )
    axes[0].bar(
        x_vals,
        observed_counts.values,
        alpha=0.6,
        color="steelblue",
        edgecolor="black",
        label=f"Observed absolute counts <=20 (n={int(observed_counts.sum())}/{len(freq)})",
    )
    axes[0].plot(
        x_vals, poisson_expected_counts, "o-", color="darkorange", label="Poisson expected (absolute)"
    )
    axes[0].set_title("Frequency: Observed vs Poisson")
    axes[0].set_xlabel("Frequency")
    axes[0].set_ylabel("Absolute Frequency")
    axes[0].set_xlim(-0.5, 20.5)
    axes[0].set_xticks(range(0, 21, 2))
    axes[0].legend()

    sorted_freq = np.sort(freq.values)
    probs = (np.arange(1, len(sorted_freq) + 1) - 0.5) / len(sorted_freq)
    poisson_quantiles = stats.poisson.ppf(probs, mu=mu_freq)
    axes[1].scatter(poisson_quantiles, sorted_freq, alpha=0.4, color="purple")
    min_q = min(poisson_quantiles.min(), sorted_freq.min())
    max_q = max(poisson_quantiles.max(), sorted_freq.max())
    axes[1].plot([min_q, max_q], [min_q, max_q], "r--", label="45-degree")
    axes[1].set_title("Q-Q: Frequency vs Poisson")
    axes[1].set_xlabel("Theoretical quantiles")
    axes[1].set_ylabel("Empirical quantiles")
    axes[1].legend()
    plt.tight_layout()
    plt.show()

    observed = freq.value_counts().sort_index()
    observed = observed[observed.index <= 20]
    expected = stats.poisson.pmf(observed.index, mu=mu_freq) * len(freq)
    valid = expected > 0
    chi2_stat = float(((observed[valid] - expected[valid]) ** 2 / expected[valid]).sum())
    dof = max(len(observed[valid]) - 2, 1)  # subtract one for total count and one estimated parameter
    chi2_p = 1 - stats.chi2.cdf(chi2_stat, dof)

    print(f"\nPoisson chi-square GOF: statistic={chi2_stat:.4f}, dof={dof}, p-value={chi2_p:.6f}")
    if chi2_p < 0.05:
        print("Conclusion: reject H0 at 5% (frequency is not Poisson).")
    else:
        print("Conclusion: not enough evidence to reject H0.")

    # Log-normal check for Monetary
    mon = rfm[mon_col].copy()
    mon_safe = mon.clip(lower=1e-9)
    # Avoid visual compression from a few extreme right-tail values.
    mon_plot_upper = float(mon_safe.quantile(0.99))
    mon_plot = mon_safe[mon_safe <= mon_plot_upper]
    log_mon = np.log(mon_safe)
    shape_ln, loc_ln, scale_ln = stats.lognorm.fit(mon_safe, floc=0)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(32, 13),
        gridspec_kw={"width_ratios": [1.8, 1.2, 1.4]},
    )
    sns.histplot(mon_plot, bins=40, kde=True, ax=axes[0, 0], color="royalblue")
    axes[0, 0].set_title("Histogram Monetary (zoom to P99)")
    axes[0, 0].set_xlabel("Monetary")
    axes[0, 0].set_ylabel("Absolute Frequency")
    axes[0, 0].set_xlim(0, mon_plot_upper)

    sns.histplot(log_mon, bins=40, kde=True, ax=axes[0, 1], color="seagreen")
    axes[0, 1].set_title("Histogram Log(Monetary)")
    axes[0, 1].set_xlabel("Log(Monetary)")
    axes[0, 1].set_ylabel("Count")

    probplot(mon, dist="norm", plot=axes[0, 2])
    axes[0, 2].set_title("Q-Q baseline: Monetary vs Normal")
    axes[0, 2].set_xlabel("Theoretical quantiles")
    axes[0, 2].set_ylabel("Sample quantiles")

    probplot(log_mon, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Q-Q check: log(Monetary) vs Normal")
    axes[1, 0].set_xlabel("Theoretical quantiles")
    axes[1, 0].set_ylabel("Sample quantiles")

    x_grid = np.linspace(mon_safe.min(), mon_plot_upper, 500)
    pdf_lognorm = stats.lognorm.pdf(x_grid, s=shape_ln, loc=loc_ln, scale=scale_ln)
    axes[1, 1].hist(
        mon_plot, bins=40, density=True, alpha=0.6, color="slateblue", label="Observed density (<=P99)"
    )
    axes[1, 1].plot(x_grid, pdf_lognorm, "r-", lw=2, label="Fitted log-normal PDF")
    axes[1, 1].set_title("Monetary with fitted Log-normal (zoom to P99)")
    axes[1, 1].set_xlabel("Monetary")
    axes[1, 1].set_ylabel("Density")
    axes[1, 1].set_xlim(0, mon_plot_upper)
    axes[1, 1].legend()

    # Separate scales to avoid flattened Log(Monetary) boxplot.
    parent_spec = axes[1, 2].get_subplotspec()
    axes[1, 2].remove()
    inner = parent_spec.subgridspec(1, 2, wspace=0.35)
    ax_box_mon = fig.add_subplot(inner[0, 0])
    ax_box_log = fig.add_subplot(inner[0, 1])

    sns.boxplot(y=mon_plot, ax=ax_box_mon, color="teal", showfliers=False)
    ax_box_mon.set_title("Boxplot Monetary")
    ax_box_mon.set_xlabel("")
    ax_box_mon.set_ylabel("Monetary")

    sns.boxplot(y=log_mon, ax=ax_box_log, color="mediumpurple", showfliers=False)
    ax_box_log.set_title("Boxplot Log(Monetary)")
    ax_box_log.set_xlabel("")
    ax_box_log.set_ylabel("Log(Monetary)")

    plt.tight_layout()
    plt.show()
    print(f"\nFitted log-normal params: shape={shape_ln:.4f}, scale={scale_ln:.4f}, loc={loc_ln:.4f}")

    # Empirical probabilities
    p_freq_gt_5 = (rfm[freq_col] > 5).mean()
    p_mon_gt_1000 = (rfm[mon_col] > 1000).mean()
    p_rec_lt_30 = (rfm[rec_col] < 30).mean()
    p_joint = ((rfm[rec_col] < 30) & (rfm[mon_col] > 1000)).mean()
    mask_freq_gt_5 = rfm[freq_col] > 5
    p_cond = (
        ((rfm[mon_col] > 1000) & mask_freq_gt_5).sum() / mask_freq_gt_5.sum()
        if mask_freq_gt_5.sum() > 0
        else np.nan
    )
    print("\nEmpirical probabilities:")
    print(f"P(Frequency > 5) = {p_freq_gt_5:.4f}")
    print(f"P(Monetary > 1000) = {p_mon_gt_1000:.4f}")
    print(f"P(Recency < 30) = {p_rec_lt_30:.4f}")
    print(f"P(Recency < 30 and Monetary > 1000) = {p_joint:.4f}")
    print(f"P(Monetary > 1000 | Frequency > 5) = {p_cond:.4f}")


def prepare_features_for_regression(rfm: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    rfm_model = rfm.copy()
    rfm_model["Monetary"] = pd.to_numeric(rfm_model["Monetary"], errors="coerce")
    rfm_model["Frequency"] = pd.to_numeric(rfm_model["Frequency"], errors="coerce")
    rfm_model["Recency"] = pd.to_numeric(rfm_model["Recency"], errors="coerce")

    rfm_model = rfm_model.replace([np.inf, -np.inf], np.nan)
    rfm_model = rfm_model.dropna(subset=["Monetary", "Frequency", "Recency", "Country"]).copy()
    rfm_model = rfm_model[rfm_model["Monetary"] > 0].copy()
    rfm_model = rfm_model[rfm_model["Frequency"] >= 0].copy()

    rfm_model["Log_Monetary"] = np.log(rfm_model["Monetary"].clip(lower=1e-9))
    rfm_model["Log_Frequency"] = np.log1p(rfm_model["Frequency"].clip(lower=0))
    rfm_model["Recency_x_Frequency"] = rfm_model["Recency"] * rfm_model["Log_Frequency"]

    top5_countries = rfm_model["Country"].value_counts().head(5).index.tolist()
    rfm_model["Country_Grouped"] = np.where(
        rfm_model["Country"].isin(top5_countries), rfm_model["Country"], "Other"
    )

    country_dummies = pd.get_dummies(
        rfm_model["Country_Grouped"], prefix="Country", drop_first=True, dtype=int
    )
    country_dummies = country_dummies.reindex(sorted(country_dummies.columns), axis=1)
    country_dummy_cols = country_dummies.columns.tolist()
    rfm_model = pd.concat([rfm_model, country_dummies], axis=1)

    print("\nTop 5 countries:", top5_countries)
    print("Country dummies:", country_dummy_cols)
    return rfm_model, country_dummy_cols, top5_countries


def correlation_analysis(rfm_model: pd.DataFrame) -> None:
    corr_cols = ["Recency", "Frequency", "Monetary", "Log_Monetary", "Log_Frequency"]
    corr_matrix = rfm_model[corr_cols].corr()
    plt.figure(figsize=(14, 8))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".3f", linewidths=0.5)
    plt.title("Correlation heatmap")
    plt.xlabel("Variables")
    plt.ylabel("Variables")
    plt.tight_layout()
    plt.show()

    corr_abs = corr_matrix.abs().copy()
    np.fill_diagonal(corr_abs.values, np.nan)
    strongest_pair = corr_abs.stack().idxmax()
    strongest_value = corr_matrix.loc[strongest_pair[0], strongest_pair[1]]
    print(
        f"Strongest correlation pair: {strongest_pair[0]} <-> {strongest_pair[1]} (r={strongest_value:.4f})"
    )


def build_models(
    rfm_model: pd.DataFrame, country_dummy_cols: List[str]
) -> Tuple[ModelingArtifacts, RegressionResultsWrapper]:
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    # Model 1
    x1 = rfm_model[["Recency", "Frequency"]]
    y1 = rfm_model["Monetary"]
    x1_const = sm.add_constant(x1)
    model1 = sm.OLS(y1, x1_const).fit()
    print("\nModel 1 summary:")
    print(model1.summary())

    # Model 2
    x2 = rfm_model[["Recency", "Log_Frequency"]]
    y2 = rfm_model["Log_Monetary"]
    x2_const = sm.add_constant(x2)
    model2 = sm.OLS(y2, x2_const).fit()
    print("\nModel 2 summary:")
    print(model2.summary())

    # Model 3
    x3 = rfm_model[["Recency", "Log_Frequency", "Recency_x_Frequency"]]
    y3 = rfm_model["Log_Monetary"]
    x3_const = sm.add_constant(x3)
    model3 = sm.OLS(y3, x3_const).fit()
    print("\nModel 3 summary:")
    print(model3.summary())

    # Model 4 (train/test split + scaling on continuous predictors)
    x4_cols = ["Recency", "Log_Frequency"] + country_dummy_cols
    x4_full = rfm_model[x4_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
    y4_full = pd.to_numeric(rfm_model["Log_Monetary"], errors="coerce").astype(float)

    x_train, x_test, y_train, y_test = train_test_split(
        x4_full, y4_full, test_size=0.2, random_state=42
    )
    cont_cols = ["Recency", "Log_Frequency"]
    scaler = StandardScaler()
    x_train_scaled = x_train.copy()
    x_test_scaled = x_test.copy()
    x_train_scaled[cont_cols] = scaler.fit_transform(x_train[cont_cols])
    x_test_scaled[cont_cols] = scaler.transform(x_test[cont_cols])

    x4_const = sm.add_constant(x_train_scaled, has_constant="add")
    model4 = sm.OLS(y_train, x4_const).fit()
    print("\nModel 4 summary:")
    print(model4.summary())

    # Out-of-sample evaluation for Model 4
    x_test_const = sm.add_constant(x_test_scaled, has_constant="add")
    y_test_pred = model4.predict(x_test_const)
    test_metrics = {
        "mae_log": float(mean_absolute_error(y_test, y_test_pred)),
        "rmse_log": float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
        "r2_log": float(r2_score(y_test, y_test_pred)),
    }
    print("\nModel 4 test-set metrics:")
    print(test_metrics)

    # Cross-validation for fair model comparison (R2 in corresponding target space)
    cv_scores = {
        "Model_1_Raw": cross_val_score(LinearRegression(), x1, y1, cv=cv, scoring="r2"),
        "Model_2_Log": cross_val_score(
            LinearRegression(), rfm_model[["Recency", "Log_Frequency"]], y2, cv=cv, scoring="r2"
        ),
        "Model_3_Interaction": cross_val_score(
            LinearRegression(),
            rfm_model[["Recency", "Log_Frequency", "Recency_x_Frequency"]],
            y3,
            cv=cv,
            scoring="r2",
        ),
        "Model_4_Full": cross_val_score(
            LinearRegression(),
            rfm_model[["Recency", "Log_Frequency"] + country_dummy_cols],
            y4_full,
            cv=cv,
            scoring="r2",
        ),
    }

    model_dict: Dict[str, RegressionResultsWrapper] = {
        "Model_1_Raw": model1,
        "Model_2_Log": model2,
        "Model_3_Interaction": model3,
        "Model_4_Full": model4,
    }
    rows = []
    for name, mdl in model_dict.items():
        rows.append(
            {
                "Model": name,
                "R2": mdl.rsquared,
                "Adj_R2": mdl.rsquared_adj,
                "AIC": mdl.aic,
                "BIC": mdl.bic,
                "F_statistic": mdl.fvalue,
                "F_pvalue": mdl.f_pvalue,
                "CV_R2_mean": float(np.mean(cv_scores[name])),
                "CV_R2_std": float(np.std(cv_scores[name], ddof=1)),
            }
        )
    model_comparison = pd.DataFrame(rows).sort_values("Adj_R2", ascending=False).reset_index(drop=True)
    print("\nModel comparison:")
    print(model_comparison)

    best_model = model4
    coef_df = pd.DataFrame(
        {
            "Variable": best_model.params.index,
            "Coefficient": best_model.params.values,
            "p_value": best_model.pvalues.values,
            "CI_lower": best_model.conf_int()[0].values,
            "CI_upper": best_model.conf_int()[1].values,
        }
    )
    coef_df["Abs_Coefficient"] = coef_df["Coefficient"].abs()
    coef_df = coef_df.sort_values("Abs_Coefficient", ascending=False).reset_index(drop=True)

    # Feature importance on standardized scale for best model (exclude intercept)
    feature_importance_df = (
        coef_df[coef_df["Variable"] != "const"][["Variable", "Coefficient", "Abs_Coefficient", "p_value"]]
        .sort_values("Abs_Coefficient", ascending=False)
        .reset_index(drop=True)
    )
    print("\nFeature importance (|standardized coefficient|):")
    print(feature_importance_df.head(10))

    artifacts = ModelingArtifacts(
        rfm_model=rfm_model,
        country_dummy_cols=country_dummy_cols,
        top5_countries=rfm_model["Country"].value_counts().head(5).index.tolist(),
        x4_cols=x4_cols,
        x4_const=x4_const,
        model1=model1,
        model2=model2,
        model3=model3,
        model4=model4,
        model_comparison=model_comparison,
        coef_df=coef_df,
        scaler=scaler,
        x4_train_columns=x_train_scaled.columns.tolist(),
        test_metrics=test_metrics,
        feature_importance_df=feature_importance_df,
    )
    return artifacts, best_model


def check_model_assumptions(best_model: RegressionResultsWrapper, x4_const: pd.DataFrame) -> pd.DataFrame:
    residuals = best_model.resid
    fitted = best_model.fittedvalues
    std_resid = (residuals - residuals.mean()) / residuals.std(ddof=1)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(20, 10),
        gridspec_kw={"width_ratios": [1.0, 1.25]},
    )
    sns.histplot(residuals, kde=True, bins=40, ax=axes[0, 0], color="teal")
    axes[0, 0].set_title("Residual histogram")
    axes[0, 0].set_xlabel("Residual")
    axes[0, 0].set_ylabel("Count")

    probplot(residuals, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title("Residual Q-Q plot")
    axes[0, 1].set_xlabel("Theoretical quantiles")
    axes[0, 1].set_ylabel("Sample quantiles")

    axes[1, 0].scatter(fitted, residuals, alpha=0.4, color="slateblue")
    axes[1, 0].axhline(0, color="red", linestyle="--")
    axes[1, 0].set_title("Residuals vs fitted")
    axes[1, 0].set_xlabel("Fitted values")
    axes[1, 0].set_ylabel("Residuals")

    axes[1, 1].scatter(fitted, np.sqrt(np.abs(std_resid)), alpha=0.4, color="darkgreen")
    axes[1, 1].set_title("Scale-location")
    axes[1, 1].set_xlabel("Fitted")
    axes[1, 1].set_ylabel("Sqrt(|standardized residuals|)")
    plt.tight_layout()
    plt.show()

    # Shapiro-Wilk with sample for n > 5000
    if len(residuals) > 5000:
        step = max(len(residuals) // 5000, 1)
        resid_shapiro = residuals.iloc[::step].iloc[:5000]
        print("Shapiro-Wilk uses systematic sample n=5000 (n > 5000).")
    else:
        resid_shapiro = residuals

    shapiro_stat, shapiro_p = stats.shapiro(resid_shapiro)
    dw_stat = durbin_watson(residuals)
    print(f"\nShapiro-Wilk: statistic={shapiro_stat:.4f}, p-value={shapiro_p:.6f}")
    print(f"Durbin-Watson: {dw_stat:.4f}")

    bp_stat, bp_p, _, _ = het_breuschpagan(residuals, x4_const)
    white_stat, white_p, _, _ = het_white(residuals, x4_const)
    rb_stat, rb_p = linear_rainbow(best_model)
    print(f"Breusch-Pagan: stat={bp_stat:.4f}, p-value={bp_p:.6f}")
    print(f"White test: stat={white_stat:.4f}, p-value={white_p:.6f}")
    print(f"Rainbow linearity: stat={rb_stat:.4f}, p-value={rb_p:.6f}")

    if bp_p < 0.05 or white_p < 0.05:
        print("Heteroscedasticity detected -> showing robust HC3 summary.")
        robust_model = best_model.get_robustcov_results(cov_type="HC3")
        print(robust_model.summary())

    plt.figure(figsize=(14, 5))
    plot_acf(residuals, lags=30)
    plt.title("Residual ACF (up to lag 30)")
    plt.tight_layout()
    plt.show()

    vif_rows = []
    for i, col in enumerate(x4_const.columns):
        if col == "const":
            continue
        vif_rows.append({"Variable": col, "VIF": variance_inflation_factor(x4_const.values, i)})
    vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False).reset_index(drop=True)
    print("\nVIF table (without const):")
    print(vif_df)
    return vif_df


def build_predict_function(
    best_model: RegressionResultsWrapper,
    top5_countries: List[str],
    country_dummy_cols: List[str],
    x4_cols: List[str],
    scaler: StandardScaler,
    x4_train_columns: List[str],
):
    def predict_customer_value(recency: float, frequency: float, country: str) -> Dict[str, float | str]:
        if frequency < 0:
            raise ValueError("frequency must be >= 0")
        country_grouped = country if country in top5_countries else "Other"
        recency_val = float(recency)
        log_frequency_val = float(np.log1p(float(frequency)))
        if not np.isfinite(recency_val) or not np.isfinite(log_frequency_val):
            raise ValueError("recency/frequency generated non-finite values")

        row = {"Recency": recency_val, "Log_Frequency": log_frequency_val}

        for c in country_dummy_cols:
            level = c.replace("Country_", "")
            row[c] = 1 if country_grouped == level else 0

        x_new = pd.DataFrame([row]).reindex(columns=x4_cols, fill_value=0).astype(float)
        x_new = x_new.reindex(columns=x4_train_columns, fill_value=0.0)
        x_new[["Recency", "Log_Frequency"]] = scaler.transform(x_new[["Recency", "Log_Frequency"]])
        x_new_const = sm.add_constant(x_new, has_constant="add")

        pred_log = float(best_model.predict(x_new_const).iloc[0])
        pred_monetary = float(np.exp(pred_log))
        return {
            "predicted_log_monetary": pred_log,
            "predicted_monetary": pred_monetary,
            "country_grouped": country_grouped,
        }

    return predict_customer_value


def run_prediction_examples(predict_fn) -> pd.DataFrame:
    sample_customers = [
        {"recency": 10, "frequency": 12, "country": "United Kingdom"},
        {"recency": 45, "frequency": 4, "country": "Germany"},
        {"recency": 120, "frequency": 2, "country": "France"},
        {"recency": 20, "frequency": 8, "country": "Vietnam"},
    ]
    rows = []
    for s in sample_customers:
        pred = predict_fn(s["recency"], s["frequency"], s["country"])
        rows.append(
            {
                "recency": s["recency"],
                "frequency": s["frequency"],
                "country": s["country"],
                "country_grouped": pred["country_grouped"],
                "predicted_log_monetary": pred["predicted_log_monetary"],
                "predicted_monetary": pred["predicted_monetary"],
            }
        )
    pred_df = pd.DataFrame(rows)
    print("\nPrediction examples:")
    print(pred_df)
    return pred_df


def print_business_report(rfm: pd.DataFrame, artifacts: ModelingArtifacts) -> None:
    best_model_name = artifacts.model_comparison.loc[0, "Model"]
    best_adj_r2 = artifacts.model_comparison.loc[0, "Adj_R2"]
    impact_df = artifacts.feature_importance_df.head(3).copy()

    print("\n" + "=" * 80)
    print("FINAL BUSINESS REPORT")
    print("=" * 80)
    print("\n1) Descriptive RFM (mean):")
    print(f"- Recency mean: {rfm['Recency'].mean():.2f} days")
    print(f"- Frequency mean: {rfm['Frequency'].mean():.2f} orders")
    print(f"- Monetary mean: {rfm['Monetary'].mean():.2f}")

    print("\n2) Probability conclusions:")
    print("- Frequency was tested against Poisson for count behavior.")
    print("- Monetary is strongly right-skewed; Log(Monetary) is more suitable for linear modeling.")
    print("- Empirical probabilities quantify high-value customer segments.")

    print("\n3) Best model:")
    print(f"- Model: {best_model_name}")
    print(f"- Adj R2: {best_adj_r2:.4f}")
    print(
        f"- Test metrics (log scale): MAE={artifacts.test_metrics['mae_log']:.4f}, "
        f"RMSE={artifacts.test_metrics['rmse_log']:.4f}, R2={artifacts.test_metrics['r2_log']:.4f}"
    )
    print(
        f"- CV R2 (mean±std): "
        f"{artifacts.model_comparison.loc[0, 'CV_R2_mean']:.4f} ± {artifacts.model_comparison.loc[0, 'CV_R2_std']:.4f}"
    )

    print("\n4) Top 3 influential factors:")
    for idx, (_, row) in enumerate(impact_df.iterrows(), start=1):
        print(f"{idx}. {row['Variable']}: beta={row['Coefficient']:.4f}, p-value={row['p_value']:.6f}")

    print("\n5) Business recommendations:")
    print("- Re-activate high-recency customers with retention campaigns.")
    print("- Increase frequency via repeat-purchase incentives and bundles.")
    print("- Build VIP journeys for high-monetary segments to maximize CLV.")
    print("- Localize promotion strategies by key countries.")


def main() -> None:
    setup_environment()
    df_raw = load_data(DATA_URL)
    analyze_missing(df_raw)
    df_clean = clean_transactions(df_raw)
    df_clean = prepare_transactions(df_clean)

    rfm = compute_rfm(df_clean)
    rfm, _ = cap_rfm_outliers(rfm)
    rfm = add_country_info(rfm, df_clean)

    distribution_analysis(rfm)
    rfm_model, country_dummy_cols, top5_countries = prepare_features_for_regression(rfm)
    correlation_analysis(rfm_model)

    artifacts, best_model = build_models(rfm_model, country_dummy_cols)
    check_model_assumptions(best_model, artifacts.x4_const)

    print("\nModel 4 coefficients:")
    print(artifacts.coef_df)

    predict_fn = build_predict_function(
        best_model=best_model,
        top5_countries=top5_countries,
        country_dummy_cols=country_dummy_cols,
        x4_cols=artifacts.x4_cols,
        scaler=artifacts.scaler,
        x4_train_columns=artifacts.x4_train_columns,
    )
    run_prediction_examples(predict_fn)
    print_business_report(rfm, artifacts)
    print("\n[OK] End-to-end analysis completed.")


if __name__ == "__main__":
    main()
