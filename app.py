import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

st.set_page_config(page_title="CLV Forecasting - OLS", layout="wide")


@st.cache_data
def load_excel(file) -> pd.DataFrame:
    return pd.read_excel(file, sheet_name=0)


def clean_transactions(df: pd.DataFrame):
    x = df.copy()
    counts = [("Raw", len(x))]

    for col in ["InvoiceNo", "StockCode", "Country"]:
        if col in x.columns:
            x[col] = x[col].astype(str).str.strip()

    x["InvoiceDate"] = pd.to_datetime(x["InvoiceDate"], errors="coerce")
    x = x.dropna(subset=["InvoiceDate"])
    counts.append(("Drop invalid InvoiceDate", len(x)))

    x = x.drop_duplicates()
    counts.append(("Drop duplicates", len(x)))

    x = x[~x["InvoiceNo"].str.upper().str.startswith("C", na=False)]
    counts.append(("Drop cancelled invoices", len(x)))

    x = x[(x["Quantity"] > 0) & (x["UnitPrice"] > 0)]
    counts.append(("Keep Quantity>0 & UnitPrice>0", len(x)))

    x = x.dropna(subset=["CustomerID"])
    x["CustomerID"] = x["CustomerID"].astype(int)
    counts.append(("Drop missing CustomerID", len(x)))

    x["Revenue"] = x["Quantity"] * x["UnitPrice"]
    counts.append(("Final", len(x)))
    report = pd.DataFrame(counts, columns=["Step", "Rows"])
    return x, report


def build_customer_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    max_date = df["InvoiceDate"].max()
    customer = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda s: (max_date - s.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
            TotalQuantity=("Quantity", "sum"),
            NumProducts=("StockCode", "nunique"),
            Country=("Country", "first"),
        )
        .reset_index()
    )
    customer["AvgOrderValue"] = customer["Monetary"] / customer["Frequency"]
    customer = customer[customer["Monetary"] > 0].copy()
    return customer


def outlier_iqr_table(df: pd.DataFrame, cols):
    rows = []
    for col in cols:
        s = df[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lo = q1 - 1.5 * iqr
        hi = q3 + 1.5 * iqr
        is_out = (s < lo) | (s > hi)
        rows.append(
            {
                "Variable": col,
                "Q1": q1,
                "Median": s.median(),
                "Q3": q3,
                "IQR": iqr,
                "OutlierRate_%": 100 * is_out.mean(),
            }
        )
    return pd.DataFrame(rows)


def build_clv_dataset(df: pd.DataFrame, pred_months: int, include_aov: bool):
    max_date = df["InvoiceDate"].max()
    cutoff_date = max_date - pd.DateOffset(months=pred_months)

    obs = df[df["InvoiceDate"] <= cutoff_date].copy()
    pred = df[df["InvoiceDate"] > cutoff_date].copy()

    if len(pred) > 0:
        assert obs["InvoiceDate"].max() <= cutoff_date
        assert pred["InvoiceDate"].min() > cutoff_date

    max_obs_date = obs["InvoiceDate"].max()
    past = (
        obs.groupby("CustomerID")
        .agg(
            Recency_past=("InvoiceDate", lambda s: (max_obs_date - s.max()).days),
            Frequency_past=("InvoiceNo", "nunique"),
            Monetary_past=("Revenue", "sum"),
            TotalQuantity_past=("Quantity", "sum"),
            NumProducts_past=("StockCode", "nunique"),
            Country=("Country", "first"),
        )
        .reset_index()
    )
    past["IsUK"] = (past["Country"] == "United Kingdom").astype(int)
    if include_aov:
        past["AvgOrderValue_past"] = past["Monetary_past"] / past["Frequency_past"]

    future = pred.groupby("CustomerID").agg(Future_Monetary=("Revenue", "sum")).reset_index()
    clv = past.merge(future, on="CustomerID", how="left")
    clv["Future_Monetary"] = clv["Future_Monetary"].fillna(0.0)

    feature_cols = [
        "Recency_past",
        "Frequency_past",
        "Monetary_past",
        "TotalQuantity_past",
        "NumProducts_past",
        "IsUK",
    ]
    if include_aov:
        feature_cols.append("AvgOrderValue_past")

    meta = {
        "max_date": max_date,
        "cutoff_date": cutoff_date,
        "observation_rows": len(obs),
        "prediction_rows": len(pred),
        "clv_customers": len(clv),
        "future_zero_ratio": float((clv["Future_Monetary"] == 0).mean()),
    }
    return clv, feature_cols, meta


def vif_table(X_scaled: pd.DataFrame) -> pd.DataFrame:
    X_ = sm.add_constant(X_scaled, has_constant="add")
    rows = []
    for i, col in enumerate(X_.columns):
        if col == "const":
            continue
        rows.append({"Feature": col, "VIF": variance_inflation_factor(X_.values, i)})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False)


def regression_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_true_log: pd.Series,
    y_pred_log: np.ndarray,
    mape_floor: float,
):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_true_log = np.asarray(y_true_log)
    y_pred_log = np.asarray(y_pred_log)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2_log = r2_score(y_true_log, y_pred_log)

    mape_all = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
    mask = y_true > mape_floor
    mape_filtered = (
        np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        if mask.any()
        else np.nan
    )
    smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-9)) * 100
    wape = (np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-9)) * 100

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2_log": float(r2_log),
        "mape_all": float(mape_all),
        "mape_filtered": float(mape_filtered) if not np.isnan(mape_filtered) else np.nan,
        "smape": float(smape),
        "wape": float(wape),
        "support_filtered": int(mask.sum()),
        "support_total": int(len(y_true)),
    }


st.title("CLV Forecasting with OLS (No Leakage)")
st.caption("Pipeline: Data cleaning -> Distribution analysis -> Temporal split CLV regression")

uploaded = st.file_uploader("Upload `Online Retail.xlsx`", type=["xlsx"])
if not uploaded:
    st.info("Hãy upload file Excel để bắt đầu.")
    st.stop()

raw = load_excel(uploaded)
df, clean_report = clean_transactions(raw)
customer = build_customer_snapshot(df)

tab_data, tab_dist, tab_model = st.tabs(
    ["Data Quality", "Distribution & Outliers", "CLV OLS Model"]
)

with tab_data:
    st.subheader("Dữ liệu sau làm sạch")
    c1, c2, c3 = st.columns(3)
    c1.metric("Raw rows", f"{len(raw):,}")
    c2.metric("Clean rows", f"{len(df):,}")
    c3.metric("Customers", f"{customer['CustomerID'].nunique():,}")

    st.write("Preview transactions:")
    st.dataframe(df.head(50), use_container_width=True)
    st.write("Cleaning report:")
    st.dataframe(clean_report, use_container_width=True)

    st.write("Mô tả customer snapshot:")
    st.dataframe(customer.describe().T, use_container_width=True)

with tab_dist:
    st.subheader("Phân bố và outlier (customer-level)")
    vars_customer = [
        "Recency",
        "Frequency",
        "Monetary",
        "AvgOrderValue",
        "TotalQuantity",
        "NumProducts",
    ]
    dist_col = st.selectbox("Chọn biến", vars_customer)
    view_mode = st.radio(
        "Chế độ hiển thị",
        ["Raw", "Raw <= p99", "log1p"],
        horizontal=True,
    )
    show_fliers = st.checkbox("Hiện outlier trên boxplot", value=False)

    s = customer[dist_col].dropna()
    if view_mode == "Raw <= p99":
        s = s[s <= s.quantile(0.99)]
    elif view_mode == "log1p":
        s = np.log1p(s)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            px.histogram(x=s, nbins=40, title=f"Histogram - {dist_col} ({view_mode})"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            px.box(y=s, points="outliers" if show_fliers else False, title=f"Boxplot - {dist_col} ({view_mode})"),
            use_container_width=True,
        )

    st.write("Bảng outlier (IQR):")
    st.dataframe(outlier_iqr_table(customer, vars_customer), use_container_width=True)

with tab_model:
    st.subheader("OLS dự báo Future_Monetary (Temporal Split CLV)")
    c1, c2, c3 = st.columns(3)
    pred_months = c1.slider("Prediction window (months)", 1, 6, 3)
    test_size = c2.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    include_aov = c3.checkbox("Include AvgOrderValue_past", value=False)

    clv, feature_cols, meta = build_clv_dataset(df, pred_months, include_aov)
    st.write(
        {
            "cutoff_date": str(meta["cutoff_date"]),
            "observation_rows": meta["observation_rows"],
            "prediction_rows": meta["prediction_rows"],
            "clv_customers": meta["clv_customers"],
            "future_zero_ratio": round(meta["future_zero_ratio"], 4),
        }
    )

    X = clv[feature_cols].copy()
    y_raw = clv["Future_Monetary"]
    y = np.log1p(y_raw)

    X_train, X_test, y_train, y_test, y_train_raw, y_test_raw = train_test_split(
        X, y, y_raw, test_size=test_size, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(
        scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index
    )
    X_test_s = pd.DataFrame(
        scaler.transform(X_test), columns=feature_cols, index=X_test.index
    )

    X_train_sm = sm.add_constant(X_train_s, has_constant="add")
    X_test_sm = sm.add_constant(X_test_s, has_constant="add")

    model = sm.OLS(y_train, X_train_sm).fit()
    pred_log = model.predict(X_test_sm)

    clip_pred = st.checkbox("Clip dự báo log theo quantile train (ổn định outlier)", value=True)
    if clip_pred:
        lo = y_train.quantile(0.001)
        hi = y_train.quantile(0.999)
        pred_log = np.clip(pred_log, lo, hi)

    pred_raw = np.expm1(pred_log)

    mape_floor = st.number_input("Ngưỡng y_true cho MAPE@threshold (GBP)", min_value=0.0, value=100.0, step=50.0)
    metrics = regression_metrics(y_test_raw, pred_raw, y_test, pred_log, mape_floor)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE (GBP)", f"{metrics['mae']:,.2f}")
    m2.metric("RMSE (GBP)", f"{metrics['rmse']:,.2f}")
    m3.metric("WAPE (%)", f"{metrics['wape']:,.2f}")
    m4.metric("R² test (log-scale)", f"{metrics['r2_log']:.4f}")

    m5, m6, m7 = st.columns(3)
    m5.metric("sMAPE (%)", f"{metrics['smape']:,.2f}")
    m6.metric("MAPE (+1, all) (%)", f"{metrics['mape_all']:,.2f}")
    m7.metric(
        f"MAPE@>{mape_floor:,.0f} GBP (%)",
        f"{metrics['mape_filtered']:,.2f}" if not np.isnan(metrics["mape_filtered"]) else "N/A",
    )
    st.caption(
        f"MAPE@threshold tính trên {metrics['support_filtered']:,}/{metrics['support_total']:,} điểm test "
        f"(để tránh thổi phồng sai số khi y gần 0)."
    )

    # Scatter raw scale with y=x line
    fig_raw = px.scatter(
        x=y_test_raw,
        y=pred_raw,
        labels={"x": "Future_Monetary thực tế", "y": "Future_Monetary dự báo"},
        title="Thực tế vs Dự báo (test set)",
    )
    lim_raw = float(max(np.max(y_test_raw), np.max(pred_raw)))
    fig_raw.add_shape(type="line", x0=0, y0=0, x1=lim_raw, y1=lim_raw, line=dict(color="red", dash="dash"))
    st.plotly_chart(fig_raw, use_container_width=True)

    # Scatter log scale with y=x line
    y_test_log_plot = np.log1p(y_test_raw)
    pred_log_plot = np.log1p(pred_raw)
    fig_log = px.scatter(
        x=y_test_log_plot,
        y=pred_log_plot,
        labels={"x": "log(1+Future_Monetary) thực tế", "y": "log(1+Future_Monetary) dự báo"},
        title="Thực tế vs Dự báo (log scale)",
    )
    lim_log = float(max(np.max(y_test_log_plot), np.max(pred_log_plot)))
    fig_log.add_shape(type="line", x0=0, y0=0, x1=lim_log, y1=lim_log, line=dict(color="red", dash="dash"))
    st.plotly_chart(fig_log, use_container_width=True)

    st.subheader("VIF")
    st.dataframe(vif_table(X_train_s), use_container_width=True)

    st.subheader("OLS summary")
    st.text(model.summary().as_text())