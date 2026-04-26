import warnings
from dataclasses import dataclass
from io import StringIO
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import shap
import streamlit as st
from bs4 import BeautifulSoup
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
TARGET_COLUMN = "inflasi_mom"

RAW_REQUIRED_COLUMNS = [
    "tanggal",
    "inflasi_mom",
    "harga_beras",
    "harga_cabai",
    "harga_bbm",
    "kurs_usd_idr",
    "bi_rate",
    "m2",
    "dummy_ramadan",
    "dummy_lebaran",
]

ALLOWED_FEATURES = [
    "inflasi_lag1",
    "inflasi_lag2",
    "inflasi_lag3",
    "inflasi_lag12",
    "harga_beras_lag1",
    "harga_cabai_lag1",
    "harga_bbm_lag1",
    "kurs_usd_idr_lag1",
    "bi_rate_lag1",
    "m2_lag1",
    "dummy_ramadan",
    "dummy_lebaran",
]

FEATURE_DISPLAY_NAME = {
    "inflasi_lag1": "inflasi bulan sebelumnya",
    "inflasi_lag2": "inflasi dua bulan sebelumnya",
    "inflasi_lag3": "inflasi tiga bulan sebelumnya",
    "inflasi_lag12": "inflasi periode yang sama tahun sebelumnya",
    "harga_beras_lag1": "harga beras bulan sebelumnya",
    "harga_cabai_lag1": "harga cabai bulan sebelumnya",
    "harga_bbm_lag1": "harga BBM bulan sebelumnya",
    "kurs_usd_idr_lag1": "kurs USD/IDR bulan sebelumnya",
    "bi_rate_lag1": "BI Rate bulan sebelumnya",
    "m2_lag1": "jumlah uang beredar M2 bulan sebelumnya",
    "dummy_ramadan": "periode Ramadan",
    "dummy_lebaran": "periode Lebaran",
}

FEATURE_GROUPS = {
    "Historis Inflasi": ["inflasi_lag1", "inflasi_lag2", "inflasi_lag3", "inflasi_lag12"],
    "Pangan": ["harga_beras_lag1", "harga_cabai_lag1"],
    "Energi": ["harga_bbm_lag1"],
    "Eksternal": ["kurs_usd_idr_lag1"],
    "Moneter": ["bi_rate_lag1", "m2_lag1"],
    "Musiman": ["dummy_ramadan", "dummy_lebaran"],
}

RISKY_TERMS = [
    "el nino",
    "perang",
    "ukraina",
    "subsidi",
    "impor",
    "ekspor",
    "gagal panen",
    "minyak dunia",
    "pengangguran",
    "upah",
]


@dataclass
class EvaluationResult:
    mae: float
    rmse: float
    smape: float
    directional_accuracy: float


def parse_number(value) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip().replace("Rp", "").replace(" ", "")
    if text.count(",") == 1 and text.count(".") >= 1:
        text = text.replace(".", "").replace(",", ".")
    elif text.count(",") == 1 and text.count(".") == 0:
        text = text.replace(",", ".")
    else:
        text = text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        return np.nan


def normalize_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result.columns = [str(col).strip().lower() for col in result.columns]
    missing = [col for col in RAW_REQUIRED_COLUMNS if col not in result.columns]
    if missing:
        raise ValueError(f"Kolom wajib belum ada: {missing}")

    result = result[RAW_REQUIRED_COLUMNS].copy()
    result["tanggal"] = pd.to_datetime(result["tanggal"], errors="coerce")

    for col in RAW_REQUIRED_COLUMNS:
        if col != "tanggal":
            result[col] = result[col].map(parse_number)

    result = result.dropna(subset=["tanggal"])
    result = result.sort_values("tanggal").reset_index(drop=True)
    result = result.drop_duplicates(subset=["tanggal"], keep="last")
    result = result.set_index("tanggal").resample("MS").mean().reset_index()
    result["dummy_ramadan"] = result["dummy_ramadan"].fillna(0).round().clip(0, 1)
    result["dummy_lebaran"] = result["dummy_lebaran"].fillna(0).round().clip(0, 1)

    numeric_cols = [col for col in RAW_REQUIRED_COLUMNS if col != "tanggal"]
    result[numeric_cols] = result[numeric_cols].interpolate(method="linear", limit_direction="both")
    result = result.dropna().reset_index(drop=True)
    return result


def generate_dummy_data(start: str = "2012-01-01", periods: int = 156, seed: int = RANDOM_SEED) -> pd.DataFrame:
    if periods < 36:
        raise ValueError("periods minimal 36.")

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=periods, freq="MS")
    index = np.arange(periods)
    trend = np.linspace(0, 1, periods)
    seasonality = 0.15 * np.sin(index * 2 * np.pi / 12)

    harga_beras = 11000 + 900 * trend + 200 * seasonality + rng.normal(0, 80, periods)
    harga_cabai = 35000 + 5000 * np.sin(index * 2 * np.pi / 10) + rng.normal(0, 2500, periods)
    harga_bbm = np.where(index < 60, 6500, np.where(index < 110, 7650, 10000)).astype(float)
    kurs_usd_idr = 12000 + 2500 * trend + rng.normal(0, 300, periods)
    bi_rate = 5.5 + 0.7 * np.sin(index * 2 * np.pi / 36) + rng.normal(0, 0.15, periods)
    m2 = 4000 + 35 * index + rng.normal(0, 80, periods)
    months = pd.Index(dates.month)
    dummy_ramadan = months.isin([3, 4, 5]).astype(int)
    dummy_lebaran = months.isin([4, 5]).astype(int)
    noise = rng.normal(0, 0.12, periods)

    inflasi = (
        0.18
        + 0.00008 * (harga_beras - np.mean(harga_beras))
        + 0.000006 * (harga_cabai - np.mean(harga_cabai))
        + 0.00003 * (kurs_usd_idr - np.mean(kurs_usd_idr))
        + 0.00004 * (harga_bbm - np.mean(harga_bbm))
        - 0.035 * (bi_rate - np.mean(bi_rate))
        + 0.08 * dummy_ramadan
        + 0.12 * dummy_lebaran
        + noise
    )

    return pd.DataFrame(
        {
            "tanggal": dates,
            "inflasi_mom": inflasi,
            "harga_beras": harga_beras,
            "harga_cabai": harga_cabai,
            "harga_bbm": harga_bbm,
            "kurs_usd_idr": kurs_usd_idr,
            "bi_rate": bi_rate,
            "m2": m2,
            "dummy_ramadan": dummy_ramadan,
            "dummy_lebaran": dummy_lebaran,
        }
    )


def load_csv_file(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        raise ValueError("File CSV belum diunggah.")
    df = pd.read_csv(uploaded_file)
    return normalize_raw_dataframe(df)


def load_csv_url(url: str) -> pd.DataFrame:
    if not url.strip():
        raise ValueError("URL CSV kosong.")
    df = pd.read_csv(url)
    return normalize_raw_dataframe(df)


def fetch_bi_kurs_latest() -> pd.DataFrame:
    url = "https://www.bi.go.id/id/statistik/informasi-kurs/transaksi-bi/default.aspx"
    html = requests.get(url, timeout=20).text
    tables = pd.read_html(StringIO(html))
    candidate = None
    for table in tables:
        cols = [str(col).lower() for col in table.columns]
        if any("mata" in col for col in cols) and any("jual" in col for col in cols):
            candidate = table
            break
    if candidate is None:
        raise ValueError("Tabel kurs BI tidak ditemukan.")
    candidate.columns = [str(col).strip().lower() for col in candidate.columns]
    return candidate


def fetch_pihps_latest_text() -> pd.DataFrame:
    url = "https://www.bi.go.id/hargapangan/"
    html = requests.get(url, timeout=20).text
    soup = BeautifulSoup(html, "html.parser")
    text_items = [item.get_text(" ", strip=True) for item in soup.find_all(["li", "div", "span", "p"])]
    commodities = []
    for item in text_items:
        lower = item.lower()
        if any(keyword in lower for keyword in ["beras", "cabai", "telur", "daging", "gula", "minyak"]):
            commodities.append(item)
    return pd.DataFrame({"teks_pihps": pd.Series(commodities).drop_duplicates().head(50)})


def create_csv_template() -> pd.DataFrame:
    return generate_dummy_data(periods=36).head(12)


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in RAW_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Kolom berikut belum tersedia: {missing}")

    result = df.copy().sort_values("tanggal").reset_index(drop=True)

    for lag in [1, 2, 3, 12]:
        result[f"inflasi_lag{lag}"] = result[TARGET_COLUMN].shift(lag)

    for col in ["harga_beras", "harga_cabai", "harga_bbm", "kurs_usd_idr", "bi_rate", "m2"]:
        result[f"{col}_lag1"] = result[col].shift(1)

    return result.dropna().reset_index(drop=True)


def time_series_train_test_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    test_size: int = 24,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    if test_size < 2:
        raise ValueError("test_size minimal 2.")
    if len(df) <= test_size:
        raise ValueError("Jumlah data harus lebih besar daripada test_size.")

    missing_features = [col for col in feature_cols if col not in df.columns]
    if missing_features:
        raise ValueError(f"Fitur berikut belum tersedia: {missing_features}")

    train_df = df.iloc[:-test_size]
    test_df = df.iloc[-test_size:]
    return train_df[feature_cols], test_df[feature_cols], train_df[target_col], test_df[target_col]


def train_xgboost_model(X_train: pd.DataFrame, y_train: pd.Series) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=250,
        learning_rate=0.04,
        max_depth=3,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    return model


def naive_forecast(y: pd.Series, test_size: int = 24) -> np.ndarray:
    shifted = y.shift(1).iloc[-test_size:]
    if shifted.isna().any():
        raise ValueError("Naive forecast menghasilkan nilai kosong.")
    return shifted.to_numpy()


def symmetric_mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = np.abs(y_true) + np.abs(y_pred)
    valid = denominator > 1e-8
    if not np.any(valid):
        return 0.0
    return float(np.mean(2 * np.abs(y_pred[valid] - y_true[valid]) / denominator[valid]))


def evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> EvaluationResult:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) != len(y_pred):
        raise ValueError("Panjang y_true dan y_pred harus sama.")
    if len(y_true) < 2:
        raise ValueError("Minimal dua observasi dibutuhkan.")

    actual_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))

    return EvaluationResult(
        mae=float(mean_absolute_error(y_true, y_pred)),
        rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
        smape=symmetric_mean_absolute_percentage_error(y_true, y_pred),
        directional_accuracy=float(np.mean(actual_direction == pred_direction)),
    )


def calculate_shap_values(model: XGBRegressor, X_test: pd.DataFrame):
    explainer = shap.TreeExplainer(model)
    raw_values = explainer.shap_values(X_test)
    base_values = np.repeat(explainer.expected_value, len(X_test))
    shap_values = shap.Explanation(
        values=raw_values,
        base_values=base_values,
        data=X_test.to_numpy(),
        feature_names=list(X_test.columns),
    )
    return explainer, shap_values


def get_local_shap_table(shap_values: shap.Explanation, X_test: pd.DataFrame, row_index: int) -> pd.DataFrame:
    values = np.asarray(shap_values.values[row_index], dtype=float)
    return pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "display_name": [FEATURE_DISPLAY_NAME.get(feature, feature) for feature in X_test.columns],
            "feature_value": X_test.iloc[row_index].to_numpy(),
            "shap_value": values,
            "abs_shap": np.abs(values),
        }
    ).sort_values("abs_shap", ascending=False).reset_index(drop=True)


def get_global_shap_table(shap_values: shap.Explanation, X_test: pd.DataFrame) -> pd.DataFrame:
    values = np.asarray(shap_values.values, dtype=float)
    mean_abs = np.abs(values).mean(axis=0)
    return pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "display_name": [FEATURE_DISPLAY_NAME.get(feature, feature) for feature in X_test.columns],
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def get_group_shap_table(local_shap_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group_name, features in FEATURE_GROUPS.items():
        subset = local_shap_df[local_shap_df["feature"].isin(features)]
        rows.append(
            {
                "group": group_name,
                "total_shap": float(subset["shap_value"].sum()),
                "total_abs_shap": float(subset["abs_shap"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("total_abs_shap", ascending=False).reset_index(drop=True)


def join_indonesian_terms(terms: List[str]) -> str:
    if not terms:
        return ""
    if len(terms) == 1:
        return terms[0]
    if len(terms) == 2:
        return f"{terms[0]} dan {terms[1]}"
    return f"{', '.join(terms[:-1])}, dan {terms[-1]}"


def generate_explanation_narrative(
    prediction: float,
    previous_inflation: float,
    local_shap_df: pd.DataFrame,
    top_k: int = 5,
) -> str:
    top_features = local_shap_df.head(top_k)
    drivers = top_features[top_features["shap_value"] > 0]
    reducers = top_features[top_features["shap_value"] < 0]
    direction = "naik" if prediction > previous_inflation else "turun" if prediction < previous_inflation else "stabil"

    sentences = [
        f"Model memprediksi inflasi sebesar {prediction:.3f}, sehingga inflasi diperkirakan {direction} dibandingkan bulan sebelumnya sebesar {previous_inflation:.3f}."
    ]

    if not drivers.empty:
        sentences.append(
            f"Berdasarkan nilai SHAP, faktor yang mendorong kenaikan prediksi adalah {join_indonesian_terms(drivers['display_name'].tolist())}."
        )

    if not reducers.empty:
        sentences.append(
            f"Faktor yang menahan atau menurunkan prediksi adalah {join_indonesian_terms(reducers['display_name'].tolist())}."
        )

    sentences.append("Penjelasan ini menggambarkan kontribusi fitur terhadap prediksi model, bukan bukti kausalitas ekonomi.")
    return " ".join(sentences)


def validate_narrative(
    narrative: str,
    allowed_display_names: List[str],
    prediction: float,
    previous_inflation: float,
) -> Dict:
    lower_text = narrative.lower()
    allowed_lower = [feature.lower() for feature in allowed_display_names]
    unsupported_terms = []

    for term in RISKY_TERMS:
        if term in lower_text and not any(term in feature for feature in allowed_lower):
            unsupported_terms.append(term)

    pred_ok = f"{prediction:.3f}" in narrative or f"{prediction:.2f}" in narrative
    prev_ok = f"{previous_inflation:.3f}" in narrative or f"{previous_inflation:.2f}" in narrative

    return {
        "is_valid": len(unsupported_terms) == 0 and pred_ok and prev_ok,
        "unsupported_terms": unsupported_terms,
        "prediction_number_ok": pred_ok,
        "previous_number_ok": prev_ok,
    }


def calculate_hallucination_rate(narrative: str, allowed_display_names: List[str]) -> float:
    lower_text = narrative.lower()
    allowed_lower = [feature.lower() for feature in allowed_display_names]
    mentioned_terms = [term for term in RISKY_TERMS if term in lower_text]
    if not mentioned_terms:
        return 0.0
    unsupported_terms = [term for term in mentioned_terms if not any(term in feature for feature in allowed_lower)]
    return len(unsupported_terms) / len(mentioned_terms)


def plot_prediction_vs_actual(test_dates: pd.Series, y_true: np.ndarray, y_pred: np.ndarray):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(test_dates, y_true, marker="o", label="Aktual")
    ax.plot(test_dates, y_pred, marker="o", label="Prediksi")
    ax.set_title("Inflasi Aktual vs Prediksi")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Inflasi m-to-m")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_local_shap(local_df: pd.DataFrame, top_k: int = 8):
    plot_df = local_df.head(top_k).sort_values("shap_value")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(plot_df["display_name"], plot_df["shap_value"])
    ax.axvline(0, linewidth=1)
    ax.set_title("Local SHAP: Kontribusi Fitur pada Satu Prediksi")
    ax.set_xlabel("Nilai SHAP")
    fig.tight_layout()
    return fig


def plot_global_shap(global_df: pd.DataFrame, top_k: int = 10):
    plot_df = global_df.head(top_k).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(plot_df["display_name"], plot_df["mean_abs_shap"])
    ax.set_title("Global SHAP: Fitur Paling Berpengaruh")
    ax.set_xlabel("Mean |SHAP|")
    fig.tight_layout()
    return fig


def plot_group_shap(group_df: pd.DataFrame):
    plot_df = group_df.sort_values("total_abs_shap")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(plot_df["group"], plot_df["total_shap"])
    ax.axvline(0, linewidth=1)
    ax.set_title("Group SHAP: Kontribusi Kelompok Faktor Ekonomi")
    ax.set_xlabel("Total SHAP")
    fig.tight_layout()
    return fig


def run_pipeline(raw_df: pd.DataFrame, test_size: int = 24):
    df = create_features(raw_df)
    X_train, X_test, y_train, y_test = time_series_train_test_split(
        df=df,
        feature_cols=ALLOWED_FEATURES,
        target_col=TARGET_COLUMN,
        test_size=test_size,
    )

    model = train_xgboost_model(X_train, y_train)
    y_pred = model.predict(X_test)
    eval_result = evaluate_forecast(y_test.to_numpy(), y_pred)
    naive_pred = naive_forecast(df[TARGET_COLUMN], test_size=test_size)
    naive_eval = evaluate_forecast(y_test.to_numpy(), naive_pred)
    explainer, shap_values = calculate_shap_values(model, X_test)
    global_shap_df = get_global_shap_table(shap_values, X_test)
    test_dates = df.iloc[-test_size:]["tanggal"].reset_index(drop=True)

    return {
        "df": df,
        "model": model,
        "X_train": X_train,
        "X_test": X_test.reset_index(drop=True),
        "y_train": y_train,
        "y_test": y_test.reset_index(drop=True),
        "y_pred": y_pred,
        "test_dates": test_dates,
        "eval_result": eval_result,
        "naive_pred": naive_pred,
        "naive_eval": naive_eval,
        "explainer": explainer,
        "shap_values": shap_values,
        "global_shap_df": global_shap_df,
    }


def main():
    st.set_page_config(page_title="Inflation AI XAI Prototype", layout="wide")
    st.title("Sistem Prediksi dan Penjelasan Inflasi Bulanan Indonesia")
    st.caption("XGBoost + SHAP + Validasi Anti-Halusinasi Narasi")

    with st.sidebar:
        st.header("Sumber Data")
        data_mode = st.radio("Pilih mode data", ["Dummy", "Upload CSV", "URL CSV"], index=0)
        uploaded_file = None
        csv_url = ""
        if data_mode == "Upload CSV":
            uploaded_file = st.file_uploader("Upload CSV real", type=["csv"])
        elif data_mode == "URL CSV":
            csv_url = st.text_input("Masukkan URL CSV")

        st.header("Pengaturan Model")
        test_size = st.slider("Jumlah bulan data testing", min_value=12, max_value=36, value=24)

    st.expander("Format CSV yang dibutuhkan").dataframe(create_csv_template(), use_container_width=True)

    try:
        if data_mode == "Dummy":
            raw_df = generate_dummy_data()
        elif data_mode == "Upload CSV":
            raw_df = load_csv_file(uploaded_file)
        else:
            raw_df = load_csv_url(csv_url)
    except Exception as exc:
        st.error(f"Data belum bisa dimuat: {exc}")
        st.stop()

    st.subheader("0. Data Mentah")
    st.dataframe(raw_df.tail(20), use_container_width=True)

    if len(raw_df) < test_size + 20:
        st.error("Data terlalu sedikit. Kurangi test_size atau tambah data historis.")
        st.stop()

    try:
        results = run_pipeline(raw_df=raw_df, test_size=test_size)
    except Exception as exc:
        st.error(f"Pipeline gagal dijalankan: {exc}")
        st.stop()

    y_test = results["y_test"]
    y_pred = results["y_pred"]
    test_dates = results["test_dates"]
    eval_result = results["eval_result"]
    naive_eval = results["naive_eval"]
    X_test = results["X_test"]
    shap_values = results["shap_values"]
    global_shap_df = results["global_shap_df"]

    selected_index = st.slider(
        "Pilih index data testing untuk local explanation",
        min_value=0,
        max_value=test_size - 1,
        value=test_size - 1,
    )

    st.subheader("1. Evaluasi Model")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("MAE XGBoost", f"{eval_result.mae:.4f}")
    col2.metric("RMSE XGBoost", f"{eval_result.rmse:.4f}")
    col3.metric("sMAPE XGBoost", f"{eval_result.smape:.2%}")
    col4.metric("Directional Accuracy", f"{eval_result.directional_accuracy:.2%}")

    comparison_df = pd.DataFrame(
        {
            "Model": ["Naive Forecast", "XGBoost"],
            "MAE": [naive_eval.mae, eval_result.mae],
            "RMSE": [naive_eval.rmse, eval_result.rmse],
            "sMAPE": [naive_eval.smape, eval_result.smape],
            "Directional Accuracy": [naive_eval.directional_accuracy, eval_result.directional_accuracy],
        }
    )
    st.dataframe(comparison_df, use_container_width=True)

    fig_prediction = plot_prediction_vs_actual(test_dates, y_test.to_numpy(), y_pred)
    st.pyplot(fig_prediction)
    plt.close(fig_prediction)

    st.subheader("2. Global Explainable AI")
    fig_global = plot_global_shap(global_shap_df)
    st.pyplot(fig_global)
    plt.close(fig_global)
    st.dataframe(global_shap_df, use_container_width=True)

    st.subheader("3. Local Explainable AI")
    selected_date = test_dates.iloc[selected_index]
    selected_prediction = float(y_pred[selected_index])
    selected_actual = float(y_test.iloc[selected_index])
    df_position = len(results["df"]) - test_size + selected_index
    previous_inflation = float(results["df"].iloc[df_position - 1][TARGET_COLUMN])

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Tanggal", selected_date.strftime("%Y-%m"))
    col_b.metric("Prediksi", f"{selected_prediction:.3f}")
    col_c.metric("Aktual", f"{selected_actual:.3f}")
    col_d.metric("Bulan Sebelumnya", f"{previous_inflation:.3f}")

    local_shap_df = get_local_shap_table(shap_values, X_test, selected_index)
    group_shap_df = get_group_shap_table(local_shap_df)

    fig_local = plot_local_shap(local_shap_df)
    st.pyplot(fig_local)
    plt.close(fig_local)
    st.dataframe(local_shap_df, use_container_width=True)

    st.subheader("4. Group SHAP")
    fig_group = plot_group_shap(group_shap_df)
    st.pyplot(fig_group)
    plt.close(fig_group)
    st.dataframe(group_shap_df, use_container_width=True)

    st.subheader("5. Narasi Penjelasan dan Validasi Anti-Halusinasi")
    narrative = generate_explanation_narrative(
        prediction=selected_prediction,
        previous_inflation=previous_inflation,
        local_shap_df=local_shap_df,
        top_k=5,
    )

    allowed_display_names = local_shap_df["display_name"].tolist()
    validation = validate_narrative(narrative, allowed_display_names, selected_prediction, previous_inflation)
    hallucination_rate = calculate_hallucination_rate(narrative, allowed_display_names)

    st.info(narrative)
    col_v1, col_v2, col_v3 = st.columns(3)
    col_v1.metric("Validasi Narasi", "Valid" if validation["is_valid"] else "Tidak Valid")
    col_v2.metric("Hallucination Rate", f"{hallucination_rate:.2%}")
    col_v3.metric("Unsupported Terms", len(validation["unsupported_terms"]))

    with st.expander("Detail validasi"):
        st.json(validation)

    st.subheader("6. Data Resmi Terbaru sebagai Referensi Tambahan")
    official_col1, official_col2 = st.columns(2)

    with official_col1:
        if st.button("Ambil kurs terbaru BI"):
            try:
                st.dataframe(fetch_bi_kurs_latest(), use_container_width=True)
            except Exception as exc:
                st.warning(f"Kurs BI tidak bisa diambil otomatis: {exc}")

    with official_col2:
        if st.button("Ambil teks harga pangan PIHPS terbaru"):
            try:
                st.dataframe(fetch_pihps_latest_text(), use_container_width=True)
            except Exception as exc:
                st.warning(f"PIHPS tidak bisa diambil otomatis: {exc}")


if __name__ == "__main__":
    main()
