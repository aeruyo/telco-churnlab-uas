# -*- coding: utf-8 -*-
"""Telco Churn Intelligence — Streamlit application."""
from __future__ import annotations

import io
import warnings
from typing import Any
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# Page setup & visual system
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Telco Churn Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#17233b; --muted:#71809a; --line:#e7ebf2; --violet:#6957e8; --cyan:#19b7b0; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: #f6f8fc; color:var(--ink); }
.block-container { padding-top:2.0rem; padding-bottom:3rem; max-width:1440px; }
[data-testid="stSidebar"] { background:#111b31; border-right:1px solid #26334c; }
[data-testid="stSidebar"] * { color:#dce5f5 !important; }
[data-testid="stSidebar"] .stRadio label { padding: .42rem .2rem; }
[data-testid="stSidebar"] [data-testid="stFileUploader"] { background:#1b2943; border-radius:12px; padding:10px; }
.hero { background:linear-gradient(115deg,#17233b 0%,#283b66 58%,#5548b9 100%); padding:32px 36px; border-radius:22px; color:white; margin-bottom:22px; position:relative; overflow:hidden; }
.hero:after { content:'◈'; position:absolute; right:34px; top:-54px; font-size:220px; color:rgba(255,255,255,.055); }
.eyebrow { color:#a9b8d8; font-size:12px; letter-spacing:2px; text-transform:uppercase; font-weight:700; }
.hero h1 { color:white; font-family:Manrope,sans-serif; font-size:34px; font-weight:800; margin:8px 0 8px; }
.hero p { color:#d3def1; max-width:760px; margin:0; font-size:15px; line-height:1.7; }
.section-kicker { color:var(--violet); font-size:11px; font-weight:800; letter-spacing:1.7px; text-transform:uppercase; margin-bottom:5px; }
.section-title { font-family:Manrope,sans-serif; font-weight:800; font-size:24px; color:#19263e; margin:0 0 14px; }
.metric-card { background:white; border:1px solid var(--line); border-radius:16px; padding:17px 19px; box-shadow:0 4px 16px rgba(24,39,75,.035); min-height:112px; }
.metric-label { color:#7b879b; font-size:12px; font-weight:600; }
.metric-value { color:#17233b; font-family:Manrope,sans-serif; font-size:29px; font-weight:800; margin-top:8px; }
.metric-note { color:#8994a7; font-size:11px; margin-top:2px; }
.panel { background:white; border:1px solid var(--line); border-radius:16px; padding:20px 22px; }
.info-strip { background:#eef1ff; border-left:4px solid #6957e8; border-radius:10px; padding:13px 16px; color:#354366; font-size:13px; }
.small-muted { color:#7d899d; font-size:12px; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; }
.stButton button, .stDownloadButton button { border-radius:10px; font-weight:700; }
hr { border-color:#e7ebf2; }
h2,h3 { font-family:Manrope,sans-serif !important; }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def section(kicker: str, title: str, description: str | None = None) -> None:
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div>', unsafe_allow_html=True)
    if description:
        st.caption(description)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    if "TotalCharges" in out.columns:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"].replace(r"^\s*$", np.nan, regex=True), errors="coerce")
    return out


def validate_dataset(df: pd.DataFrame) -> list[str]:
    issues = []
    if "Churn" not in df.columns:
        issues.append("Kolom target **Churn** tidak ditemukan.")
    if "customerID" not in df.columns:
        issues.append("Kolom **customerID** tidak ditemukan. Aplikasi tetap dapat berjalan tanpa kolom ini.")
    if "Churn" in df.columns and df["Churn"].dropna().nunique() < 2:
        issues.append("Kolom Churn harus memiliki minimal dua kelas (Yes dan No).")
    return issues


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, categorical)], remainder="drop")


class GradientDescentLogistic:
    """Binary logistic regression trained with batch gradient descent."""
    def __init__(self, learning_rate: float = 0.1, iterations: int = 1000, l2: float = 0.001):
        self.learning_rate, self.iterations, self.l2 = learning_rate, iterations, l2
        self.theta_: np.ndarray | None = None
        self.loss_history_: list[float] = []

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientDescentLogistic":
        Xb = np.c_[np.ones(X.shape[0]), X]
        self.theta_ = np.zeros(Xb.shape[1])
        n = len(y)
        self.loss_history_ = []
        for _ in range(self.iterations):
            p = self.sigmoid(Xb @ self.theta_)
            grad = (Xb.T @ (p - y)) / n
            grad[1:] += self.l2 * self.theta_[1:]
            self.theta_ -= self.learning_rate * grad
            p = np.clip(self.sigmoid(Xb @ self.theta_), 1e-15, 1 - 1e-15)
            loss = -np.mean(y * np.log(p) + (1-y) * np.log(1-p))
            loss += self.l2 * np.sum(self.theta_[1:] ** 2) / 2
            self.loss_history_.append(float(loss))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.theta_ is None:
            raise RuntimeError("Model belum dilatih")
        p = self.sigmoid(np.c_[np.ones(X.shape[0]), X] @ self.theta_)
        return np.c_[1-p, p]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


@st.cache_resource(show_spinner="Melatih model Random Forest dan Logistic Regression...")
def train_models(csv_bytes: bytes, iterations: int = 1000) -> dict[str, Any]:
    raw = pd.read_csv(io.BytesIO(csv_bytes))
    data = clean_data(raw).dropna(subset=["Churn"]).copy()
    data["Churn"] = data["Churn"].astype(str).str.strip()
    data = data[data["Churn"].isin(["Yes", "No"])].copy()
    if len(data) < 20 or data["Churn"].nunique() < 2:
        raise ValueError("Dataset perlu minimal 20 baris dan memiliki kelas Churn Yes serta No.")
    X = data.drop(columns=[c for c in ["Churn", "customerID"] if c in data.columns])
    y = data["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=42, stratify=y
    )
    prep_rf = make_preprocessor(X_train)
    rf = Pipeline([("preprocessor", prep_rf), ("classifier", RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1,
        min_samples_leaf=2
    ))])
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_prob = rf.predict_proba(X_test)[:, 1]

    prep_gd = make_preprocessor(X_train)
    Xtr = prep_gd.fit_transform(X_train)
    Xte = prep_gd.transform(X_test)
    gd = GradientDescentLogistic(learning_rate=.1, iterations=iterations, l2=.001).fit(Xtr, y_train.to_numpy())
    gd_pred = gd.predict(Xte)
    gd_prob = gd.predict_proba(Xte)[:, 1]

    def metrics(ytrue, pred, prob):
        return {
            "Accuracy": accuracy_score(ytrue, pred),
            "Precision": precision_score(ytrue, pred, zero_division=0),
            "Recall": recall_score(ytrue, pred, zero_division=0),
            "F1-Score": f1_score(ytrue, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(ytrue, prob),
        }
    return {
        "data": data, "X_train": X_train, "X_test": X_test,
        "y_test": y_test.to_numpy(), "rf": rf, "gd": gd,
        "gd_preprocessor": prep_gd,
        "rf_pred": rf_pred, "rf_prob": rf_prob,
        "gd_pred": gd_pred, "gd_prob": gd_prob,
        "rf_metrics": metrics(y_test, rf_pred, rf_prob),
        "gd_metrics": metrics(y_test, gd_pred, gd_prob),
        "loss_history": gd.loss_history_,
    }


def show_chart(fig: go.Figure, height: int = 360) -> None:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=42, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="DM Sans", color="#526079"),
                      legend_title_text="")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div style='font-size:12px;letter-spacing:2px;color:#8ea1c4;font-weight:800'>TELCO ANALYTICS</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-family:Manrope;font-size:23px;font-weight:800;color:white;margin:4px 0 2px'>Churn<span style='color:#8c82ff'>Lab.</span></div>", unsafe_allow_html=True)
    st.caption("Customer intelligence workspace")
    st.divider()
    page = st.radio("NAVIGASI", [
        "Overview", "Dataset Explorer", "EDA & Data Quality", "Preprocessing & PCA",
        "Model Lab", "Single Prediction", "Batch Prediction", "Insight & Rekomendasi"
    ], label_visibility="visible")
    st.divider()
    st.markdown("**SUMBER DATA**")
    st.success("Dataset: Telco-Customer-Churn.csv")
    st.markdown("<div style='font-size:11px;color:#91a1bd;margin-top:22px;line-height:1.7'>Telco Customer Churn<br/>Project Ujian Akhir Semester 5<br/>Ahmad Faiz Arkan<br/>Muhammad Al Fajri</div>", unsafe_allow_html=True)

# Dataset utama dibundel bersama aplikasi; pengunjung tidak dapat menggantinya.
DATASET_PATH = Path(__file__).resolve().parent / "Telco-Customer-Churn.csv"
try:
    csv_bytes = DATASET_PATH.read_bytes()
    df = clean_data(pd.read_csv(io.BytesIO(csv_bytes)))
except Exception as e:
    st.error(f"Dataset utama tidak dapat dibaca: {e}")
    st.stop()

issues = validate_dataset(df)
if any("tidak ditemukan" in x and "customerID" not in x for x in issues) or ("Churn" in df.columns and df["Churn"].dropna().nunique() < 2):
    st.error("Dataset utama belum sesuai format. Pastikan terdapat kolom Churn dengan nilai Yes dan No.")
    st.stop()

# -----------------------------------------------------------------------------
# Overview
# -----------------------------------------------------------------------------
if page == "Overview":
    st.markdown(f"""<div class="hero"><div class="eyebrow">TELCO CUSTOMER ANALYTICS / OVERVIEW</div>
    <h1>Customer Churn<br>Intelligence.</h1><p>Ubah data pelanggan menjadi insight yang dapat ditindaklanjuti. Jelajahi karakteristik pelanggan, temukan pola risiko churn, dan evaluasi model prediksi dalam satu workspace.</p></div>""", unsafe_allow_html=True)
    total = len(df)
    churn_n = int((df["Churn"].astype(str).str.strip() == "Yes").sum())
    churn_rate = churn_n / total if total else 0
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card("TOTAL PELANGGAN", f"{total:,}", "Baris pada dataset")
    with c2: metric_card("CHURN RATE", f"{churn_rate:.1%}", f"{churn_n:,} pelanggan churn")
    with c3: metric_card("FITUR TERSEDIA", str(df.shape[1]-1), "Termasuk kolom identitas bila ada")
    with c4: metric_card("MISSING VALUES", f"{int(df.isna().sum().sum()):,}", "Setelah konversi TotalCharges")
    st.write("")
    left,right = st.columns([1.1,.9])
    with left:
        section("CUSTOMER LANDSCAPE", "Komposisi status pelanggan")
        counts = df["Churn"].astype(str).value_counts().reindex(["No","Yes"]).fillna(0).astype(int)
        fig = px.pie(values=counts.values, names=["Tidak Churn","Churn"], hole=.68,
                     color_discrete_sequence=["#19b7b0","#6957e8"])
        fig.update_traces(textposition="outside", textinfo="label+percent")
        show_chart(fig, 330)
    with right:
        section("DATA SNAPSHOT", "Ringkasan struktur")
        snapshot = pd.DataFrame({"Atribut":["Jumlah baris","Jumlah kolom","Kolom numerik","Kolom kategorikal","Duplikasi baris"],
                                 "Nilai":[f"{len(df):,}",df.shape[1],len(df.select_dtypes(include=np.number).columns),len(df.select_dtypes(exclude=np.number).columns),int(df.duplicated().sum())]})
        st.dataframe(snapshot, hide_index=True, use_container_width=True)
        st.markdown("<div class='info-strip'>Catatan: churn rate dihitung langsung dari label aktual pada dataset, bukan hasil prediksi model.</div>", unsafe_allow_html=True)
    section("FIRST LOOK", "Preview data pelanggan")
    st.dataframe(df.head(8), use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# Dataset explorer
# -----------------------------------------------------------------------------
elif page == "Dataset Explorer":
    section("DATA UNDERSTANDING", "Dataset Explorer", "Kenali struktur, tipe data, statistik, dan distribusi setiap kolom.")
    tab1,tab2,tab3 = st.tabs(["Data preview","Schema & nulls","Statistics"])
    with tab1:
        q = st.text_input("Cari nama kolom", placeholder="Contoh: Contract")
        view = df[[c for c in df.columns if q.lower() in c.lower()]] if q else df
        st.caption(f"Menampilkan {len(view.columns)} dari {df.shape[1]} kolom")
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.download_button("Download data yang sedang ditampilkan", view.to_csv(index=False).encode("utf-8"), "telco_data_preview.csv", "text/csv")
    with tab2:
        schema = pd.DataFrame({"Kolom":df.columns,"Tipe data":df.dtypes.astype(str).values,"Non-null":df.notna().sum().values,"Missing":df.isna().sum().values,"Unique":df.nunique(dropna=True).values})
        st.dataframe(schema, use_container_width=True, hide_index=True)
    with tab3:
        st.dataframe(df.describe(include="all").T, use_container_width=True)

# -----------------------------------------------------------------------------
# EDA
# -----------------------------------------------------------------------------
elif page == "EDA & Data Quality":
    section("EXPLORATORY DATA ANALYSIS", "10 pemeriksaan kritis kualitas data")
    checks = [
        ("01", "Data leakage", "Leakage merupakan masalah alur kerja. Split data terlebih dahulu; fit preprocessing hanya pada data train."),
        ("02", "Skewness & distribusi", "Nilai |skewness| > 1 menjadi indikasi awal distribusi sangat menceng. Periksa histogram dan boxplot."),
        ("03", "Missing values", "Periksa jumlah dan proporsi nilai kosong. Hindari penghapusan baris secara sembarangan."),
        ("04", "Multikolinearitas", "Korelasi tinggi dan VIF menjadi diagnostik tambahan, bukan alasan otomatis menghapus fitur."),
        ("05", "Class imbalance", "Bandingkan jumlah kelas Yes/No. Accuracy saja dapat menyesatkan saat kelas tidak seimbang."),
        ("06", "Hubungan non-linear", "Pearson tidak menangkap semua hubungan. Bandingkan Pearson, Spearman, dan Mutual Information."),
        ("07", "Unique identifier", "customerID adalah identitas pelanggan dan umumnya tidak digunakan sebagai prediktor."),
        ("08", "Outlier detection", "Bandingkan Z-Score, IQR, dan Modified Z-Score. Nilai ekstrem belum tentu kesalahan."),
        ("09", "Multimodalitas", "Puncak ganda dapat mengindikasikan subpopulasi tersembunyi dan perlu ditinjau per kelompok."),
        ("10", "Outlier & target", "Periksa distribusi churn pada baris outlier dan non-outlier sebelum memutuskan penanganan."),
    ]
    with st.expander("Lihat kerangka 10 masalah kritis", expanded=False):
        for no,title,desc in checks:
            st.markdown(f"**{no} · {title}** — {desc}")
    t1,t2,t3,t4 = st.tabs(["Target & imbalance","Missing & skewness","Korelasi","Outlier & multimodal"])
    with t1:
        counts = df["Churn"].astype(str).value_counts().rename_axis("Churn").reset_index(name="Jumlah")
        counts["Persentase (%)"] = counts["Jumlah"] / counts["Jumlah"].sum()*100
        l,r = st.columns([.9,1.1])
        with l: st.dataframe(counts.round(2), hide_index=True, use_container_width=True)
        with r:
            fig = px.bar(counts, x="Churn", y="Jumlah", color="Churn", color_discrete_map={"No":"#19b7b0","Yes":"#6957e8"}, text="Jumlah")
            show_chart(fig,300)
        if len(counts)==2 and counts["Jumlah"].min()>0:
            st.info(f"Imbalance ratio mayoritas/minoritas: {counts['Jumlah'].max()/counts['Jumlah'].min():.2f}:1")
    with t2:
        miss = pd.DataFrame({"Missing":df.isna().sum(),"Persentase (%)":df.isna().mean()*100}).sort_values("Missing",ascending=False)
        l,r=st.columns([1,1])
        with l: st.dataframe(miss, use_container_width=True)
        with r:
            fig=px.bar(miss.reset_index(names="Kolom").query("Missing > 0"),x="Kolom",y="Missing",color_discrete_sequence=["#6957e8"])
            show_chart(fig,300)
        numeric=df.select_dtypes(include=np.number).columns.tolist()
        if numeric:
            skew=pd.DataFrame({"Fitur":numeric,"Skewness":[df[c].skew() for c in numeric]}).sort_values("Skewness",key=lambda x:x.abs(),ascending=False)
            st.markdown("**Skewness fitur numerik**")
            st.dataframe(skew.round(3),hide_index=True,use_container_width=True)
            col=st.selectbox("Pilih fitur untuk distribusi",numeric,key="skew_col")
            fig=px.histogram(df,x=col,marginal="box",color_discrete_sequence=["#6957e8"],nbins=35)
            show_chart(fig,320)
    with t3:
        numeric=[c for c in df.select_dtypes(include=np.number).columns if c!="Churn"]
        if len(numeric)>=2:
            corr=df[numeric].corr()
            fig=px.imshow(corr,text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,aspect="auto")
            show_chart(fig,480)
            pairs=[]
            for i,c1 in enumerate(numeric):
                for c2 in numeric[i+1:]:
                    val=corr.loc[c1,c2]
                    if abs(val)>=.8: pairs.append({"Fitur 1":c1,"Fitur 2":c2,"Korelasi":val})
            st.markdown("**Pasangan dengan |korelasi| ≥ 0,80**")
            st.dataframe(pd.DataFrame(pairs) if pairs else pd.DataFrame(columns=["Fitur 1","Fitur 2","Korelasi"]),hide_index=True,use_container_width=True)
        else: st.info("Diperlukan minimal dua fitur numerik.")
    with t4:
        continuous=[c for c in ["tenure","MonthlyCharges","TotalCharges"] if c in df.columns]
        if continuous:
            col=st.selectbox("Pilih fitur numerik",continuous,key="outlier_col")
            x=df[col].dropna(); q1,q3=x.quantile([.25,.75]); iqr=q3-q1
            lower,upper=q1-1.5*iqr,q3+1.5*iqr
            n=int(((x<lower)|(x>upper)).sum())
            a,b,c=st.columns(3)
            with a: metric_card("CALON OUTLIER",f"{n:,}","Metode Tukey IQR")
            with b: metric_card("BATAS BAWAH",f"{lower:,.2f}","Q1 − 1,5 × IQR")
            with c: metric_card("BATAS ATAS",f"{upper:,.2f}","Q3 + 1,5 × IQR")
            fig=px.histogram(df,x=col,color="Churn",marginal="box",barmode="overlay",opacity=.7,color_discrete_map={"No":"#19b7b0","Yes":"#6957e8"})
            show_chart(fig,340)
            st.caption("Outlier statistik tidak otomatis merupakan kesalahan data. Validasi konteks bisnis sebelum menghapusnya.")
        else: st.info("Kolom tenure, MonthlyCharges, atau TotalCharges tidak ditemukan.")

# -----------------------------------------------------------------------------
# Preprocessing & PCA
# -----------------------------------------------------------------------------
elif page == "Preprocessing & PCA":
    section("FEATURE ENGINEERING", "Preprocessing & dimensionality reduction", "Eksplorasi encoding, standardisasi, dan PCA dengan target variansi yang dapat diatur.")
    work=df.drop(columns=[c for c in ["customerID","Churn"] if c in df.columns]).copy()
    if "TotalCharges" in work.columns:
        work["TotalCharges"]=pd.to_numeric(work["TotalCharges"],errors="coerce")
    for c in work.select_dtypes(include="object").columns:
        work[c]=work[c].fillna(work[c].mode().iloc[0] if not work[c].mode().empty else "Unknown")
    for c in work.select_dtypes(include=np.number).columns:
        work[c]=work[c].fillna(work[c].median())
    encoded=pd.get_dummies(work,drop_first=False,dtype=int)
    encoded=encoded.replace([np.inf,-np.inf],np.nan).fillna(0)
    if encoded.shape[1]>=2 and len(encoded)>=3:
        scaled=StandardScaler().fit_transform(encoded)
        threshold=st.slider("Target variansi kumulatif",.70,.99,.90,.01,format="%.0f%%")
        full=PCA().fit(scaled)
        cumulative=np.cumsum(full.explained_variance_ratio_)
        ncomp=int(np.argmax(cumulative>=threshold)+1)
        reduced=PCA(n_components=threshold).fit_transform(scaled)
        a,b,c,d=st.columns(4)
        with a: metric_card("FITUR SETELAH ENCODING",f"{encoded.shape[1]}","Sebelum PCA")
        with b: metric_card("KOMPONEN UTAMA",f"{reduced.shape[1]}","Setelah PCA")
        with c: metric_card("REDUKSI DIMENSI",f"{(1-reduced.shape[1]/encoded.shape[1])*100:.1f}%","Pengurangan jumlah fitur")
        with d: metric_card("VARIANSI DIPERTAHANKAN",f"{cumulative[ncomp-1]:.1%}","Target tercapai")
        fig=go.Figure()
        fig.add_trace(go.Bar(x=list(range(1,len(cumulative)+1)),y=full.explained_variance_ratio_*100,name="Variansi per PC",marker_color="#19b7b0"))
        fig.add_trace(go.Scatter(x=list(range(1,len(cumulative)+1)),y=cumulative*100,name="Kumulatif",line=dict(color="#6957e8",width=3),yaxis="y2"))
        fig.add_hline(y=threshold*100,line_dash="dash",line_color="#e39a3d",yref="y2")
        fig.update_layout(title="Explained variance PCA",xaxis_title="Principal component",yaxis=dict(title="Variansi per komponen (%)"),yaxis2=dict(title="Kumulatif (%)",overlaying="y",side="right",range=[0,105]))
        show_chart(fig,390)
        st.markdown("**Ringkasan dimensi**")
        st.dataframe(pd.DataFrame({"Tahap":["Fitur setelah one-hot encoding","Komponen setelah PCA","Reduksi dimensi (%)","Variansi dipertahankan (%)"],"Nilai":[encoded.shape[1],reduced.shape[1],round((1-reduced.shape[1]/encoded.shape[1])*100,2),round(cumulative[ncomp-1]*100,2)]}),hide_index=True,use_container_width=True)
        if reduced.shape[1]>=2 and "Churn" in df.columns:
            plot=pd.DataFrame({"PC1":reduced[:,0],"PC2":reduced[:,1],"Churn":df["Churn"].astype(str).values})
            fig=px.scatter(plot,x="PC1",y="PC2",color="Churn",opacity=.55,color_discrete_map={"No":"#19b7b0","Yes":"#6957e8"},title="Proyeksi pelanggan pada PC1 dan PC2")
            show_chart(fig,430)
        st.caption("CustomerID dan Churn tidak digunakan untuk membentuk komponen. Label Churn hanya dipakai untuk pewarnaan visualisasi.")
    else: st.warning("Data tidak memiliki cukup fitur numerik/kategorikal untuk PCA.")

# -----------------------------------------------------------------------------
# Model Lab
# -----------------------------------------------------------------------------
elif page == "Model Lab":
    section("MODEL DEVELOPMENT", "Model Lab", "Perbandingan Random Forest Classifier dengan Logistic Regression yang dioptimasi Gradient Descent.")
    if st.button("Train / refresh model", type="primary") or "model_result" not in st.session_state:
        try:
            st.session_state["model_result"]=train_models(csv_bytes)
        except Exception as e:
            st.error(f"Model gagal dilatih: {e}")
            st.stop()
    result=st.session_state["model_result"]
    metrics_df=pd.DataFrame([result["rf_metrics"],result["gd_metrics"]],index=["Random Forest","Logistic Regression (GD)"]).T
    best=metrics_df.loc["F1-Score"].idxmax()
    a,b,c=st.columns(3)
    with a: metric_card("MODEL TERBAIK (F1)",best,"Berdasarkan data uji")
    with b: metric_card("DATA TRAIN",f"{len(result['X_train']):,}","80% dari data")
    with c: metric_card("DATA TEST",f"{len(result['X_test']):,}","20% dari data")
    st.markdown("**Perbandingan metrik evaluasi**")
    st.dataframe(metrics_df.style.format("{:.3f}"),use_container_width=True)
    fig=px.bar(metrics_df.reset_index(names="Metrik").melt(id_vars="Metrik",var_name="Model",value_name="Skor"),x="Metrik",y="Skor",color="Model",barmode="group",color_discrete_sequence=["#6957e8","#19b7b0"],range_y=[0,1])
    show_chart(fig,360)
    l,r=st.columns(2)
    for col,model_name,pred in [(l,"Random Forest",result["rf_pred"]),(r,"Logistic Regression (GD)",result["gd_pred"])]:
        with col:
            st.markdown(f"**Confusion Matrix — {model_name}**")
            cm=confusion_matrix(result["y_test"],pred,labels=[0,1])
            fig=px.imshow(cm,text_auto=True,x=["Prediksi No","Prediksi Yes"],y=["Aktual No","Aktual Yes"],color_continuous_scale="Purples",aspect="auto")
            show_chart(fig,290)
    st.markdown("**Konvergensi Gradient Descent**")
    loss=pd.DataFrame({"Iterasi":np.arange(1,len(result["loss_history"])+1),"Log Loss":result["loss_history"]})
    fig=px.line(loss,x="Iterasi",y="Log Loss",color_discrete_sequence=["#6957e8"])
    show_chart(fig,300)
    st.caption("Split menggunakan test_size=0.20, random_state=42, dan stratify=y. Preprocessing di-fit hanya pada data training untuk mengurangi risiko data leakage.")

# -----------------------------------------------------------------------------
# Single prediction
# -----------------------------------------------------------------------------
elif page == "Single Prediction":
    section("PREDICTIVE APPLICATION", "Prediksi satu pelanggan", "Isi profil pelanggan untuk memperkirakan probabilitas churn.")
    try:
        result=st.session_state.get("model_result") or train_models(csv_bytes)
        st.session_state["model_result"]=result
    except Exception as e:
        st.error(f"Model belum dapat digunakan: {e}"); st.stop()
    feature_cols=result["X_train"].columns.tolist()
    sample=result["X_train"].iloc[0]
    with st.form("single_prediction"):
        st.markdown("<div class='panel'>",unsafe_allow_html=True)
        model_choice=st.selectbox("Model prediksi",["Random Forest","Logistic Regression (GD)"],key="single_model")
        values={}
        numeric=[c for c in feature_cols if pd.api.types.is_numeric_dtype(result["X_train"][c])]
        categorical=[c for c in feature_cols if c not in numeric]
        st.markdown("**Profil pelanggan**")
        c1,c2=st.columns(2)
        for i,col in enumerate(numeric):
            with (c1 if i%2==0 else c2):
                default=float(sample[col]) if pd.notna(sample[col]) else 0.0
                values[col]=st.number_input(col,min_value=0.0,value=max(0.0,default),step=1.0,key=f"single_{col}")
        st.markdown("**Layanan & kontrak**")
        c1,c2=st.columns(2)
        for i,col in enumerate(categorical):
            opts=sorted(result["X_train"][col].dropna().astype(str).unique().tolist())
            if not opts: opts=["Unknown"]
            default=str(sample[col]) if pd.notna(sample[col]) else opts[0]
            with (c1 if i%2==0 else c2):
                values[col]=st.selectbox(col,opts,index=opts.index(default) if default in opts else 0,key=f"single_{col}")
        st.markdown("</div>",unsafe_allow_html=True)
        submitted=st.form_submit_button("Analisis risiko churn",type="primary",use_container_width=True)
    if submitted:
        row=pd.DataFrame([values],columns=feature_cols)
        rf_prob=float(result["rf"].predict_proba(row)[0,1])
        gd_x=result["gd_preprocessor"].transform(row)
        gd_prob=float(result["gd"].predict_proba(gd_x)[0,1])
        prob=rf_prob if model_choice=="Random Forest" else gd_prob
        st.markdown("---")
        a,b=st.columns([.8,1.2])
        with a:
            metric_card("PROBABILITAS CHURN",f"{prob:.1%}",model_choice)
        with b:
            if prob>=.5: st.error("RISIKO TINGGI — Model memperkirakan pelanggan berpotensi churn.")
            else: st.success("RISIKO LEBIH RENDAH — Model memperkirakan pelanggan cenderung bertahan.")
            st.progress(prob)
        st.caption("Hasil merupakan estimasi model, bukan kepastian perilaku pelanggan. Ambang klasifikasi default: 50%.")

# -----------------------------------------------------------------------------
# Batch prediction
# -----------------------------------------------------------------------------
elif page == "Batch Prediction":
    section("BATCH SCORING", "Prediksi massal pelanggan", "Upload CSV berisi fitur pelanggan. Kolom Churn dan customerID boleh disertakan; keduanya tidak digunakan sebagai input prediksi.")
    try:
        result=st.session_state.get("model_result") or train_models(csv_bytes)
        st.session_state["model_result"]=result
    except Exception as e:
        st.error(f"Model belum dapat digunakan: {e}"); st.stop()
    model_choice=st.selectbox("Model",["Random Forest","Logistic Regression (GD)"])
    batch=st.file_uploader("Upload file pelanggan (.csv)",type=["csv"],key="batch_csv")
    if batch:
        try:
            incoming=clean_data(pd.read_csv(batch))
            required=result["X_train"].columns.tolist()
            missing=[c for c in required if c not in incoming.columns]
            if missing:
                st.error("Kolom berikut belum ada pada file: "+", ".join(missing))
            else:
                Xb=incoming[required].copy()
                if model_choice=="Random Forest":
                    probs=result["rf"].predict_proba(Xb)[:,1]
                else:
                    probs=result["gd"].predict_proba(result["gd_preprocessor"].transform(Xb))[:,1]
                output=incoming.copy()
                output["Churn_Probability"]=probs
                output["Churn_Prediction"]=np.where(probs>=.5,"Yes","No")
                a,b,c=st.columns(3)
                with a: metric_card("TOTAL DIPREDIKSI",f"{len(output):,}","Baris input")
                with b: metric_card("PREDIKSI CHURN",f"{(output['Churn_Prediction']=='Yes').sum():,}","Estimasi kelas Yes")
                with c: metric_card("RATA-RATA RISIKO",f"{probs.mean():.1%}","Probabilitas churn")
                st.dataframe(output,use_container_width=True,hide_index=True)
                st.download_button("Download hasil prediksi CSV",output.to_csv(index=False).encode("utf-8"),"telco_churn_predictions.csv","text/csv",type="primary")
        except Exception as e: st.error(f"CSV tidak dapat diproses: {e}")
    else:
        st.markdown("<div class='info-strip'>Pastikan format kolom pada file prediksi sama dengan dataset training. Kolom target Churn tidak diperlukan.</div>",unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Conclusion
# -----------------------------------------------------------------------------
elif page == "Insight & Rekomendasi":
    section("BUSINESS TAKEAWAYS", "Insight & rekomendasi", "Rangkuman hasil aktual dataset dan langkah lanjutan yang dapat dipertimbangkan.")
    churn=df["Churn"].astype(str).str.strip().eq("Yes")
    rate=float(churn.mean())
    st.markdown(f"<div class='hero'><div class='eyebrow'>CURRENT DATASET SIGNAL</div><h1>{rate:.1%} pelanggan tercatat churn.</h1><p>Angka ini menggambarkan proporsi label aktual pada dataset yang diunggah. Gunakan analisis segmen dan hasil model untuk memahami kelompok pelanggan yang memerlukan perhatian.</p></div>",unsafe_allow_html=True)
    recs=[
        ("01","Prioritaskan pelanggan berisiko","Gunakan probabilitas model untuk menyusun daftar pelanggan yang perlu ditinjau tim retensi."),
        ("02","Evaluasi metrik kelas churn","Perhatikan precision, recall, F1-score, dan ROC-AUC; jangan hanya mengandalkan accuracy."),
        ("03","Validasi kualitas data","Periksa missing value, distribusi fitur, class imbalance, dan calon outlier sebelum deployment."),
        ("04","Cegah data leakage","Pisahkan data train dan test sebelum fit imputasi, scaling, maupun encoding."),
        ("05","Pantau performa berkala","Evaluasi ulang model saat pola pelanggan, produk, atau kebijakan layanan berubah."),
    ]
    for no,title,desc in recs:
        st.markdown(f"<div class='panel' style='margin-bottom:10px;display:flex;gap:18px;align-items:flex-start'><div style='font-size:22px;font-weight:800;color:#6957e8'>{no}</div><div><b>{title}</b><div class='small-muted'>{desc}</div></div></div>",unsafe_allow_html=True)
    st.caption("Catatan: rekomendasi di atas merupakan arahan analitis umum. Efektivitas tindakan retensi perlu diuji dengan data operasional dan eksperimen bisnis.")

st.markdown("<hr><div style='text-align:center;color:#98a2b3;font-size:11px'>· TELCO CUSTOMER CHURN ANALYTICS · Project UAS</div>",unsafe_allow_html=True)
