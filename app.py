from pathlib import Path
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================
# KONFIGURASI HALAMAN & PATH DATA
# ==============================
st.set_page_config(
    page_title="Dashboard KPI Pendidikan",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
KPI_CSV_PATH = MODEL_DIR / "v_kpi_status.csv"
PRED_CSV_PATH = MODEL_DIR / "prediksi_mahasiswa.csv"
MODEL_PKL_PATH = MODEL_DIR / "model_prediksi_dropout.pkl"

KPI_ACCENT_COLORS = {
    "K1": "#B42336",
    "K2": "#3B82F6",
    "K3": "#10B981",
    "K4": "#8B5CF6",
    "K5": "#F59E0B",
    "K6": "#94A3B8",
}

RISK_COLORS = {
    "Rendah": "#4F83E3",
    "Sedang": "#F5B45C",
    "Tinggi": "#E66B8A",
}

CLASS_COLORS = {
    "Bukan dropout": "#4F83E3",
    "Dropout": "#E66B8A",
}


# ==============================
# DATA LOADERS (100% DARI COLAB)
# ==============================
@st.cache_data(ttl=60)
def load_kpi_data() -> pd.DataFrame:
    """Load KPI status summary exported from Google Colab."""
    if not KPI_CSV_PATH.exists():
        raise FileNotFoundError(f"File KPI tidak ditemukan: {KPI_CSV_PATH}")
    df = pd.read_csv(KPI_CSV_PATH)
    df["kode"] = df["kode"].astype(str).str.strip()
    df["kpi"] = df["kpi"].astype(str).str.strip()
    df["arah"] = df["arah"].astype(str).str.strip()
    df["status"] = df["status"].astype(str).str.strip()
    df["aktual"] = pd.to_numeric(df["aktual"], errors="coerce")
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    return df


@st.cache_data(ttl=60)
def load_prediction_data() -> pd.DataFrame:
    """Load student dropout predictions exported from Google Colab."""
    if not PRED_CSV_PATH.exists():
        raise FileNotFoundError(f"File prediksi tidak ditemukan: {PRED_CSV_PATH}")
    df = pd.read_csv(PRED_CSV_PATH)
    df["prob_dropout"] = pd.to_numeric(df["prob_dropout"], errors="coerce")
    df["level_risiko"] = df["level_risiko"].astype(str).str.strip()
    df["kelas_prediksi"] = df["kelas_prediksi"].astype(str).str.strip()
    return df


@st.cache_data(ttl=60)
def load_optional_cohort_data() -> pd.DataFrame | None:
    """Detect optional cohort CSV exported from Colab containing tahun_masuk."""
    excluded = {KPI_CSV_PATH.name, PRED_CSV_PATH.name}
    for folder in (MODEL_DIR, BASE_DIR):
        for csv_path in sorted(folder.glob("*.csv")):
            if csv_path.name in excluded:
                continue
            try:
                sample = pd.read_csv(csv_path, nrows=5)
            except Exception:
                continue
            cols = {c.lower() for c in sample.columns}
            if "tahun_masuk" in cols or "angkatan" in cols:
                return pd.read_csv(csv_path)
    return None


@st.cache_resource
def load_model_bundle() -> dict | None:
    """Load trained dropout prediction pipeline and feature medians."""
    if not MODEL_PKL_PATH.exists():
        return None
    bundle = joblib.load(MODEL_PKL_PATH)
    pipe = bundle["model"]
    pre = pipe.named_steps["pre"]
    num_imp = pre.named_transformers_["num"].named_steps["imp"]
    kat_imp = pre.named_transformers_["kat"].named_steps["imp"]
    kat_oh = pre.named_transformers_["kat"].named_steps["oh"]

    defaults = dict(zip(bundle["fitur_numerik"], [float(v) for v in num_imp.statistics_]))
    for col, val in zip(bundle["fitur_kategorik"], kat_imp.statistics_):
        defaults[col] = str(val)

    bundle["defaults"] = defaults
    bundle["kelas_options"] = [str(x) for x in kat_oh.categories_[0]]
    return bundle


# ==============================
# HELPER FORMATTING & HTML
# ==============================
def render_html(html: str) -> None:
    """Render HTML cleanly without Markdown 4-space code block parsing."""
    cleaned = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def fmt_num(val: float, decimals: int = 2) -> str:
    """Format number using Indonesian comma decimal separator."""
    return f"{val:,.{decimals}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_int(val: int) -> str:
    """Format integer with Indonesian thousand separator."""
    return f"{val:,}".replace(",", ".")


def fmt_target(target_val: float, arah: str, is_percent: bool) -> str:
    """Format KPI target label with Unicode comparison sign."""
    sign = "≥" if arah == ">=" else "≤"
    suffix = "%" if is_percent else ""
    target_str = f"{int(target_val)}" if float(target_val).is_integer() else fmt_num(target_val, 2)
    return f"Target {sign} {target_str}{suffix}"


def is_percent_kpi(kode: str) -> bool:
    """Return True if KPI code represents a percentage metric."""
    return kode != "K4"


def normalize_kpi_title(kode: str, raw_title: str) -> str:
    """Format KPI title consistently for compact cards."""
    titles = {
        "K1": "Tingkat Kelulusan Tepat Waktu",
        "K2": "Angka Putus Studi",
        "K3": "Rasio SKS Lulus",
        "K4": "Rata-rata Nilai",
        "K5": "Mahasiswa dengan UKT Lancar",
        "K6": "Mahasiswa Berisiko Tinggi (prediksi model)",
    }
    return titles.get(kode, raw_title)


def build_recommendations(kpi_df: pd.DataFrame, pred_df: pd.DataFrame) -> list[str]:
    """Generate 3 actionable recommendations directly from Colab KPI & prediction data."""
    by_code = kpi_df.set_index("kode").to_dict("index")
    recs: list[str] = []

    if "K2" in by_code and "tidak" in by_code["K2"]["status"].lower():
        k2 = by_code["K2"]
        recs.append(
            f"Putus studi {fmt_num(k2['aktual'])}% di atas target "
            f"{int(k2['target']) if float(k2['target']).is_integer() else fmt_num(k2['target'])}%, "
            "perlu peningkatan pendampingan mahasiswa semester awal."
        )

    total_mhs = len(pred_df)
    tinggi_count = int((pred_df["level_risiko"] == "Tinggi").sum())
    tinggi_pct = (tinggi_count / total_mhs * 100.0) if total_mhs else 0.0
    recs.append(
        f"{fmt_num(tinggi_pct)}% ({fmt_int(tinggi_count)} mahasiswa) berisiko tinggi menurut model, "
        "perlu intervensi lebih lanjut."
    )

    if "K3" in by_code and "tidak" in by_code["K3"]["status"].lower():
        k3 = by_code["K3"]
        k1 = by_code.get("K1")
        if k1 and "tidak" in k1["status"].lower():
            recs.append(
                f"Kelulusan ({fmt_num(k1['aktual'])}%) dan rasio SKS lulus ({fmt_num(k3['aktual'])}%) "
                "di bawah target, fokus pada bimbingan akademik."
            )
        else:
            recs.append(
                f"Rasio SKS lulus {fmt_num(k3['aktual'])}% di bawah target "
                f"{int(k3['target'])}%, fokus pada pendampingan nilai dan SKS."
            )
    else:
        recs.append("Pertahankan kinerja akademik serta kelancaran pembayaran UKT mahasiswa.")

    return recs[:3]


def compute_cohort_rates(cohort_df: pd.DataFrame) -> pd.DataFrame | None:
    """Compute per-cohort graduation & dropout rates if a cohort dataset is present."""
    cols_lower = {c.lower(): c for c in cohort_df.columns}
    year_col = cols_lower.get("tahun_masuk") or cols_lower.get("angkatan")
    status_col = cols_lower.get("status") or cols_lower.get("target") or cols_lower.get("kelas")
    if not year_col or not status_col:
        return None

    tmp = cohort_df[[year_col, status_col]].dropna().copy()
    tmp[status_col] = tmp[status_col].astype(str).str.lower().str.strip()
    grouped = tmp.groupby(year_col)[status_col].agg(
        Lulus=lambda s: (s.isin({"graduate", "lulus", "1"})).mean() * 100.0,
        Putus_Studi=lambda s: (s.isin({"dropout", "putus studi", "drop out"})).mean() * 100.0,
    ).reset_index()
    grouped = grouped.rename(columns={year_col: "Angkatan", "Putus_Studi": "Putus Studi"})
    return grouped.sort_values("Angkatan")


# ==============================
# GLOBAL CSS (RAPI, PENUH & NO SCROLL)
# ==============================
def inject_css() -> None:
    """Inject clean dashboard theme matching the reference image."""
    render_html(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            html, body, .stApp, [data-testid="stAppViewContainer"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                background-color: #F4F5F8 !important;
                color: #17243B !important;
            }

            @media (min-height: 700px) {
                html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
                    height: 100vh !important;
                    max-height: 100vh !important;
                    overflow: hidden !important;
                }
            }

            header[data-testid="stHeader"] {
                background: transparent !important;
            }

            [data-testid="stToolbar"],
            [data-testid="stDecoration"],
            #MainMenu,
            footer {
                display: none !important;
            }

            [data-testid="stMainBlockContainer"],
            .block-container {
                padding: 0.9rem 1.5rem 0.65rem 1.5rem !important;
                max-width: 100% !important;
            }

            [data-testid="stVerticalBlock"] {
                gap: 0.85rem !important;
            }

            [data-testid="stHorizontalBlock"] {
                gap: 0.85rem !important;
            }

            /* SIDEBAR */
            [data-testid="stSidebar"][aria-expanded="true"] {
                background-color: #FFFFFF !important;
                border-right: 1px solid #EAECF0 !important;
                width: 212px !important;
                min-width: 212px !important;
                max-width: 212px !important;
            }

            [data-testid="stSidebarContent"] {
                padding: 0.9rem 0.85rem 0.85rem 0.85rem !important;
            }

            [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
                gap: 0.35rem !important;
            }

            [data-testid="stSidebar"] button {
                border-radius: 10px !important;
                padding: 0.52rem 0.85rem !important;
                font-size: 13.5px !important;
                justify-content: flex-start !important;
                min-height: 39px !important;
                box-shadow: none !important;
                transition: all 0.15s ease !important;
            }

            [data-testid="stSidebar"] button[kind="primary"] {
                background-color: #991B2D !important;
                color: #FFFFFF !important;
                border: 1px solid #991B2D !important;
                font-weight: 600 !important;
            }

            [data-testid="stSidebar"] button[kind="secondary"] {
                background-color: transparent !important;
                color: #475467 !important;
                border: 1px solid transparent !important;
                font-weight: 500 !important;
            }

            [data-testid="stSidebar"] button[kind="secondary"]:hover {
                background-color: #F2F4F7 !important;
                color: #1E293B !important;
            }

            [data-testid="stSidebar"] button p {
                font-size: 13.5px !important;
                margin: 0 !important;
            }

            .brand-box {
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                padding: 2px 0 12px 0;
                border-bottom: 1px solid #F2F4F7;
                margin-bottom: 8px;
            }

            .brand-name {
                font-size: 16px;
                font-weight: 700;
                color: #111827;
                line-height: 1.1;
                margin-top: 4px;
            }

            .brand-sub {
                font-size: 12px;
                color: #475467;
                font-weight: 500;
            }

            .sidebar-footer {
                font-size: 11px;
                color: #667085;
                line-height: 1.4;
                padding-top: 10px;
                border-top: 1px solid #F2F4F7;
            }

            /* HEADER */
            .dash-title {
                font-size: clamp(22px, 2.7vh, 27px);
                font-weight: 700;
                color: #111827;
                line-height: 1.15;
                letter-spacing: -0.02em;
                margin: 0;
            }

            .dash-subtitle {
                font-size: clamp(12px, 1.4vh, 13.5px);
                color: #667085;
                margin-top: 3px;
                line-height: 1.25;
            }

            div[data-testid="stSelectbox"] > div > div {
                background-color: #FFFFFF !important;
                border: 1px solid #E4E7EC !important;
                border-radius: 10px !important;
                min-height: 38px !important;
                box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04) !important;
            }
            div[data-testid="stSelectbox"] label {
                font-size: 11px !important;
                color: #667085 !important;
                margin-bottom: 2px !important;
                line-height: 1.1 !important;
            }

            /* 6 KPI CARDS GRID */
            .kpi-grid {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 11px;
                width: 100%;
                margin-bottom: 10px;
            }

            .kpi-card {
                background: #FFFFFF;
                border: 1px solid #E4E7EC;
                border-radius: 12px;
                padding: 13px 17px;
                min-height: clamp(92px, 12vh, 110px);
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                gap: 8px;
                box-shadow: 0 1px 3px rgba(16, 24, 40, 0.04);
                box-sizing: border-box;
            }

            .kpi-title {
                font-size: 13.5px;
                font-weight: 600;
                color: #1E293B;
                line-height: 1.25;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }

            .kpi-bottom {
                display: flex;
                align-items: flex-end;
                justify-content: space-between;
                gap: 8px;
            }

            .kpi-value {
                font-size: clamp(23px, 3vh, 28px);
                font-weight: 700;
                color: #0F172A;
                line-height: 1.05;
                letter-spacing: -0.02em;
            }

            .kpi-target {
                font-size: 12px;
                color: #667085;
                margin-top: 4px;
                line-height: 1.15;
            }

            .status-pill {
                display: inline-flex;
                align-items: center;
                gap: 5px;
                padding: 4px 10px;
                border-radius: 999px;
                font-size: 11.5px;
                font-weight: 600;
                white-space: nowrap;
                line-height: 1.15;
                flex-shrink: 0;
            }

            .pill-ok {
                background-color: #E6F6EC;
                color: #16804A;
            }

            .pill-bad {
                background-color: #FCE8EB;
                color: #B42336;
            }

            .pill-icon {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 14px;
                height: 14px;
                border-radius: 50%;
                font-size: 9px;
                color: #FFFFFF;
                font-weight: 700;
                flex-shrink: 0;
            }

            .pill-ok .pill-icon {
                background-color: #16804A;
            }

            .pill-bad .pill-icon {
                background-color: #B42336;
            }

            /* PLOTLY CHART SEBAGAI KARTU PUTIH BERSIH (PADDING DI DALAM SVG AGAR TIDAK MELUBER) */
            [data-testid="stPlotlyChart"] {
                background-color: #FFFFFF !important;
                border: 1px solid #E4E7EC !important;
                border-radius: 12px !important;
                padding: 0 !important;
                overflow: hidden !important;
                box-shadow: 0 1px 3px rgba(16, 24, 40, 0.04) !important;
                box-sizing: border-box !important;
            }

            .white-panel {
                background-color: #FFFFFF;
                border: 1px solid #E4E7EC;
                border-radius: 12px;
                padding: 14px 16px;
                box-shadow: 0 1px 3px rgba(16, 24, 40, 0.04);
            }

            .card-title {
                font-size: 15px;
                font-weight: 700;
                color: #111827;
                line-height: 1.3;
                margin-bottom: 8px;
            }

            /* BOTTOM UNIFIED CARD */
            .bottom-grid-card {
                background: #FFFFFF;
                border: 1px solid #E4E7EC;
                border-radius: 12px;
                padding: 15px 22px;
                min-height: clamp(114px, 15vh, 134px);
                display: grid;
                grid-template-columns: 2.25fr 1fr;
                gap: 20px;
                box-shadow: 0 1px 3px rgba(16, 24, 40, 0.04);
                box-sizing: border-box;
            }

            .bottom-left {
                display: flex;
                flex-direction: column;
                justify-content: center;
                min-width: 0;
            }

            .bottom-right {
                border-left: 1px solid #EAECF0;
                padding-left: 22px;
                display: flex;
                flex-direction: column;
                justify-content: center;
            }

            .bottom-heading {
                display: flex;
                align-items: center;
                gap: 7px;
                font-size: 15px;
                font-weight: 700;
                color: #111827;
                margin-bottom: 8px;
            }

            .rec-item {
                display: flex;
                align-items: center;
                gap: 9px;
                font-size: 13px;
                color: #344054;
                line-height: 1.4;
                margin-bottom: 6px;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }

            .rec-item:last-child {
                margin-bottom: 0;
            }

            .rec-badge {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 18px;
                height: 18px;
                border-radius: 50%;
                background-color: #FCE8EB;
                color: #B42336;
                font-size: 10px;
                font-weight: 700;
                flex-shrink: 0;
            }

            .risk-big-val {
                font-size: clamp(22px, 2.9vh, 28px);
                font-weight: 700;
                color: #0F172A;
                line-height: 1.05;
                margin-bottom: 4px;
            }

            .risk-sub {
                font-size: 12px;
                color: #667085;
                line-height: 1.35;
            }

            .stTabs [data-baseweb="tab-list"] {
                gap: 8px;
                margin-bottom: 4px;
            }
            .stTabs [data-baseweb="tab"] {
                padding: 6px 14px;
                font-size: 13px;
                font-weight: 600;
            }
        </style>
        """
    )


# ==============================
# SIDEBAR
# ==============================
def render_sidebar() -> str:
    """Render white Telkom University sidebar with pill navigation."""
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Beranda"

    nav_items = [
        ("Beranda", ":material/home:"),
        ("Analisis KPI", ":material/bar_chart:"),
        ("Prediksi Dropout", ":material/auto_fix_high:"),
        ("Tentang", ":material/info:"),
    ]

    with st.sidebar:
        render_html(
            """
            <div class="brand-box">
                <svg width="36" height="38" viewBox="0 0 64 68" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M10 10C10 6 14 4 20 6L32 10L44 6C50 4 54 6 54 10V26C54 44 43 56 32 62C21 56 10 44 10 26V10Z" fill="#D1D5DB"/>
                    <path d="M14 12C14 9 17 8 22 9.5L32 13L42 9.5C47 8 50 9 50 12V24C50 38 41 48 32 54C23 48 14 38 14 24V12Z" fill="#991B2D"/>
                    <path d="M20 20C20 17 24 16 32 20C40 16 44 17 44 20V31C44 37 39 42 32 45C25 42 20 37 20 31V20Z" fill="#FFFFFF"/>
                    <path d="M32 20V45" stroke="#991B2D" stroke-width="2.5"/>
                    <path d="M23 11L32 15L41 11" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>
                </svg>
                <div class="brand-name">Telkom</div>
                <div class="brand-sub">University</div>
            </div>
            """
        )

        for label, icon in nav_items:
            btn_type = "primary" if st.session_state.active_page == label else "secondary"
            if st.button(label, key=f"nav_{label}", icon=icon, type=btn_type, use_container_width=True):
                st.session_state.active_page = label
                st.rerun()

        render_html('<div style="height: 22vh;"></div>')
        render_html(
            """
            <div class="sidebar-footer">
                <b>Dashboard KPI Pendidikan</b><br/>
                Telkom University
            </div>
            """
        )

    return st.session_state.active_page


# ==============================
# HALAMAN: BERANDA
# ==============================
def render_beranda(kpi_df: pd.DataFrame, pred_df: pd.DataFrame, cohort_df: pd.DataFrame | None) -> None:
    """Render clean, full-width single-screen dashboard matching the reference layout."""
    cohort_rates = compute_cohort_rates(cohort_df) if cohort_df is not None else None

    col_head, col_filter = st.columns([4.6, 1.35])
    with col_head:
        render_html(
            """
            <div class="dash-title">Dashboard KPI Pendidikan</div>
            <div class="dash-subtitle">Monitoring dan Prediksi Risiko Dropout Mahasiswa</div>
            """
        )

    with col_filter:
        if cohort_rates is not None and not cohort_rates.empty:
            years = ["Semua"] + [str(y) for y in cohort_rates["Angkatan"].tolist()]
            selected_year = st.selectbox("Tahun Angkatan", years, index=0, key="filter_angkatan")
            selected_risk = "Semua Risiko"
        else:
            selected_year = "Semua"
            selected_risk = st.selectbox(
                "Filter Risiko (Colab)",
                ["Semua Risiko", "Rendah", "Sedang", "Tinggi"],
                index=0,
                key="filter_risiko_beranda",
            )

    # 6 KPI CARDS DALAM 1 GRID (CLEAN HTML TANPA INDENTASI)
    cards_html = []
    for item in kpi_df.to_dict("records")[:6]:
        kode = item["kode"]
        pct = is_percent_kpi(kode)
        val_text = f"{fmt_num(item['aktual'])}{'%' if pct else ''}"
        target_text = fmt_target(item["target"], item["arah"], pct)
        achieved = item["status"].lower() == "tercapai"
        pill_cls = "pill-ok" if achieved else "pill-bad"
        pill_icon = "✓" if achieved else "✕"
        status_label = "Tercapai" if achieved else "Tidak Tercapai"
        accent = KPI_ACCENT_COLORS.get(kode, "#991B2D")
        title = normalize_kpi_title(kode, item["kpi"])

        cards_html.append(
            f'<div class="kpi-card" style="border-left: 4px solid {accent};">'
            f'<div class="kpi-title">{kode}. {title}</div>'
            f'<div class="kpi-bottom">'
            f'<div><div class="kpi-value">{val_text}</div><div class="kpi-target">{target_text}</div></div>'
            f'<span class="status-pill {pill_cls}"><span class="pill-icon">{pill_icon}</span>{status_label}</span>'
            f'</div></div>'
        )

    render_html(f'<div class="kpi-grid">{"".join(cards_html)}</div>')

    # BARIS GRAFIK TENGAH
    col_chart, col_donut = st.columns([1.65, 1.0])

    with col_chart:
        if cohort_rates is not None and not cohort_rates.empty:
            chart_title = "<b>Kelulusan vs Putus Studi per Angkatan</b>"
            plot_df = cohort_rates.copy()
            if selected_year != "Semua":
                plot_df = plot_df[plot_df["Angkatan"].astype(str) == selected_year]

            fig_left = go.Figure()
            fig_left.add_trace(
                go.Scatter(
                    x=plot_df["Angkatan"].astype(str),
                    y=plot_df["Lulus"],
                    mode="lines+markers",
                    name="Lulus",
                    line=dict(color="#4F83E3", width=2.4),
                    marker=dict(size=7, color="#4F83E3"),
                    hovertemplate="Angkatan %{x}<br>Lulus: %{y:.2f}%<extra></extra>",
                )
            )
            fig_left.add_trace(
                go.Scatter(
                    x=plot_df["Angkatan"].astype(str),
                    y=plot_df["Putus Studi"],
                    mode="lines+markers",
                    name="Putus Studi",
                    line=dict(color="#E66B8A", width=2.4),
                    marker=dict(size=7, color="#E66B8A"),
                    hovertemplate="Angkatan %{x}<br>Putus Studi: %{y:.2f}%<extra></extra>",
                )
            )
            y_range = [0, 85]
        else:
            chart_title = "<b>Aktual vs Target KPI Akademik (%)</b>"
            pct_kpis = kpi_df[kpi_df["kode"] != "K4"].copy()
            short_names = {
                "K1": "K1 Kelulusan",
                "K2": "K2 Putus Studi",
                "K3": "K3 Rasio SKS",
                "K5": "K5 UKT Lancar",
                "K6": "K6 Risiko",
            }
            pct_kpis["label"] = pct_kpis["kode"].map(short_names).fillna(pct_kpis["kode"])

            fig_left = go.Figure()
            fig_left.add_trace(
                go.Scatter(
                    x=pct_kpis["label"],
                    y=pct_kpis["aktual"],
                    mode="lines+markers",
                    name="Aktual (Colab)",
                    line=dict(color="#4F83E3", width=2.6),
                    marker=dict(size=8, color="#4F83E3"),
                    hovertemplate="%{x}<br>Aktual: %{y:.2f}%<extra></extra>",
                )
            )
            fig_left.add_trace(
                go.Scatter(
                    x=pct_kpis["label"],
                    y=pct_kpis["target"],
                    mode="lines+markers",
                    name="Target",
                    line=dict(color="#E66B8A", width=2.2, dash="dash"),
                    marker=dict(size=7, color="#E66B8A"),
                    hovertemplate="%{x}<br>Target: %{y:.2f}%<extra></extra>",
                )
            )
            y_range = [0, 102]

        fig_left.update_layout(
            title=dict(text=chart_title, x=0.03, y=0.94, font=dict(size=14.5, color="#111827")),
            height=252,
            margin=dict(l=42, r=24, t=48, b=32),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font=dict(family="Inter, sans-serif", size=11.5, color="#475467"),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=0.98,
                font=dict(size=11.5),
            ),
            xaxis=dict(showgrid=True, gridcolor="#F2F4F7", linecolor="#EAECF0"),
            yaxis=dict(range=y_range, showgrid=True, gridcolor="#EEF0F4", zeroline=False),
        )
        st.plotly_chart(fig_left, width="stretch", config={"displayModeBar": False})

    with col_donut:
        filtered_pred = pred_df if selected_risk == "Semua Risiko" else pred_df[pred_df["level_risiko"] == selected_risk]

        if selected_risk == "Semua Risiko":
            donut_title = "<b>Distribusi Risiko Mahasiswa</b>"
            order = ["Rendah", "Sedang", "Tinggi"]
            counts = filtered_pred["level_risiko"].value_counts().reindex(order, fill_value=0)
            labels = counts.index.tolist()
            values = counts.values.tolist()
            colors = [RISK_COLORS[k] for k in labels]
        else:
            donut_title = f"<b>Klasifikasi Risiko {selected_risk}</b>"
            order = ["Bukan dropout", "Dropout"]
            counts = filtered_pred["kelas_prediksi"].value_counts().reindex(order, fill_value=0)
            labels = counts.index.tolist()
            values = counts.values.tolist()
            colors = [CLASS_COLORS[k] for k in labels]

        fig_donut = go.Figure(
            go.Pie(
                labels=labels,
                values=values,
                hole=0.56,
                sort=False,
                direction="clockwise",
                domain=dict(x=[0.03, 0.68], y=[0.04, 0.94]),
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent",
                textposition="inside",
                textfont=dict(size=11.5, color="#111827"),
                hovertemplate="%{label}: %{value:,} mahasiswa (%{percent})<extra></extra>",
            )
        )
        fig_donut.update_layout(
            title=dict(text=donut_title, x=0.04, y=0.94, font=dict(size=14.5, color="#111827")),
            height=252,
            margin=dict(l=14, r=18, t=48, b=16),
            paper_bgcolor="#FFFFFF",
            font=dict(family="Inter, sans-serif", size=11.5, color="#344054"),
            legend=dict(
                orientation="v",
                yanchor="middle",
                y=0.5,
                xanchor="left",
                x=0.73,
                font=dict(size=12),
            ),
        )
        st.plotly_chart(fig_donut, width="stretch", config={"displayModeBar": False})

    # BARIS BAWAH: REKOMENDASI & PREDIKSI RISIKO DROPOUT
    recs = build_recommendations(kpi_df, pred_df)
    total_all = len(pred_df)
    if selected_risk == "Semua Risiko":
        risk_count = int((pred_df["level_risiko"] == "Tinggi").sum())
        risk_pct = (risk_count / total_all * 100.0) if total_all else 0.0
        risk_desc = f"Mahasiswa berpotensi dropout tinggi ({fmt_int(risk_count)} / {fmt_int(total_all)} mhs)."
    else:
        risk_count = len(filtered_pred)
        risk_pct = (risk_count / total_all * 100.0) if total_all else 0.0
        avg_prob = filtered_pred["prob_dropout"].mean() * 100.0 if risk_count else 0.0
        risk_desc = f"Proporsi risiko {selected_risk.lower()} ({fmt_int(risk_count)} mhs • rata-rata prob {fmt_num(avg_prob)}%)."

    rec_html = "".join(
        f'<div class="rec-item"><span class="rec-badge">{i}</span><span>{txt}</span></div>'
        for i, txt in enumerate(recs, start=1)
    )

    render_html(
        f"""
        <div class="bottom-grid-card">
            <div class="bottom-left">
                <div class="bottom-heading">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="#991B2D">
                        <path d="M9 21h6v-1.5H9V21zm3-19C8.14 2 5 5.14 5 9c0 2.38 1.19 4.47 3 5.74V17c0 .55.45 1 1 1h6c.55 0 1-.45 1-1v-2.26c1.81-1.27 3-3.36 3-5.74 0-3.86-3.14-7-7-7z"/>
                    </svg>
                    <span>Rekomendasi Tindak Lanjut</span>
                </div>
                {rec_html}
            </div>
            <div class="bottom-right">
                <div class="bottom-heading" style="margin-bottom:4px;">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#991B2D" stroke-width="2.3">
                        <polyline points="23 6 13.5 15.5 8.5 10.5 1 18"></polyline>
                        <polyline points="17 6 23 6 23 12"></polyline>
                    </svg>
                    <span>Prediksi Risiko Dropout</span>
                </div>
                <div class="risk-big-val">{fmt_num(risk_pct)}%</div>
                <div class="risk-sub">{risk_desc}</div>
            </div>
        </div>
        """
    )


# ==============================
# HALAMAN: ANALISIS KPI
# ==============================
def render_analisis_kpi(kpi_df: pd.DataFrame, pred_df: pd.DataFrame) -> None:
    """Render compact single-screen KPI gap analysis using v_kpi_status.csv."""
    achieved_cnt = int((kpi_df["status"].str.lower() == "tercapai").sum())
    not_achieved_cnt = len(kpi_df) - achieved_cnt

    col_h, col_s = st.columns([4.2, 1.8])
    with col_h:
        render_html(
            """
            <div class="dash-title">Analisis Indikator Kinerja (KPI)</div>
            <div class="dash-subtitle">Evaluasi capaian 6 indikator utama terhadap target institusi (sumber: v_kpi_status.csv)</div>
            """
        )
    with col_s:
        render_html(
            f"""
            <div style="display:flex; justify-content:flex-end; align-items:center; height:48px; gap:8px;">
                <span class="status-pill pill-ok"><span class="pill-icon">✓</span>{achieved_cnt} Tercapai</span>
                <span class="status-pill pill-bad"><span class="pill-icon">✕</span>{not_achieved_cnt} Belum</span>
            </div>
            """
        )

    col_left, col_right = st.columns([1.15, 1.0])

    with col_left:
        pct_df = kpi_df[kpi_df["kode"] != "K4"].copy()
        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                name="Aktual",
                x=pct_df["kode"],
                y=pct_df["aktual"],
                marker_color="#4F83E3",
                text=[f"{fmt_num(v)}%" for v in pct_df["aktual"]],
                textposition="outside",
            )
        )
        fig_bar.add_trace(
            go.Bar(
                name="Target",
                x=pct_df["kode"],
                y=pct_df["target"],
                marker_color="#CBD5E1",
                text=[f"{int(v)}%" for v in pct_df["target"]],
                textposition="outside",
            )
        )
        fig_bar.update_layout(
            title=dict(text="<b>Perbandingan Aktual vs Target (%)</b>", x=0.01, y=0.96, font=dict(size=14.5, color="#111827")),
            barmode="group",
            height=410,
            margin=dict(l=10, r=10, t=48, b=10),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            yaxis=dict(range=[0, 108], gridcolor="#EEF0F4"),
            legend=dict(orientation="h", y=1.08, x=0.99, xanchor="right"),
        )
        st.plotly_chart(fig_bar, width="stretch", config={"displayModeBar": False})

    with col_right:
        render_html('<div class="card-title">Tabel Status & Selisih Target</div>')
        table_df = kpi_df.copy()
        table_df["Gap"] = table_df.apply(
            lambda r: round(r["aktual"] - r["target"], 2)
            if r["arah"] == ">="
            else round(r["target"] - r["aktual"], 2),
            axis=1,
        )
        display_df = pd.DataFrame(
            {
                "Kode": table_df["kode"],
                "Indikator": table_df["kpi"],
                "Aktual": [
                    f"{fmt_num(r['aktual'])}{'%' if is_percent_kpi(r['kode']) else ''}"
                    for _, r in table_df.iterrows()
                ],
                "Target": [
                    fmt_target(r["target"], r["arah"], is_percent_kpi(r["kode"])).replace("Target ", "")
                    for _, r in table_df.iterrows()
                ],
                "Selisih": [f"{'+' if g >= 0 else ''}{fmt_num(g)}" for g in table_df["Gap"]],
                "Status": table_df["status"],
            }
        )
        st.dataframe(display_df, width="stretch", hide_index=True, height=275)

        avg_prob = pred_df["prob_dropout"].mean() * 100.0
        dropout_rate = (pred_df["kelas_prediksi"] == "Dropout").mean() * 100.0
        model_name = pred_df["nama_model"].iloc[0] if not pred_df.empty else "-"
        pred_date = pred_df["tanggal_prediksi"].iloc[0] if not pred_df.empty else "-"
        render_html(
            f"""
            <div style="margin-top:10px; padding:11px 13px; background:#FFFFFF; border-radius:10px; border:1px solid #E4E7EC; font-size:12px; color:#344054;">
                <b>Ringkasan Model Colab ({model_name}):</b> Total <b>{fmt_int(len(pred_df))}</b> mahasiswa
                • Prediksi Dropout <b>{fmt_num(dropout_rate)}%</b>
                • Rata-rata Probabilitas <b>{fmt_num(avg_prob)}%</b>
                • Update: <b>{pred_date}</b>
            </div>
            """
        )


# ==============================
# HALAMAN: PREDIKSI DROPOUT
# ==============================
def render_prediksi_dropout(pred_df: pd.DataFrame, model_bundle: dict | None) -> None:
    """Render Colab prediction explorer and single-student ML simulator."""
    render_html(
        """
        <div class="dash-title">Prediksi Risiko Dropout</div>
        <div class="dash-subtitle">Eksplorasi hasil prediksi Colab (4.424 mahasiswa) dan simulasi model</div>
        """
    )

    tab_data, tab_sim = st.tabs(["Hasil Prediksi Colab (prediksi_mahasiswa.csv)", "Simulasi Prediksi Mahasiswa (.pkl)"])

    with tab_data:
        c_f1, c_f2, c_stat = st.columns([1.1, 1.1, 2.0])
        with c_f1:
            risk_opt = st.selectbox("Level Risiko", ["Semua", "Tinggi", "Sedang", "Rendah"], key="pred_risk_filter")
        with c_f2:
            cls_opt = st.selectbox("Kelas Prediksi", ["Semua", "Dropout", "Bukan dropout"], key="pred_cls_filter")

        df_view = pred_df.copy()
        if risk_opt != "Semua":
            df_view = df_view[df_view["level_risiko"] == risk_opt]
        if cls_opt != "Semua":
            df_view = df_view[df_view["kelas_prediksi"] == cls_opt]

        with c_stat:
            avg_p = df_view["prob_dropout"].mean() * 100.0 if len(df_view) else 0.0
            render_html(
                f"""
                <div style="background:#FFFFFF; border:1px solid #E4E7EC; border-radius:10px; padding:9px 14px; margin-top:16px; font-size:12.5px;">
                    Menampilkan <b>{fmt_int(len(df_view))}</b> dari <b>{fmt_int(len(pred_df))}</b> mahasiswa
                    • Rata-rata Probabilitas Dropout: <b>{fmt_num(avg_p)}%</b>
                </div>
                """
            )

        col_hist, col_tbl = st.columns([1.0, 1.35])
        with col_hist:
            fig_hist = go.Figure(
                go.Histogram(
                    x=df_view["prob_dropout"] * 100.0,
                    nbinsx=20,
                    marker_color="#4F83E3",
                    hovertemplate="Prob %{x:.0f}%: %{y} mhs<extra></extra>",
                )
            )
            fig_hist.update_layout(
                title=dict(text="<b>Distribusi Probabilitas Dropout</b>", x=0.01, y=0.96, font=dict(size=14.5, color="#111827")),
                height=345,
                margin=dict(l=10, r=10, t=44, b=10),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                xaxis=dict(title="Probabilitas Dropout (%)", gridcolor="#F2F4F7"),
                yaxis=dict(title="Jumlah Mahasiswa", gridcolor="#EEF0F4"),
            )
            st.plotly_chart(fig_hist, width="stretch", config={"displayModeBar": False})

        with col_tbl:
            render_html('<div class="card-title">Daftar Prediksi Mahasiswa</div>')
            show_df = df_view[["mahasiswa_id", "prob_dropout", "kelas_prediksi", "level_risiko", "nama_model"]].copy()
            show_df.columns = ["ID Mhs", "Prob Dropout", "Kelas Prediksi", "Risiko", "Model"]
            st.dataframe(show_df, width="stretch", hide_index=True, height=305)

    with tab_sim:
        if model_bundle is None:
            st.warning("File model_prediksi_dropout.pkl tidak ditemukan.")
            return

        c1, c2, c3 = st.columns(3)
        with c1:
            sks_ambil_s1 = st.number_input("SKS Diambil S1", 0, 40, 6)
            sks_lulus_s1 = st.number_input("SKS Lulus S1", 0, 40, 5)
            nilai_s1 = st.number_input("Nilai S1 (0-20)", 0.0, 20.0, 12.67, step=0.1)
            ukt_lancar = st.selectbox("Status UKT", [("Lancar", 1), ("Menunggak", 0)], format_func=lambda x: x[0])[1]
        with c2:
            sks_ambil_s2 = st.number_input("SKS Diambil S2", 0, 40, 6)
            sks_lulus_s2 = st.number_input("SKS Lulus S2", 0, 40, 5)
            nilai_s2 = st.number_input("Nilai S2 (0-20)", 0.0, 20.0, 12.67, step=0.1)
            beasiswa = st.selectbox("Penerima Beasiswa", [("Tidak", 0), ("Ya", 1)], format_func=lambda x: x[0])[1]
        with c3:
            usia_masuk = st.number_input("Usia Masuk", 16, 65, 20)
            tahun_masuk = st.number_input("Tahun Masuk", 2005, 2030, 2021)
            kelas = st.selectbox("Kelas", model_bundle["kelas_options"])
            debitur = st.selectbox("Status Debitur", [("Tidak", 0), ("Ya", 1)], format_func=lambda x: x[0])[1]

        row = dict(model_bundle["defaults"])
        rasio_s1 = (sks_lulus_s1 / sks_ambil_s1) if sks_ambil_s1 > 0 else 0.0
        rasio_s2 = (sks_lulus_s2 / sks_ambil_s2) if sks_ambil_s2 > 0 else 0.0
        total_ambil = sks_ambil_s1 + sks_ambil_s2
        total_lulus = sks_lulus_s1 + sks_lulus_s2
        rasio_total = (total_lulus / total_ambil) if total_ambil > 0 else 0.0

        row.update(
            {
                "sks_diambil_s1": sks_ambil_s1,
                "sks_dievaluasi_s1": sks_ambil_s1,
                "sks_lulus_s1": sks_lulus_s1,
                "nilai_s1": nilai_s1,
                "sks_diambil_s2": sks_ambil_s2,
                "sks_dievaluasi_s2": sks_ambil_s2,
                "sks_lulus_s2": sks_lulus_s2,
                "nilai_s2": nilai_s2,
                "rasio_lulus_s1": rasio_s1,
                "rasio_lulus_s2": rasio_s2,
                "rasio_lulus_total": rasio_total,
                "nilai_rata_rata": (nilai_s1 + nilai_s2) / 2.0,
                "ukt_lancar": ukt_lancar,
                "penerima_beasiswa": beasiswa,
                "usia_masuk": usia_masuk,
                "tahun_masuk": tahun_masuk,
                "kelas": kelas,
                "debitur": debitur,
            }
        )

        input_df = pd.DataFrame([row])[model_bundle["fitur"]]
        prob = float(model_bundle["model"].predict_proba(input_df)[0][1])
        if prob >= model_bundle["risiko_tinggi"]:
            lvl, badge_cls = "Risiko Tinggi", "pill-bad"
        elif prob >= model_bundle["risiko_sedang"]:
            lvl, badge_cls = "Risiko Sedang", "pill-bad"
        else:
            lvl, badge_cls = "Risiko Rendah", "pill-ok"

        pred_label = "Berpotensi Dropout" if prob >= model_bundle["threshold_dropout"] else "Aman / Tidak Dropout"
        render_html(
            f"""
            <div style="margin-top:8px; padding:14px 18px; background:#FFFFFF; border:1px solid #E4E7EC; border-radius:12px; display:flex; align-items:center; justify-content:space-between;">
                <div>
                    <div style="font-size:12px; color:#667085;">Hasil Prediksi ({model_bundle['nama_model']})</div>
                    <div style="font-size:24px; font-weight:700; color:#0F172A;">Probabilitas Dropout: {fmt_num(prob * 100)}%</div>
                </div>
                <div style="display:flex; gap:8px; align-items:center;">
                    <span class="status-pill {badge_cls}">{lvl}</span>
                    <span class="status-pill {'pill-bad' if prob >= model_bundle['threshold_dropout'] else 'pill-ok'}">{pred_label}</span>
                </div>
            </div>
            """
        )


# ==============================
# HALAMAN: TENTANG
# ==============================
def render_tentang(kpi_df: pd.DataFrame, pred_df: pd.DataFrame, model_bundle: dict | None) -> None:
    """Render concise single-screen documentation of connected Colab sources."""
    render_html(
        """
        <div class="dash-title">Tentang Dashboard KPI Pendidikan</div>
        <div class="dash-subtitle">Informasi sumber data Google Colab, definisi KPI, dan konfigurasi model</div>
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        model_csv = pred_df["nama_model"].iloc[0] if not pred_df.empty else "-"
        tgl_csv = pred_df["tanggal_prediksi"].iloc[0] if not pred_df.empty else "-"
        pkl_name = model_bundle["nama_model"] if model_bundle else "-"
        pkl_feat = len(model_bundle["fitur"]) if model_bundle else 0
        render_html(
            f"""
            <div class="white-panel">
                <div class="card-title">Sumber Data Terhubung (Google Colab)</div>
                <div style="font-size:13.5px; color:#344054; line-height:1.75;">
                    <b>1. Status KPI:</b> <code>model/v_kpi_status.csv</code> ({len(kpi_df)} indikator KPI)<br/>
                    <b>2. Prediksi Mahasiswa:</b> <code>model/prediksi_mahasiswa.csv</code> ({fmt_int(len(pred_df))} baris • model <b>{model_csv}</b> • tanggal <b>{tgl_csv}</b>)<br/>
                    <b>3. Model Pipeline:</b> <code>model/model_prediksi_dropout.pkl</code> (<b>{pkl_name}</b> • {pkl_feat} fitur)<br/><br/>
                    Seluruh metrik, distribusi risiko, dan rekomendasi pada dashboard ini dihitung 100% langsung dari file hasil ekspor Google Colab di atas.
                </div>
            </div>
            """
        )

    with col2:
        render_html(
            """
            <div class="white-panel">
                <div class="card-title">Aturan Kategori Risiko & Target KPI</div>
                <div style="font-size:13.5px; color:#344054; line-height:1.75;">
                    <b>Kategori Risiko Prediksi Model:</b><br/>
                    • <span style="color:#4F83E3; font-weight:600;">Rendah</span>: Probabilitas dropout &lt; 30%<br/>
                    • <span style="color:#D97706; font-weight:600;">Sedang</span>: Probabilitas dropout 30% – &lt; 60%<br/>
                    • <span style="color:#B42336; font-weight:600;">Tinggi</span>: Probabilitas dropout ≥ 60%<br/><br/>
                    <b>Target KPI Utama:</b><br/>
                    • Kelulusan ≥ 55% • Putus Studi ≤ 25% • Rasio SKS ≥ 75%<br/>
                    • Rata-rata Nilai ≥ 12 • UKT Lancar ≥ 85% • Risiko Tinggi ≤ 20%
                </div>
            </div>
            """
        )


# ==============================
# ENTRYPOINT
# ==============================
def main() -> None:
    """Application entrypoint."""
    inject_css()
    page = render_sidebar()

    try:
        kpi_df = load_kpi_data()
        pred_df = load_prediction_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    cohort_df = load_optional_cohort_data()
    model_bundle = load_model_bundle()

    if page == "Beranda":
        render_beranda(kpi_df, pred_df, cohort_df)
    elif page == "Analisis KPI":
        render_analisis_kpi(kpi_df, pred_df)
    elif page == "Prediksi Dropout":
        render_prediksi_dropout(pred_df, model_bundle)
    else:
        render_tentang(kpi_df, pred_df, model_bundle)


if __name__ == "__main__":
    main()
