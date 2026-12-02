
"""Dashboard profesional para el sistema NIDS basado en UNSW-NB15."""

import hashlib
import io
import textwrap
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import MODELS_DIR
from src.inference import predict

# ================================================================
# RENDERIZADO HTML: CORRECCIÓN DE INDENTACIÓN EN STREAMLIT
# ================================================================

_original_st_markdown = st.markdown


def render_markdown(body, *args, **kwargs):
    """Evita que la indentación convierta bloques HTML en bloques de código."""
    if kwargs.get("unsafe_allow_html", False) and isinstance(body, str):
        body = "\n".join(
            line.lstrip()
            for line in body.splitlines()
        )

    return _original_st_markdown(body, *args, **kwargs)
# ================================================================
# CONFIGURACIÓN GENERAL
# ================================================================

st.set_page_config(
    page_title="NIDS | Network Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "background": "#071321",
    "surface": "#0d1d2d",
    "surface_alt": "#11263a",
    "border": "rgba(139, 171, 198, 0.16)",
    "text": "#edf5fc",
    "muted": "#91a8bc",
    "cyan": "#39c6dc",
    "blue": "#5b9df9",
    "red": "#ff647c",
    "green": "#36d6a0",
    "orange": "#ffb454",
}

PRIORITY_COLORS = {
    "Crítica": COLORS["red"],
    "Alta": COLORS["orange"],
    "Media": COLORS["blue"],
    "Baja": COLORS["green"],
}

PRIORITY_ORDER = ["Crítica", "Alta", "Media", "Baja"]


def render_html(content: str) -> None:
    """Renderiza HTML eliminando la indentación accidental del código Python."""
    render_markdown(
        textwrap.dedent(content).strip(),
        unsafe_allow_html=True,
    )


# ================================================================
# MODELO: DESCARGA, EXTRACCIÓN Y VALIDACIÓN
# ================================================================

MODEL_URL = (
    "https://github.com/user-attachments/files/35707202/"
    "binary_xgb_model_v1.0.0.zip"
)

MODEL_FILENAME = "binary_xgb.joblib"

MODEL_SHA256 = (
    "4db0163e3fd5bb3fb836a6ee53fce4e2b57ab49a47ed753fc219bad750e99ef4"
)


@st.cache_resource(show_spinner=False)
def ensure_model() -> Path:
    """Descarga y valida el modelo binario si todavía no existe localmente."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / MODEL_FILENAME

    if model_path.is_file():
        current_hash = hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()

        if current_hash == MODEL_SHA256:
            return model_path

        model_path.unlink()

    request = urllib.request.Request(
        MODEL_URL,
        headers={"User-Agent": "NIDS-Streamlit-Demo/1.0"},
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        candidates = [
            name
            for name in archive.namelist()
            if Path(name).name == MODEL_FILENAME
        ]

        if len(candidates) != 1:
            raise RuntimeError(
                f"El ZIP no contiene exactamente un archivo {MODEL_FILENAME}."
            )

        model_bytes = archive.read(candidates[0])

    downloaded_hash = hashlib.sha256(model_bytes).hexdigest()

    if downloaded_hash != MODEL_SHA256:
        raise RuntimeError(
            "La verificación SHA-256 del modelo falló. "
            f"Hash recibido: {downloaded_hash}"
        )

    temporary_path = model_path.with_suffix(".joblib.tmp")

    try:
        temporary_path.write_bytes(model_bytes)
        temporary_path.replace(model_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return model_path


# ================================================================
# ESTILOS
# ================================================================

render_html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #071321;
        --surface: #0d1d2d;
        --surface-alt: #11263a;
        --border: rgba(139, 171, 198, 0.16);
        --text: #edf5fc;
        --muted: #91a8bc;
        --cyan: #39c6dc;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 8% 0%, rgba(36, 151, 183, .13), transparent 32%),
            radial-gradient(ellipse at 92% 8%, rgba(58, 116, 190, .10), transparent 30%),
            #071321;
        color: var(--text);
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stHeader"] {
        background: rgba(7, 19, 33, .72);
    }

    [data-testid="stToolbar"] {
        right: 1rem;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4 {
        color: var(--text) !important;
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -.035em;
    }

    h1 { font-size: 2.25rem !important; }
    h2 { font-size: 1.55rem !important; }
    h3 { font-size: 1.15rem !important; }

    p, label, .stMarkdown {
        color: #c2d0dc;
    }

    [data-testid="stSidebar"] {
        background: #091827;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    .topline {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: 1.2rem;
    }

    .eyebrow {
        color: var(--cyan);
        font-size: .69rem;
        font-weight: 700;
        letter-spacing: .19em;
        text-transform: uppercase;
    }

    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(112deg, rgba(17, 43, 64, .98), rgba(10, 28, 45, .96));
        border: 1px solid rgba(57, 198, 220, .25);
        border-radius: 22px;
        padding: 2rem 2.15rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 18px 55px rgba(0,0,0,.18);
    }

    .hero:after {
        content: "";
        position: absolute;
        width: 290px;
        height: 290px;
        right: -95px;
        top: -155px;
        border-radius: 50%;
        border: 1px solid rgba(57,198,220,.16);
        box-shadow:
            0 0 0 28px rgba(57,198,220,.025),
            0 0 0 58px rgba(57,198,220,.02);
        pointer-events: none;
    }

    .hero-title {
        color: #f4f9ff;
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(1.65rem, 3vw, 2.35rem);
        font-weight: 700;
        letter-spacing: -.045em;
        margin: .55rem 0 .5rem;
    }

    .hero-copy {
        color: #a9bdcf;
        max-width: 760px;
        line-height: 1.65;
    }

    .hero-meta {
        display: flex;
        flex-wrap: wrap;
        gap: .55rem;
        margin-top: 1.2rem;
    }

    .pill {
        display: inline-flex;
        align-items: center;
        gap: .4rem;
        padding: .42rem .72rem;
        border-radius: 999px;
        border: 1px solid rgba(126, 164, 193, .22);
        background: rgba(7, 19, 33, .38);
        color: #c8d8e6;
        font-size: .72rem;
        font-weight: 600;
    }

    .pill-live {
        color: #5ce0b1;
        border-color: rgba(54,214,160,.3);
    }

    .section-head {
        display: flex;
        align-items: end;
        justify-content: space-between;
        gap: 1rem;
        margin: 1.5rem 0 .9rem;
    }

    .section-kicker {
        color: var(--cyan);
        font-size: .67rem;
        font-weight: 700;
        letter-spacing: .17em;
        text-transform: uppercase;
        margin-bottom: .28rem;
    }

    .section-subtitle {
        color: var(--muted);
        font-size: .88rem;
    }

    .panel {
        background: linear-gradient(145deg, rgba(17,38,58,.94), rgba(12,29,45,.96));
        border: 1px solid var(--border);
        border-radius: 17px;
        padding: 1.1rem 1.2rem;
        height: 100%;
    }

    .metric-label {
        color: #9bb0c3;
        text-transform: uppercase;
        letter-spacing: .11em;
        font-size: .68rem;
        font-weight: 700;
    }

    .metric-value {
        color: #f4f9ff;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.2;
        margin: .45rem 0 .25rem;
    }

    .metric-foot {
        color: #8199ad;
        font-size: .75rem;
    }

    .metric-accent {
        width: 34px;
        height: 3px;
        border-radius: 4px;
        margin-bottom: .85rem;
    }

    [data-testid="stFileUploader"] {
        background: rgba(12, 29, 45, .55);
        border: 1px dashed rgba(57,198,220,.42);
        border-radius: 13px;
        padding: .75rem;
    }

    [data-testid="stFileUploader"] section {
        background: transparent;
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 10px;
        min-height: 2.8rem;
        font-weight: 700;
        transition: all .18s ease;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(100deg, #087fa8, #18aec0);
        border: 0;
        color: white;
    }

    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(100deg, #0996bd, #25c5d2);
        box-shadow: 0 0 24px rgba(32,190,215,.2);
    }

    .stDownloadButton > button {
        background: rgba(54,214,160,.10);
        color: #6de5b8;
        border: 1px solid rgba(54,214,160,.35);
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }

    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div {
        background: #10263a;
        border-color: #29445b;
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    hr {
        border-color: var(--border);
        margin: 1.4rem 0;
    }

    .footer {
        border-top: 1px solid var(--border);
        margin-top: 2.5rem;
        padding-top: 1rem;
        color: #71899e;
        font-size: .72rem;
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        flex-wrap: wrap;
    }
    </style>
    """
)


# ================================================================
# PREPARACIÓN DEL MODELO
# ================================================================

model_ready = False
model_error = None

try:
    with st.spinner("Preparando el motor de detección..."):
        ensure_model()

    model_ready = True

except Exception as error:
    model_error = str(error)


# ================================================================
# BARRA LATERAL
# ================================================================

with st.sidebar:
    render_html(
        """
        <div class="eyebrow">NIDS / CONTROL CENTER</div>
        """
    )

    render_markdown("## 🛡️ Defensa de la red")
    st.caption(
        "Panel de análisis de tráfico y detección de intrusiones."
    )

    st.divider()

    render_markdown("**MOTOR DE DETECCIÓN**")
    render_markdown("XGBoost · Clasificación binaria")
    render_markdown("Normal / Ataque")

    render_markdown("**GESTIÓN DE ALERTAS**")
    render_markdown("Priorización operativa")
    st.caption("Crítica · Alta · Media · Baja")

    render_markdown("**ESTADO DEL MODELO**")

    if model_ready:
        st.success("Modelo cargado y verificado")
        st.caption("Integridad SHA-256 validada.")
    else:
        st.error("Modelo no disponible")
        st.caption(model_error or "Error desconocido")

    st.divider()

    render_markdown("**ACERCA DEL PROYECTO**")
    st.caption(
        "Sistema académico de detección de intrusiones basado en "
        "UNSW-NB15 y técnicas de Machine Learning."
    )
    st.caption("Versión del modelo: Binary XGBoost v1.0.0")


# ================================================================
# ENCABEZADO PRINCIPAL
# ================================================================

render_html(
    """
    <div class="topline">
        <div class="eyebrow">
            SEGURIDAD DE REDES / APRENDIZAJE AUTOMÁTICO
        </div>
        <div class="pill pill-live">● SISTEMA OPERATIVO</div>
    </div>

    <div class="hero">
        <div class="eyebrow">
            NETWORK INTRUSION DETECTION SYSTEM
        </div>

        <div class="hero-title">
            Visibilidad sobre el tráfico. Control sobre las amenazas.
        </div>

        <div class="hero-copy">
            Analizá flujos de red con un modelo XGBoost entrenado sobre
            UNSW-NB15. Cargá un conjunto de datos, ejecutá la detección
            y explorá las clasificaciones, probabilidades estimadas
            y prioridades operativas.
        </div>

        <div class="hero-meta">
            <span class="pill">🧠 XGBoost</span>
            <span class="pill">📡 UNSW-NB15</span>
            <span class="pill">◈ Clasificación binaria</span>
            <span class="pill">⚑ Priorización de alertas</span>
        </div>
    </div>
    """
)


# ================================================================
# INGESTA DE DATOS
# ================================================================

render_html(
    """
    <div class="section-head">
        <div>
            <div class="section-kicker">01 / INGESTA DE DATOS</div>
            <h2 style="margin:0">Analizar tráfico de red</h2>
            <div class="section-subtitle">
                Cargá un CSV con las características de los flujos que querés evaluar.
            </div>
        </div>
    </div>
    """
)

with st.container(border=True):
    uploaded_file = st.file_uploader(
        "ARCHIVO CSV DE ENTRADA",
        type=["csv"],
        help=(
            "El archivo debe contener las características requeridas "
            "por el modelo."
        ),
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        current_hash = hashlib.sha256(file_bytes).hexdigest()

        try:
            df = pd.read_csv(io.BytesIO(file_bytes))

            if df.empty:
                st.warning("El archivo CSV no contiene registros.")
                df = None
            else:
                st.success(
                    f"Archivo recibido: **{uploaded_file.name}** · "
                    f"**{len(df):,} flujos** · "
                    f"**{len(df.columns)} columnas**"
                )

                with st.expander("Vista previa de los datos de entrada"):
                    st.dataframe(
                        df.head(8),
                        use_container_width=True,
                        hide_index=True,
                    )

        except (pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"No se pudo interpretar el CSV: {error}")
            df = None

        except Exception as error:
            st.error(f"Error al leer el archivo: {error}")
            df = None

    else:
        current_hash = None
        df = None
        st.caption("Todavía no se cargó ningún archivo.")


# ================================================================
# EJECUCIÓN DE LA DETECCIÓN
# ================================================================

if df is not None:
    render_html(
        """
        <div class="section-head">
            <div>
                <div class="section-kicker">02 / MOTOR DE DETECCIÓN</div>
                <h2 style="margin:0">Ejecutar análisis</h2>
                <div class="section-subtitle">
                    El modelo estima la probabilidad de que cada flujo
                    pertenezca a la clase ataque.
                </div>
            </div>
        </div>
        """
    )

    run_col, info_col = st.columns([1.2, 2])

    with run_col:
        run_analysis = st.button(
            "▶  INICIAR DETECCIÓN",
            type="primary",
            use_container_width=True,
            disabled=not model_ready,
        )

    with info_col:
        st.caption(
            "El análisis utiliza el modelo binario principal. "
            "Las predicciones son estimaciones del modelo, no "
            "confirmaciones definitivas de incidentes."
        )

    if run_analysis:
        try:
            with st.spinner("Analizando flujos con XGBoost..."):
                results = predict(
                    df=df,
                    task="binary",
                    model="xgb",
                )

            st.session_state["results"] = results.copy()
            st.session_state["analyzed_hash"] = current_hash
            st.session_state["analyzed_file"] = uploaded_file.name

            st.success("Análisis completado.")

        except FileNotFoundError:
            st.error(
                "No se encontró el modelo local. "
                "Reiniciá la aplicación para intentar descargarlo."
            )

        except (ValueError, KeyError) as error:
            st.error(f"No se pudo procesar el archivo: {error}")

        except Exception as error:
            st.error(f"Error durante la inferencia: {error}")


# ================================================================
# DISPONIBILIDAD DE RESULTADOS
# ================================================================

results_available = (
    current_hash is not None
    and "results" in st.session_state
    and st.session_state.get("analyzed_hash") == current_hash
)


# ================================================================
# RESULTADOS Y VISUALIZACIONES
# ================================================================

if results_available:
    results = st.session_state["results"].copy()

    expected_columns = {
        "etiqueta",
        "prob_ataque",
        "prioridad_score",
        "prioridad",
        "motivo_prioridad",
    }

    missing_columns = expected_columns.difference(results.columns)

    if missing_columns:
        st.error(
            "El resultado de inferencia no contiene las columnas "
            "esperadas: "
            f"{', '.join(sorted(missing_columns))}. "
            "Verificá la integración de la priorización en "
            "src/inference.py."
        )

    else:
        total = len(results)

        attacks = int(
            (results["etiqueta"] == "ataque").sum()
        )

        normal = int(
            (results["etiqueta"] == "normal").sum()
        )

        attack_rate = attacks / total if total else 0
        normal_rate = normal / total if total else 0

        mean_probability = (
            float(results["prob_ataque"].mean())
            if total
            else 0
        )

        # --------------------------------------------------------
        # RESUMEN EJECUTIVO
        # --------------------------------------------------------

        render_html(
            """
            <div class="section-head">
                <div>
                    <div class="section-kicker">03 / RESUMEN EJECUTIVO</div>
                    <h2 style="margin:0">Panorama de detección</h2>
                    <div class="section-subtitle">
                        Resultados del archivo analizado y distribución de las predicciones.
                    </div>
                </div>
            </div>
            """
        )

        st.caption(
            f"Archivo analizado: "
            f"**{st.session_state.get('analyzed_file', '')}**"
        )

        metric_cols = st.columns(4)

        metric_data = [
            (
                "FLUJOS ANALIZADOS",
                f"{total:,}",
                "Registros procesados",
                COLORS["cyan"],
            ),
            (
                "ATAQUES DETECTADOS",
                f"{attacks:,}",
                f"{attack_rate:.1%} del total",
                COLORS["red"],
            ),
            (
                "TRÁFICO NORMAL",
                f"{normal:,}",
                f"{normal_rate:.1%} del total",
                COLORS["green"],
            ),
            (
                "PROBABILIDAD MEDIA",
                f"{mean_probability:.1%}",
                "Probabilidad estimada de ataque",
                COLORS["blue"],
            ),
        ]

        for col, (label, value, foot, accent) in zip(
            metric_cols,
            metric_data,
        ):
            with col:
                render_html(
                    f"""
                    <div class="panel">
                        <div class="metric-accent"
                             style="background:{accent}"></div>
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{value}</div>
                        <div class="metric-foot">{foot}</div>
                    </div>
                    """
                )

        # --------------------------------------------------------
        # GRÁFICOS GENERALES
        # --------------------------------------------------------

        chart_left, chart_right = st.columns([1, 1.25])

        with chart_left:
            render_markdown("#### Distribución de clasificaciones")

            donut = go.Figure(
                data=[
                    go.Pie(
                        labels=["Ataques", "Normales"],
                        values=[attacks, normal],
                        hole=0.72,
                        sort=False,
                        marker=dict(
                            colors=[
                                COLORS["red"],
                                COLORS["green"],
                            ],
                            line=dict(
                                color=COLORS["surface"],
                                width=4,
                            ),
                        ),
                        textinfo="label+percent",
                        textposition="outside",
                        textfont=dict(
                            color="#dce8f2",
                            size=12,
                        ),
                        hovertemplate=(
                            "%{label}<br>%{value} flujos"
                            "<br>%{percent}<extra></extra>"
                        ),
                    )
                ]
            )

            donut.update_layout(
                height=340,
                margin=dict(l=20, r=20, t=18, b=18),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                annotations=[
                    dict(
                        text=(
                            f"<b>{total:,}</b><br>"
                            "<span style='font-size:11px'>flujos</span>"
                        ),
                        x=.5,
                        y=.5,
                        showarrow=False,
                        font=dict(
                            size=23,
                            color="#f1f7fc",
                        ),
                    )
                ],
            )

            st.plotly_chart(
                donut,
                use_container_width=True,
                config={"displayModeBar": False},
            )

        with chart_right:
            render_markdown("#### Volumen por clasificación")

            bar = go.Figure(
                go.Bar(
                    x=[attacks, normal],
                    y=["Ataques", "Normales"],
                    orientation="h",
                    marker=dict(
                        color=[
                            COLORS["red"],
                            COLORS["green"],
                        ],
                        line=dict(width=0),
                    ),
                    text=[
                        f"{attacks:,} · {attack_rate:.1%}",
                        f"{normal:,} · {normal_rate:.1%}",
                    ],
                    textposition="outside",
                    textfont=dict(
                        color="#dce8f2",
                        size=12,
                    ),
                    hovertemplate="%{y}: %{x} flujos<extra></extra>",
                )
            )

            bar.update_layout(
                height=340,
                margin=dict(l=10, r=65, t=18, b=35),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(
                    title="Cantidad de flujos",
                    showgrid=True,
                    gridcolor="rgba(145,168,188,.12)",
                    zeroline=False,
                    color="#91a8bc",
                ),
                yaxis=dict(
                    showgrid=False,
                    color="#dce8f2",
                    autorange="reversed",
                ),
                font=dict(
                    family="DM Sans, sans-serif",
                    color="#dce8f2",
                ),
                bargap=.55,
            )

            st.plotly_chart(
                bar,
                use_container_width=True,
                config={"displayModeBar": False},
            )

        # --------------------------------------------------------
        # DISTRIBUCIÓN DE PROBABILIDADES
        # --------------------------------------------------------

        render_markdown("#### Distribución de probabilidades")

        probability_values = pd.to_numeric(
            results["prob_ataque"],
            errors="coerce",
        ).dropna()

        histogram = px.histogram(
            x=probability_values,
            nbins=20,
            labels={
                "x": "Probabilidad estimada de ataque",
                "count": "Cantidad de flujos",
            },
            color_discrete_sequence=[COLORS["blue"]],
        )

        histogram.update_traces(
            marker_line_color="rgba(255,255,255,.18)",
            marker_line_width=1,
            hovertemplate=(
                "Probabilidad: %{x:.1%}"
                "<br>Flujos: %{y}<extra></extra>"
            ),
        )

        histogram.update_layout(
            height=285,
            margin=dict(l=10, r=15, t=15, b=45),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                family="DM Sans, sans-serif",
                color="#91a8bc",
            ),
            xaxis=dict(
                tickformat=".0%",
                range=[0, 1],
                gridcolor="rgba(145,168,188,.10)",
                title="Probabilidad de ataque",
            ),
            yaxis=dict(
                gridcolor="rgba(145,168,188,.10)",
                title="Cantidad de flujos",
            ),
            bargap=.08,
        )

        st.plotly_chart(
            histogram,
            use_container_width=True,
            config={"displayModeBar": False},
        )

        # --------------------------------------------------------
        # PRIORIZACIÓN OPERATIVA DE ALERTAS
        # --------------------------------------------------------

        render_html(
            """
            <div class="section-head">
                <div>
                    <div class="section-kicker">04 / PRIORIZACIÓN OPERATIVA</div>
                    <h2 style="margin:0">Gestión de alertas sospechosas</h2>
                    <div class="section-subtitle">
                        Organización de los flujos detectados según la confianza
                        del modelo y el contexto de actividad.
                    </div>
                </div>
            </div>
            """
        )

        attack_results = results[
            results["etiqueta"] == "ataque"
        ].copy()

        priority_counts = (
            attack_results["prioridad"]
            .value_counts()
            .reindex(PRIORITY_ORDER, fill_value=0)
        )

        priority_cols = st.columns(4)

        for col, priority in zip(
            priority_cols,
            PRIORITY_ORDER,
        ):
            count = int(priority_counts[priority])
            percentage = count / attacks if attacks else 0
            accent = PRIORITY_COLORS[priority]

            with col:
                render_html(
                    f"""
                    <div class="panel">
                        <div class="metric-accent"
                             style="background:{accent}"></div>
                        <div class="metric-label">{priority.upper()}</div>
                        <div class="metric-value">{count:,}</div>
                        <div class="metric-foot">
                            {percentage:.1%} de las alertas
                        </div>
                    </div>
                    """
                )

        priority_chart_col, priority_info_col = st.columns([1.2, 1])

        with priority_chart_col:
            render_markdown("#### Distribución de prioridades")

            priority_chart = go.Figure(
                go.Bar(
                    x=priority_counts.values,
                    y=priority_counts.index,
                    orientation="h",
                    marker=dict(
                        color=[
                            PRIORITY_COLORS[level]
                            for level in priority_counts.index
                        ],
                        line=dict(width=0),
                    ),
                    text=[
                        f"{value:,}"
                        for value in priority_counts.values
                    ],
                    textposition="outside",
                    textfont=dict(
                        color="#dce8f2",
                        size=12,
                    ),
                    hovertemplate=(
                        "Prioridad: %{y}"
                        "<br>Alertas: %{x}<extra></extra>"
                    ),
                )
            )

            priority_chart.update_layout(
                height=300,
                margin=dict(l=10, r=55, t=15, b=30),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(
                    title="Cantidad de alertas",
                    showgrid=True,
                    gridcolor="rgba(145,168,188,.10)",
                    zeroline=False,
                    color="#91a8bc",
                ),
                yaxis=dict(
                    showgrid=False,
                    color="#dce8f2",
                    autorange="reversed",
                ),
                font=dict(
                    family="DM Sans, sans-serif",
                    color="#dce8f2",
                ),
                bargap=.4,
            )

            st.plotly_chart(
                priority_chart,
                use_container_width=True,
                config={"displayModeBar": False},
            )

        with priority_info_col:
            render_markdown("#### Criterios de prioridad")

            with st.container(border=True):
                render_markdown("🔴 **Crítica**")
                st.caption(
                    "Confianza de ataque igual o superior al 85%."
                )

                st.divider()

                render_markdown("🟠 **Alta**")
                st.caption(
                    "Confianza de ataque desde el 70% hasta menos del 85%."
                )

                st.divider()

                render_markdown("🔵 **Media**")
                st.caption(
                    "Confianza de ataque desde el 50% hasta menos del 70%."
                )

                st.divider()

                render_markdown("🟢 **Baja**")
                st.caption(
                    "Confianza de ataque inferior al 50%."
                )

        st.caption(
            "Los niveles son categorías operativas definidas a partir de "
            "la confianza del modelo. Los indicadores de actividad aportan "
            "contexto explicativo, pero no modifican el puntaje ni el orden "
            "de las alertas. La prioridad no representa una probabilidad "
            "calibrada de riesgo."
        )

        # --------------------------------------------------------
        # EXPLORADOR DE EVENTOS
        # --------------------------------------------------------

        render_html(
            """
            <div class="section-head">
                <div>
                    <div class="section-kicker">05 / EXPLORADOR DE EVENTOS</div>
                    <h2 style="margin:0">Detalle de predicciones</h2>
                    <div class="section-subtitle">
                        Filtrá los resultados, consultá las prioridades
                        y revisá el contexto de cada alerta.
                    </div>
                </div>
            </div>
            """
        )

        filter_col, priority_filter_col, count_col = st.columns(
            [1, 1, 1.5]
        )

        with filter_col:
            filter_option = st.selectbox(
                "CLASIFICACIÓN",
                [
                    "Todos los flujos",
                    "Solo ataques",
                    "Solo normales",
                ],
            )

        with priority_filter_col:
            priority_option = st.selectbox(
                "PRIORIDAD",
                [
                    "Todas las prioridades",
                    "Crítica",
                    "Alta",
                    "Media",
                    "Baja",
                ],
            )

        displayed_results = results.copy()

        if filter_option == "Solo ataques":
            displayed_results = displayed_results[
                displayed_results["etiqueta"] == "ataque"
            ]

        elif filter_option == "Solo normales":
            displayed_results = displayed_results[
                displayed_results["etiqueta"] == "normal"
            ]

        if priority_option != "Todas las prioridades":
            displayed_results = displayed_results[
                displayed_results["prioridad"] == priority_option
            ]

        displayed_results = displayed_results.sort_values(
            by="prioridad_score",
            ascending=False,
            kind="stable",
        )

        with count_col:
            render_markdown(
                f"""
                <div style="padding-top:1.8rem;color:#91a8bc;font-size:.85rem">
                    Mostrando
                    <b style="color:#edf5fc">{len(displayed_results):,}</b>
                    de {total:,} flujos
                </div>
                """,
                unsafe_allow_html=True,
            )

        display_results = displayed_results.copy()

        display_results["prob_ataque"] = pd.to_numeric(
            display_results["prob_ataque"],
            errors="coerce",
        )

        display_results["prioridad_score"] = pd.to_numeric(
            display_results["prioridad_score"],
            errors="coerce",
        )

        preferred_columns = [
            "etiqueta",
            "prioridad",
            "prioridad_score",
            "prob_ataque",
            "motivo_prioridad",
        ]

        ordered_columns = [
            column
            for column in preferred_columns
            if column in display_results.columns
        ]

        remaining_columns = [
            column
            for column in display_results.columns
            if column not in ordered_columns
        ]

        display_results = display_results[
            ordered_columns + remaining_columns
        ]

        column_config = {
            "etiqueta": st.column_config.TextColumn(
                "Clasificación",
            ),
            "prioridad": st.column_config.TextColumn(
                "Prioridad",
                help=(
                    "Nivel operativo asignado a partir de "
                    "la confianza del modelo."
                ),
            ),
            "prioridad_score": st.column_config.NumberColumn(
                "Puntaje de prioridad",
                help=(
                    "Confianza del modelo expresada "
                    "en una escala de 0 a 100."
                ),
                format="%.2f",
            ),
            "prob_ataque": st.column_config.ProgressColumn(
                "Probabilidad de ataque",
                help="Probabilidad estimada por el modelo XGBoost.",
                format="percent",
                min_value=0,
                max_value=1,
            ),
            "motivo_prioridad": st.column_config.TextColumn(
                "Contexto de la alerta",
                help=(
                    "Explicación de la confianza y "
                    "los indicadores de actividad."
                ),
                width="large",
            ),
        }

        st.dataframe(
            display_results,
            use_container_width=True,
            hide_index=True,
            column_config=column_config,
            height=430,
        )

        # --------------------------------------------------------
        # EXPORTACIÓN DE RESULTADOS
        # --------------------------------------------------------

        export_col, note_col = st.columns([1, 2])

        with export_col:
            csv_data = results.to_csv(
                index=False,
            ).encode("utf-8")

            st.download_button(
                "⬇  EXPORTAR RESULTADOS CSV",
                data=csv_data,
                file_name="predicciones_nids.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with note_col:
            st.caption(
                "El informe exportado contiene el conjunto completo "
                "de predicciones, incluyendo los niveles de prioridad "
                "y el contexto de las alertas, independientemente de "
                "los filtros aplicados en pantalla."
            )


elif uploaded_file is None:
    render_html(
        """
        <div class="panel" style="margin-top:1rem">
            <div class="eyebrow">EN ESPERA</div>

            <div style="
                font-family:'Space Grotesk';
                font-size:1.15rem;
                color:#edf5fc;
                margin:.45rem 0;
            ">
                Listo para analizar tráfico
            </div>

            <div style="color:#91a8bc;font-size:.86rem">
                Cargá un archivo CSV para iniciar el proceso de detección.
            </div>
        </div>
        """
    )


# ================================================================
# PIE DE PÁGINA
# ================================================================

render_html(
    """
    <div class="footer">
        <span>NIDS · UNSW-NB15 · BINARY XGBOOST</span>
        <span>
            Las predicciones son estimaciones del modelo,
            no confirmaciones definitivas de incidentes.
        </span>
    </div>
    """
)
