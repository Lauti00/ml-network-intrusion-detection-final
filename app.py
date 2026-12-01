
"""Dashboard web para el sistema NIDS basado en UNSW-NB15."""

import hashlib

import pandas as pd
import streamlit as st

from src.inference import predict


# ================================================================
# CONFIGURACIÓN
# ================================================================

st.set_page_config(
    page_title="NIDS | Network Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ================================================================
# ESTILOS VISUALES
# ================================================================

st.markdown(
    """
    <style>

    /* Fondo general */

    .stApp {
        background:
            radial-gradient(
                ellipse at 15% 0%,
                rgba(0, 170, 210, 0.12),
                transparent 40%
            ),
            linear-gradient(
                135deg,
                #07111f 0%,
                #0a1626 50%,
                #0b192b 100%
            );
        color: #e5edf5;
    }

    /* Contenedor principal */

    .block-container {
        max-width: 1400px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    /* Tipografía */

    h1, h2, h3 {
        color: #edf6ff !important;
        font-weight: 650 !important;
        letter-spacing: -0.5px;
    }

    .stMarkdown p {
        color: #a9bacb;
    }

    /* Encabezado */

    .hero {
        background: linear-gradient(
            115deg,
            #0f273d,
            #0a1d30
        );
        border: 1px solid rgba(44, 190, 220, 0.25);
        border-radius: 18px;
        padding: 32px 36px;
        margin-bottom: 26px;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.18);
    }

    .hero-label {
        color: #35c5dc;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2.5px;
        margin-bottom: 12px;
    }

    .hero-title {
        color: #f0f7ff;
        font-size: 32px;
        font-weight: 750;
        margin-bottom: 8px;
        line-height: 1.3;
    }

    .hero-description {
        color: #9eb2c5;
        font-size: 15px;
        line-height: 1.7;
    }

    .hero-status {
        display: inline-block;
        margin-top: 18px;
        padding: 7px 13px;
        border-radius: 20px;
        background: rgba(35, 197, 139, 0.10);
        border: 1px solid rgba(35, 197, 139, 0.35);
        color: #48d9a3;
        font-size: 12px;
        font-weight: 650;
        letter-spacing: 0.5px;
    }

    /* Etiquetas de sección */

    .section-label {
        color: #36c5dc;
        font-size: 11px;
        font-weight: 750;
        letter-spacing: 2px;
        margin-bottom: 7px;
    }

    /* Tarjetas de métricas */

    .metric-card {
        background: linear-gradient(
            145deg,
            #12273c,
            #0d1f31
        );
        border: 1px solid rgba(116, 155, 185, 0.17);
        border-radius: 14px;
        padding: 21px 23px;
        min-height: 125px;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.12);
    }

    .metric-label {
        color: #9db1c4;
        font-size: 12px;
        font-weight: 650;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .metric-value {
        color: #f0f7ff;
        font-size: 32px;
        font-weight: 750;
        margin-top: 12px;
    }

    .metric-attack {
        border-left: 3px solid #ef6370;
    }

    .metric-normal {
        border-left: 3px solid #32c995;
    }

    .metric-total {
        border-left: 3px solid #35c5dc;
    }

    /* Carga de archivos */

    [data-testid="stFileUploader"] {
        background: rgba(15, 37, 57, 0.65);
        border: 1px dashed rgba(53, 197, 220, 0.5);
        border-radius: 14px;
        padding: 14px;
    }

    [data-testid="stFileUploader"] section {
        background: transparent;
    }

    /* Botones */

    .stButton > button {
        background: linear-gradient(
            100deg,
            #087eaa,
            #0da7bd
        );
        color: white;
        border: none;
        border-radius: 9px;
        font-weight: 700;
        min-height: 46px;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        background: linear-gradient(
            100deg,
            #0996c4,
            #18bfd1
        );
        color: white;
        border: none;
        box-shadow: 0 0 20px rgba(22, 185, 215, 0.22);
    }

    /* Botón de descarga */

    .stDownloadButton > button {
        background: rgba(26, 173, 132, 0.12);
        color: #55ddb0;
        border: 1px solid rgba(45, 211, 158, 0.4);
        border-radius: 9px;
        font-weight: 700;
        min-height: 44px;
    }

    .stDownloadButton > button:hover {
        background: rgba(26, 173, 132, 0.24);
        color: #75f0c3;
        border-color: #39d8a5;
    }

    /* Selectores */

    [data-baseweb="select"] > div {
        background-color: #10243a;
        border-color: #29465f;
    }

    /* Tabla */

    [data-testid="stDataFrame"] {
        border: 1px solid rgba(116, 155, 185, 0.18);
        border-radius: 10px;
        overflow: hidden;
    }

    /* Divisores */

    hr {
        border-color: rgba(112, 151, 180, 0.18);
        margin-top: 25px;
        margin-bottom: 25px;
    }

    /* Pie de página */

    .footer {
        text-align: center;
        color: #637d94;
        font-size: 11px;
        letter-spacing: 1px;
        padding-top: 18px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ================================================================
# ENCABEZADO PRINCIPAL
# ================================================================

st.html("""
<div class="hero">

    <div class="hero-label">
        NETWORK SECURITY / MACHINE LEARNING
    </div>

    <div class="hero-title">
        🛡️ NIDS — Intrusion Detection System
    </div>

    <div class="hero-description">
        Plataforma de análisis y detección de amenazas en tráfico
        de red mediante modelos de Machine Learning.
        <br>
        Basada en el conjunto de datos UNSW-NB15.
    </div>

    <div class="hero-status">
        ● SISTEMA DE ANÁLISIS DISPONIBLE
    </div>

</div>
""")


# ================================================================
# CONFIGURACIÓN DEL MODELO
# ================================================================

st.markdown(
    '<div class="section-label">01 / CONFIGURACIÓN</div>',
    unsafe_allow_html=True,
)

st.subheader("Motor de detección")

col_model, col_task = st.columns(2)

with col_model:
    st.markdown("**Modelo de Machine Learning**")
    st.info("XGBoost — Clasificador binario principal")

with col_task:
    st.markdown("**Tipo de análisis**")
    st.info("Detección binaria — Normal / Ataque")

st.divider()


# ================================================================
# CARGA DE DATOS
# ================================================================

st.markdown(
    '<div class="section-label">02 / INGESTA DE DATOS</div>',
    unsafe_allow_html=True,
)

st.subheader("Cargar tráfico de red")

st.write(
    "Seleccioná un archivo CSV que contenga los atributos "
    "de los flujos de red que querés analizar."
)

uploaded_file = st.file_uploader(
    "ARCHIVO DE ENTRADA",
    type=["csv"],
    help="El archivo debe contener las características requeridas por el modelo.",
)


# ================================================================
# LECTURA Y VALIDACIÓN BÁSICA
# ================================================================

current_hash = None
df = None

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()
    current_hash = hashlib.sha256(file_bytes).hexdigest()

    try:
        df = pd.read_csv(uploaded_file)

        if df.empty:

            st.warning("El archivo CSV no contiene registros.")
            df = None

        else:

            st.success(
                f"Archivo recibido correctamente: "
                f"{len(df):,} flujos de red."
            )

            with st.expander("Consultar datos de entrada"):

                st.dataframe(
                    df.head(100),
                    use_container_width=True,
                    hide_index=True,
                )

    except (pd.errors.ParserError, UnicodeDecodeError):

        st.error(
            "No fue posible interpretar el archivo. "
            "Verificá que sea un CSV válido."
        )

    except Exception as error:

        st.error(f"Error al cargar el archivo: {error}")


# ================================================================
# EJECUCIÓN DEL ANÁLISIS
# ================================================================

if df is not None:

    st.markdown(
        '<div class="section-label">03 / DETECCIÓN</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Ejecutar análisis")

    st.write(
        "El modelo procesará cada flujo y estimará su probabilidad "
        "de pertenecer a la clase ataque."
    )

    if st.button(
        "▶  INICIAR ANÁLISIS DE SEGURIDAD",
        use_container_width=True,
        type="primary",
    ):

        with st.spinner("Procesando tráfico de red con XGBoost..."):

            try:

                results = predict(
                    df=df,
                    task="binary",
                    model="xgb",
                )

                st.session_state["results"] = results
                st.session_state["analyzed_hash"] = current_hash
                st.session_state["analyzed_file"] = uploaded_file.name

                st.success("Análisis finalizado correctamente.")

            except FileNotFoundError:

                st.error(
                    "No se encontró el modelo entrenado. "
                    "Verificá que exista models/binary_xgb.joblib."
                )

            except (ValueError, KeyError) as error:

                st.error(
                    f"No se pudo procesar el archivo: {error}"
                )

            except Exception as error:

                st.error(
                    f"Error durante la inferencia: {error}"
                )


# ================================================================
# RESULTADOS DEL ANÁLISIS
# ================================================================

results_available = (
    "results" in st.session_state
    and current_hash is not None
    and st.session_state.get("analyzed_hash") == current_hash
)

if results_available:

    results = st.session_state["results"]

    total = len(results)

    attacks = int(
        (results["etiqueta"] == "ataque").sum()
    )

    normal = int(
        (results["etiqueta"] == "normal").sum()
    )

    attack_rate = attacks / total if total else 0

    st.divider()

    st.markdown(
        '<div class="section-label">04 / CENTRO DE RESULTADOS</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Resumen de detección")

    st.caption(
        f"Archivo analizado: "
        f"{st.session_state.get('analyzed_file', '')}"
    )

    # ------------------------------------------------------------
    # INDICADORES PRINCIPALES
    # ------------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.html(f"""
        <div class="metric-card metric-total">
            <div class="metric-label">
                TOTAL DE FLUJOS
            </div>
            <div class="metric-value">
                {total:,}
            </div>
        </div>
        """)

    with col2:

        st.html(f"""
        <div class="metric-card metric-attack">
            <div class="metric-label">
                ATAQUES DETECTADOS
            </div>
            <div class="metric-value">
                {attacks:,}
            </div>
        </div>
        """)

    with col3:

        st.html(f"""
        <div class="metric-card metric-normal">
            <div class="metric-label">
                FLUJOS NORMALES
            </div>
            <div class="metric-value">
                {normal:,}
            </div>
        </div>
        """)

    # ------------------------------------------------------------
    # DISTRIBUCIÓN DE CLASIFICACIONES
    # ------------------------------------------------------------

    st.markdown("### Distribución de clasificaciones")

    chart_col, info_col = st.columns([1.5, 1])

    with chart_col:

        distribution = pd.DataFrame(
            {
                "Clasificación": [
                    "Ataques",
                    "Normales",
                ],
                "Cantidad": [
                    attacks,
                    normal,
                ],
            }
        )

        st.bar_chart(
            distribution,
            x="Clasificación",
            y="Cantidad",
        )

    with info_col:

        st.markdown("#### Indicadores del análisis")

        st.metric(
            "Porcentaje clasificado como ataque",
            f"{attack_rate * 100:.2f}%",
        )

        st.metric(
            "Porcentaje clasificado como normal",
            f"{(1 - attack_rate) * 100:.2f}%",
        )

        st.progress(
            attack_rate,
            text="Proporción de flujos clasificados como ataque",
        )

    # ------------------------------------------------------------
    # DETALLE DE PREDICCIONES
    # ------------------------------------------------------------

    st.divider()

    st.markdown("### Detalle de predicciones")

    filter_option = st.selectbox(
        "Filtrar resultados",
        [
            "Todos los flujos",
            "Solo ataques",
            "Solo normales",
        ],
    )

    if filter_option == "Solo ataques":

        displayed_results = results[
            results["etiqueta"] == "ataque"
        ]

    elif filter_option == "Solo normales":

        displayed_results = results[
            results["etiqueta"] == "normal"
        ]

    else:

        displayed_results = results

    st.caption(
        f"Mostrando {len(displayed_results):,} "
        f"de {total:,} registros."
    )

    st.dataframe(
        displayed_results,
        use_container_width=True,
        hide_index=True,
        column_config={
            "prob_ataque": st.column_config.NumberColumn(
                "Probabilidad de ataque",
                format="percent",
            ),
            "etiqueta": st.column_config.TextColumn(
                "Clasificación",
            ),
        },
    )

    # ------------------------------------------------------------
    # DESCARGA DE RESULTADOS
    # ------------------------------------------------------------

    st.divider()

    st.markdown("### Exportar resultados")

    st.write(
        "Descargá el resultado completo del análisis "
        "en formato CSV."
    )

    csv_data = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇  DESCARGAR INFORME CSV",
        data=csv_data,
        file_name="predicciones_nids.csv",
        mime="text/csv",
        use_container_width=True,
    )


elif uploaded_file is None:

    st.info(
        "Esperando archivo de entrada. "
        "Cargá un CSV para comenzar el análisis."
    )


# ================================================================
# PIE DE PÁGINA
# ================================================================

st.divider()

st.caption(
    "NIDS — Proyecto académico de detección de intrusiones "
    "basado en UNSW-NB15 y XGBoost. Las predicciones son resultados "
    "del modelo, no una confirmación definitiva de incidentes reales."
)

st.html("""
<div class="footer">
    NETWORK SECURITY • MACHINE LEARNING • UNSW-NB15
</div>
""")
