import json
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="LQM — LoL Match Analyzer",
    page_icon="🎮",
    layout="centered"
)

# Oculta la barra superior, el menú y el pie de página de Streamlit
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stHeader"] {display: none;}
    [data-testid="stToolbar"] {display: none;}
    [data-testid="stDecoration"] {display: none;}
    .block-container {padding-top: 1.5rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def cargar_datos():
    with open("datos_motor_web.json", "r", encoding="utf-8") as f:
        return json.load(f)

datos = cargar_datos()
params = datos["parametros"]
equipos = datos["equipos"]

# Solo equipos con región validada (el motor no calibró las demás ligas).
lista_equipos = [k for k, v in equipos.items() if v.get("region_validada")]
if len(lista_equipos) < 2:
    lista_equipos = list(equipos.keys())

LN10 = np.log(10)

# Mismos parámetros que el cuaderno (vienen en datos_motor_web.json)
SHRINK_BO = {int(k): float(v) for k, v in params.get("shrink_bo", {}).items()}
# Diferencia modelo-mercado a partir de la cual se muestra el aviso REVISAR.
# En las 77 series iniciales el máximo fue 24.9 pts; en las 207 nuevas hubo
# 11 casos por encima de 25 pts (muestra demasiado pequeña para concluir).
DIF_MAX_MERCADO = 0.25

# Resultados de la prueba con series NUEVAS (no usadas para ajustar el modelo).
# 207 series de LEC, LPL, LCS, LCK, CBLOL y otras; cuotas de Pinnacle.
# Actualizar a mano cuando se agreguen series.
PRUEBA = {
    "n": 207,
    "acierto_modelo": 64.7,    # IC95 58.0 - 70.9
    "acierto_apertura": 68.6,  # IC95 62.0 - 74.5
    "acierto_cierre": 71.5,    # IC95 65.0 - 77.2
    "brier_modelo": 0.2232, "brier_apertura": 0.2154, "brier_cierre": 0.2014,
    "apuestas_sim": 77, "aciertos_sim": 43.0, "roi_sim": -3.8,
}


def sig(x):
    x = np.clip(float(x), -30, 30)
    return 1.0 / (1.0 + np.exp(-x))

def prob_mapa(r1, r2, a, b, shrink=1.0):
    x = (r1 - r2) * LN10 / 400.0
    x = x * float(shrink)
    p_azul = sig(a * x + b)
    p_rojo = 1.0 - sig(-a * x + b)
    return (p_azul + p_rojo) / 2.0

def prob_serie(p, mejor_de):
    p = float(np.clip(p, 0.0, 1.0))
    if mejor_de == 1:
        return p
    if mejor_de == 3:
        return (p ** 2) * (3 - 2 * p)
    if mejor_de == 5:
        return (p ** 3) * (10 - 15 * p + 6 * (p ** 2))
    return p

def probabilidades_sin_vig(c1, c2):
    q1, q2 = 1.0 / c1, 1.0 / c2
    s = q1 + q2
    return q1 / s, q2 / s

# --- ESTADO INICIAL E INVERSIÓN DE EQUIPOS ---
def _default(nombre, alterno):
    if nombre in lista_equipos:
        return nombre
    return lista_equipos[alterno]

if st.session_state.get("eq1") not in lista_equipos:
    st.session_state["eq1"] = _default("T1 (LCK)", 0)
if st.session_state.get("eq2") not in lista_equipos:
    st.session_state["eq2"] = _default("Gen.G (LCK)", min(1, len(lista_equipos) - 1))
st.session_state.setdefault("cuota_1", 1.85)
st.session_state.setdefault("cuota_2", 1.95)

def invertir_equipos():
    """Intercambia equipos y sus cuotas para que sigan emparejadas."""
    ss = st.session_state
    ss["eq1"], ss["eq2"] = ss["eq2"], ss["eq1"]
    ss["cuota_1"], ss["cuota_2"] = ss["cuota_2"], ss["cuota_1"]


# --- ENCABEZADO ---
st.title("🎮 LQM — LoL Match Analyzer")
st.caption(f"{datos['version']} · Base actualizada al {datos['fecha_actualizacion']}")

# --- RESULTADOS DE LA PRUEBA (visibles siempre) ---
st.subheader(f"📊 ¿Qué tan bien ha funcionado? ({PRUEBA['n']} series nuevas)")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Moneda al aire", "50%")
k2.metric("Este modelo", f"{PRUEBA['acierto_modelo']:.1f}%", f"{PRUEBA['acierto_modelo'] - 50:+.1f} pts vs moneda", delta_color="off")
k3.metric("Cuotas de apertura", f"{PRUEBA['acierto_apertura']:.1f}%")
k4.metric("Cuotas de cierre", f"{PRUEBA['acierto_cierre']:.1f}%")
st.markdown(
    "**El modelo acierta más que una moneda al aire, pero no le gana a las casas de apuestas.** "
    "Hasta ahora no se ha demostrado que supere a las cuotas: en la prueba fue peor que las de cierre "
    "y no mejor que las de apertura."
)

with st.expander("Ver detalles y límites de la prueba", expanded=False):
    st.markdown(f"""
    **Aciertos (equipo favorito = más probable)**
    * Modelo: {PRUEBA['acierto_modelo']:.1f}% (margen de error aprox. 58.0–70.9%). Supera claramente al 50% de una moneda.
    * Cuotas de apertura: {PRUEBA['acierto_apertura']:.1f}% · Cuotas de cierre: {PRUEBA['acierto_cierre']:.1f}%.

    **Calidad de las probabilidades (Brier, menor es mejor; la moneda da 0.250)**
    * Modelo {PRUEBA['brier_modelo']:.4f} · Apertura {PRUEBA['brier_apertura']:.4f} · Cierre {PRUEBA['brier_cierre']:.4f}.
    * Frente al cierre, el modelo es peor de forma estadísticamente clara. Frente a la apertura, es algo peor, pero la diferencia no es concluyente.

    **Apuestas simuladas con los filtros de la herramienta (cuotas de apertura)**
    * {PRUEBA['apuestas_sim']} apuestas, {PRUEBA['aciertos_sim']:.0f}% de aciertos, ROI {PRUEBA['roi_sim']:+.1f}% (rango posible: de −31% a +25%). No hay evidencia de que sea rentable: el resultado no se distingue del azar.
    * Una prueba anterior con 77 series había dado 71.4% de aciertos y ROI +21%, pero no se repitió con series nuevas.

    **Límites**
    * Son {PRUEBA['n']} series: es una muestra pequeña y los márgenes de error son amplios.
    * Solo ligas principales (LEC, LPL, LCS, LCK y similares). Cuotas de Pinnacle.
    * No ve noticias en vivo: suplentes, enfermedades ni cambios de última hora.
    * Beta abierta experimental; no es asesoría financiera.
    """)

st.markdown("---")

# --- SELECTOR DE EQUIPOS Y FORMATO ---
col1, col_btn, col2 = st.columns([5, 1.3, 5])
with col1:
    eq1_label = st.selectbox("🔵 Equipo 1", lista_equipos, key="eq1")
with col_btn:
    st.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
    st.button("⇄", on_click=invertir_equipos, help="Invertir equipos y cuotas", use_container_width=True)
with col2:
    eq2_label = st.selectbox("🔴 Equipo 2", lista_equipos, key="eq2")

formato = st.radio("Formato de la Serie", ["Bo1 (1 Mapa)", "Bo3 (Mejor de 3)", "Bo5 (Mejor de 5)"], index=1, horizontal=True)
mejor_de = 1 if "Bo1" in formato else (3 if "Bo3" in formato else 5)

st.subheader("💰 Cuotas de Apertura del Mercado")
c_odd1, c_odd2 = st.columns(2)
with c_odd1:
    cuota_1 = st.number_input(f"Cuota {equipos[eq1_label]['nombre']}", min_value=1.01, max_value=50.0, step=0.01, key="cuota_1")
with c_odd2:
    cuota_2 = st.number_input(f"Cuota {equipos[eq2_label]['nombre']}", min_value=1.01, max_value=50.0, step=0.01, key="cuota_2")

# --- CÁLCULO Y SEMÁFORO VISUAL ---
if eq1_label == eq2_label:
    st.warning("⚠️ Selecciona dos equipos diferentes para analizar el enfrentamiento.")
else:
    d1 = equipos[eq1_label]
    d2 = equipos[eq2_label]

    shrink = SHRINK_BO.get(mejor_de, 1.0)
    p_map_1 = prob_mapa(d1["elo"], d2["elo"], params["a"], params["b"], shrink=shrink)
    p_ser_1 = prob_serie(p_map_1, mejor_de)
    p_ser_2 = 1.0 - p_ser_1

    ev_1 = (p_ser_1 * cuota_1) - 1.0
    ev_2 = (p_ser_2 * cuota_2) - 1.0

    st.markdown("---")
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Prob. {d1['nombre']}", f"{p_ser_1 * 100:.1f}%", f"Elo {d1['elo']}")
    m2.metric(f"Prob. {d2['nombre']}", f"{p_ser_2 * 100:.1f}%", f"Elo {d2['elo']}")
    m3.metric("Diferencia Elo", f"{d1['elo'] - d2['elo']:+.1f}", f"Mapas mín {min(d1['mapas_365'], d2['mapas_365'])}")

    min_mapas = min(d1["mapas_365"], d2["mapas_365"])
    mejor_ev = max(ev_1, ev_2)
    equipo_sel = d1["nombre"] if ev_1 >= ev_2 else d2["nombre"]
    prob_sel = p_ser_1 if ev_1 >= ev_2 else p_ser_2
    cuota_justa = 1.0 / prob_sel

    pm1, pm2 = probabilidades_sin_vig(cuota_1, cuota_2)
    p_mkt_sel = pm1 if ev_1 >= ev_2 else pm2
    dif_mkt = prob_sel - p_mkt_sel

    if not d1["region_validada"] or not d2["region_validada"]:
        color_bg, borde, titulo_sem, desc_sem = (
            "#3d3514", "#f1c40f",
            "🟡 PRECAUCIÓN — REGIÓN PENDIENTE",
            "Uno de los equipos pertenece a una liga secundaria sin techo regional validado. No se recomienda operar."
        )
    elif min_mapas < params["umbral_mapas"]:
        color_bg, borde, titulo_sem, desc_sem = (
            "#3d1818", "#e74c3c",
            "🔴 SEÑAL ROJA — MUESTRA INSUFICIENTE",
            f"Al menos un equipo tiene menos de {params['umbral_mapas']} mapas recientes. Alta incertidumbre."
        )
    elif dif_mkt > DIF_MAX_MERCADO:
        color_bg, borde, titulo_sem, desc_sem = (
            "#2b1f3d", "#9b59b6",
            f"🟣 REVISAR — DIFERENCIA MUY GRANDE CON EL MERCADO ({equipo_sel})",
            f"El modelo da <b>{prob_sel * 100:.1f}%</b> y el mercado <b>{p_mkt_sel * 100:.1f}%</b> "
            f"(diferencia {dif_mkt * 100:+.1f} pts). En la prueba hubo solo 11 casos así: el modelo acertó 6, "
            "pero con tan pocos casos no se puede concluir nada. Puede que el mercado sepa algo "
            "(plantel, forma, suplentes) que este modelo no ve. Revisa las noticias antes de decidir."
        )
    elif mejor_ev >= params["umbral_ev"] and prob_sel >= params["umbral_prob"]:
        color_bg, borde, titulo_sem, desc_sem = (
            "#143d22", "#2ecc71",
            f"🟢 EL MODELO VE VALOR EN {equipo_sel.upper()} (sin ventaja demostrada)",
            f"Valor Esperado (EV) según el modelo: <b>+{mejor_ev * 100:.1f}%</b> · Cuota justa estimada <b>{cuota_justa:.2f}</b>. "
            "En las pruebas, este tipo de señales no han demostrado ganar dinero. "
            "No es una recomendación de apostar; si decides hacerlo, arriesga solo lo que puedas perder."
        )
    elif mejor_ev > 0:
        color_bg, borde, titulo_sem, desc_sem = (
            "#3d3514", "#f1c40f",
            f"🟡 SEÑAL AMARILLA — MARGEN ESTRECHO ({equipo_sel})",
            f"Ventaja leve de <b>+{mejor_ev * 100:.1f}%</b> (inferior al umbral mínimo del {params['umbral_ev'] * 100:.0f}% o probabilidad menor al {params['umbral_prob'] * 100:.0f}%)."
        )
    else:
        color_bg, borde, titulo_sem, desc_sem = (
            "#3d1818", "#e74c3c",
            "🔴 SEÑAL ROJA — SIN VENTAJA MATEMÁTICA",
            f"Las cuotas actuales no ofrecen valor (EV {d1['nombre']} {ev_1 * 100:+.1f}% | EV {d2['nombre']} {ev_2 * 100:+.1f}%). La casa tiene ventaja."
        )

    st.markdown(f"""
    <div style="background-color:{color_bg}; border-left: 8px solid {borde}; padding: 18px; border-radius: 10px; margin-top: 15px;">
        <h3 style="margin:0 0 8px 0; color:white;">{titulo_sem}</h3>
        <p style="margin:0; color:#e0e0e0; font-size:15px;">{desc_sem}</p>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        f"{equipo_sel}: modelo {prob_sel * 100:.1f}% · mercado sin margen {p_mkt_sel * 100:.1f}% "
        f"· diferencia {dif_mkt * 100:+.1f} pts · ajuste Bo{mejor_de}: {shrink:.2f}"
    )

st.markdown("---")
st.caption("⚠️ Aviso Legal y Estadístico: Herramienta educativa en Beta Abierta. Los modelos estadísticos no garantizan resultados futuros y hasta ahora no se ha demostrado que superen a las cuotas de las casas de apuestas. Si decides apostar, hazlo bajo tu propio riesgo.")
