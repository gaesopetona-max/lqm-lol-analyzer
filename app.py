import json
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="LQM — LoL Match Analyzer",
    page_icon="🎮",
    layout="centered"
)

@st.cache_data
def cargar_datos():
    with open("datos_motor_web.json", "r", encoding="utf-8") as f:
        return json.load(f)

datos = cargar_datos()
params = datos["parametros"]
equipos = datos["equipos"]
lista_equipos = list(equipos.keys())
LN10 = np.log(10)

def sig(x):
    x = np.clip(float(x), -30, 30)
    return 1.0 / (1.0 + np.exp(-x))

def prob_mapa(r1, r2, a, b):
    x = (r1 - r2) * LN10 / 400.0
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

# --- ENCABEZADO ---
st.title("🎮 LQM — LoL Match Analyzer")
st.caption(f"{datos['version']} · Base actualizada al {datos['fecha_actualizacion']}")

# --- GUÍA DE TRANSPARENCIA (PROS Y CONTRAS) ---
with st.expander("ℹ️ Guía de Transparencia: ¿Cuándo funciona este modelo y cuándo NO? (Leer antes de usar)", expanded=False):
    c_pro, c_con = st.columns(2)
    with c_pro:
        st.markdown("""
        **✅ Dónde SÍ tiene ventaja (Apertura)**
        * **Acierto general en series:** ~71.4% en auditoría limpia.
        * **Entradas filtradas en apertura:** 75.0% de acierto (+16.9% ROI en piloto de 77 series).
        * **Uso ideal:** Consultar días antes del partido, apenas salen las cuotas iniciales.
        """)
    with c_con:
        st.markdown("""
        **⚠️ Dónde PIERDE (Cierre y contexto)**
        * **Inferior al cierre:** Minutos antes del partido, las casas de apuestas son más precisas que este motor (66% vs 63%).
        * **Sin noticias en vivo:** No detecta suplentes de última hora ni enfermedades.
        * **Estado:** Beta abierta experimental; no es asesoría financiera.
        """)

st.markdown("---")

# --- SELECTOR DE EQUIPOS Y FORMATO ---
col1, col2 = st.columns(2)
with col1:
    idx_1 = lista_equipos.index("T1 (LCK)") if "T1 (LCK)" in lista_equipos else 0
    eq1_label = st.selectbox("🔵 Equipo 1", lista_equipos, index=idx_1)
with col2:
    idx_2 = lista_equipos.index("Gen.G (LCK)") if "Gen.G (LCK)" in lista_equipos else min(1, len(lista_equipos) - 1)
    eq2_label = st.selectbox("🔴 Equipo 2", lista_equipos, index=idx_2)

formato = st.radio("Formato de la Serie", ["Bo1 (1 Mapa)", "Bo3 (Mejor de 3)", "Bo5 (Mejor de 5)"], index=1, horizontal=True)
mejor_de = 1 if "Bo1" in formato else (3 if "Bo3" in formato else 5)

st.subheader("💰 Cuotas de Apertura del Mercado")
c_odd1, c_odd2 = st.columns(2)
with c_odd1:
    cuota_1 = st.number_input(f"Cuota {equipos[eq1_label]['nombre']}", min_value=1.01, max_value=50.0, value=1.85, step=0.01)
with c_odd2:
    cuota_2 = st.number_input(f"Cuota {equipos[eq2_label]['nombre']}", min_value=1.01, max_value=50.0, value=1.95, step=0.01)

# --- CÁLCULO Y SEMÁFORO VISUAL ---
if eq1_label == eq2_label:
    st.warning("⚠️ Selecciona dos equipos diferentes para analizar el enfrentamiento.")
else:
    d1 = equipos[eq1_label]
    d2 = equipos[eq2_label]

    p_map_1 = prob_mapa(d1["elo"], d2["elo"], params["a"], params["b"])
    p_ser_1 = prob_serie(p_map_1, mejor_de)
    p_ser_2 = 1.0 - p_ser_1

    ev_1 = (p_ser_1 * cuota_1) - 1.0
    ev_2 = (p_ser_2 * cuota_2) - 1.0

    st.markdown("---")
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Prob. {d1['nombre']}", f"{p_ser_1 * 100:.1f}%", f"Elo {d1['elo']}")
    m2.metric(f"Prob. {d2['nombre']}", f"{p_ser_2 * 100:.1f}%", f"Elo {d2['elo']}")
    m3.metric("Diferencia Elo", f"{d1['elo'] - d2['elo']:+.1f}", f"Mapas mín {min(d1['mapas_365'], d2['mapas_365'])}")

    # Determinar color del semáforo
    min_mapas = min(d1["mapas_365"], d2["mapas_365"])
    mejor_ev = max(ev_1, ev_2)
    equipo_sel = d1["nombre"] if ev_1 >= ev_2 else d2["nombre"]
    prob_sel = p_ser_1 if ev_1 >= ev_2 else p_ser_2
    cuota_justa = 1.0 / prob_sel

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
    elif mejor_ev >= params["umbral_ev"] and prob_sel >= params["umbral_prob"]:
        color_bg, borde, titulo_sem, desc_sem = (
            "#143d22", "#2ecc71",
            f"🟢 SEÑAL VERDE — VALOR DETECTADO EN {equipo_sel.upper()}",
            f"Valor Esperado (EV) <b>+{mejor_ev * 100:.1f}%</b> · Cuota justa estimada <b>{cuota_justa:.2f}</b>. Válido únicamente si es cuota de apertura."
        )
    elif mejor_ev > 0:
        color_bg, borde, titulo_sem, desc_sem = (
            "#3d3514", "#f1c40f",
            f"🟡 SEÑAL AMARILLA — MARGEN ESTRECHO ({equipo_sel})",
            f"Ventaja leve de <b>+{mejor_ev * 100:.1f}%</b> (inferior al umbral mínimo del 5% o probabilidad menor al 45%)."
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

st.markdown("---")
st.caption("⚠️ Aviso Legal y Estadístico: Herramienta educativa en Beta Abierta. Los modelos estadísticos no garantizan resultados futuros y son inferiores a las cuotas de cierre del mercado. Si decides apostar, hazlo bajo tu propio riesgo.")
