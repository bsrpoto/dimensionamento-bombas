# app.py
# Ferramenta preliminar para dimensionamento e selecao de bombas centrifugas
# Execucao: streamlit run app.py

import math
import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

G = 9.80665
STANDARD_MOTORS_KW = [0.75, 1.1, 1.5, 2.2, 3, 4, 5.5, 7.5, 11, 15, 18.5, 22, 30, 37,
                      45, 55, 75, 90, 110, 132, 160, 200, 250, 315, 355, 400, 450, 500,
                      560, 630, 710, 800, 900, 1000, 1120, 1250, 1400, 1600]

st.set_page_config(page_title="Dimensionamento de Bombas", page_icon="💧", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
[data-testid="stMetricValue"] {font-size: 1.65rem;}
.small-note {color:#5d6670;font-size:0.88rem;}
.good {background:#e9f7ef;padding:10px;border-left:5px solid #1e8449;border-radius:5px;}
.warn {background:#fff4e5;padding:10px;border-left:5px solid #e67e22;border-radius:5px;}
.bad {background:#fdecec;padding:10px;border-left:5px solid #c0392b;border-radius:5px;}
</style>
""", unsafe_allow_html=True)

st.title("Dimensionamento e Seleção Preliminar de Bombas")
st.caption("Curva do sistema, ponto de operação, NPSH, potência, motor e ranking técnico de bombas.")

# ---------- Funcoes de engenharia ----------
def water_vapor_pressure_kpa(temp_c: float) -> float:
    """Antoine para agua, faixa usual de projeto. Retorna kPa abs."""
    if temp_c <= 99:
        A, B, C = 8.07131, 1730.63, 233.426
    else:
        A, B, C = 8.14019, 1810.94, 244.485
    mmhg = 10 ** (A - B / (C + temp_c))
    return mmhg * 0.133322368


def friction_factor(reynolds: float, roughness_m: float, diameter_m: float) -> float:
    if reynolds <= 0:
        return 0.0
    if reynolds < 2300:
        return 64.0 / reynolds
    # Swamee-Jain
    return 0.25 / (math.log10(roughness_m / (3.7 * diameter_m) + 5.74 / reynolds**0.9) ** 2)


def calc_hydraulics(q_m3h, static_head, length_m, diameter_mm, roughness_mm,
                    density, viscosity_cp, k_total):
    q_m3s = q_m3h / 3600.0
    d = diameter_mm / 1000.0
    area = math.pi * d**2 / 4
    velocity = q_m3s / area if area > 0 else 0
    mu = viscosity_cp / 1000.0
    reynolds = density * velocity * d / mu if mu > 0 else 0
    f = friction_factor(reynolds, roughness_mm / 1000.0, d)
    dynamic = velocity**2 / (2 * G)
    hf_pipe = f * (length_m / d) * dynamic
    hf_minor = k_total * dynamic
    hf_total = hf_pipe + hf_minor
    hmt = static_head + hf_total
    return dict(q_m3s=q_m3s, d=d, area=area, velocity=velocity, reynolds=reynolds,
                f=f, hf_pipe=hf_pipe, hf_minor=hf_minor, hf_total=hf_total, hmt=hmt)


def npsha_calc(atm_kpa, suction_surface_kpa_g, suction_static_head_m,
               suction_loss_m, vapor_kpa, density):
    # pressao atmosferica + pressao manometrica na superficie + carga estatica - perdas - vapor
    pressure_head = (atm_kpa + suction_surface_kpa_g) * 1000 / (density * G)
    vapor_head = vapor_kpa * 1000 / (density * G)
    return pressure_head + suction_static_head_m - suction_loss_m - vapor_head


def system_head(q, q_design, static_head, hf_design):
    return static_head + hf_design * (q / q_design) ** 2 if q_design > 0 else static_head


def pump_head(q, shutoff_head, q_bep, head_bep, q_max, head_qmax):
    points_q = np.array([0.0, q_bep, q_max], dtype=float)
    points_h = np.array([shutoff_head, head_bep, head_qmax], dtype=float)
    # parabola pelos tres pontos
    return float(np.polyval(np.polyfit(points_q, points_h, 2), q))


def pump_eff(q, q_bep, eff_bep):
    if q_bep <= 0:
        return 0.0
    x = q / q_bep
    return max(1.0, eff_bep * (1 - 0.55 * (x - 1) ** 2))


def pump_npshr(q, q_bep, npshr_bep):
    if q_bep <= 0:
        return npshr_bep
    return max(0.1, npshr_bep * (0.65 + 0.35 * (q / q_bep) ** 2))


def operating_point(pump, q_design, static_head, hf_design):
    q_lim = max(float(pump["Q_max_m3h"]), q_design * 1.5)
    qs = np.linspace(0.01, q_lim, 1600)
    diffs = []
    for q in qs:
        hp = pump_head(q, pump["H_shutoff_m"], pump["Q_BEP_m3h"], pump["H_BEP_m"],
                       pump["Q_max_m3h"], pump["H_at_Qmax_m"])
        hs = system_head(q, q_design, static_head, hf_design)
        diffs.append(abs(hp - hs))
    idx = int(np.argmin(diffs))
    qop = float(qs[idx])
    hop = system_head(qop, q_design, static_head, hf_design)
    hp = pump_head(qop, pump["H_shutoff_m"], pump["Q_BEP_m3h"], pump["H_BEP_m"],
                   pump["Q_max_m3h"], pump["H_at_Qmax_m"])
    valid = abs(hp - hop) <= max(1.0, 0.03 * max(hop, 1)) and qop <= pump["Q_max_m3h"]
    return qop, hop, valid


def next_motor(required_kw):
    for value in STANDARD_MOTORS_KW:
        if value >= required_kw:
            return value
    return math.ceil(required_kw / 100) * 100


# Banco demonstrativo, nao representa curvas oficiais de fabricantes.
DEFAULT_PUMPS = pd.DataFrame([
    ["B-01 Água 200", "Centrífuga horizontal", 260, 53, 66, 360, 35, 84, 4.0],
    ["B-02 Água 250", "Centrífuga horizontal", 500, 47, 60, 700, 28, 87, 5.2],
    ["B-03 Processo 300", "Centrífuga horizontal", 700, 58, 72, 950, 34, 85, 6.4],
    ["B-04 Polpa 10x8", "Bomba de polpa", 560, 46, 60, 780, 28, 78, 5.8],
    ["B-05 Polpa 12x10", "Bomba de polpa", 820, 52, 68, 1100, 30, 80, 7.0],
], columns=["Modelo", "Tipo", "Q_BEP_m3h", "H_BEP_m", "H_shutoff_m", "Q_max_m3h",
            "H_at_Qmax_m", "Efic_BEP_pct", "NPSHr_BEP_m"])

with st.sidebar:
    st.header("Configuração")
    fluid_type = st.selectbox("Serviço", ["Água / líquido homogêneo", "Polpa mineral - avaliação preliminar"])
    st.info("Para polpa, confirme velocidade crítica, correção de altura/eficiência e desgaste com dados reológicos e curvas do fabricante.")
    uploaded = st.file_uploader("Banco de bombas CSV", type=["csv"], help="Use o modelo disponível na aba Banco de bombas.")
    st.markdown("**Critérios padrão**")
    bep_min = st.number_input("Limite inferior do BEP (%)", 50.0, 100.0, 80.0, 1.0)
    bep_max = st.number_input("Limite superior do BEP (%)", 100.0, 140.0, 110.0, 1.0)
    npsh_margin_min = st.number_input("Margem mínima NPSH (m)", 0.0, 10.0, 1.0, 0.1)
    motor_margin = st.number_input("Margem sobre potência no eixo (%)", 0.0, 50.0, 15.0, 1.0)

pumps = DEFAULT_PUMPS.copy()
if uploaded is not None:
    try:
        candidate = pd.read_csv(uploaded)
        required = set(DEFAULT_PUMPS.columns)
        if not required.issubset(candidate.columns):
            st.sidebar.error("CSV inválido. Baixe e use o modelo da aba Banco de bombas.")
        else:
            pumps = candidate[list(DEFAULT_PUMPS.columns)].copy()
    except Exception as exc:
        st.sidebar.error(f"Falha ao ler CSV: {exc}")

tab_input, tab_results, tab_bank, tab_help = st.tabs([
    "1. Dados de entrada", "2. Resultados e seleção", "3. Banco de bombas", "4. Descrição dos dados"
])

with tab_input:
    st.subheader("Dados de processo e linha de recalque")
    c1, c2, c3 = st.columns(3)
    with c1:
        q_design = st.number_input("Vazão de projeto Q (m³/h)", min_value=0.1, value=500.0, step=10.0,
                                   help="Vazão requerida pelo processo no cenário de dimensionamento.")
        static_head = st.number_input("Carga estática total (m)", value=30.0, step=1.0,
                                      help="Diferença entre as cargas piezométricas da descarga e da sucção. Pode ser negativa.")
        length_m = st.number_input("Comprimento equivalente reto (m)", min_value=0.0, value=150.0, step=10.0,
                                   help="Comprimento real da linha. Acessórios são tratados separadamente pelo K total.")
    with c2:
        diameter_mm = st.number_input("Diâmetro interno (mm)", min_value=1.0, value=250.0, step=5.0)
        roughness_mm = st.number_input("Rugosidade absoluta (mm)", min_value=0.0001, value=0.045, format="%.4f",
                                       help="Exemplo indicativo: aço comercial novo próximo de 0,045 mm.")
        k_total = st.number_input("Coeficiente K total dos acessórios", min_value=0.0, value=8.0, step=0.5,
                                  help="Soma dos K de curvas, válvulas, tês, entradas, saídas, reduções etc.")
    with c3:
        density = st.number_input("Densidade do fluido (kg/m³)", min_value=1.0, value=1000.0, step=10.0)
        viscosity = st.number_input("Viscosidade dinâmica (cP)", min_value=0.01, value=1.0, step=0.1)
        temp_c = st.number_input("Temperatura (°C)", min_value=0.0, max_value=200.0, value=25.0, step=1.0)

    st.subheader("Dados de sucção e NPSH")
    n1, n2, n3, n4 = st.columns(4)
    with n1:
        atm_kpa = st.number_input("Pressão atmosférica (kPa abs)", min_value=1.0, value=101.325, step=1.0)
    with n2:
        surface_pressure_g = st.number_input("Pressão na superfície (kPa man.)", value=0.0, step=5.0,
                                             help="0 para tanque aberto. Use pressão manométrica para vaso fechado.")
    with n3:
        suction_static = st.number_input("Carga estática de sucção (m)", value=2.0, step=0.5,
                                         help="Positiva com nível acima do eixo; negativa quando a bomba precisa elevar na sucção.")
    with n4:
        suction_loss = st.number_input("Perdas na sucção (m)", min_value=0.0, value=1.0, step=0.1)

    st.caption("Os resultados são atualizados automaticamente na aba 2.")

# Calculos
hyd = calc_hydraulics(q_design, static_head, length_m, diameter_mm, roughness_mm,
                      density, viscosity, k_total)
vapor_kpa = water_vapor_pressure_kpa(temp_c)
npsha = npsha_calc(atm_kpa, surface_pressure_g, suction_static, suction_loss, vapor_kpa, density)

rows = []
for _, p in pumps.iterrows():
    qop, hop, intersects = operating_point(p, q_design, static_head, hyd["hf_total"])
    eff = pump_eff(qop, p["Q_BEP_m3h"], p["Efic_BEP_pct"])
    npshr = pump_npshr(qop, p["Q_BEP_m3h"], p["NPSHr_BEP_m"])
    bep_pct = 100 * qop / p["Q_BEP_m3h"]
    shaft_kw = density * G * (qop / 3600) * hop / (eff / 100) / 1000
    motor_required = shaft_kw * (1 + motor_margin / 100)
    motor_kw = next_motor(motor_required)
    flow_error = abs(qop - q_design) / q_design * 100
    npsh_margin = npsha - npshr
    bep_ok = bep_min <= bep_pct <= bep_max
    npsh_ok = npsh_margin >= npsh_margin_min
    flow_ok = flow_error <= 5
    feasible = bool(intersects and bep_ok and npsh_ok and flow_ok)
    # Menor score e melhor. Penalidades grandes para nao conformidades.
    score = (flow_error * 0.40 + abs(100 - bep_pct) * 0.25 + (100 - eff) * 0.20
             + max(0, npsh_margin_min - npsh_margin) * 10)
    if not intersects: score += 500
    if not bep_ok: score += 80
    if not npsh_ok: score += 150
    if not flow_ok: score += 60
    rows.append({
        "Modelo": p["Modelo"], "Tipo": p["Tipo"], "Q operação (m³/h)": qop,
        "H operação (m)": hop, "Q/QBEP (%)": bep_pct, "Eficiência estimada (%)": eff,
        "NPSHr estimado (m)": npshr, "Margem NPSH (m)": npsh_margin,
        "Potência eixo (kW)": shaft_kw, "Motor sugerido (kW)": motor_kw,
        "Erro de vazão (%)": flow_error, "Viável": "SIM" if feasible else "NÃO", "Score": score
    })
ranking = pd.DataFrame(rows).sort_values(["Score", "Eficiência estimada (%)"], ascending=[True, False]).reset_index(drop=True)
ranking.insert(0, "Ranking", np.arange(1, len(ranking) + 1))
best = ranking.iloc[0]

with tab_results:
    st.subheader("Resumo hidráulico")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("HMT", f"{hyd['hmt']:.2f} m")
    m2.metric("Perda total", f"{hyd['hf_total']:.2f} m")
    m3.metric("Velocidade", f"{hyd['velocity']:.2f} m/s")
    m4.metric("Reynolds", f"{hyd['reynolds']:.0f}")
    m5.metric("NPSHa", f"{npsha:.2f} m")

    st.markdown(f"**Perda distribuída:** {hyd['hf_pipe']:.2f} m | **Perda localizada:** {hyd['hf_minor']:.2f} m | "
                f"**Fator de atrito Darcy:** {hyd['f']:.4f} | **Pressão de vapor:** {vapor_kpa:.2f} kPa abs")

    if hyd["velocity"] < 1.0:
        st.markdown('<div class="warn">Velocidade baixa. Verifique sedimentação, em especial para polpa.</div>', unsafe_allow_html=True)
    elif hyd["velocity"] > 4.5:
        st.markdown('<div class="warn">Velocidade elevada. Verifique erosão, ruído, golpe de aríete e custo energético.</div>', unsafe_allow_html=True)

    st.subheader("Melhor alternativa do banco")
    if best["Viável"] == "SIM":
        st.markdown(f'<div class="good"><b>{best["Modelo"]}</b> atende aos critérios configurados no ponto calculado.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="bad"><b>{best["Modelo"]}</b> é apenas a alternativa de menor score. Nenhuma garantia de adequação: confira as não conformidades no ranking.</div>', unsafe_allow_html=True)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Ponto de operação", f"{best['Q operação (m³/h)']:.1f} m³/h", f"{best['H operação (m)']:.1f} m")
    r2.metric("Posição em relação ao BEP", f"{best['Q/QBEP (%)']:.1f}%")
    r3.metric("Eficiência estimada", f"{best['Eficiência estimada (%)']:.1f}%")
    r4.metric("Motor sugerido", f"{best['Motor sugerido (kW)']:.1f} kW")

    # Grafico
    fig = go.Figure()
    q_curve_max = max(float(pumps["Q_max_m3h"].max()), q_design * 1.35)
    qsys = np.linspace(0, q_curve_max, 250)
    hsys = [system_head(q, q_design, static_head, hyd["hf_total"]) for q in qsys]
    fig.add_trace(go.Scatter(x=qsys, y=hsys, mode="lines", name="Curva do sistema", line=dict(width=4, color="#111827")))
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    for i, (_, p) in enumerate(pumps.iterrows()):
        qp = np.linspace(0, float(p["Q_max_m3h"]), 180)
        hp = [max(0, pump_head(q, p["H_shutoff_m"], p["Q_BEP_m3h"], p["H_BEP_m"],
                              p["Q_max_m3h"], p["H_at_Qmax_m"])) for q in qp]
        fig.add_trace(go.Scatter(x=qp, y=hp, mode="lines", name=str(p["Modelo"]),
                                 line=dict(width=2, color=colors[i % len(colors)])))
        fig.add_trace(go.Scatter(x=[p["Q_BEP_m3h"]], y=[p["H_BEP_m"]], mode="markers",
                                 marker=dict(size=9, symbol="diamond", color=colors[i % len(colors)]),
                                 name=f"BEP {p['Modelo']}", showlegend=False,
                                 hovertemplate="BEP<br>Q=%{x:.1f}<br>H=%{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[best["Q operação (m³/h)"]], y=[best["H operação (m)"]], mode="markers",
                             marker=dict(size=15, color="#e31a1c", symbol="x"), name="Ponto selecionado"))
    fig.update_layout(title="Curvas das bombas e curva do sistema", xaxis_title="Vazão (m³/h)",
                      yaxis_title="Altura manométrica (m)", hovermode="x unified", height=610,
                      legend=dict(orientation="h", yanchor="bottom", y=-0.32, xanchor="left", x=0))
    st.plotly_chart(fig, use_container_width=True)

    show_cols = ["Ranking", "Modelo", "Q operação (m³/h)", "H operação (m)", "Q/QBEP (%)",
                 "Eficiência estimada (%)", "NPSHr estimado (m)", "Margem NPSH (m)",
                 "Potência eixo (kW)", "Motor sugerido (kW)", "Erro de vazão (%)", "Viável"]
    st.dataframe(ranking[show_cols].style.format({c: "{:.2f}" for c in show_cols if c not in ["Ranking", "Modelo", "Viável"]}),
                 use_container_width=True, hide_index=True)

    csv_result = ranking[show_cols].to_csv(index=False).encode("utf-8-sig")
    st.download_button("Baixar ranking em CSV", csv_result, "ranking_bombas.csv", "text/csv")

    st.warning("Seleção preliminar: valide curva oficial, diâmetro do rotor, rotação, faixa operacional permitida, potência não sobrecarregável, NPSH3, selo, materiais, esforços nos bocais, transientes e requisitos da API 610/ISO 5199 quando aplicáveis.")

with tab_bank:
    st.subheader("Banco de bombas")
    st.dataframe(pumps, use_container_width=True, hide_index=True)
    st.download_button("Baixar modelo CSV", DEFAULT_PUMPS.to_csv(index=False).encode("utf-8-sig"),
                       "modelo_banco_bombas.csv", "text/csv")
    st.markdown("""
**Como cadastrar curvas:** cada linha representa uma bomba por três pontos de altura, além do BEP. Para seleção final, substitua o banco demonstrativo por dados oficiais do fabricante e, idealmente, evolua o algoritmo para interpolar a curva completa Q × H × eficiência × NPSHr.

- `H_shutoff_m`: altura aproximada em vazão zero.
- `Q_BEP_m3h` e `H_BEP_m`: ponto de melhor eficiência.
- `Q_max_m3h` e `H_at_Qmax_m`: extremo direito permitido da curva.
- `Efic_BEP_pct`: eficiência máxima no BEP.
- `NPSHr_BEP_m`: NPSH requerido no BEP.
""")

with tab_help:
    st.subheader("Descrição dos dados e critérios")
    definitions = pd.DataFrame([
        ["Vazão de projeto", "m³/h", "Demanda hidráulica do processo no cenário analisado. Avalie mínimo, normal e máximo."],
        ["Carga estática", "m", "Diferença de carga piezométrica entre destino e origem, sem incluir atrito."],
        ["Comprimento", "m", "Comprimento físico da linha usado na perda distribuída de Darcy-Weisbach."],
        ["Diâmetro interno", "mm", "Diâmetro hidráulico real. Não use apenas o diâmetro nominal."],
        ["Rugosidade", "mm", "Representa a condição da parede interna; incrustação e desgaste elevam a perda."],
        ["K total", "-", "Soma dos coeficientes de perdas localizadas de válvulas, curvas, tês, entradas e reduções."],
        ["Densidade", "kg/m³", "Afeta pressão, potência e conversão de pressão para metros de fluido."],
        ["Viscosidade", "cP", "Afeta Reynolds e fator de atrito. Fluidos viscosos exigem correções específicas na bomba."],
        ["HMT", "m", "Carga estática mais perdas distribuídas e localizadas no ponto de projeto."],
        ["NPSHa", "m", "NPSH disponível no sistema: pressão absoluta na sucção menos pressão de vapor e perdas."],
        ["NPSHr", "m", "NPSH requerido estimado da bomba. Deve ser substituído pela curva oficial do fabricante."],
        ["BEP", "%", "Best Efficiency Point. A posição Q/QBEP indica quão distante a operação está do ponto ótimo."],
        ["Potência no eixo", "kW", "Potência hidráulica dividida pela eficiência estimada da bomba."],
        ["Motor sugerido", "kW", "Próxima potência padronizada acima da potência no eixo acrescida da margem configurada."],
        ["Score", "-", "Índice comparativo que penaliza erro de vazão, afastamento do BEP, baixa eficiência e NPSH insuficiente."],
    ], columns=["Dado", "Unidade", "Descrição"])
    st.dataframe(definitions, use_container_width=True, hide_index=True)
    st.markdown("""
### Lógica de seleção
1. Calcula-se a curva do sistema por `H(Q) = Hestática + K·Q²`.
2. Para cada bomba, procura-se a interseção entre a curva da bomba e a curva do sistema.
3. Verificam-se erro de vazão, faixa em relação ao BEP, margem de NPSH e eficiência.
4. Calculam-se potência no eixo e motor padronizado com margem.
5. O ranking prioriza atendimento hidráulico e segurança de NPSH. Uma bomba marcada como **NÃO viável** não deve ser selecionada apenas por estar em primeiro lugar.

### Limitações importantes
- O banco padrão é **demonstrativo e sintético**, sem associação a modelos comerciais.
- Para polpa mineral, o cálculo não substitui método de Wilson, Hydraulic Institute ou correções específicas do fabricante.
- A ferramenta não calcula transientes, golpe de aríete, velocidade crítica de deposição, vida de desgaste, empuxo axial/radial ou esforços de tubulação.
- A seleção final deve usar curvas certificadas e análise dos cenários mínimo, normal e máximo.
""")
