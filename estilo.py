"""Identidade visual do Radar de Mercado (tema escuro, 'sala de análise').

Paleta de dados validada para fundo escuro (CVD e contraste):
  abaixo do mercado (oportunidade) = ciano-esverdeado  #00A888
  acima do mercado                 = laranja           #E76624
  tipos de transferência           = azul #338CED, âmbar #D28E05, violeta #9887EF, cinza #5B6B74
A cor nunca carrega a informação sozinha: sinais (+/−) e setas acompanham sempre.
"""
import html

import plotly.graph_objects as go
import plotly.io as pio

BG, SURFACE, RAISED, LINE = "#0F1418", "#151C21", "#1C252B", "#26323A"
TEXT, MUTED, FAINT = "#E6EDEF", "#8B9BA4", "#56656E"
ACCENT = "#2EE6B0"          # interface (botões, navegação), não dados
ABAIXO, ACIMA = "#00A888", "#E76624"
T_DEF, T_EMP, T_FIM, T_OUT = "#338CED", "#D28E05", "#9887EF", "#5B6B74"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,300..800&display=swap');
html, body, [class*="st-"], .stMarkdown, button, input, textarea, select {{
  font-family: 'Archivo', system-ui, sans-serif !important; font-variant-numeric: tabular-nums;
}}
[data-testid="stIconMaterial"], span[class*="material-symbols"], .material-symbols-rounded {{
  font-family: 'Material Symbols Rounded' !important; font-variant-numeric: normal; }}
[data-testid="stAppViewContainer"] {{ background: {BG}; }}
[data-testid="stHeader"] {{ background: {BG}F2; backdrop-filter: blur(6px); border-bottom: 1px solid {LINE}; }}
.block-container {{ padding-top: 4.2rem; max-width: 1280px; }}
h1, h2, h3 {{ font-stretch: 118%; letter-spacing: -0.01em; color: {TEXT}; }}
h2 {{ font-size: 1.35rem !important; font-weight: 700 !important; margin-top: .6rem; }}
h3 {{ font-size: 1.05rem !important; font-weight: 650 !important; }}
p, li, label, .stCaption {{ color: {MUTED}; }}
hr {{ border-color: {LINE} !important; }}

/* navegação no topo */
[data-testid="stTopNavLink"] {{ border-radius: 6px; }}
[data-testid="stTopNavLink"][aria-current="page"] span {{ color: {ACCENT} !important; font-weight: 650; }}

/* cabeçalho de página */
.hero {{ position: relative; padding: 26px 30px 24px; margin: 0 0 22px; border: 1px solid {LINE};
  border-radius: 14px; overflow: hidden;
  background:
    radial-gradient(circle at 100% 50%, transparent 118px, {LINE}66 119px, {LINE}66 120px, transparent 121px),
    linear-gradient(90deg, transparent calc(100% - 1px), {LINE}66 calc(100% - 1px)) right / 1px 100% no-repeat,
    {SURFACE}; }}
.hero h1 {{ font-size: clamp(2rem, 4vw, 3.1rem); font-weight: 760; font-stretch: 122%; line-height: .98;
  margin: 0; padding: 0; }}
.hero p {{ margin: 10px 0 0; max-width: 62ch; font-size: 1.02rem; color: {MUTED}; }}
.hero .meta {{ position: absolute; right: 30px; top: 28px; text-align: right; font-size: .82rem; color: {FAINT}; }}
.hero .meta b {{ color: {TEXT}; font-weight: 600; }}

/* faixa de números */
.strip {{ display: flex; gap: 0; margin: 4px 0 18px; border-top: 1px solid {LINE}; border-bottom: 1px solid {LINE}; }}
.strip > div {{ flex: 1; padding: 14px 18px 12px; border-left: 1px solid {LINE}; }}
.strip > div:first-child {{ border-left: 0; padding-left: 2px; }}
.strip .n {{ font-size: 2rem; font-weight: 720; font-stretch: 112%; color: {TEXT}; line-height: 1; }}
.strip .n.pos {{ color: {ABAIXO}; }} .strip .n.neg {{ color: {ACIMA}; }}
.strip .l {{ font-size: .85rem; color: {MUTED}; margin-top: 6px; }}

/* ficha do jogador */
.ficha {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 0; border: 1px solid {LINE};
  border-radius: 12px; background: {SURFACE}; margin: 6px 0 22px; }}
.ficha > div {{ padding: 12px 16px; border-left: 1px solid {LINE}; }}
.ficha > div:first-child {{ border-left: 0; }}
.ficha .l {{ font-size: .78rem; color: {FAINT}; }}
.ficha .v {{ font-size: 1.05rem; color: {TEXT}; font-weight: 600; margin-top: 2px; }}
@media (max-width: 800px) {{ .ficha {{ grid-template-columns: repeat(3, 1fr); }}
  .ficha > div:nth-child(4) {{ border-left: 0; }} .hero .meta {{ position: static; text-align: left; margin-top: 10px; }} }}

.nome-jog {{ font-size: clamp(2.2rem, 5vw, 3.6rem); font-weight: 780; font-stretch: 124%; line-height: .95;
  color: {TEXT}; margin: 6px 0 6px; letter-spacing: -0.015em; }}
.sub-jog {{ color: {MUTED}; font-size: 1.05rem; }}
.sub-jog b {{ color: {TEXT}; font-weight: 600; }}

/* veredito + régua de valor */
.veredito {{ border: 1px solid {LINE}; border-radius: 14px; background: {SURFACE}; padding: 20px 24px 14px; margin-bottom: 8px; }}
.veredito .topo {{ display: flex; gap: 34px; align-items: flex-end; flex-wrap: wrap; }}
.veredito .k {{ font-size: .82rem; color: {FAINT}; }}
.veredito .val {{ font-size: 1.9rem; font-weight: 720; font-stretch: 112%; color: {TEXT}; line-height: 1.05; }}
.veredito .val.mod {{ color: {ABAIXO}; }} .veredito .val.mod.acima {{ color: {ACIMA}; }}
.veredito .frase {{ margin-left: auto; max-width: 420px; color: {TEXT}; font-size: .98rem; line-height: 1.45; }}
.veredito .frase small {{ display: block; color: {MUTED}; margin-top: 4px; font-size: .84rem; }}

/* componentes invisíveis (leitura/gravação dos favoritos no navegador) */
[data-testid="stElementContainer"]:has(iframe[title*="streamlit_js_eval"]),
.element-container:has(iframe[title*="streamlit_js_eval"]) {{ height: 0 !important; margin: 0 !important;
  overflow: hidden; position: absolute; }}
button[kind="primary"] p, [data-testid="stBaseButton-primary"] p {{ color: {BG} !important; font-weight: 650; }}
.nota {{ color: {FAINT}; font-size: .84rem; margin-top: -4px; }}
[data-testid="stMetricValue"] {{ font-stretch: 112%; font-weight: 700; }}
[data-testid="stExpander"] details {{ border-color: {LINE}; background: {SURFACE}; border-radius: 12px; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 10px; }}
</style>
"""


def plotly_tema():
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family="Archivo, system-ui, sans-serif", color=MUTED, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE, tickcolor=LINE),
        yaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE, tickcolor=LINE),
        hoverlabel=dict(bgcolor=RAISED, bordercolor=LINE, font=dict(color=TEXT, family="Archivo")),
        legend=dict(font=dict(color=MUTED)), margin=dict(l=0, r=10, t=10, b=0),
        title=dict(font=dict(color=TEXT, size=15)),
    )
    pio.templates["radar"] = t
    pio.templates.default = "radar"


LOG_TICKS = [1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 3e8]
LOG_TEXT = ["€ 10 mil", "€ 30 mil", "€ 100 mil", "€ 300 mil", "€ 1 mi", "€ 3 mi", "€ 10 mi", "€ 30 mi",
            "€ 100 mi", "€ 300 mi"]


def eixo_log(esparso=False, **kw):
    v, t = (LOG_TICKS[::2], LOG_TEXT[::2]) if esparso else (LOG_TICKS, LOG_TEXT)
    return dict(type="log", tickvals=v, ticktext=t, **kw)


def esc(x) -> str:
    return html.escape(str(x))


def hero(titulo, texto, meta_html=""):
    return (f'<div class="hero"><h1>{esc(titulo)}</h1><p>{esc(texto)}</p>'
            f'{f"<div class=meta>{meta_html}</div>" if meta_html else ""}</div>')


def faixa(itens):
    """itens = [(numero, rótulo, classe)]"""
    cel = "".join(f'<div><div class="n {c}">{esc(n)}</div><div class="l">{esc(l)}</div></div>' for n, l, c in itens)
    return f'<div class="strip">{cel}</div>'
