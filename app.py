"""Radar de Mercado: valor de mercado e monitoramento em 31 ligas (Streamlit)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import estilo as E
from streamlit_js_eval import streamlit_js_eval

ASSETS = Path(__file__).parent / "assets"
st.set_page_config(page_title="Radar de Mercado", page_icon=str(ASSETS / "favicon_64.png"), layout="wide")
st.logo(str(ASSETS / "logo_nav.png"), size="large")
st.markdown(E.CSS, unsafe_allow_html=True)
E.plotly_tema()
CFG = {"displayModeBar": False}

D = Path(__file__).parent / "data" / "processed"
TIPOS = {
    "definitiva_com_valor": "Definitiva com valor", "definitiva_valor_nao_divulgado": "Definitiva, valor não divulgado",
    "definitiva_sem_custo": "Definitiva sem custo", "compra_apos_emprestimo": "Compra após empréstimo",
    "emprestimo": "Empréstimo", "emprestimo_com_taxa": "Empréstimo com taxa", "fim_emprestimo": "Fim de empréstimo",
    "sem_informacao": "Sem informação", "outro": "Outro",
}
GRUPO_TIPO = {"definitiva_com_valor": "Definitiva", "definitiva_valor_nao_divulgado": "Definitiva",
              "definitiva_sem_custo": "Definitiva", "compra_apos_emprestimo": "Definitiva",
              "emprestimo": "Empréstimo", "emprestimo_com_taxa": "Empréstimo", "fim_emprestimo": "Fim de empréstimo"}
COR_GRUPO = {"Definitiva": E.T_DEF, "Empréstimo": E.T_EMP, "Fim de empréstimo": E.T_FIM, "Outro": E.T_OUT}
POS_PT = {"Goalkeeper": "Goleiro", "Centre-Back": "Zagueiro", "Left-Back": "Lateral esquerdo",
          "Right-Back": "Lateral direito", "Defensive Midfield": "Volante", "Central Midfield": "Meia central",
          "Attacking Midfield": "Meia ofensivo", "Left Midfield": "Meia esquerda", "Right Midfield": "Meia direita",
          "Left Winger": "Ponta esquerda", "Right Winger": "Ponta direita", "Centre-Forward": "Centroavante",
          "Second Striker": "Segundo atacante"}
GRUPO_POS = {"Goalkeeper": "Goleiro", "Centre-Back": "Zagueiro", "Left-Back": "Lateral", "Right-Back": "Lateral",
             "Defensive Midfield": "Volante", "Central Midfield": "Meia", "Attacking Midfield": "Meia",
             "Left Midfield": "Meia", "Right Midfield": "Meia", "Left Winger": "Ponta", "Right Winger": "Ponta",
             "Centre-Forward": "Atacante", "Second Striker": "Atacante"}
ORDEM_POS = ["Goleiro", "Zagueiro", "Lateral", "Volante", "Meia", "Ponta", "Atacante"]


# ------------------------------------------------------------------ dados
@st.cache_data(show_spinner="Carregando dados…")
def carregar(versao):
    """`versao` = data de modificação dos arquivos: quando a atualização semanal chega, o cache é refeito."""
    A = pd.read_csv(D / "jogadores_atual.csv")
    P = pd.read_csv(D / "previsoes.csv")
    V = pd.read_csv(D / "variacao_valor.csv")
    PC = pd.read_csv(D / "percentis.csv")
    J = (A.merge(P, on="jogador_id", how="left").merge(V, on="jogador_id", how="left")
          .merge(PC, on="jogador_id", how="left"))
    if (D / "olheiro.csv").exists():
        J = J.merge(pd.read_csv(D / "olheiro.csv"), on="jogador_id", how="left")
    J["posicao_pt"] = J.posicao.map(POS_PT).fillna(J.posicao)
    J["grupo_pos"] = J.posicao.map(GRUPO_POS)
    J["rotulo"] = J.nome + "  (" + J.clube.fillna("") + ")"
    H = pd.read_csv(D / "historico_valores.csv", parse_dates=["data"])
    T = pd.read_csv(D / "transferencias.csv", parse_dates=["data"], low_memory=False)
    for c in ("valor_pago_eur", "valor_mercado_eur"):
        T[c] = pd.to_numeric(T[c], errors="coerce")
    T["tipo_pt"] = T.tipo.map(TIPOS).fillna("Outro")
    T["grupo"] = T.tipo.map(GRUPO_TIPO).fillna("Outro")
    T["estimado"] = T.tipo_estimado.astype(str).str.lower().eq("true")
    S = pd.read_csv(D / "similares.csv")
    PF = pd.read_csv(D / "perfis.csv")
    BT = json.loads((D / "backtest.json").read_text(encoding="utf-8")) if (D / "backtest.json").exists() else None
    BTJ = pd.read_csv(D / "backtest_jogadores.csv") if (D / "backtest_jogadores.csv").exists() else None
    M = json.loads((D / "metricas_modelo.json").read_text(encoding="utf-8"))
    OL = json.loads((D / "olheiro.json").read_text(encoding="utf-8")) if (D / "olheiro.json").exists() else None
    return J, H, T, S, M, PF, BT, BTJ, OL


J, H, T, S, M, PF, BT, BTJ, OL = carregar(max(f.stat().st_mtime for f in D.glob("*")))
FEATS = [c for c in PF.columns if c not in ("jogador_id", "grupo_posicao")]


# ------------------------------------------------------------------ favoritos (salvos no navegador)
CHAVE_FAV = "radar_mercado_favoritos"


def carregar_favoritos():
    """Lê a lista salva no localStorage do navegador (chega na 2ª execução do script)."""
    if "favs" in st.session_state:
        return
    raw = streamlit_js_eval(js_expressions=f"localStorage.getItem('{CHAVE_FAV}') || '[]'", key="ler_favs")
    if raw is not None:
        try:
            st.session_state["favs"] = [int(x) for x in json.loads(raw)]
        except (ValueError, TypeError):
            st.session_state["favs"] = []


def salvar_favoritos():
    n = st.session_state.get("_fav_n", 0) + 1
    st.session_state["_fav_n"] = n
    st.session_state["_fav_pendente"] = json.dumps(st.session_state.get("favs", []))


def gravar_pendente():
    if "_fav_pendente" in st.session_state:
        js = st.session_state.pop("_fav_pendente").replace("'", "")
        streamlit_js_eval(js_expressions=f"localStorage.setItem('{CHAVE_FAV}', '{js}')",
                          key=f"gravar_favs_{st.session_state['_fav_n']}")


def alternar_favorito(jid):
    favs = st.session_state.setdefault("favs", [])
    if jid in favs:
        favs.remove(jid)
    else:
        favs.append(jid)
    salvar_favoritos()


def parecidos(alvo, n):
    """Os n jogadores do mesmo grupo de posição com o perfil mais parecido (cosseno no perfil padronizado)."""
    linha = PF[PF.jogador_id == alvo]
    if linha.empty:
        return pd.Series(dtype=float)
    g = PF[PF.grupo_posicao == linha.grupo_posicao.iloc[0]]
    X = g[FEATS].values
    v = linha[FEATS].values[0]
    sim = (X @ v) / (np.linalg.norm(X, axis=1) * np.linalg.norm(v) + 1e-9)
    s = pd.Series(sim, index=g.jogador_id).drop(alvo, errors="ignore")
    return s.sort_values(ascending=False).head(n)
DATA_COLETA = pd.to_datetime(J.data_coleta.max())
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
DATA_TXT = f"{DATA_COLETA.day} {MESES[DATA_COLETA.month - 1]} {DATA_COLETA.year}"
META = f"Atualizado em <b>{DATA_TXT}</b><br>{J.liga.nunique()} ligas, {J.continente.nunique()} regiões"


def eur(v, curto=False):
    if pd.isna(v):
        return "–"
    v = float(v)
    if abs(v) >= 1e9:
        return f"€ {v / 1e9:.1f} bi".replace(".", ",")
    if abs(v) >= 1e6:
        s = f"{v / 1e6:.1f}".replace(".", ",")
        return f"€ {s} mi"
    if abs(v) >= 1e3:
        return f"€ {v / 1e3:.0f} mil"
    return f"€ {v:.0f}"


def abrir_jogador(jid):
    st.session_state["jogador_id"] = int(jid)
    st.switch_page(PG_JOGADOR)


def filtros(df, chave, com_valor=True, valor_min=0.0):
    c1, c2, c3, c4 = st.columns([1.1, 1.6, 1.3, 1.5])
    regioes = c1.multiselect("Região", sorted(df.continente.dropna().unique()), key=f"{chave}_reg", placeholder="Todas")
    base = df[df.continente.isin(regioes)] if regioes else df
    ligas = c2.multiselect("Liga", sorted((base.nome_liga + " (" + base.pais_pt + ")").dropna().unique()),
                           key=f"{chave}_liga", placeholder="Todas")
    pos = c3.multiselect("Posição", ORDEM_POS, key=f"{chave}_pos", placeholder="Todas")
    idade = c4.slider("Idade", 15, 42, (16, 40), key=f"{chave}_idade")
    out = base
    if ligas:
        out = out[(out.nome_liga + " (" + out.pais_pt + ")").isin(ligas)]
    if pos:
        out = out[out.grupo_pos.isin(pos)]
    out = out[out.idade.between(*idade)]
    if com_valor:
        opc = [0, 0.25e6, 0.5e6, 1e6, 2e6, 5e6, 10e6, 20e6, 50e6, 100e6, 300e6]
        v1, v2 = st.select_slider("Valor de mercado", options=opc, value=(valor_min, 300e6), format_func=eur,
                                  key=f"{chave}_valor",
                                  help="Valores muito baixos costumam ser de jogadores que o Transfermarkt ainda não reavaliou.")
        out = out[out.valor_mercado_eur.between(v1, v2)]
    return out


# ------------------------------------------------------------------ Radar
def pagina_radar():
    st.markdown(E.hero("Radar de mercado",
                       "Jogadores que os números colocam acima do valor de mercado. Cada um foi estimado por um "
                       "modelo que nunca viu ninguém do clube dele.", META), unsafe_allow_html=True)
    base = J[J.valor_previsto_eur.notna()]
    ids = J.sort_values("valor_mercado_eur", ascending=False).jogador_id.tolist()
    rot = dict(zip(J.jogador_id, J.rotulo))
    with st.expander("Filtros", expanded=True):
        p1, p2 = st.columns([2.2, 1])
        alvo_pre = st.session_state.get("parecido_com")
        alvo = p1.selectbox("Parecidos com", ids, index=ids.index(alvo_pre) if alvo_pre in ids else None,
                            format_func=lambda i: rot.get(i, str(i)), placeholder="Escolha um jogador (opcional)",
                            help="Mostra os jogadores de perfil mais parecido na mesma posição: idade, minutos, titularidade, "
                                 "nível do clube, altura e estatísticas avançadas (xG, xA, ações defensivas, passes, "
                                 "dribles e nota).")
        st.session_state["parecido_com"] = alvo
        n_par = p2.slider("Quantos parecidos", 10, 100, 30, step=10, disabled=alvo is None)
        df = filtros(base, "radar", valor_min=0.0 if alvo else 0.5e6)
        c1, c2, c3 = st.columns([1.4, 1.4, 1.6])
        min_min = c1.slider("Minutos mínimos na liga", 0, 3000, 0 if alvo else 600, step=100)
        gap_min = c2.slider("Modelo acima do mercado em pelo menos", -100, 200, -100 if alvo else 30, step=10,
                            format="%d%%")
        robusto = c3.toggle("Só oportunidades robustas", alvo is None,
                            help="Até o cenário pessimista do modelo (p10) fica acima do valor de mercado.")
    df = df[(df.minutos >= min_min) & (df.gap_pct >= gap_min)]
    if robusto:
        df = df[df.previsto_p10_eur > df.valor_mercado_eur]
    if alvo is not None:
        sim = parecidos(alvo, n_par)
        df = df[df.jogador_id.isin(sim.index)].copy()
        df["semelhanca"] = df.jogador_id.map(sim)
        df = df.sort_values("semelhanca", ascending=False)
        st.markdown(f'<div class="nota" style="margin:2px 0 10px">Mostrando os mais parecidos com '
                    f'<b style="color:{E.TEXT}">{E.esc(rot.get(alvo))}</b>, do mais ao menos parecido. Os filtros '
                    f'acima continuam valendo.</div>', unsafe_allow_html=True)
    else:
        df = df.sort_values("gap_pct", ascending=False)
    st.markdown(E.faixa([
        (f"{len(df):,}".replace(",", "."), "jogadores parecidos com os filtros atuais" if alvo is not None
         else "oportunidades com os filtros atuais", ""),
        (df.liga.nunique(), "ligas representadas", ""),
        (f"{df.gap_pct.median():+.0f}%" if len(df) else "–", "diferença mediana para o mercado",
         "pos" if len(df) and df.gap_pct.median() > 0 else "neg"),
        (eur(df.valor_mercado_eur.median()) if len(df) else "–", "valor de mercado mediano", ""),
    ]), unsafe_allow_html=True)
    if df.empty:
        st.info("Nenhum jogador com esses filtros. Reduza os minutos mínimos ou a diferença exigida.")
        return

    st.markdown("## " + ("Mercado e modelo dos mais parecidos" if alvo is not None
                         else "Onde o mercado e o modelo mais discordam"))
    st.markdown('<div class="nota">Círculo vazio: valor de mercado. Ponto cheio: valor do modelo. Faixa: '
                'cenário pessimista a otimista. Clique em um jogador para abrir a análise.</div>', unsafe_allow_html=True)
    top = df.head(18).iloc[::-1]
    nomes = top.nome + "  ·  " + top.clube.fillna("")
    fig = go.Figure()
    for (_, r), n in zip(top.iterrows(), nomes):
        fig.add_trace(go.Scatter(x=[r.previsto_p10_eur, r.previsto_p90_eur], y=[n, n], mode="lines",
                                 line=dict(color=E.ABAIXO if r.gap_pct >= 0 else E.ACIMA, width=9), opacity=.22,
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=[r.valor_mercado_eur, r.valor_previsto_eur], y=[n, n], mode="lines",
                                 line=dict(color=E.FAINT, width=1.5), hoverinfo="skip", showlegend=False))
    cd = np.c_[top.jogador_id, top.gap_pct, top.idade.round(0), top.posicao_pt, top.nome_liga]
    fig.add_trace(go.Scatter(x=top.valor_mercado_eur, y=nomes, mode="markers", name="Mercado", customdata=cd,
                             marker=dict(size=11, color=E.BG, line=dict(color=E.MUTED, width=2)),
                             hovertemplate="%{customdata[3]}, %{customdata[2]} anos, %{customdata[4]}"
                                           "<br>Mercado € %{x:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=top.valor_previsto_eur, y=nomes, mode="markers+text", name="Modelo", customdata=cd,
                             text=[f"{g:+.0f}%" for g in top.gap_pct], textposition="middle right",
                             textfont=dict(color=E.TEXT, size=11),
                             marker=dict(size=12, color=np.where(top.gap_pct >= 0, E.ABAIXO, E.ACIMA),
                                         line=dict(color=E.BG, width=2)),
                             hovertemplate="Modelo € %{x:,.0f}<br>%{customdata[1]:+.0f}% sobre o mercado<extra></extra>"))
    fig.update_layout(height=620, showlegend=False, margin=dict(l=0, r=60, t=10, b=0),
                      xaxis=E.eixo_log(title="Valor (escala logarítmica)", showgrid=True),
                      yaxis=dict(showgrid=False, tickfont=dict(color=E.TEXT, size=12)), hovermode="closest")
    ev = st.plotly_chart(fig, config=CFG, on_select="rerun", selection_mode="points", key="halteres",
                         width="stretch")
    pts = (ev.selection or {}).get("points", []) if ev else []
    if pts and pts[0].get("customdata"):
        abrir_jogador(pts[0]["customdata"][0])

    st.markdown("## Lista completa")
    show = pd.DataFrame({
        "Jogador": df.nome, "Idade": df.idade.round(0).astype("Int64"), "Posição": df.posicao_pt,
        "Clube": df.clube, "Liga": df.nome_liga, "Minutos": df.minutos.astype("Int64"),
        "G+A": (df.gols + df.assistencias).astype("Int64"),
        "Mercado": df.valor_mercado_eur / 1e6, "Modelo": df.valor_previsto_eur / 1e6,
        "Diferença": df.gap_pct, "Contrato até": pd.to_datetime(df.contrato_ate).dt.strftime("%m/%Y"),
    })
    if "recomendacao" in df:
        show.insert(1, "Olheiro", df.recomendacao.fillna("").values)
    if alvo is not None:
        show.insert(1, "Semelhança", df.semelhanca.values)
    favs = set(st.session_state.get("favs", []))
    show.insert(0, "★", np.where(df.jogador_id.isin(favs), "★", ""))
    ev = st.dataframe(show, hide_index=True, width="stretch", height=460, on_select="rerun",
                      selection_mode="single-row",
                      column_config={"Mercado": st.column_config.NumberColumn(format="€ %.1f mi"),
                                     "Modelo": st.column_config.NumberColumn(format="€ %.1f mi"),
                                     "Diferença": st.column_config.NumberColumn(format="%+.0f%%"),
                                     "Semelhança": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                   format="%.2f"),
                                     "★": st.column_config.TextColumn(width=30)})
    if ev.selection.rows:
        abrir_jogador(df.iloc[ev.selection.rows[0]].jogador_id)


# ------------------------------------------------------------------ Jogador
POS_AVANC = {
    "Goleiro": ["fm_pct_defesas", "fm_defesas_p90", "fm_gols_evitados_p90", "fm_passes_p90", "fm_lancamentos_p90", "fm_nota"],
    "Zagueiro": ["fm_acoes_def_p90", "fm_intercept_p90", "fm_cortes_p90", "fm_desarmes_p90", "fm_passes_p90",
                 "fm_quebra_linha_p90", "fm_lancamentos_p90", "fm_nota"],
    "Lateral": ["fm_acoes_def_p90", "fm_desarmes_p90", "fm_xa_p90", "fm_chances_p90", "fm_dribles_p90",
                "fm_passes_p90", "fm_nota"],
    "Volante": ["fm_acoes_def_p90", "fm_desarmes_p90", "fm_intercept_p90", "fm_recuperacoes_p90", "fm_passes_p90",
                "fm_quebra_linha_p90", "fm_nota"],
    "Meia": ["fm_xa_p90", "fm_chances_p90", "fm_quebra_linha_p90", "fm_passes_p90", "fm_xg_p90", "fm_dribles_p90",
             "fm_nota"],
    "Ponta": ["fm_xg_p90", "fm_xa_p90", "fm_dribles_p90", "fm_chances_p90", "fm_toques_area_p90", "fm_roubadas_p90",
              "fm_nota"],
    "Atacante": ["fm_xg_p90", "fm_finalizacoes_p90", "fm_toques_area_p90", "fm_xa_p90", "fm_grandes_chances_p90",
                 "fm_nota"],
}
def regua(p):
    """A régua de valor: mercado x modelo, com a faixa de incerteza."""
    acima = p.valor_previsto_eur < p.valor_mercado_eur
    cor = E.ACIMA if acima else E.ABAIXO
    lo = min(p.previsto_p10_eur, p.valor_mercado_eur) / 2.2
    hi = max(p.previsto_p90_eur, p.valor_mercado_eur) * 2.2
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[p.previsto_p10_eur, p.previsto_p90_eur], y=[0, 0], mode="lines",
                             line=dict(color=cor, width=22), opacity=.2, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[p.valor_mercado_eur, p.valor_previsto_eur], y=[0, 0], mode="lines",
                             line=dict(color=E.MUTED, width=1.5, dash="dot"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[p.valor_mercado_eur], y=[0], mode="markers+text", text=["Mercado"],
                             textposition="bottom center", textfont=dict(color=E.MUTED),
                             marker=dict(size=18, color=E.BG, line=dict(color=E.TEXT, width=2.5)),
                             hovertemplate="Mercado € %{x:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[p.valor_previsto_eur], y=[0], mode="markers+text", text=["Modelo"],
                             textposition="top center", textfont=dict(color=cor),
                             marker=dict(size=18, color=cor, line=dict(color=E.BG, width=3)),
                             hovertemplate="Modelo € %{x:,.0f}<extra></extra>"))
    fig.update_layout(height=150, showlegend=False, margin=dict(l=10, r=10, t=24, b=6),
                      xaxis=E.eixo_log(range=[np.log10(lo), np.log10(hi)], showgrid=False, showline=False,
                                       ticks="outside"),
                      yaxis=dict(visible=False, range=[-1, 1]))
    return fig


# ------------------------------------------------------------------ relatório de olheiro
COR_REC = {"Contratar": E.ABAIXO, "Observar": "#D28E05", "Preço justo": E.MUTED, "Caro": E.ACIMA,
           "Inconclusivo": E.FAINT}
ROT_COMP = {"gols_p90": "gols por 90 (Transfermarkt)", "assist_p90": "assistências por 90 (Transfermarkt)"}


def cor_atributo(v):
    return E.ABAIXO if v >= 15 else (E.TEXT if v >= 11 else (E.MUTED if v >= 6 else E.ACIMA))


def chips(txt, cor):
    itens = [t for t in str(txt).split(" | ") if t and t != "nan"]
    if not itens:
        return f'<span style="color:{E.FAINT}">nenhum destaque</span>'
    return " ".join(f'<span style="display:inline-block;padding:3px 10px;margin:2px 4px 2px 0;border-radius:99px;'
                    f'border:1px solid {cor};color:{cor};font-size:.85rem">{E.esc(t)}</span>' for t in itens)


def bloco_potencial(p):
    vp = OL.get("validacao_potencial", {})
    n = f"{int(p.pot_n):,}".replace(",", ".")
    k = f"color:{E.FAINT};font-size:.78rem"
    v = "font-size:1.25rem;font-weight:650"
    return (f'<div style="margin-top:18px;border-top:1px solid {E.LINE};padding-top:12px">'
            f'<div style="color:{E.MUTED};font-size:.8rem">POTENCIAL: PICO DE VALOR NOS PRÓXIMOS 4 ANOS</div>'
            f'<div style="display:flex;gap:26px;margin-top:6px;flex-wrap:wrap">'
            f'<div><div style="{k}">Hoje</div><div style="{v}">{eur(p.valor_mercado_eur)}</div></div>'
            f'<div><div style="{k}">Faixa provável</div><div style="{v};color:{E.ABAIXO}">'
            f'{eur(p.pot_p25_eur)} a {eur(p.pot_p75_eur)}</div></div>'
            f'<div><div style="{k}">Mediana</div><div style="{v}">{eur(p.pot_p50_eur)}</div></div></div>'
            f'<div class="nota" style="margin-top:8px">Baseado em {n} jogadores do histórico (2013-2022) com a mesma '
            f'posição e idade e valor parecidos na época. {p.pot_pct_dobrou:.0f}% deles chegaram a dobrar de valor. '
            f'No teste fora da amostra, o pico real caiu dentro da faixa provável em '
            f'{vp.get("pct_dentro_p25_p75", 0):.0f}% dos casos (o esperado é 50%).</div></div>')


def relatorio_olheiro(p):
    if OL is None:
        return
    goleiro = p.grupo_pos == "Goleiro"
    defs = OL["atributos"]["goleiro" if goleiro else "linha"]
    rel = OL["relevantes"].get(p.grupo_pos, [])
    tem_at = any(pd.notna(p.get(f"at_{n}")) for n in defs)
    rec = p.get("recomendacao")
    rec = rec if isinstance(rec, str) and rec else None
    tem_pot = pd.notna(p.get("pot_p50_eur"))
    if not (tem_at or rec or tem_pot):
        return
    st.markdown("## Relatório do olheiro")
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        if rec:
            cor = COR_REC.get(rec, E.MUTED)
            st.markdown(f'<div style="border:1px solid {E.LINE};border-left:4px solid {cor};border-radius:8px;'
                        f'padding:14px 18px;background:{E.SURFACE};margin-bottom:14px">'
                        f'<div style="font-size:.75rem;letter-spacing:.08em;text-transform:uppercase;color:{E.FAINT}">'
                        f'Recomendação</div><div style="font-size:1.7rem;font-weight:740;font-stretch:115%;'
                        f'color:{cor};line-height:1.1;margin:2px 0 6px">{E.esc(rec)}</div>'
                        f'<div style="color:{E.MUTED};font-size:.92rem">{E.esc(p.get("motivo", ""))}</div></div>',
                        unsafe_allow_html=True)
        if tem_at:
            st.markdown(f'<div style="margin:2px 0 4px;color:{E.MUTED};font-size:.8rem">PONTOS FORTES</div>'
                        f'{chips(p.get("pontos_fortes"), E.ABAIXO)}'
                        f'<div style="margin:12px 0 4px;color:{E.MUTED};font-size:.8rem">PONTOS FRACOS</div>'
                        f'{chips(p.get("pontos_fracos"), E.ACIMA)}', unsafe_allow_html=True)
        if tem_pot:
            st.markdown(bloco_potencial(p), unsafe_allow_html=True)
    with c2:
        if tem_at:
            ordem = [n for n in defs if n in rel] + [n for n in defs if n not in rel]
            rot = M.get("rotulos", {})
            linhas = []
            for n in ordem:
                v = p.get(f"at_{n}")
                if pd.isna(v):
                    continue
                comp = " + ".join(ROT_COMP.get(c, rot.get(c, c)) for c in defs[n])
                dica = (f"{n}: percentil {p.get(f'atp_{n}', 0):.0f} entre {str(p.grupo_pos).lower()}s titulares das 5 grandes "
                        f"ligas, no nível da Premier League. Calculado com: {comp}")
                op = "1" if n in rel else ".5"
                linhas.append(f'<div title="{E.esc(dica)}" style="display:flex;align-items:center;gap:12px;'
                              f'padding:7px 2px;border-bottom:1px solid {E.LINE};opacity:{op};cursor:help">'
                              f'<div style="flex:1;color:{E.TEXT}">{E.esc(n)}</div>'
                              f'<div style="width:120px;height:6px;background:{E.RAISED};border-radius:3px">'
                              f'<div style="width:{v / 20 * 100:.0f}%;height:6px;background:{cor_atributo(v)};'
                              f'border-radius:3px"></div></div>'
                              f'<div style="width:28px;text-align:right;font-weight:720;font-size:1.1rem;'
                              f'color:{cor_atributo(v)}">{v:.0f}</div></div>')
            st.markdown("".join(linhas), unsafe_allow_html=True)
            nl = p.get("nota_liga")
            if pd.notna(nl):
                liga_txt = (f"Nesta liga ({E.esc(p.nome_liga)}), a nota FotMob de um mesmo jogador costuma ser "
                            f"{nl:.2f} ponto maior que na Premier League; os atributos descontam essa diferença, "
                            "medida com jogadores que trocaram de liga. ".replace(".", ",", 1)
                            if p.liga != "GB1" else "")
            else:
                fl = p.get("fator_liga")
                liga_txt = (f"Na {E.esc(p.nome_liga)}, a nota vale {fl:.0%} da que teria na liga mais forte. "
                            if pd.notna(fl) else "")
            st.markdown(f'<div class="nota" style="margin-top:8px">Atributos de 1 a 20 calculados só com estatísticas '
                        f'reais (Opta via FotMob e Transfermarkt). 10 é o {str(p.grupo_pos).lower()} titular mediano das 5 grandes '
                        f'ligas da Europa, no nível da Premier League. {liga_txt}Com poucos minutos, a nota é puxada para o típico da liga. Passe o mouse sobre um '
                        'atributo para ver como é calculado. Os esmaecidos pesam menos para a posição.</div>',
                        unsafe_allow_html=True)
        elif rec:
            st.markdown('<div class="nota">Sem atributos: são precisos pelo menos 450 minutos com estatísticas do '
                        'FotMob nesta temporada.</div>', unsafe_allow_html=True)


def pagina_jogador():
    opcoes = J.sort_values("valor_mercado_eur", ascending=False)
    ids = opcoes.jogador_id.tolist()
    rotulos = dict(zip(opcoes.jogador_id, opcoes.rotulo))
    atual = st.session_state.get("jogador_id", ids[0])
    jid = st.selectbox("Buscar jogador", ids, index=ids.index(atual) if atual in ids else 0,
                       format_func=lambda i: rotulos.get(i, str(i)), label_visibility="collapsed")
    st.session_state["jogador_id"] = jid
    p = J.set_index("jogador_id").loc[jid]

    def dt(x, fmt="%m/%Y"):
        return pd.to_datetime(x).strftime(fmt) if pd.notna(x) else "–"

    cnome, cbot = st.columns([2.5, 1.7], vertical_alignment="bottom")
    cnome.markdown(f'<div class="nome-jog">{E.esc(p.nome)}</div>'
                   f'<div class="sub-jog"><b>{E.esc(p.posicao_pt)}</b> do <b>{E.esc(p.clube)}</b>, '
                   f'{E.esc(p.nome_liga)} ({E.esc(p.pais_pt)})</div>', unsafe_allow_html=True)
    eh_fav = jid in st.session_state.get("favs", [])
    b1, b2, b3 = cbot.columns(3)
    if b1.button("★ Favorito" if eh_fav else "☆ Favoritar", type="primary" if eh_fav else "secondary",
                 width="stretch", help="Salvo neste navegador. Veja a lista na aba Favoritos."):
        alternar_favorito(int(jid))
        st.rerun()
    if b2.button("Parecidos", width="stretch", help="Abre o radar filtrado pelos jogadores de perfil parecido."):
        st.session_state["parecido_com"] = int(jid)
        st.switch_page(PG_RADAR)
    if b3.button("Comparar", width="stretch", help="Abre o comparador com este jogador."):
        outros = [i for i in st.session_state.get("comparar", []) if i != int(jid)]
        st.session_state["comparar"] = ([int(jid)] + outros)[:3]
        st.switch_page(PG_CMP)
    pe = {"right": "Direito", "left": "Esquerdo", "both": "Ambos"}.get(p.pe, "–")
    ficha = [("Idade", f"{p.idade:.0f} anos" if pd.notna(p.idade) else "–"),
             ("Nacionalidade", p.nacionalidade if isinstance(p.nacionalidade, str) else "–"),
             ("Altura", f"{p.altura_cm / 100:.2f} m".replace(".", ",") if pd.notna(p.altura_cm) else "–"),
             ("Pé", pe), ("Contrato até", dt(p.contrato_ate)), ("No clube desde", dt(p.no_clube_desde))]
    st.markdown('<div class="ficha">' + "".join(
        f'<div><div class="l">{k}</div><div class="v">{E.esc(v)}</div></div>' for k, v in ficha) + "</div>",
        unsafe_allow_html=True)

    if pd.notna(p.valor_previsto_eur):
        gap = p.gap_pct
        poucos = pd.isna(p.minutos) or p.minutos < 450
        if poucos and gap < 0:
            frase = ("Inconclusivo", "Poucos minutos na temporada (lesão, chegada recente ou reserva). O modelo se "
                                     "apoia em desempenho e tende a subestimar esses casos.")
        elif p.previsto_p10_eur > p.valor_mercado_eur:
            frase = (f"Abaixo do que os números indicam ({gap:+.0f}%)",
                     "Até o cenário pessimista do modelo fica acima do valor de mercado.")
        elif p.previsto_p90_eur < p.valor_mercado_eur:
            frase = (f"Acima do que os números indicam ({gap:+.0f}%)",
                     "Até o cenário otimista do modelo fica abaixo do valor de mercado.")
        else:
            frase = (f"Dentro do esperado ({gap:+.0f}%)", "O valor de mercado cai dentro da faixa do modelo.")
        cls = "acima" if gap < 0 else ""
        st.markdown(f'''<div class="veredito"><div class="topo">
            <div><div class="k">Valor de mercado</div><div class="val">{eur(p.valor_mercado_eur)}</div></div>
            <div><div class="k">Valor do modelo</div><div class="val mod {cls}">{eur(p.valor_previsto_eur)}</div></div>
            <div><div class="k">Faixa do modelo (80%)</div><div class="val" style="font-size:1.2rem;color:{E.MUTED}">
              {eur(p.previsto_p10_eur)} a {eur(p.previsto_p90_eur)}</div></div>
            <div class="frase"><b>{frase[0]}</b><small>{frase[1]}</small></div></div></div>''',
                    unsafe_allow_html=True)
        st.plotly_chart(regua(p), config=CFG, width="stretch")

    relatorio_olheiro(p)

    col1, col2 = st.columns([1.05, 1], gap="large")
    with col1:
        if pd.notna(p.valor_previsto_eur):
            st.markdown("## O que puxa o valor")
            sh = pd.Series({k[5:]: p[k] for k in J.columns if k.startswith("shap_") and k != "shap_base"}).dropna()
            sh = sh[sh.abs().sort_values(ascending=False).index[:8]].iloc[::-1]
            rot = M.get("rotulos", {})
            efe = (np.exp(sh.values) - 1) * 100
            fig = go.Figure(go.Bar(x=efe, y=[rot.get(k, k) for k in sh.index], orientation="h",
                                   marker=dict(color=[E.ABAIXO if e >= 0 else E.ACIMA for e in efe], cornerradius=4),
                                   text=[f"{e:+.0f}%" for e in efe], textposition="outside", cliponaxis=False,
                                   textfont=dict(color=E.TEXT), hovertemplate="%{y}: %{x:+.0f}%<extra></extra>"))
            pad = max(abs(efe).max() * 0.25, 10)
            fig.update_layout(height=330, xaxis=dict(ticksuffix="%", zeroline=True, zerolinecolor=E.MUTED,
                                                     range=[min(efe.min(), 0) - pad, max(efe.max(), 0) + pad]),
                              yaxis=dict(tickfont=dict(color=E.TEXT)))
            st.plotly_chart(fig, config=CFG, width="stretch")
            st.markdown('<div class="nota">Efeito de cada fator no valor estimado, comparado a um jogador médio '
                        'da base (contribuições SHAP).</div>', unsafe_allow_html=True)
    with col2:
        st.markdown("## Temporada na liga")
        st.markdown(E.faixa([
            (int(p.jogos) if pd.notna(p.jogos) else 0, "jogos", ""),
            (f"{int(p.minutos):,}".replace(",", ".") if pd.notna(p.minutos) else 0, "minutos", ""),
            (int(p.gols) if pd.notna(p.gols) else 0, "gols", ""),
            (int(p.assistencias) if pd.notna(p.assistencias) else 0, "assistências", ""),
        ]), unsafe_allow_html=True)
        pct = {"Minutos jogados": "minutos_pct", "Parte dos minutos do time": "pct_minutos_pct",
               "Gols por 90": "gols_p90_pct", "Assistências por 90": "assist_p90_pct", "G+A por 90": "ga_p90_pct"}
        if p.posicao == "Goalkeeper":
            pct = {k: c for k, c in pct.items() if "90" not in k}
        vals = {k: p.get(c) for k, c in pct.items() if pd.notna(p.get(c))}
        if vals:
            fig = go.Figure()
            for k, v in vals.items():
                fig.add_trace(go.Bar(x=[100], y=[k], orientation="h", marker=dict(color=E.RAISED, cornerradius=4),
                                     hoverinfo="skip", showlegend=False))
                fig.add_trace(go.Bar(x=[v], y=[k], orientation="h", marker=dict(color=E.T_DEF, cornerradius=4),
                                     text=[f"{v:.0f}"], textposition="outside", cliponaxis=False, textfont=dict(color=E.TEXT),
                                     hovertemplate=f"{k}: percentil %{{x:.0f}}<extra></extra>", showlegend=False))
            fig.update_layout(barmode="overlay", height=230, xaxis=dict(range=[0, 108], showgrid=False, visible=False),
                              yaxis=dict(autorange="reversed", tickfont=dict(color=E.TEXT)), bargap=.45)
            st.plotly_chart(fig, config=CFG, width="stretch")
            st.markdown(f'<div class="nota">Percentil entre {E.esc(GRUPO_POS.get(p.posicao, "jogadores")).lower()}s '
                        f'da {E.esc(p.nome_liga)}. Taxas por 90 só a partir de 270 minutos.</div>',
                        unsafe_allow_html=True)

    av = [c for c in POS_AVANC.get(p.grupo_pos, []) if c in J.columns]
    vals = [(c, p.get(c), p.get(c + "_pct")) for c in av if pd.notna(p.get(c))]
    if vals:
        st.markdown("## Estatísticas avançadas")
        rot = M.get("rotulos", {})
        fig = go.Figure()
        nomes = [rot.get(c, c) for c, _, _ in vals]
        pcts = [0 if pd.isna(q) else q for _, _, q in vals]
        fig.add_trace(go.Bar(x=[100] * len(vals), y=nomes, orientation="h", marker=dict(color=E.RAISED, cornerradius=4),
                             hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Bar(
            x=pcts, y=nomes, orientation="h", showlegend=False,
            marker=dict(color=[E.ABAIXO if q >= 66 else (E.T_DEF if q >= 33 else E.ACIMA) for q in pcts], cornerradius=4),
            text=[f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",") + f"   P{q:.0f}" for (_, v, _), q in zip(vals, pcts)],
            textposition="outside", cliponaxis=False, textfont=dict(color=E.TEXT),
            hovertemplate="%{y}: percentil %{x:.0f}<extra></extra>"))
        fig.update_layout(barmode="overlay", height=60 + 38 * len(vals), bargap=.4,
                          xaxis=dict(range=[0, 122], visible=False),
                          yaxis=dict(autorange="reversed", tickfont=dict(color=E.TEXT)), margin=dict(l=0, r=10, t=0, b=0))
        st.plotly_chart(fig, config=CFG, width="stretch")
        st.markdown(f'<div class="nota">Dados Opta via FotMob. Valor por 90 minutos e percentil entre '
                    f'{E.esc(str(p.grupo_pos).lower())}s da {E.esc(p.nome_liga)}. Ciano: entre os melhores; '
                    'laranja: abaixo da média.</div>', unsafe_allow_html=True)

    st.markdown("## Valor ao longo da carreira")
    h = H[H.jogador_id == jid]
    t = T[(T.jogador_id == jid) & (T.data <= pd.Timestamp.today())].sort_values("data")
    if len(h):
        fig = go.Figure(go.Scatter(x=h.data, y=h.valor_eur, mode="lines", line=dict(color=E.TEXT, width=2, shape="hv"),
                                   fill="tozeroy", fillcolor="rgba(230,237,239,0.05)", name="Valor de mercado",
                                   hovertemplate="%{x|%m/%Y}: € %{y:,.0f}<extra></extra>"))
        topo = h.valor_eur.max()
        for g, cor in COR_GRUPO.items():
            tg = t[t.grupo == g]
            if tg.empty:
                continue
            fig.add_trace(go.Scatter(
                x=tg.data, y=[topo * 1.12] * len(tg), mode="markers", name=g,
                marker=dict(symbol="triangle-down", size=13, color=cor, line=dict(color=E.BG, width=2)),
                customdata=np.c_[tg.de_clube.fillna("?"), tg.para_clube.fillna("?"), tg.tipo_pt, tg.valor_pago_eur.map(eur)],
                hovertemplate="%{x|%d/%m/%Y}<br>%{customdata[0]} → %{customdata[1]}<br>%{customdata[2]}, %{customdata[3]}<extra></extra>"))
        fig.update_layout(height=320, yaxis=dict(tickprefix="€ ", tickformat="~s", rangemode="tozero"),
                          legend=dict(orientation="h", y=-0.18), hovermode="closest")
        st.plotly_chart(fig, config=CFG, width="stretch")
    if len(t):
        st.dataframe(pd.DataFrame({
            "Data": t.data.dt.strftime("%d/%m/%Y"), "De": t.de_clube, "Para": t.para_clube,
            "Tipo": t.tipo_pt + np.where(t.estimado, " (estimado)", ""),
            "Valor pago": t.valor_pago_eur.map(eur), "Valor de mercado na época": t.valor_mercado_eur.map(eur)}).iloc[::-1],
            hide_index=True, width="stretch")

    st.markdown("## Perfil parecido, valor menor")
    s = S[S.jogador_id == jid].merge(J, left_on="similar_id", right_on="jogador_id", suffixes=("", "_s"))
    if len(s):
        tab = pd.DataFrame({"Jogador": s.nome, "Idade": s.idade.round(0).astype("Int64"), "Posição": s.posicao_pt,
                            "Clube": s.clube, "Liga": s.nome_liga, "Mercado": s.valor_mercado_eur / 1e6,
                            "Modelo": s.valor_previsto_eur / 1e6, "Semelhança": s.similaridade})
        ev = st.dataframe(tab, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                          column_config={"Mercado": st.column_config.NumberColumn(format="€ %.1f mi"),
                                         "Modelo": st.column_config.NumberColumn(format="€ %.1f mi"),
                                         "Semelhança": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
        if ev.selection.rows:
            abrir_jogador(s.iloc[ev.selection.rows[0]].similar_id)
    else:
        st.markdown('<div class="nota">Nenhum jogador mais barato com perfil parecido.</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ Transferências
def pagina_transferencias():
    st.markdown(E.hero("Transferências",
                       "Quem saiu, quem chegou e em que condição nas 31 ligas monitoradas. Clique em uma linha "
                       "para abrir o jogador.", META), unsafe_allow_html=True)
    hoje = pd.Timestamp.today()
    cobertos = set(J.clube_id.dropna().astype(int))
    df = T[(T.data <= hoje) & (T.de_clube_id.isin(cobertos) | T.para_clube_id.isin(cobertos))]
    c1, c2, c3 = st.columns([2, 1.1, 1.5])
    tipos = c1.multiselect("Tipo", list(TIPOS.values()), placeholder="Todos")
    periodo = c2.selectbox("Período", ["Últimos 6 meses", "Último ano", "Desde 2023"], index=1)
    busca = c3.text_input("Clube ou jogador", placeholder="Ex.: Flamengo")
    dias = {"Últimos 6 meses": 182, "Último ano": 365, "Desde 2023": 4000}[periodo]
    df = df[df.data >= hoje - pd.Timedelta(days=dias)]
    if tipos:
        df = df[df.tipo_pt.isin(tipos)]
    if busca:
        b = busca.lower()
        df = df[df.nome.str.lower().str.contains(b, na=False) | df.de_clube.str.lower().str.contains(b, na=False)
                | df.para_clube.str.lower().str.contains(b, na=False)]

    pagos = df[df.tipo.isin(["definitiva_com_valor", "compra_apos_emprestimo"]) & (df.valor_pago_eur > 0)].copy()
    razao = pagos.valor_pago_eur / pagos.valor_mercado_eur
    st.markdown(E.faixa([
        (f"{len(df):,}".replace(",", "."), "movimentações", ""),
        (f"{(df.grupo == 'Empréstimo').mean() * 100:.0f}%" if len(df) else "–", "são empréstimos", ""),
        (eur(pagos.valor_pago_eur.sum()), "em compras com valor divulgado", ""),
        (f"{(razao > 1.25).mean() * 100:.0f}%" if len(pagos) else "–", "das compras acima de 125% do valor de mercado", "neg"),
    ]), unsafe_allow_html=True)

    a, b = st.columns([1, 1.25], gap="large")
    with a:
        st.markdown("## Por tipo")
        cont = df.grupo.value_counts().reindex(list(COR_GRUPO)).fillna(0)
        fig = go.Figure(go.Bar(x=cont.values, y=cont.index, orientation="h",
                               marker=dict(color=list(COR_GRUPO.values()), cornerradius=4),
                               text=[f"{int(v):,}".replace(",", ".") for v in cont.values], textposition="outside", cliponaxis=False,
                               textfont=dict(color=E.TEXT), hovertemplate="%{y}: %{x:,}<extra></extra>"))
        fig.update_layout(height=220, xaxis=dict(visible=False), margin=dict(l=0, r=50, t=0, b=0),
                          yaxis=dict(autorange="reversed", tickfont=dict(color=E.TEXT)))
        st.plotly_chart(fig, config=CFG, width="stretch")
    with b:
        st.markdown("## Pago x valor de mercado")
        if len(pagos):
            fig = go.Figure(go.Scatter(
                x=pagos.valor_mercado_eur, y=pagos.valor_pago_eur, mode="markers",
                marker=dict(size=7, color=np.where(razao > 1, E.ACIMA, E.ABAIXO), opacity=.75,
                            line=dict(color=E.BG, width=1)),
                customdata=np.c_[pagos.nome, pagos.de_clube.fillna("?"), pagos.para_clube.fillna("?")],
                hovertemplate="%{customdata[0]}<br>%{customdata[1]} → %{customdata[2]}"
                              "<br>Pago € %{y:,.0f}<br>Mercado € %{x:,.0f}<extra></extra>"))
            m = [max(1e5, pagos.valor_mercado_eur.min()), pagos.valor_mercado_eur.max()]
            fig.add_trace(go.Scatter(x=m, y=m, mode="lines", line=dict(color=E.MUTED, dash="dot", width=1),
                                     hoverinfo="skip"))
            fig.update_layout(height=220, showlegend=False,
                              xaxis=E.eixo_log(True, title="Valor de mercado na época"),
                              yaxis=E.eixo_log(True, title="Valor pago"))
            st.plotly_chart(fig, config=CFG, width="stretch")
            st.markdown('<div class="nota">Acima da linha pontilhada, o clube pagou mais que o valor de mercado '
                        '(laranja); abaixo, menos. Só compras definitivas.</div>', unsafe_allow_html=True)

    show = pd.DataFrame({
        "Data": df.data, "Jogador": df.nome, "De": df.de_clube, "Para": df.para_clube,
        "Tipo": df.tipo_pt + np.where(df.estimado, " (estimado)", ""),
        "Pago": np.where(df.tipo.isin(["definitiva_com_valor", "compra_apos_emprestimo", "emprestimo_com_taxa"]),
                         df.valor_pago_eur.map(eur), "–"),
        "Mercado": df.valor_mercado_eur.map(eur),
        "Pago / mercado": (df.valor_pago_eur / df.valor_mercado_eur).where(
            df.tipo.isin(["definitiva_com_valor", "compra_apos_emprestimo"]) & (df.valor_pago_eur > 0)
        ).map(lambda r: "–" if pd.isna(r) else f"{r:.2f}x".replace(".", ",")),
    }).sort_values("Data", ascending=False)
    ev = st.dataframe(show, hide_index=True, width="stretch", height=480, on_select="rerun",
                      selection_mode="single-row",
                      column_config={"Data": st.column_config.DateColumn(format="DD/MM/YYYY")})
    st.markdown('<div class="nota">"Estimado": na base histórica (antes de jul/2026) empréstimo e transferência '
                'gratuita não vêm separados; o tipo foi deduzido pelo padrão de ida e volta. Nas transferências da '
                'coleta própria, a data é aproximada (início da janela ou semana em que apareceu).</div>',
                unsafe_allow_html=True)
    if ev.selection.rows:
        jid = df.loc[show.index[ev.selection.rows[0]], "jogador_id"]
        if jid in set(J.jogador_id):
            abrir_jogador(jid)
        else:
            st.info("Esse jogador não está hoje em nenhum clube das 31 ligas monitoradas.")


# ------------------------------------------------------------------ Variação
def pagina_variacao():
    st.markdown(E.hero("Variação de valor", "Quem mais ganhou e quem mais perdeu valor de mercado no período.", META),
                unsafe_allow_html=True)
    janela = st.segmented_control("Período", ["30 dias", "90 dias", "180 dias", "1 ano"], default="180 dias")
    d = {"30 dias": 30, "90 dias": 90, "180 dias": 180, "1 ano": 365}[janela or "180 dias"]
    with st.expander("Filtros", expanded=False):
        df = filtros(J, "var", com_valor=False)
    ce, cp = f"var_{d}d_eur", f"var_{d}d_pct"
    df = df[df[ce].notna()]

    def barras(sub, cor):
        sub = sub.iloc[::-1]
        fig = go.Figure(go.Bar(
            x=sub[ce].abs(), y=sub.nome + "  ·  " + sub.clube.fillna(""), orientation="h",
            marker=dict(color=cor, cornerradius=4), customdata=np.c_[sub[cp], sub.valor_mercado_eur, sub.jogador_id],
            text=[("+" if v > 0 else "−") + eur(abs(v)) for v in sub[ce]], textposition="outside", cliponaxis=False,
            textfont=dict(color=E.TEXT, size=11),
            hovertemplate="%{y}<br>%{customdata[0]:+.0f}%, hoje € %{customdata[1]:,.0f}<extra></extra>"))
        fig.update_layout(height=470, margin=dict(l=0, r=70, t=0, b=0),
                          xaxis=dict(visible=False, range=[0, sub[ce].abs().max() * 1.3]),
                          yaxis=dict(tickfont=dict(color=E.TEXT)))
        return fig

    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("## Maiores valorizações")
        ev1 = st.plotly_chart(barras(df.nlargest(15, ce), E.ABAIXO), config=CFG, on_select="rerun",
                              selection_mode="points", key="val_up", width="stretch")
    with b:
        st.markdown("## Maiores desvalorizações")
        ev2 = st.plotly_chart(barras(df.nsmallest(15, ce), E.ACIMA), config=CFG, on_select="rerun",
                              selection_mode="points", key="val_down", width="stretch")
    for ev in (ev1, ev2):
        pts = (ev.selection or {}).get("points", []) if ev else []
        if pts and pts[0].get("customdata"):
            abrir_jogador(pts[0]["customdata"][2])

    show = pd.DataFrame({"Jogador": df.nome, "Idade": df.idade.round(0).astype("Int64"), "Posição": df.posicao_pt,
                         "Clube": df.clube, "Liga": df.nome_liga, "Valor atual": df.valor_mercado_eur / 1e6,
                         "Variação": df[ce] / 1e6, "Variação %": df[cp]}).sort_values("Variação", ascending=False)
    ev = st.dataframe(show, hide_index=True, width="stretch", height=420, on_select="rerun", selection_mode="single-row",
                      column_config={"Valor atual": st.column_config.NumberColumn(format="€ %.1f mi"),
                                     "Variação": st.column_config.NumberColumn(format="%+.1f mi"),
                                     "Variação %": st.column_config.NumberColumn(format="%+.0f%%")})
    if ev.selection.rows:
        abrir_jogador(df.loc[show.index[ev.selection.rows[0]], "jogador_id"])


# ------------------------------------------------------------------ Clube
PICO = (24, 29)  # faixa de idade em que o jogador costuma estar no auge
TITULARES = {"Goleiro": 1, "Zagueiro": 2, "Lateral": 2, "Volante": 1, "Meia": 2, "Ponta": 2, "Atacante": 1}
CORES_POS = {"Goleiro": E.T_OUT, "Zagueiro": E.T_DEF, "Lateral": E.T_FIM, "Volante": E.T_EMP,
             "Meia": E.ABAIXO, "Ponta": E.ACIMA, "Atacante": E.TEXT}


def diagnostico(E_, liga):
    diag = []
    for g in ORDEM_POS:
        s = E_[E_.grupo_pos == g].sort_values("minutos", ascending=False)
        n_tit = TITULARES[g]
        tit = s.head(n_tit)
        motivos, pontos = [], 0
        if len(s) < n_tit + 1:
            motivos.append(f"só {len(s)} no elenco")
            pontos += 2
        velhos = tit[tit.idade >= 31]
        if len(velhos):
            motivos.append("titular com " + " e ".join(f"{v:.0f}" for v in velhos.idade) + " anos")
            pontos += len(velhos)
        fim = tit[tit.contrato_meses.fillna(99) <= 12]
        if len(fim):
            motivos.append(f"{len(fim)} titular(es) com contrato terminando em até 12 meses")
            pontos += len(fim)
        ref = liga[liga.grupo_pos == g].groupby("clube_id").valor_previsto_eur.max().median()
        melhor = tit.valor_previsto_eur.max()
        if pd.notna(ref) and pd.notna(melhor) and melhor < 0.7 * ref:
            motivos.append("titular abaixo do nível médio da liga, pelo modelo")
            pontos += 2
        diag.append((g, pontos, motivos, tit))
    return sorted(diag, key=lambda d: -d[1])


def pagina_clube():
    clubes = (J.groupby(["clube_id", "clube", "nome_liga"]).valor_mercado_eur.sum()
               .reset_index().sort_values("valor_mercado_eur", ascending=False))
    rot = {r.clube_id: f"{r.clube}  ({r.nome_liga})" for r in clubes.itertuples()}
    ids = clubes.clube_id.tolist()
    padrao = st.session_state.get("clube_id") or next((c for c in ids if "Flamengo" in rot[c]), ids[0])
    cid = st.selectbox("Clube", ids, index=ids.index(padrao) if padrao in ids else 0,
                       format_func=lambda i: rot.get(i, str(i)), label_visibility="collapsed")
    st.session_state["clube_id"] = cid
    E_ = J[J.clube_id == cid].copy()
    E_["pct_min"] = E_.minutos / max(E_.minutos.max(), 1) * 100
    c0 = E_.iloc[0]
    st.markdown(f'<div class="nome-jog">{E.esc(c0.clube)}</div><div class="sub-jog"><b>{E.esc(c0.nome_liga)}</b>, '
                f'{E.esc(c0.pais_pt)}</div>', unsafe_allow_html=True)
    jogaram = E_[E_.minutos > 0]
    idade_min = np.average(jogaram.idade, weights=jogaram.minutos) if len(jogaram) else np.nan
    estr = (E_.nacionalidade != E_.pais).mean() * 100
    soma_mod, soma_mer = E_.valor_previsto_eur.sum(), E_.valor_mercado_eur.sum()
    st.markdown(E.faixa([
        (len(E_), "jogadores no elenco", ""),
        (eur(soma_mer), "valor de mercado do elenco", ""),
        (eur(soma_mod), "pelo modelo", "pos" if soma_mod > soma_mer else "neg"),
        (f"{idade_min:.1f}".replace(".", ",") if pd.notna(idade_min) else "–", "idade média, ponderada pelos minutos", ""),
        (f"{estr:.0f}%", "de estrangeiros", ""),
    ]), unsafe_allow_html=True)

    liga = J[(J.liga == c0.liga) & (J.minutos > 0)]
    diag = diagnostico(E_, liga)
    a1, a2 = st.columns([1.25, 1], gap="large")
    with a1:
        st.markdown("## Idade x minutos")
        st.markdown(f'<div class="nota">A faixa clara marca a idade de auge ({PICO[0]} a {PICO[1]} anos). O tamanho do '
                    'ponto é o valor de mercado. Clique em um jogador para abrir a análise.</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_vrect(x0=PICO[0], x1=PICO[1], fillcolor=E.RAISED, opacity=.8, line_width=0, layer="below")
        for g in ORDEM_POS:
            s = E_[E_.grupo_pos == g]
            if s.empty:
                continue
            fig.add_trace(go.Scatter(
                x=s.idade, y=s.pct_min, mode="markers+text", name=g,
                text=s.nome.str.split().str[-1], textposition="top center", textfont=dict(size=10, color=E.MUTED),
                marker=dict(size=np.clip(np.sqrt(s.valor_mercado_eur.fillna(0) / 1e5) * 2.2, 7, 30), color=CORES_POS[g],
                            line=dict(color=E.BG, width=1.5)),
                customdata=np.c_[s.jogador_id, s.nome, s.posicao_pt, s.valor_mercado_eur.fillna(0),
                                 pd.to_datetime(s.contrato_ate).dt.strftime("%m/%Y").fillna("–")],
                hovertemplate="<b>%{customdata[1]}</b>, %{customdata[2]}<br>%{x:.0f} anos, %{y:.0f}% dos minutos "
                              "do mais utilizado<br>€ %{customdata[3]:,.0f}, contrato até %{customdata[4]}<extra></extra>"))
        fig.update_layout(height=460, xaxis=dict(title="Idade", range=[16, max(38, E_.idade.max() + 1)]),
                          yaxis=dict(title="Minutos na liga (% do mais utilizado)", range=[-6, 112], ticksuffix="%"),
                          legend=dict(orientation="h", y=-0.18), hovermode="closest")
        ev = st.plotly_chart(fig, config=CFG, on_select="rerun", selection_mode="points", key="clube_pts",
                             width="stretch")
        pts = (ev.selection or {}).get("points", []) if ev else []
        if pts and pts[0].get("customdata"):
            abrir_jogador(pts[0]["customdata"][0])
    with a2:
        st.markdown("## Onde o elenco está carente")
        for g, pontos, motivos, tit in diag:
            cor = E.ACIMA if pontos >= 3 else (E.T_EMP if pontos else E.ABAIXO)
            txt = "; ".join(motivos) if motivos else "sem alerta"
            nomes = ", ".join(tit.nome.head(2)) or "ninguém"
            st.markdown(f'<div style="display:flex;gap:12px;align-items:flex-start;padding:9px 0;border-bottom:1px '
                        f'solid {E.LINE}"><div style="width:10px;height:10px;border-radius:50%;background:{cor};'
                        f'margin-top:6px;flex:none"></div><div><b style="color:{E.TEXT}">{g}</b> '
                        f'<span style="color:{E.FAINT}">({E.esc(nomes)})</span><br><span style="color:{E.MUTED};'
                        f'font-size:.9rem">{E.esc(txt)}</span></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="nota" style="margin-top:8px">Laranja: prioridade; âmbar: atenção; ciano: sem alerta. '
                    'Regras sobre os titulares de cada posição (quem mais jogou): idade, fim de contrato, número de '
                    'opções e valor pelo modelo comparado aos titulares da mesma posição na liga.</div>',
                    unsafe_allow_html=True)

    st.markdown("## Reforços que cabem no orçamento")
    carentes = [d[0] for d in diag if d[1] > 0] or ORDEM_POS[:1]
    c1, c2, c3, c4 = st.columns([1.3, 1.4, 1, 1.4])
    pos = c1.selectbox("Posição", ORDEM_POS, index=ORDEM_POS.index(carentes[0]))
    teto = c2.select_slider("Até quanto pagar (valor de mercado)",
                            options=[0.5e6, 1e6, 2e6, 3e6, 5e6, 8e6, 10e6, 15e6, 20e6, 30e6, 50e6, 80e6], value=5e6,
                            format_func=eur)
    idade_max = c3.slider("Idade máxima", 18, 35, 28)
    regioes = c4.multiselect("Regiões", sorted(J.continente.dropna().unique()), placeholder="Todas")
    tit_pos = E_[E_.grupo_pos == pos].sort_values("minutos", ascending=False).head(TITULARES[pos])
    nivel = tit_pos.valor_previsto_eur.median() if len(tit_pos) else 0
    nivel = 0 if pd.isna(nivel) else nivel
    cand = J[(J.grupo_pos == pos) & (J.clube_id != cid) & (J.valor_mercado_eur <= teto) & (J.idade <= idade_max)
             & (J.minutos >= 600) & J.valor_previsto_eur.notna()]
    if regioes:
        cand = cand[cand.continente.isin(regioes)]
    cand = cand[cand.valor_previsto_eur >= nivel * 0.9].sort_values("gap_pct", ascending=False).head(25)
    st.markdown(f'<div class="nota">{pos}s com valor de mercado até {eur(teto)}, até {idade_max} anos e pelo menos 600 '
                f'minutos na temporada, que o modelo coloca no nível dos titulares atuais do clube ou acima '
                f'({eur(nivel)}). Ordenados pela diferença para o mercado.</div>', unsafe_allow_html=True)
    if cand.empty:
        st.info("Ninguém com esses critérios. Aumente o orçamento ou a idade máxima.")
        return
    show = pd.DataFrame({"Jogador": cand.nome, "Idade": cand.idade.round(0).astype("Int64"), "Posição": cand.posicao_pt,
                         "Clube": cand.clube, "Liga": cand.nome_liga, "Minutos": cand.minutos.astype("Int64"),
                         "Contrato até": pd.to_datetime(cand.contrato_ate).dt.strftime("%m/%Y"),
                         "Mercado": cand.valor_mercado_eur / 1e6, "Modelo": cand.valor_previsto_eur / 1e6,
                         "Diferença": cand.gap_pct})
    ev = st.dataframe(show, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                      key="clube_cand",
                      column_config={"Mercado": st.column_config.NumberColumn(format="€ %.1f mi"),
                                     "Modelo": st.column_config.NumberColumn(format="€ %.1f mi"),
                                     "Diferença": st.column_config.NumberColumn(format="%+.0f%%")})
    if ev.selection.rows:
        abrir_jogador(cand.iloc[ev.selection.rows[0]].jogador_id)


# ------------------------------------------------------------------ Comparar
CORES_CMP = [E.T_DEF, E.T_EMP, E.T_FIM]
METS_CMP = {"Nota FotMob": "fm_nota", "xG + xA por 90": "xgxa", "Ações defensivas por 90": "fm_acoes_def_p90",
            "Passes certos por 90": "fm_passes_p90", "Dribles por 90": "fm_dribles_p90",
            "Parte dos minutos do time": "pct_min_clube", "Valor pelo modelo": "valor_previsto_eur"}


def cartao(p, cor):
    gap = p.gap_pct
    contrato = pd.to_datetime(p.contrato_ate).strftime("%m/%Y") if pd.notna(p.contrato_ate) else "–"
    cls = "acima" if gap < 0 else ""
    return (f'<div class="veredito" style="border-top:3px solid {cor}">'
            f'<div style="font-size:1.5rem;font-weight:760;font-stretch:118%;color:{E.TEXT};line-height:1">{E.esc(p.nome)}</div>'
            f'<div class="sub-jog" style="font-size:.92rem;margin:4px 0 12px">{E.esc(p.posicao_pt)}, {p.idade:.0f} anos<br>'
            f'{E.esc(p.clube)} ({E.esc(p.nome_liga)})</div>'
            f'<div class="topo" style="gap:22px"><div><div class="k">Mercado</div>'
            f'<div class="val" style="font-size:1.4rem">{eur(p.valor_mercado_eur)}</div></div>'
            f'<div><div class="k">Modelo</div><div class="val mod {cls}" style="font-size:1.4rem">'
            f'{eur(p.valor_previsto_eur)}</div></div></div>'
            f'<div class="k" style="margin-top:10px">{gap:+.0f}% sobre o mercado, contrato até {contrato}</div></div>')


def pagina_comparar():
    st.markdown(E.hero("Comparar jogadores", "Até três jogadores lado a lado: valor, perfil e carreira.", META),
                unsafe_allow_html=True)
    ids = J.sort_values("valor_mercado_eur", ascending=False).jogador_id.tolist()
    rot = dict(zip(J.jogador_id, J.rotulo))
    padrao = (st.session_state.get("comparar") or [f for f in st.session_state.get("favs", []) if f in rot][:3]
              or ids[:2])
    sel = st.multiselect("Jogadores", ids, default=[i for i in padrao if i in rot][:3], max_selections=3,
                         format_func=lambda i: rot.get(i, str(i)), placeholder="Escolha até 3 jogadores")
    st.session_state["comparar"] = sel
    if len(sel) < 2:
        st.info("Escolha pelo menos dois jogadores.")
        return
    P = J.set_index("jogador_id").loc[sel]
    for c, (_, p), cor in zip(st.columns(len(sel)), P.iterrows(), CORES_CMP):
        c.markdown(cartao(p, cor), unsafe_allow_html=True)

    base = J.copy()
    m90 = (base.minutos / 90).where(base.minutos >= 270)
    base["gols_p90"], base["assist_p90"] = base.gols / m90, base.assistencias / m90
    base["forca_clube_v"] = base.groupby("clube_id").valor_mercado_eur.transform("median")
    base["pct_min_clube"] = base.minutos / base.groupby("clube_id").minutos.transform("max").replace(0, np.nan)
    base["xgxa"] = base.get("fm_xg_p90", np.nan) + base.get("fm_xa_p90", np.nan)
    for c in METS_CMP.values():
        if c not in base:
            base[c] = np.nan
    a, b = st.columns([1, 1.1], gap="large")
    with a:
        st.markdown("## Perfil")
        fig = go.Figure()
        for (jid, p), cor in zip(P.iterrows(), CORES_CMP):
            grupo = base[base.grupo_pos == p.grupo_pos]
            linha = base[base.jogador_id == jid].iloc[0]
            vals = [float((grupo[c].dropna() < linha[c]).mean() * 100) if pd.notna(linha[c]) else 0
                    for c in METS_CMP.values()]
            nomes = list(METS_CMP)
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=nomes + nomes[:1], name=p.nome,
                                          line=dict(color=cor, width=2.5), fill="toself", opacity=.7,
                                          hovertemplate="%{theta}: percentil %{r:.0f}<extra>" + E.esc(p.nome) + "</extra>"))
        fig.update_layout(height=420, legend=dict(orientation="h", y=-0.12), margin=dict(l=50, r=50, t=20, b=20),
                          polar=dict(bgcolor="rgba(0,0,0,0)",
                                     radialaxis=dict(range=[0, 100], gridcolor=E.LINE, tickfont=dict(size=9), showline=False),
                                     angularaxis=dict(gridcolor=E.LINE, tickfont=dict(color=E.TEXT, size=11))))
        st.plotly_chart(fig, config=CFG, width="stretch")
        st.markdown('<div class="nota">Percentil entre jogadores do mesmo grupo de posição, nas 31 ligas.</div>',
                    unsafe_allow_html=True)
    with b:
        st.markdown("## Valor ao longo da carreira")
        fig = go.Figure()
        for (jid, p), cor in zip(P.iterrows(), CORES_CMP):
            h = H[H.jogador_id == jid]
            if len(h):
                fig.add_trace(go.Scatter(x=h.data, y=h.valor_eur, mode="lines", name=p.nome,
                                         line=dict(color=cor, width=2.5, shape="hv"),
                                         hovertemplate="%{x|%m/%Y}: € %{y:,.0f}<extra>" + E.esc(p.nome) + "</extra>"))
        fig.update_layout(height=420, yaxis=dict(tickprefix="€ ", tickformat="~s", rangemode="tozero"),
                          legend=dict(orientation="h", y=-0.12), hovermode="x unified")
        st.plotly_chart(fig, config=CFG, width="stretch")

    st.markdown("## Lado a lado")
    pe = {"right": "Direito", "left": "Esquerdo", "both": "Ambos"}
    linhas = {
        "Idade": lambda p: f"{p.idade:.0f}", "Posição": lambda p: p.posicao_pt, "Clube": lambda p: p.clube,
        "Liga": lambda p: p.nome_liga, "Nacionalidade": lambda p: p.nacionalidade,
        "Altura": lambda p: f"{p.altura_cm / 100:.2f} m".replace(".", ",") if pd.notna(p.altura_cm) else "–",
        "Pé": lambda p: pe.get(p.pe, "–"),
        "Jogos na liga": lambda p: f"{p.jogos:.0f}" if pd.notna(p.jogos) else "0",
        "Minutos": lambda p: f"{p.minutos:,.0f}".replace(",", ".") if pd.notna(p.minutos) else "0",
        "Gols": lambda p: f"{p.gols:.0f}" if pd.notna(p.gols) else "0",
        "Assistências": lambda p: f"{p.assistencias:.0f}" if pd.notna(p.assistencias) else "0",
        "Valor de mercado": lambda p: eur(p.valor_mercado_eur), "Valor do modelo": lambda p: eur(p.valor_previsto_eur),
        "Faixa do modelo": lambda p: f"{eur(p.previsto_p10_eur)} a {eur(p.previsto_p90_eur)}",
        "Variação em 1 ano": lambda p: f"{p.var_365d_pct:+.0f}%" if pd.notna(p.var_365d_pct) else "–",
        "Contrato até": lambda p: pd.to_datetime(p.contrato_ate).strftime("%m/%Y") if pd.notna(p.contrato_ate) else "–",
    }
    tab = pd.DataFrame({"": list(linhas), **{p.nome: [str(f(p)) for f in linhas.values()] for _, p in P.iterrows()}})
    st.dataframe(tab, width="stretch", hide_index=True, height=38 + 35 * len(linhas),
                 column_config={"": st.column_config.TextColumn(width="medium")})


# ------------------------------------------------------------------ Contratos
def pagina_contratos():
    st.markdown(E.hero("Contratos terminando",
                       "Jogadores que ficam livres em breve. Nos últimos seis meses de contrato, a maioria das ligas "
                       "já permite assinar um pré-contrato com outro clube, sem pagar transferência.", META),
                unsafe_allow_html=True)
    janela = st.segmented_control("Contrato termina em", ["6 meses", "12 meses", "18 meses"], default="12 meses")
    meses = {"6 meses": 6, "12 meses": 12, "18 meses": 18}[janela or "12 meses"]
    base = J[J.contrato_meses.between(0, meses) & J.valor_previsto_eur.notna()]
    with st.expander("Filtros", expanded=False):
        df = filtros(base, "contr", valor_min=0.0)
        c1, c2 = st.columns(2)
        min_min = c1.slider("Minutos mínimos na liga", 0, 3000, 450, step=50, key="contr_min")
        so_acima = c2.toggle("Só quando o modelo vê valor acima do mercado", False, key="contr_acima")
    df = df[df.minutos >= min_min]
    if so_acima:
        df = df[df.gap_pct > 0]
    df = df.sort_values("valor_previsto_eur", ascending=False)
    fim = (DATA_COLETA + pd.DateOffset(months=meses))
    st.markdown(E.faixa([
        (f"{len(df):,}".replace(",", "."), f"jogadores livres até {MESES[fim.month - 1]}/{fim.year}", ""),
        (eur(df.valor_mercado_eur.sum()), "em valor de mercado", ""),
        (eur(df.valor_previsto_eur.sum()), "pelo modelo", "pos" if df.valor_previsto_eur.sum() > df.valor_mercado_eur.sum() else ""),
        (f"{(df.gap_pct > 0).mean() * 100:.0f}%" if len(df) else "–", "com modelo acima do mercado", ""),
    ]), unsafe_allow_html=True)
    if df.empty:
        st.info("Nenhum jogador com esses filtros. Aumente o prazo ou reduza os minutos mínimos.")
        return
    st.markdown("## Quem fica livre, por posição")
    st.markdown('<div class="nota">Cada ponto é um jogador, posicionado pelo valor estimado pelo modelo. Ciano: o '
                'modelo vê valor acima do mercado; laranja, abaixo. Clique para abrir o jogador.</div>',
                unsafe_allow_html=True)
    top = df[df.grupo_pos.notna()].head(600)
    ordem = [g for g in ORDEM_POS if g in set(top.grupo_pos)]
    ypos = top.grupo_pos.map({g: i for i, g in enumerate(ordem)})
    jit = ((top.jogador_id * 2654435761) % 1000 / 1000 - 0.5) * 0.62  # espalhamento fixo por jogador
    fig = go.Figure(go.Scatter(
        x=top.valor_previsto_eur, y=ypos + jit, mode="markers",
        marker=dict(size=9, color=np.where(top.gap_pct >= 0, E.ABAIXO, E.ACIMA), opacity=.85,
                    line=dict(color=E.BG, width=1)),
        customdata=np.c_[top.jogador_id, top.nome, top.clube.fillna(""), top.posicao_pt, top.idade.round(0),
                         pd.to_datetime(top.contrato_ate).dt.strftime("%m/%Y"), top.gap_pct],
        hovertemplate="<b>%{customdata[1]}</b>, %{customdata[3]}, %{customdata[4]} anos<br>%{customdata[2]}"
                      "<br>Contrato até %{customdata[5]}<br>Modelo € %{x:,.0f} (%{customdata[6]:+.0f}% sobre o mercado)"
                      "<extra></extra>"))
    fig.update_layout(height=90 + 62 * len(ordem), xaxis=E.eixo_log(title="Valor do modelo"),
                      yaxis=dict(tickvals=list(range(len(ordem))), ticktext=ordem, autorange="reversed",
                                 tickfont=dict(color=E.TEXT), showgrid=False, zeroline=False), hovermode="closest")
    ev = st.plotly_chart(fig, config=CFG, on_select="rerun", selection_mode="points", key="contr_pts", width="stretch")
    pts = (ev.selection or {}).get("points", []) if ev else []
    if pts and pts[0].get("customdata"):
        abrir_jogador(pts[0]["customdata"][0])

    st.markdown("## Lista")
    favs = set(st.session_state.get("favs", []))
    show = pd.DataFrame({
        "★": np.where(df.jogador_id.isin(favs), "★", ""), "Jogador": df.nome, "Idade": df.idade.round(0).astype("Int64"),
        "Posição": df.posicao_pt, "Clube": df.clube, "Liga": df.nome_liga,
        "Contrato até": pd.to_datetime(df.contrato_ate).dt.strftime("%m/%Y"),
        "Meses": df.contrato_meses.round(0).astype("Int64"), "Minutos": df.minutos.astype("Int64"),
        "Mercado": df.valor_mercado_eur / 1e6, "Modelo": df.valor_previsto_eur / 1e6, "Diferença": df.gap_pct})
    ev = st.dataframe(show, hide_index=True, width="stretch", height=460, on_select="rerun", selection_mode="single-row",
                      column_config={"Mercado": st.column_config.NumberColumn(format="€ %.1f mi"),
                                     "Modelo": st.column_config.NumberColumn(format="€ %.1f mi"),
                                     "Diferença": st.column_config.NumberColumn(format="%+.0f%%"),
                                     "★": st.column_config.TextColumn(width=30)})
    if ev.selection.rows:
        abrir_jogador(df.iloc[ev.selection.rows[0]].jogador_id)
    st.markdown('<div class="nota">Contrato conforme o Transfermarkt; renovações recentes podem levar alguns dias para '
                'aparecer. Jogadores emprestados mostram o contrato com o clube atual. As regras de pré-contrato variam '
                'por país.</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ Backtest
def pagina_backtest():
    st.markdown(E.hero("O radar funciona?",
                       "Recriamos o modelo em quatro momentos do passado, só com o que se sabia em cada data, e "
                       "medimos o que aconteceu com o valor dos jogadores nos 12 meses seguintes.", META),
                unsafe_allow_html=True)
    if not BT:
        st.info("O teste no passado ainda não foi gerado.")
        return
    tot, q = BT["total"], BT["quintis_total"]
    st.markdown(E.faixa([
        (f"{BT['n_jogadores']:,}".replace(",", "."), f"casos testados em {BT['n_ligas']} ligas europeias, 2022 a 2025", ""),
        (f"{q['5']['media_acima_idade_pct']:+.0f}%", "variação acima do esperado para a idade, nos 20% mais baratos", "pos"),
        (f"{q['1']['media_acima_idade_pct']:+.0f}%", "nos 20% mais caros segundo o modelo", "neg"),
        (f"{BT['efeito_robusta_controlado_pct']:+.0f}%", "vantagem das oportunidades robustas, comparando mesma idade, liga e ano", "pos"),
    ]), unsafe_allow_html=True)

    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("## Quanto mais barato, mais valorizou")
        rotq = {"1": "20% mais caros", "2": "2º", "3": "3º", "4": "4º", "5": "20% mais baratos"}
        ks = ["1", "2", "3", "4", "5"]
        vals = [q[k]["media_acima_idade_pct"] for k in ks]
        fig = go.Figure(go.Bar(x=[rotq[k] for k in ks], y=vals,
                               marker=dict(color=[E.ABAIXO if v >= 0 else E.ACIMA for v in vals], cornerradius=4),
                               text=[f"{v:+.0f}%" for v in vals], textposition="outside", cliponaxis=False,
                               textfont=dict(color=E.TEXT),
                               hovertemplate="%{x}: %{y:+.1f}% acima do esperado para a idade<extra></extra>"))
        fig.update_layout(height=320, yaxis=dict(ticksuffix="%", zeroline=True, zerolinecolor=E.MUTED,
                                                 range=[min(vals) - 6, max(vals) + 8]),
                          xaxis=dict(title="Grupos pela diferença modelo x mercado na data do teste"))
        st.plotly_chart(fig, config=CFG, width="stretch")
        st.markdown('<div class="nota">Variação média do valor em 12 meses, descontada a variação típica dos '
                    'jogadores da mesma faixa de idade.</div>', unsafe_allow_html=True)
    with b:
        st.markdown("## Em todas as idades")
        pi = BT["por_idade"]
        fx = list(pi.keys())
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Oportunidades robustas", x=fx, y=[pi[f]["pct_val_robustas"] for f in fx],
                             marker=dict(color=E.ABAIXO, cornerradius=4), text=[f"{pi[f]['pct_val_robustas']:.0f}%" for f in fx],
                             textposition="outside", cliponaxis=False, textfont=dict(color=E.TEXT)))
        fig.add_trace(go.Bar(name="Demais jogadores", x=fx, y=[pi[f]["pct_val_demais"] for f in fx],
                             marker=dict(color=E.T_OUT, cornerradius=4), text=[f"{pi[f]['pct_val_demais']:.0f}%" for f in fx],
                             textposition="outside", cliponaxis=False, textfont=dict(color=E.MUTED)))
        fig.update_layout(height=320, barmode="group", bargap=.3, bargroupgap=.08,
                          yaxis=dict(ticksuffix="%", title="Valorizaram em 12 meses", range=[0, 75]),
                          xaxis=dict(title="Idade na data do teste"), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, config=CFG, width="stretch")
        st.markdown('<div class="nota">Parte dos jogadores cujo valor subiu em 12 meses. Jovens valorizam mais em '
                    'geral; a vantagem das oportunidades aparece dentro de cada faixa.</div>', unsafe_allow_html=True)

    st.markdown("## Ano a ano")
    co = BT["coortes"]
    anos = list(co.keys())
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Oportunidades robustas", x=[a_[:4] for a_ in anos],
                         y=[co[k]["pct_robustas_valorizaram"] for k in anos], marker=dict(color=E.ABAIXO, cornerradius=4),
                         text=[f"{co[k]['pct_robustas_valorizaram']:.0f}%" for k in anos], textposition="outside",
                         cliponaxis=False, textfont=dict(color=E.TEXT)))
    fig.add_trace(go.Bar(name="Demais jogadores", x=[a_[:4] for a_ in anos],
                         y=[co[k]["pct_demais_valorizaram"] for k in anos], marker=dict(color=E.T_OUT, cornerradius=4),
                         text=[f"{co[k]['pct_demais_valorizaram']:.0f}%" for k in anos], textposition="outside",
                         cliponaxis=False, textfont=dict(color=E.MUTED)))
    fig.update_layout(height=260, barmode="group", bargap=.35, bargroupgap=.08,
                      yaxis=dict(ticksuffix="%", title="Valorizaram em 12 meses", range=[0, 50]),
                      xaxis=dict(title="Temporada do teste (julho)", type="category"), legend=dict(orientation="h", y=1.15))
    st.plotly_chart(fig, config=CFG, width="stretch")

    st.markdown("## Alguns que o modelo apontou antes de valorizar")
    if BTJ is not None:
        ex = BTJ.head(15)
        st.dataframe(pd.DataFrame({
            "Data do teste": ex.t0.str[:4], "Jogador": ex.name, "Idade": ex.idade.round(0).astype("Int64"),
            "Clube na época": ex.clube, "Valor na época": ex.valor0.map(eur), "Modelo na época": ex.previsto.map(eur),
            "Valor 12 meses depois": ex.valor12.map(eur)}), hide_index=True, width="stretch")
        st.markdown(f'<div class="nota">Exemplos escolhidos entre os maiores acertos. A maioria das apostas não '
                    f'explode assim: das oportunidades robustas, {tot["robustas"]["pct_valorizaram"]:.0f}% valorizaram em 12 '
                    f'meses, contra {tot["demais"]["pct_valorizaram"]:.0f}% dos demais.</div>', unsafe_allow_html=True)
    cf = BT.get("comparacao_fotmob")
    if cf:
        sem, com = cf["sem_fotmob"], cf["com_fotmob"]
        st.markdown("## As estatísticas avançadas ajudam?")
        st.markdown('<div class="nota" style="margin-bottom:10px">Mesmo teste nas 13 ligas europeias com dados do '
                    'FotMob, com dois modelos treinados sobre os mesmos jogadores: um só com as variáveis do teste '
                    'acima e outro com as 21 estatísticas avançadas da temporada anterior (xG, xA, ações defensivas, '
                    'passes, dribles...).</div>', unsafe_allow_html=True)
        linhas = [("Erro mediano no valor da época (450+ min)", "erro_mediano_pct_450min", "{:.0f}%", -1),
                  ("Correlação entre o sinal do modelo e a valorização", "spearman_gap_cresc", "{:.2f}", 1),
                  ("Distância entre o 5º e o 1º quinto (acima do esperado p/ idade)", "distancia_q5_q1", "{:.1f} pontos", 1),
                  ("Oportunidades robustas que valorizaram", "robustas_pct_valorizaram", "{:.0f}%", 1),
                  ("Vantagem das robustas (mesma idade, liga e ano)", "efeito_robusta_controlado_pct", "{:+.0f}%", 1)]
        st.dataframe(pd.DataFrame([{"Medida": n, "Sem FotMob": f.format(sem[k]).replace(".", ","),
                                    "Com FotMob": f.format(com[k]).replace(".", ","),
                                    "Melhorou?": "sim" if (com[k] - sem[k]) * d > 0 else "não"}
                                   for n, k, f, d in linhas]), hide_index=True, width="stretch")
        melhores = sum((cf["com_fotmob"]["por_coorte"][t]["spearman"] > cf["sem_fotmob"]["por_coorte"][t]["spearman"])
                       for t in cf["com_fotmob"]["por_coorte"])
        st.markdown(f'<div class="nota">O ganho é moderado, mas aparece em todas as medidas e em {melhores} de '
                    f'{len(cf["coortes"])} anos testados. As estatísticas avançadas ajudam mais a estimar o valor atual '
                    'do que a prever a valorização, que depende também de lesões, transferências e sorte.</div>',
                    unsafe_allow_html=True)

    pr = BT.get("precos_reais")
    if pr:
        st.markdown("## E contra preços pagos de verdade?")
        st.markdown('<div class="nota" style="margin-bottom:10px">O alvo do modelo é o valor do Transfermarkt, que é uma '
                    f'estimativa. Aqui o teste é contra {pr["n_vendas"]:,} vendas definitivas com valor pago nos 12 meses '.replace(",", ".") +
                    'seguintes a cada data de teste (sem empréstimos).</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown(E.faixa([
                (f"{pr['erro_mediano_transfermarkt_pct']:.0f}%", "erro do Transfermarkt", ""),
                (f"{pr['erro_mediano_modelo_pct']:.0f}%", "erro do modelo", "neg"),
            ]), unsafe_allow_html=True)
            st.markdown('<div class="nota">Diferença mediana entre o preço pago e cada estimativa na data do teste. '
                        'Para prever quanto um clube vai pagar, o valor do site é melhor que o do modelo: ele já '
                        'incorpora informações que o modelo não tem (contrato, lesões, interesse de outros clubes).'
                        '</div>', unsafe_allow_html=True)
        with c2:
            st.markdown(E.faixa([
                (f"{pr['robustas']['pct_vendidas_acima_tm']:.0f}%", "das robustas vendidas acima do site", "pos"),
                (f"{pr['demais']['pct_vendidas_acima_tm']:.0f}%", "dos demais", ""),
            ]), unsafe_allow_html=True)
            st.markdown(f'<div class="nota">Mas o sinal do radar aparece no preço: os jogadores apontados como baratos '
                        f'foram vendidos pela mediana de {pr["robustas"]["razao_mediana"]:.2f}× o valor do site, contra '.replace(".", ",") +
                        f'{pr["demais"]["razao_mediana"]:.2f}× dos demais ({pr["robustas"]["n"]} vendas de oportunidades '.replace(".", ",") +
                        'robustas).</div>', unsafe_allow_html=True)

    st.markdown("## Como o teste foi feito")
    st.markdown("""
- **Quatro datas:** julho de 2022, 2023, 2024 e 2025. Em cada uma, o modelo foi treinado de novo só com os dados
  disponíveis naquele dia (valor de mercado, perfil e os 12 meses anteriores de minutos, gols e assistências).
- **Fora da amostra:** como no app, cada jogador é estimado por um modelo que não viu ninguém do clube dele.
- **Resultado medido depois:** o valor registrado entre 10 e 14 meses após a data do teste.
- **Escopo:** as 14 ligas europeias com estatísticas jogo a jogo na base histórica. Contrato e convocações ficaram
  de fora, porque a base só tem o valor atual dessas informações.
- **Limite:** jogadores sem valor 12 meses depois (aposentados, ou que foram para ligas fora da base) não entram.
""")


# ------------------------------------------------------------------ Achados
def pagina_achados():
    st.markdown(E.hero("Achados",
                       "O que os dados dizem sobre o mercado: oportunidades de hoje, o que funcionou no passado e o "
                       "nível de cada liga. Os números se atualizam toda semana.", META), unsafe_allow_html=True)
    arq = D / "achados.json"
    if not arq.exists():
        st.info("Os achados aparecem depois da próxima atualização dos dados.")
        return
    achados = json.loads(arq.read_text(encoding="utf-8"))
    for grupo in dict.fromkeys(a["grupo"] for a in achados):
        st.markdown(f"## {grupo}")
        itens = [a for a in achados if a["grupo"] == grupo]
        for a in itens:
            c1, c2 = st.columns([1, 2.2], gap="large", vertical_alignment="center")
            c1.markdown(f'<div style="font-size:2.6rem;font-weight:760;font-stretch:118%;color:{E.ABAIXO};'
                        f'line-height:1">{E.esc(a["numero"])}</div><div style="color:{E.MUTED};font-size:.9rem;'
                        f'margin-top:6px">{E.esc(a["rotulo"])}</div>', unsafe_allow_html=True)
            c2.markdown(f'<div style="font-size:1.15rem;font-weight:680;color:{E.TEXT};margin-bottom:6px">'
                        f'{E.esc(a["titulo"])}</div><div style="color:{E.MUTED};line-height:1.55">{E.esc(a["texto"])}'
                        '</div>', unsafe_allow_html=True)
            g = a.get("grafico")
            if g and a["id"] == "ligas_baratas":
                x, y = g["x"][:15][::-1], g["y"][:15][::-1]
                fig = go.Figure(go.Bar(x=y, y=x, orientation="h", marker=dict(color=E.ABAIXO, cornerradius=4),
                                       text=[f"{v:.0f}%" for v in y], textposition="outside", cliponaxis=False,
                                       textfont=dict(color=E.TEXT), hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
                fig.update_layout(height=60 + 26 * len(x), xaxis=dict(visible=False),
                                  yaxis=dict(tickfont=dict(color=E.TEXT)), margin=dict(l=0, r=40, t=6, b=0))
                with st.expander("Ver as 15 ligas com mais oportunidades robustas"):
                    st.plotly_chart(fig, config=CFG, width="stretch")
            if g and a["id"] == "nivel":
                cores = [E.ABAIXO if n >= 80 else E.FAINT for n in g["n"]]
                fig = go.Figure(go.Bar(
                    x=g["y"], y=g["x"], orientation="h", marker=dict(color=cores, cornerradius=4),
                    customdata=g["n"], text=[f"+{v:.2f}".replace(".", ",") for v in g["y"]], textposition="outside",
                    cliponaxis=False, textfont=dict(color=E.TEXT),
                    hovertemplate="%{y}: nota %{x:+.2f} vs Premier League<br>%{customdata} jogadores em comum"
                                  "<extra></extra>"))
                fig.update_layout(height=70 + 22 * len(g["x"]), xaxis=dict(visible=False),
                                  yaxis=dict(tickfont=dict(color=E.TEXT, size=11)), margin=dict(l=0, r=50, t=6, b=0))
                with st.expander("Ver o nível de todas as ligas"):
                    st.plotly_chart(fig, config=CFG, width="stretch")
                    st.markdown('<div class="nota">Quanto maior a barra, mais a nota de um mesmo jogador sobe nessa liga '
                                'em relação à Premier League (ou seja, mais fácil é a liga). Em cinza, ligas com menos '
                                'de 80 jogadores em comum com as outras: o número se apoia mais na força dos clubes.'
                                '</div>', unsafe_allow_html=True)
            st.markdown(f'<div style="border-bottom:1px solid {E.LINE};margin:14px 0 18px"></div>',
                        unsafe_allow_html=True)


# ------------------------------------------------------------------ Favoritos
def pagina_favoritos():
    favs = st.session_state.get("favs")
    if favs is None:
        st.info("Carregando seus favoritos…")
        return
    st.markdown(E.hero("Favoritos", "Os jogadores que você marcou com a estrela, por posição. A lista fica salva "
                       "neste navegador e os números se atualizam toda semana.", META), unsafe_allow_html=True)
    F = J[J.jogador_id.isin(favs)].copy()
    if F.empty:
        st.markdown('<div class="nota">Nenhum favorito ainda. Abra um jogador e clique em ☆ Favoritar.</div>',
                    unsafe_allow_html=True)
        return
    F["ordem"] = F.grupo_pos.map({g: i for i, g in enumerate(ORDEM_POS)}).fillna(99)
    st.markdown(E.faixa([
        (len(F), "jogadores na lista", ""),
        (eur(F.valor_mercado_eur.sum()), "em valor de mercado somado", ""),
        (eur(F.valor_previsto_eur.sum()), "pelo modelo", "pos" if F.valor_previsto_eur.sum() > F.valor_mercado_eur.sum() else "neg"),
    ]), unsafe_allow_html=True)
    for grupo, G in F.sort_values(["ordem", "valor_mercado_eur"], ascending=[True, False]).groupby("ordem", sort=True):
        nome_g = G.grupo_pos.iloc[0] if isinstance(G.grupo_pos.iloc[0], str) else "Outros"
        st.markdown(f"## {nome_g}{'s' if not nome_g.endswith('s') else ''} ({len(G)})")
        show = pd.DataFrame({
            "Jogador": G.nome, "Idade": G.idade.round(0).astype("Int64"), "Posição": G.posicao_pt, "Clube": G.clube,
            "Liga": G.nome_liga, "Minutos": G.minutos.astype("Int64"), "G+A": (G.gols + G.assistencias).astype("Int64"),
            "Mercado": G.valor_mercado_eur / 1e6, "Modelo": G.valor_previsto_eur / 1e6, "Diferença": G.gap_pct,
            "Variação 90 dias": G.var_90d_pct, "Contrato até": pd.to_datetime(G.contrato_ate).dt.strftime("%m/%Y")})
        ev = st.dataframe(show, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                          key=f"fav_{grupo}",
                          column_config={"Mercado": st.column_config.NumberColumn(format="€ %.1f mi"),
                                         "Modelo": st.column_config.NumberColumn(format="€ %.1f mi"),
                                         "Diferença": st.column_config.NumberColumn(format="%+.0f%%"),
                                         "Variação 90 dias": st.column_config.NumberColumn(format="%+.0f%%")})
        if ev.selection.rows:
            abrir_jogador(G.iloc[ev.selection.rows[0]].jogador_id)
    st.divider()
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    rot = dict(zip(F.jogador_id, F.rotulo))
    tirar = c1.multiselect("Remover da lista", F.jogador_id.tolist(), format_func=lambda i: rot.get(i, str(i)),
                           placeholder="Escolha jogadores")
    if c2.button("Remover", disabled=not tirar, width="stretch"):
        st.session_state["favs"] = [f for f in favs if f not in tirar]
        salvar_favoritos()
        st.rerun()
    csv = F.sort_values("ordem")[["nome", "posicao_pt", "idade", "clube", "nome_liga", "valor_mercado_eur",
                                  "valor_previsto_eur", "gap_pct", "contrato_ate"]].to_csv(index=False).encode("utf-8")
    st.download_button("Baixar lista (CSV)", csv, "favoritos.csv", "text/csv")


# ------------------------------------------------------------------ Sobre
def pagina_sobre():
    st.markdown(E.hero("Como o modelo funciona",
                       "Um modelo de gradient boosting estima o valor de mercado a partir de perfil, contexto e "
                       "desempenho. O que importa no radar é onde ele discorda do mercado.", META),
                unsafe_allow_html=True)
    st.markdown(E.faixa([
        (f"{M['n_jogadores']:,}".replace(",", "."), "jogadores no treino", ""),
        (f"{M['spearman']:.2f}", "acerto da ordem (Spearman)", ""),
        (f"{M['r2_log']:.2f}", "R² em log", ""),
        (f"{M['erro_mediano_pct']:.0f}%", "erro mediano", ""),
        (f"{M['dentro_faixa_p10_p90_pct']:.0f}%", "dos valores dentro da faixa", ""),
    ]), unsafe_allow_html=True)
    a, b = st.columns([1.1, 1], gap="large")
    with a:
        st.markdown("## O que mais pesa")
        imp = pd.Series(M["importancia"]).head(12).iloc[::-1]
        fig = go.Figure(go.Bar(x=imp.values * 100, y=imp.index, orientation="h",
                               marker=dict(color=E.T_DEF, cornerradius=4), text=[f"{v * 100:.0f}%" for v in imp.values],
                               textposition="outside", cliponaxis=False, textfont=dict(color=E.TEXT),
                               hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        fig.update_layout(height=400, xaxis=dict(visible=False), margin=dict(l=0, r=40, t=0, b=0),
                          yaxis=dict(tickfont=dict(color=E.TEXT)))
        st.plotly_chart(fig, config=CFG, width="stretch")
    with b:
        st.markdown("## Método")
        st.markdown(f"""
- **Previsões fora da amostra.** Validação cruzada agrupada por clube (5 partes): cada jogador é estimado por
  um modelo que não viu ninguém do clube dele.
- **Sem vazamento.** A força do clube e da liga usa valores de antes de julho de 2026, e não o valor atual do
  próprio jogador.
- **Comparável entre ligas.** As ligas estão em pontos diferentes da temporada, então o modelo usa proporções
  (parte dos minutos do time, taxas por 90) em vez de totais.
- **Idade com peso de contratação.** A idade entra como "anos até os 28" e "anos acima dos 28", com uma
  restrição: depois do auge, ficar mais velho nunca aumenta o valor. Minutos e produção são multiplicados pelos
  anos de carreira pela frente, porque o mercado paga pelo futuro.
- **Faixa calibrada.** Os erros fora da amostra definem a faixa de 80%, separada por faixa de idade e de valor.
  Uma oportunidade só é "robusta" quando até o cenário pessimista supera o mercado.
""")
        st.markdown("## Erro por região")
        st.dataframe(pd.DataFrame([{"Região": k, "Jogadores": v["n"], "Erro mediano": v["erro_mediano_pct"]}
                                   for k, v in M["por_continente"].items()]), hide_index=True, width="stretch",
                     column_config={"Erro mediano": st.column_config.NumberColumn(format="%.0f%%")})
    st.markdown("## Relatório do olheiro")
    vp = (OL or {}).get("validacao_potencial", {})
    st.markdown(f"""
A ideia vem do Football Manager, mas sem notas inventadas: tudo sai de dados reais.

- **Atributos de 1 a 20.** Cada atributo combina estatísticas Opta (via FotMob) e Transfermarkt, como Finalização
  (xG, finalizações e gols por 90) ou Desarme (desarmes e interceptações por 90). A escala é absoluta, como no
  jogo: 10 é o titular mediano da posição nas 5 grandes ligas da Europa, no nível da Premier League. O nível de cada
  liga foi medido com milhares de jogadores que trocaram de liga desde 2021/22: se a Criação de quem sai da
  Eredivisie para a Premier League cai, em média, um certo tanto, esse é o desconto aplicado à Eredivisie (por
  atributo). Com poucos minutos, a nota é puxada para o típico da liga; ela só aparece a partir de 450 minutos.
- **Pontos fortes e fracos.** Fortes são os atributos com nota 14 ou mais; fracos, os de nota 7 ou menos entre os
  que importam para a posição (um centroavante não é criticado por desarmar pouco).
- **Recomendação.** *Contratar* quando até o cenário pessimista do modelo supera o mercado, com até 29 anos e
  900+ minutos. *Observar* quando há sinal positivo, mas com idade, minutagem ou incerteza contra. *Caro* quando
  até o cenário otimista fica abaixo do mercado. *Inconclusivo* com menos de 450 minutos.
- **Potencial.** Buscamos no histórico (2013-2022) jogadores com mesma posição e idade e valor parecidos na época,
  e vemos o maior valor que atingiram nos 4 anos seguintes. Num teste fora da amostra, o pico real caiu dentro da
  faixa provável em {vp.get("pct_dentro_p25_p75", 0):.0f}% dos casos, abaixo dela em {vp.get("pct_abaixo", 0):.0f}%
  e acima em {vp.get("pct_acima", 0):.0f}% (o ideal é 50/25/25).
""")
    st.markdown("## Limites")
    st.markdown("""
- O alvo é o valor do Transfermarkt, que é uma estimativa e não o preço de uma venda. O modelo aponta onde os
  números divergem do mercado; lesões, potencial e vídeo continuam sendo trabalho do scout.
- É conservador com as estrelas mais caras: modelos de árvore não extrapolam acima dos maiores valores que já viram.
- Veteranos ainda podem aparecer com valor do modelo acima do mercado; no teste no passado, a vantagem do radar
  é bem maior entre jogadores de até 30 anos.
- As estatísticas cobrem só a liga nacional, sem copas e torneios continentais.
""")
    st.markdown('<div class="nota">Fontes: Transfermarkt (coleta própria semanal) e transfermarkt-datasets '
                '(histórico até jul/2026). Projeto de estudo, sem fins comerciais.</div>', unsafe_allow_html=True)


PG_RADAR = st.Page(pagina_radar, title="Radar", default=True)
PG_JOGADOR = st.Page(pagina_jogador, title="Jogador", url_path="jogador")
PG_TRANSF = st.Page(pagina_transferencias, title="Transferências", url_path="transferencias")
PG_VAR = st.Page(pagina_variacao, title="Variação de valor", url_path="variacao")
PG_SOBRE = st.Page(pagina_sobre, title="Como funciona", url_path="modelo")
PG_FAV = st.Page(pagina_favoritos, title="Favoritos", url_path="favoritos")
PG_CONTR = st.Page(pagina_contratos, title="Contratos", url_path="contratos")
PG_CLUBE = st.Page(pagina_clube, title="Clube", url_path="clube")
PG_CMP = st.Page(pagina_comparar, title="Comparar", url_path="comparar")
PG_BT = st.Page(pagina_backtest, title="O radar funciona?", url_path="backtest")
PG_ACH = st.Page(pagina_achados, title="Achados", url_path="achados")
carregar_favoritos()
gravar_pendente()
DIAS_SEM_COLETA = (pd.Timestamp.now().normalize() - DATA_COLETA.normalize()).days
if DIAS_SEM_COLETA > 10:
    st.markdown(
        f'<div style="margin:0 0 14px;padding:10px 16px;border:1px solid #E76624;border-left-width:4px;'
        f'border-radius:6px;background:rgba(231,102,36,.08);color:#E6EDEF;font-size:.92rem">'
        f'<b style="color:#E76624">Dados desatualizados.</b> A última coleta foi em {DATA_TXT}, '
        f'há {DIAS_SEM_COLETA} dias. Valores e estatísticas podem ter mudado desde então.</div>',
        unsafe_allow_html=True)
st.navigation({"Scouting": [PG_RADAR, PG_JOGADOR, PG_CMP, PG_CLUBE, PG_CONTR, PG_FAV],
               "Mercado": [PG_TRANSF, PG_VAR], "Sobre": [PG_ACH, PG_BT, PG_SOBRE]}, position="top").run()
