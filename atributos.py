"""Atributos de 1 a 20, relatório de olheiro e potencial — tudo a partir de dados reais.

Atributos: cada um combina estatísticas Opta (via FotMob) e Transfermarkt. O jogador é comparado
com os da mesma posição nas 5 grandes ligas europeias (percentil), com dois ajustes:
  1. nível da liga, medido em ajuste_liga.py com jogadores que trocaram de liga: para cada atributo,
     quanto o percentil (em logit) de um mesmo jogador sobe naquela liga em relação à Premier League.
     Esse efeito é descontado, levando todos ao nível da Premier League. Sem o arquivo, usa a regra
     antiga: percentil × fator entre 0,75 (liga mais fraca) e 1,0 (mais forte);
  2. amostra: com poucos minutos o percentil é puxado para a média (peso pleno a partir de 1.350 min ou
     de 60% dos minutos possíveis na liga até agora, o que vier primeiro).
Escala: 1 + 19 × percentil (10 ≈ titular mediano da posição nas 5 grandes ligas, 19-20 ≈ top 5%).

Potencial: jogadores do histórico (transfermarkt-datasets, 2013-2022) com mesma posição, idade
(±1 ano) e valor parecido (±25%) na mesma época. Olhamos o maior valor que cada um atingiu nos 4
anos seguintes. Resultado: mediana e faixa provável (p25-p75), validada fora da amostra.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data/processed")
RAW = Path("data/raw")
MIN_MINUTOS = 450
MIN_PLENO = 1350

POS_GRUPO = {
    "Goalkeeper": "Goleiro", "Centre-Back": "Zagueiro", "Left-Back": "Lateral", "Right-Back": "Lateral",
    "Defensive Midfield": "Volante", "Central Midfield": "Meia", "Attacking Midfield": "Meia",
    "Left Midfield": "Meia", "Right Midfield": "Meia", "Left Winger": "Ponta", "Right Winger": "Ponta",
    "Centre-Forward": "Atacante", "Second Striker": "Atacante",
}

# atributo -> {coluna: peso}
ATRIB_LINHA = {
    "Finalização": {"fm_xg_p90": .45, "fm_finalizacoes_p90": .2, "gols_p90": .35},
    "Criação": {"fm_xa_p90": .35, "fm_chances_p90": .25, "fm_grandes_chances_p90": .2, "assist_p90": .2},
    "Drible": {"fm_dribles_p90": .7, "fm_toques_area_p90": .3},
    "Passe": {"fm_passes_p90": .4, "fm_quebra_linha_p90": .35, "fm_lancamentos_p90": .25},
    "Desarme": {"fm_desarmes_p90": .55, "fm_intercept_p90": .45},
    "Proteção da área": {"fm_cortes_p90": .6, "fm_bloqueios_p90": .4},
    "Pressão": {"fm_recuperacoes_p90": .5, "fm_roubadas_p90": .5},
    "Desempenho": {"fm_nota": 1.0},
}
ATRIB_GOL = {
    "Defesas": {"fm_pct_defesas": .6, "fm_defesas_p90": .4},
    "Gols evitados": {"fm_gols_evitados_p90": 1.0},
    "Jogo com os pés": {"fm_passes_p90": .5, "fm_lancamentos_p90": .5},
    "Desempenho": {"fm_nota": 1.0},
}
# atributos que importam para cada posição (pontos fracos só saem daqui)
RELEVANTES = {
    "Goleiro": list(ATRIB_GOL),
    "Zagueiro": ["Desarme", "Proteção da área", "Passe", "Pressão", "Desempenho"],
    "Lateral": ["Desarme", "Criação", "Drible", "Passe", "Pressão", "Desempenho"],
    "Volante": ["Desarme", "Pressão", "Passe", "Proteção da área", "Desempenho"],
    "Meia": ["Criação", "Passe", "Drible", "Finalização", "Pressão", "Desempenho"],
    "Ponta": ["Finalização", "Criação", "Drible", "Pressão", "Desempenho"],
    "Atacante": ["Finalização", "Criação", "Drible", "Pressão", "Desempenho"],
}
NAO_CONTAGEM = {"fm_nota", "fm_pct_defesas", "gols_p90", "assist_p90"}


# ------------------------------------------------------------ atributos
def base():
    J = pd.read_csv(D / "jogadores_atual.csv")
    P = pd.read_csv(D / "previsoes.csv")
    F = pd.read_csv(D / "perfis.csv")[["jogador_id", "forca_clube"]]
    A = J.merge(P[["jogador_id", "valor_previsto_eur", "previsto_p10_eur", "previsto_p90_eur", "gap_pct"]],
                on="jogador_id", how="left").merge(F, on="jogador_id", how="left")
    A["grupo"] = A.posicao.map(POS_GRUPO)
    m90 = (A.minutos.fillna(0) / 90).where(A.minutos >= 270)
    A["gols_p90"] = A.gols.fillna(0) / m90
    A["assist_p90"] = A.assistencias.fillna(0) / m90
    return A


def fator_liga(A):
    """0,75 para a liga mais fraca até 1,0 para a mais forte (mediana da força dos clubes, já em escala log
    padronizada em perfis.csv)."""
    fl = A.groupby("liga").forca_clube.median()
    k = (fl - fl.min()) / (fl.max() - fl.min())
    return (0.75 + 0.25 * k).rename("fator_liga")


# estatísticas do Transfermarkt usam o efeito da estatística equivalente do FotMob
EQUIV_AJUSTE = {"gols_p90": "fm_xg_p90", "assist_p90": "fm_xa_p90"}


def carregar_ajuste():
    arq = D / "ajuste_liga.json"
    return json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else None


def ajustar_liga(A, cols, AJ):
    """Converte cada estatística para o nível da liga de referência (Premier League)."""
    A = A.copy()
    for c in cols:
        e = AJ["estatisticas"].get(EQUIV_AJUSTE.get(c, c))
        if not e or c not in A:
            continue
        b = A.liga.map(e["efeito"]).fillna(0.0)
        if e["aditiva"]:
            A[c] = A[c] - b
        else:
            # log(x + c) - b, de volta à escala original; para gols/assistências usamos só a proporção
            cc = e["c"] if c not in EQUIV_AJUSTE else 0.0
            A[c] = ((A[c] + cc) * np.exp(-b) - cc).clip(lower=0)
    return A


TOP5 = ["GB1", "ES1", "IT1", "L1", "FR1"]


def logit(p):
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def cdf(ref, x):
    """Percentil de cada valor de x dentro da distribuição de referência (NaN continua NaN)."""
    r = np.sort(ref.dropna().to_numpy(float))
    if not len(r):
        return pd.Series(np.nan, index=x.index)
    v = x.to_numpy(float)
    p = (np.searchsorted(r, v, "left") + np.searchsorted(r, v, "right")) / 2 / len(r)
    return pd.Series(np.where(np.isnan(v), np.nan, p), index=x.index)


def atributos(A):
    A = A.copy()
    AJ = carregar_ajuste()
    cols = sorted({c for d in (ATRIB_LINHA, ATRIB_GOL) for a in d.values() for c in a})
    # Na lista do FotMob, quem não aparece numa estatística de contagem tem zero
    # (só vale se a liga tiver essa estatística; ex.: KR1, TS1, RO1, SER1 não têm xG).
    tem = A[A.fm_minutos >= MIN_MINUTOS].groupby("liga")[cols].apply(lambda d: d.notna().any())
    for c in cols:
        if c in NAO_CONTAGEM:
            continue
        ok = A.liga.map(tem[c]).fillna(False).astype(bool) & (A.fm_minutos >= MIN_MINUTOS)
        A.loc[ok & A[c].isna(), c] = 0
    A = A.merge(fator_liga(A), left_on="liga", right_index=True, how="left")
    if AJ:
        A["fator_liga"] = 1.0  # o nível da liga entra pelo efeito estimado em cada atributo (abaixo)
    elig = (A.fm_minutos >= MIN_MINUTOS) & A.grupo.notna()
    # peso pleno a partir de 1.350 min, ou de 60% dos minutos possíveis na liga até agora
    # (ligas europeias estão no meio da temporada; Brasil e MLS, no fim)
    pleno = np.minimum(MIN_PLENO, 0.6 * A.groupby("liga").fm_minutos.transform("max"))
    peso_amostra = (A.fm_minutos / pleno).clip(upper=1)
    saida = A[["jogador_id"]].copy()
    detalhe = {}
    for grupo, g in A[elig].groupby("grupo"):
        defs = ATRIB_GOL if grupo == "Goleiro" else ATRIB_LINHA
        # referência: jogadores da posição nas 5 grandes ligas (com o ajuste, todos já estão no nível
        # da Premier League; sem ele, a referência são as 31 ligas, como antes)
        # só titulares (peso pleno de minutos): 10 = titular mediano da posição nas 5 grandes ligas
        ref = (g.liga.isin(TOP5) & (peso_amostra[g.index] >= 1)) if AJ else pd.Series(True, index=g.index)
        pct_col = {c: cdf(g.loc[ref, c], g[c]) for c in {c for d in defs.values() for c in d} if c in g}
        efeitos = (AJ or {}).get("atributos", {})
        for nome, comp in defs.items():
            num = sum(pct_col[c].fillna(0) * w for c, w in comp.items() if c in pct_col)
            den = sum(pct_col[c].notna() * w for c, w in comp.items() if c in pct_col)
            bruto = (num / den.replace(0, np.nan))
            comp_pct = cdf(bruto[ref], bruto)
            ef = efeitos.get(("gol:" if grupo == "Goleiro" else "") + nome)
            if ef:
                # leva ao nível da Premier League: tira o efeito da liga em escala logit. Efeitos negativos
                # (a liga "esconderia" o jogador) vêm de mudança de papel no time e são zerados.
                b = g.liga.map(ef).fillna(0.0).clip(lower=0)
                z = logit(comp_pct.clip(0.01, 0.99)) - b
                comp_pct = cdf(z[ref], z)  # 10 = titular mediano das 5 grandes, já no nível da Premier League
            # com poucos minutos, puxa para o típico da liga do jogador (não para o da referência)
            tipico = comp_pct.groupby(g.liga).transform("median")
            ajust = (tipico + (comp_pct - tipico) * peso_amostra[g.index]) * g.fator_liga
            nota = (1 + 19 * ajust).round().clip(1, 20)
            saida.loc[g.index, f"at_{nome}"] = nota
            saida.loc[g.index, f"atp_{nome}"] = (comp_pct * 100).round()
        detalhe[grupo] = list(defs)
    saida["fator_liga"] = A.fator_liga
    if AJ and "fm_nota" in AJ["estatisticas"]:
        saida["nota_liga"] = A.liga.map(AJ["estatisticas"]["fm_nota"]["efeito"])
    return saida, detalhe


# ------------------------------------------------------------ relatório
def relatorio(A, S):
    R = A[["jogador_id", "grupo", "idade", "minutos", "fm_minutos", "contrato_meses", "valor_mercado_eur",
           "valor_previsto_eur", "previsto_p10_eur", "previsto_p90_eur", "gap_pct"]].merge(S, on="jogador_id")
    fortes, fracos, rec, motivo = [], [], [], []
    for r in R.itertuples(index=False):
        d = r._asdict()
        g = d["grupo"]
        defs = ATRIB_GOL if g == "Goleiro" else ATRIB_LINHA
        at = {n: d.get(f"at_{n}") for n in defs}
        at = {n: v for n, v in at.items() if pd.notna(v)}
        rel = RELEVANTES.get(g, [])
        f_ = [n for n, v in sorted(at.items(), key=lambda x: -x[1]) if v >= 14][:3]
        w_ = [n for n, v in sorted(at.items(), key=lambda x: x[1]) if v <= 7 and n in rel][:3]
        fortes.append(" | ".join(f_))
        fracos.append(" | ".join(w_))
        # recomendação
        v, p10, p90 = d["valor_mercado_eur"], d["previsto_p10_eur"], d["previsto_p90_eur"]
        idade, mins = d["idade"], d["minutos"] if pd.notna(d["minutos"]) else 0
        if pd.isna(d["valor_previsto_eur"]) or pd.isna(v):
            rec.append(""); motivo.append(""); continue
        if mins < 450:
            rec.append("Inconclusivo"); motivo.append("Poucos minutos na temporada para uma conclusão segura.")
        elif p10 > v and idade <= 29 and mins >= 900:
            rec.append("Contratar")
            txt = "Até o cenário pessimista do modelo supera o valor de mercado, com minutagem sólida."
            if pd.notna(d["contrato_meses"]) and d["contrato_meses"] <= 18:
                txt += " Contrato curto ajuda a negociar."
            motivo.append(txt)
        elif p10 > v:
            rec.append("Observar")
            motivo.append("Abaixo do que os números indicam, mas " +
                          ("a idade reduz o retorno de revenda." if idade > 29 else "com pouca minutagem ainda."))
        elif d["gap_pct"] >= 20:
            rec.append("Observar"); motivo.append("Sinal positivo do modelo, mas a faixa de incerteza inclui o preço atual.")
        elif p90 < v:
            rec.append("Caro"); motivo.append("Até o cenário otimista do modelo fica abaixo do valor de mercado.")
        else:
            rec.append("Preço justo"); motivo.append("O valor de mercado cai dentro da faixa do modelo.")
    R["pontos_fortes"], R["pontos_fracos"], R["recomendacao"], R["motivo"] = fortes, fracos, rec, motivo
    return R


# ------------------------------------------------------------ potencial
def snapshots_historicos():
    pl = pd.read_csv(RAW / "players.csv.gz", usecols=["player_id", "date_of_birth", "sub_position"])
    pl["grupo"] = pl.sub_position.map(POS_GRUPO)
    pl["nasc"] = pd.to_datetime(pl.date_of_birth, errors="coerce")
    pv = pd.read_csv(RAW / "player_valuations.csv.gz", usecols=["player_id", "date", "market_value_in_eur"])
    pv["date"] = pd.to_datetime(pv.date)
    pv = pv[pv.market_value_in_eur > 0].sort_values("date")
    snaps = []
    for ano in range(2013, 2023):
        for mes in (1, 7):
            d0 = pd.Timestamp(ano, mes, 1)
            if d0 > pd.Timestamp(2022, 7, 1):
                continue
            ult = pv[(pv.date <= d0) & (pv.date > d0 - pd.DateOffset(months=12))].groupby("player_id").tail(1)
            fut = pv[(pv.date > d0) & (pv.date <= d0 + pd.DateOffset(years=4))]
            pico = fut.groupby("player_id").market_value_in_eur.max().rename("pico")
            s = ult[["player_id", "market_value_in_eur"]].rename(columns={"market_value_in_eur": "valor"})
            s = s.merge(pico, on="player_id", how="left")
            s["data"] = d0
            snaps.append(s)
    S = pd.concat(snaps).merge(pl[["player_id", "grupo", "nasc"]], on="player_id")
    S["idade"] = (S.data - S.nasc).dt.days / 365.25
    S = S[S.grupo.notna() & S.idade.between(16, 33) & (S.valor >= 1e5)]
    # ~4% somem da base (sem nenhuma avaliação nos 4 anos seguintes) e ficam de fora
    S["razao"] = S.pico / S.valor
    return S.dropna(subset=["razao"])


def vizinhos(H, grupo, idade, valor, min_n=40):
    h = H[grupo]
    for tol_i, tol_v in ((1.0, 0.25), (1.5, 0.4), (2.0, 0.6), (2.5, 0.9)):
        m = (np.abs(h[:, 0] - idade) <= tol_i) & (np.abs(h[:, 1] - np.log(valor)) <= tol_v)
        if m.sum() >= min_n:
            return h[m, 2]
    return None


def potencial(A, S):
    H = {g: d[["idade", "valor", "razao"]].assign(valor=np.log(d.valor)).to_numpy() for g, d in S.groupby("grupo")}
    rows = []
    for r in A[A.grupo.notna() & A.valor_mercado_eur.gt(0) & A.idade.le(30)].itertuples():
        rz = vizinhos(H, r.grupo, r.idade, r.valor_mercado_eur)
        if rz is None:
            continue
        q = np.quantile(rz, [.25, .5, .75])
        rows.append((r.jogador_id, *(q * r.valor_mercado_eur), len(rz), (rz >= 2).mean() * 100))
    return pd.DataFrame(rows, columns=["jogador_id", "pot_p25_eur", "pot_p50_eur", "pot_p75_eur", "pot_n",
                                       "pot_pct_dobrou"])


def validar_potencial(S):
    """Referência 2013-2017, teste 2018-2022 (resultado conhecido só pelo histórico, sem vazar)."""
    ref, tes = S[S.data < pd.Timestamp(2018, 1, 1)], S[S.data >= pd.Timestamp(2018, 7, 1)]
    ref = ref[ref.data + pd.DateOffset(years=4) <= pd.Timestamp(2018, 7, 1)]  # pico já observado na época
    H = {g: d[["idade", "valor", "razao"]].assign(valor=np.log(d.valor)).to_numpy() for g, d in ref.groupby("grupo")}
    amostra = tes[tes.idade <= 30].sample(min(6000, len(tes)), random_state=1)
    dentro50 = abaixo = acima = n = 0
    for r in amostra.itertuples():
        rz = vizinhos(H, r.grupo, r.idade, r.valor)
        if rz is None:
            continue
        q25, q75 = np.quantile(rz, [.25, .75])
        n += 1
        if r.razao < q25:
            abaixo += 1
        elif r.razao > q75:
            acima += 1
        else:
            dentro50 += 1
    return {"n_teste": n, "pct_dentro_p25_p75": round(100 * dentro50 / n, 1),
            "pct_abaixo": round(100 * abaixo / n, 1), "pct_acima": round(100 * acima / n, 1),
            "n_historico": int(len(S)), "periodo": "2013-2022"}


def main():
    A = base()
    S_at, _ = atributos(A)
    R = relatorio(A, S_at)
    print("atributos:", R.filter(like="at_").notna().any(axis=1).sum(), "jogadores")
    print(R.recomendacao.value_counts().to_string())
    H = snapshots_historicos()
    print("histórico:", len(H), "fotos de jogadores")
    P = potencial(A, H)
    print("potencial:", len(P), "jogadores")
    val = validar_potencial(H)
    print("validação:", val)
    R = R.drop(columns=["grupo", "idade", "minutos", "fm_minutos", "contrato_meses", "valor_mercado_eur",
                        "valor_previsto_eur", "previsto_p10_eur", "previsto_p90_eur", "gap_pct"])
    R = R.merge(P, on="jogador_id", how="left")
    R.to_csv(D / "olheiro.csv", index=False)
    AJ = carregar_ajuste()
    meta = {"atributos": {"linha": ATRIB_LINHA, "goleiro": ATRIB_GOL}, "relevantes": RELEVANTES,
            "validacao_potencial": val,
            "ajuste_liga": ({"n_jogadores_trocaram": AJ["n_jogadores_trocaram"], "referencia": AJ["referencia"]}
                            if AJ else None)}
    (D / "olheiro.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
