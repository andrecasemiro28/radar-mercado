"""Backtest: o radar teria funcionado no passado?

Para cada temporada (julho de 2022, 2023, 2024 e 2025), recria o modelo com o que se sabia
NAQUELA data e mede o que aconteceu com o valor de mercado nos 12 meses seguintes.

Pergunta: os jogadores que o modelo apontava como "abaixo do mercado" valorizaram mais
do que os outros, inclusive comparando jogadores da mesma idade?

Escopo: as 14 ligas europeias em que a base histórica tem minutos, gols e assistências
jogo a jogo. Variáveis que só existem "hoje" (contrato, convocações) ficam de fora, para
não usar informação do futuro.

Saídas em data/processed/: backtest.json e backtest_jogadores.csv
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

RAIZ = Path(__file__).parent
RAW, OUT = RAIZ / "data" / "raw", RAIZ / "data" / "processed"
COORTES = ["2022-07-01", "2023-07-01", "2024-07-01", "2025-07-01"]
LIGAS = ["GB1", "ES1", "IT1", "L1", "FR1", "PO1", "NL1", "TR1", "BE1", "RU1", "UKR1", "SC1", "GR1", "DK1"]
POS_GRUPO = {"Goalkeeper": "Goleiro", "Centre-Back": "Zagueiro", "Left-Back": "Lateral", "Right-Back": "Lateral",
             "Defensive Midfield": "Volante", "Central Midfield": "Meia", "Attacking Midfield": "Meia",
             "Left Midfield": "Meia", "Right Midfield": "Meia", "Left Winger": "Ponta", "Right Winger": "Ponta",
             "Centre-Forward": "Atacante", "Second Striker": "Atacante"}
CATEG = ["posicao", "grupo_posicao", "liga", "pe"]
NUM = ["idade_ate_28", "anos_apos_28", "anos_restantes", "min_x_anos_rest", "ga_x_anos_rest",
       "altura_cm", "pct_minutos", "pct_jogos", "gols_p90", "assist_p90", "ga_p90", "forca_clube", "forca_liga"]
MONOTONO = {"anos_apos_28": -1, "anos_restantes": 1, "min_x_anos_rest": 1, "ga_x_anos_rest": 1}


def carregar():
    V = pd.read_csv(RAW / "player_valuations.csv.gz", parse_dates=["date"])
    P = pd.read_csv(RAW / "players.csv.gz", parse_dates=["date_of_birth"],
                    usecols=["player_id", "name", "sub_position", "foot", "height_in_cm", "date_of_birth"])
    A = pd.read_csv(RAW / "appearances.csv.gz", parse_dates=["date"],
                    usecols=["player_id", "player_club_id", "date", "competition_id", "minutes_played", "goals", "assists"])
    A = A[A.competition_id.isin(LIGAS)]
    C = pd.read_csv(RAW / "clubs.csv.gz", usecols=["club_id", "name"])
    return V, P, A, C


def valor_em(V, data, janela_dias):
    """Último valor de cada jogador em (data - janela, data]."""
    d = pd.Timestamp(data)
    v = V[(V.date <= d) & (V.date > d - pd.Timedelta(days=janela_dias))].sort_values("date")
    return v.groupby("player_id").tail(1).set_index("player_id")


def montar_coorte(t0, V, P, A):
    t0 = pd.Timestamp(t0)
    v0 = valor_em(V, t0, 200)
    v0 = v0[v0.player_club_domestic_competition_id.isin(LIGAS)]
    # desempenho na temporada anterior (12 meses até t0), só liga nacional
    a = A[(A.date < t0) & (A.date >= t0 - pd.Timedelta(days=365))]
    st = a.groupby(["player_id", "player_club_id", "competition_id"]).agg(
        minutos=("minutes_played", "sum"), jogos=("minutes_played", "size"),
        gols=("goals", "sum"), assistencias=("assists", "sum")).reset_index()
    st = st.sort_values("minutos").groupby("player_id").tail(1)  # clube principal na temporada
    st["pct_minutos"] = st.minutos / st.groupby("player_club_id").minutos.transform("max")
    st["pct_jogos"] = st.jogos / st.groupby("competition_id").jogos.transform("max")
    D = (v0[["market_value_in_eur", "current_club_id", "player_club_domestic_competition_id"]]
         .rename(columns={"market_value_in_eur": "valor0", "current_club_id": "clube_id",
                          "player_club_domestic_competition_id": "liga"})
         .join(P.set_index("player_id"), how="inner")
         .join(st.set_index("player_id")[["minutos", "jogos", "gols", "assistencias", "pct_minutos", "pct_jogos"]],
               how="left"))
    for c in ("minutos", "jogos", "gols", "assistencias", "pct_minutos", "pct_jogos"):
        D[c] = D[c].fillna(0)
    m90 = (D.minutos / 90).where(D.minutos >= 270)
    D["gols_p90"], D["assist_p90"] = D.gols / m90, D.assistencias / m90
    D["ga_p90"] = (D.gols + D.assistencias) / m90
    D["idade"] = (t0 - D.date_of_birth).dt.days / 365.25
    D = D[D.idade.between(16, 40) & (D.valor0 > 0)]
    D["idade_ate_28"] = D.idade.clip(upper=28)
    D["anos_apos_28"] = (D.idade - 28).clip(lower=0)
    D["anos_restantes"] = (35 - D.idade).clip(lower=0)
    D["min_x_anos_rest"] = D.pct_minutos.fillna(0) * D.anos_restantes
    D["ga_x_anos_rest"] = D.ga_p90.fillna(0) * D.anos_restantes
    # força do clube = mediana dos colegas (sem o próprio jogador); da liga = mediana dos clubes
    def loo_med(s):
        vals = s.values
        return pd.Series([np.median(np.delete(vals, i)) if len(vals) > 1 else np.nan for i in range(len(vals))],
                         index=s.index)
    D["forca_clube"] = np.log1p(D.groupby("clube_id").valor0.transform(loo_med))
    D["forca_liga"] = D.groupby("liga").forca_clube.transform("median")
    D = D.rename(columns={"sub_position": "posicao", "foot": "pe", "height_in_cm": "altura_cm"})
    D["grupo_posicao"] = D.posicao.map(POS_GRUPO).fillna("Outro")
    for c in CATEG:
        D[c] = D[c].fillna("?").astype("category")
    D["y"] = np.log1p(D.valor0)
    # resultado: valor 12 meses depois (registrado entre 10 e 14 meses após t0)
    v1 = V[(V.date > t0 + pd.Timedelta(days=300)) & (V.date <= t0 + pd.Timedelta(days=430))].sort_values("date")
    v1 = v1.groupby("player_id").tail(1).set_index("player_id").market_value_in_eur
    D["valor12"] = v1.reindex(D.index)
    D["t0"] = t0.date().isoformat()
    return D


def prever(D):
    X, y = D[CATEG + NUM], D.y
    params = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1,
                  monotone_constraints=[MONOTONO.get(f, 0) for f in CATEG + NUM],
                  monotone_constraints_method="advanced")
    prev = pd.Series(index=D.index, dtype=float)
    for tr, te in GroupKFold(5).split(X, y, D.clube_id):
        m = lgb.LGBMRegressor(**params).fit(X.iloc[tr], y.iloc[tr])
        prev.iloc[te] = m.predict(X.iloc[te])
    # mesma faixa do app: quantil 10% dos erros por faixa de idade e de valor
    res = y - prev
    grupo = pd.cut(D.idade, [0, 21, 24, 28, 31, 50]).astype(str) + "|" + pd.qcut(prev, 4, labels=False).astype(str)
    p10 = prev + res.groupby(grupo).transform(lambda r: r.quantile(.10))
    D = D.copy()
    D["previsto"] = np.expm1(prev)
    D["gap_pct"] = (D.previsto / D.valor0 - 1) * 100
    D["robusta"] = np.expm1(p10) > D.valor0
    return D


def resumir(B):
    B = B[B.valor12.notna()].copy()
    B["cresc"] = np.log(B.valor12 / B.valor0)
    B["faixa_idade"] = pd.cut(B.idade, [15, 21, 24, 27, 30, 41], labels=["até 21", "22-24", "25-27", "28-30", "31+"])
    B["quintil"] = B.groupby("t0").gap_pct.transform(lambda s: pd.qcut(s, 5, labels=False)) + 1
    # crescimento acima do esperado para a idade (mediana da mesma coorte e faixa de idade)
    B["cresc_ajust"] = B.cresc - B.groupby(["t0", "faixa_idade"], observed=True).cresc.transform("median")
    pct = lambda x: float((np.exp(np.median(x)) - 1) * 100)
    res = {"n_jogadores": int(len(B)), "n_ligas": int(B.liga.nunique()), "coortes": {}}
    for t0, g in B.groupby("t0"):
        res["coortes"][t0] = {
            "n": int(len(g)),
            "quintis": {int(q): {"mediana_var_pct": pct(x.cresc), "acima_idade_pct": pct(x.cresc_ajust),
                                 "n": int(len(x))} for q, x in g.groupby("quintil")},
            "robustas": {"n": int(g.robusta.sum()), "mediana_var_pct": pct(g[g.robusta].cresc),
                         "acima_idade_pct": pct(g[g.robusta].cresc_ajust)},
            "demais": {"mediana_var_pct": pct(g[~g.robusta].cresc), "acima_idade_pct": pct(g[~g.robusta].cresc_ajust)},
            "spearman_gap_cresc": float(g.gap_pct.corr(g.cresc, method="spearman")),
            "pct_robustas_valorizaram": float((g[g.robusta].valor12 > g[g.robusta].valor0).mean() * 100),
            "pct_demais_valorizaram": float((g[~g.robusta].valor12 > g[~g.robusta].valor0).mean() * 100),
        }
    tot = {"robustas": B[B.robusta], "demais": B[~B.robusta]}
    res["total"] = {k: {"n": int(len(g)), "mediana_var_pct": pct(g.cresc), "acima_idade_pct": pct(g.cresc_ajust),
                        "pct_valorizaram": float((g.valor12 > g.valor0).mean() * 100)} for k, g in tot.items()}
    res["quintis_total"] = {int(q): {"mediana_var_pct": pct(x.cresc), "acima_idade_pct": pct(x.cresc_ajust),
                                     "pct_valorizaram": float((x.valor12 > x.valor0).mean() * 100),
                                     "media_acima_idade_pct": float((np.exp(x.cresc_ajust.mean()) - 1) * 100),
                                     "n": int(len(x))} for q, x in B.groupby("quintil")}
    res["por_idade"] = {str(f): {"robustas": pct(x[x.robusta].cresc), "demais": pct(x[~x.robusta].cresc),
                                 "pct_val_robustas": float((x[x.robusta].valor12 > x[x.robusta].valor0).mean() * 100),
                                 "pct_val_demais": float((x[~x.robusta].valor12 > x[~x.robusta].valor0).mean() * 100),
                                 "n_robustas": int(x.robusta.sum())}
                        for f, x in B.groupby("faixa_idade", observed=True)}
    # efeito controlando idade, liga e coorte (regressão simples)
    X = pd.get_dummies(B[["faixa_idade", "liga", "t0"]].astype(str), drop_first=True).astype(float)
    X["robusta"] = B.robusta.astype(float)
    X["const"] = 1.0
    beta, *_ = np.linalg.lstsq(X.values, B.cresc.values, rcond=None)
    res["efeito_robusta_controlado_pct"] = float((np.exp(beta[list(X.columns).index("robusta")]) - 1) * 100)
    return res, B


def main():
    V, P, A, C = carregar()
    partes = []
    for t0 in COORTES:
        D = prever(montar_coorte(t0, V, P, A))
        partes.append(D)
        print(t0, len(D), "jogadores,", int(D.valor12.notna().sum()), "com valor 12 meses depois")
    res, B = resumir(pd.concat(partes))
    nomes = C.set_index("club_id").name
    ex = B[B.robusta].assign(clube=lambda d: d.clube_id.map(nomes)).sort_values("cresc", ascending=False)
    cols = ["t0", "name", "idade", "posicao", "clube", "liga", "valor0", "previsto", "gap_pct", "valor12"]
    ex[cols].round(1).to_csv(OUT / "backtest_jogadores.csv", index=False)
    (OUT / "backtest.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n_jogadores", "total", "efeito_robusta_controlado_pct", "quintis_total")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
