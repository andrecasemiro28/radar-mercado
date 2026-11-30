"""Modelo de valor de mercado.

Prevê log(valor de mercado) a partir de perfil, contexto (liga/clube), desempenho na
temporada e contrato. As previsões usadas no app são *fora da amostra*: cada jogador é
previsto por um modelo que não viu nenhum jogador do clube dele (GroupKFold por clube).
Assim, a diferença entre o valor previsto e o valor de mercado mede algo real, e não
apenas o quanto o modelo decorou os dados.

Saídas em data/processed/:
  previsoes.csv        valor previsto, faixa (p10-p90), gap e contribuições (SHAP) por jogador
  metricas_modelo.json desempenho na validação cruzada
  similares.csv        5 jogadores de perfil parecido e mais baratos para cada jogador
  percentis.csv        percentil de cada métrica por 90 min vs. mesma posição e liga
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

RAIZ = Path(__file__).parent
OUT = RAIZ / "data" / "processed"
SEED = 42

POS_GRUPO = {
    "Goalkeeper": "Goleiro",
    "Centre-Back": "Zagueiro", "Left-Back": "Lateral", "Right-Back": "Lateral",
    "Defensive Midfield": "Volante", "Central Midfield": "Meia", "Attacking Midfield": "Meia",
    "Left Midfield": "Meia", "Right Midfield": "Meia",
    "Left Winger": "Ponta", "Right Winger": "Ponta",
    "Centre-Forward": "Atacante", "Second Striker": "Atacante",
}
CATEG = ["posicao", "grupo_posicao", "liga", "continente", "pe"]
# Contagens brutas (minutos, gols) não entram: as ligas estão em pontos diferentes da
# temporada (Europa na 13ª rodada, Brasil/MLS no fim). Usamos proporções e taxas por 90.
# Idade entra em duas partes: até os 28 (livre) e anos acima dos 28 (restrição monotônica:
# depois do auge, ficar mais velho nunca pode aumentar o valor). Mais duas interações dizem ao
# modelo que minutos e produção de um jogador com poucos anos de carreira pela frente valem menos.
NUM = ["idade_ate_28", "anos_apos_28", "anos_restantes", "min_x_anos_rest", "ga_x_anos_rest",
       "altura_cm", "contrato_meses", "pct_minutos", "pct_jogos",
       "gols_p90", "assist_p90", "ga_p90", "titular_pct",
       "forca_clube", "forca_liga", "estrangeiro", "dupla_nacionalidade", "convocacoes"]
ROTULOS = {
    "idade": "Idade", "idade_ate_28": "Idade (até 28)", "anos_apos_28": "Anos acima dos 28",
    "anos_restantes": "Anos de carreira pela frente", "min_x_anos_rest": "Minutos x anos pela frente",
    "ga_x_anos_rest": "G+A x anos pela frente", "altura_cm": "Altura", "contrato_meses": "Contrato restante",
    "minutos": "Minutos na liga", "jogos": "Jogos", "pct_jogos": "Jogos (% da temporada)", "pct_minutos": "% dos minutos do time",
    "gols_p90": "Gols por 90", "assist_p90": "Assistências por 90", "ga_p90": "G+A por 90",
    "gols": "Gols", "assistencias": "Assistências", "titular_pct": "% de jogos como titular",
    "forca_clube": "Força do clube", "forca_liga": "Força da liga", "estrangeiro": "Estrangeiro na liga",
    "dupla_nacionalidade": "Dupla nacionalidade", "convocacoes": "Jogos pela seleção",
    "posicao": "Posição", "grupo_posicao": "Grupo de posição", "liga": "Liga",
    "continente": "Continente", "pe": "Pé dominante",
}


def preparar(A: pd.DataFrame) -> pd.DataFrame:
    A = A[A.valor_mercado_eur.notna() & (A.valor_mercado_eur > 0) & A.idade.between(15, 45)].copy()
    A["grupo_posicao"] = A.posicao.map(POS_GRUPO).fillna("Outro")
    for c in ("minutos", "jogos", "gols", "assistencias", "entrou"):
        A[c] = A[c].fillna(0)
    m90 = (A.minutos / 90).where(A.minutos >= 270)
    A["gols_p90"] = A.gols / m90
    A["assist_p90"] = A.assistencias / m90
    A["ga_p90"] = (A.gols + A.assistencias) / m90
    A["titular_pct"] = ((A.jogos - A.entrou) / A.jogos.where(A.jogos > 0)).clip(0, 1)
    A["idade_ate_28"] = A.idade.clip(upper=28)
    A["anos_apos_28"] = (A.idade - 28).clip(lower=0)
    A["anos_restantes"] = (35 - A.idade).clip(lower=0)  # carreira típica até ~35
    A["pct_minutos"] = A.minutos / A.groupby("clube_id").minutos.transform("max").replace(0, np.nan)
    A["pct_jogos"] = A.jogos / A.groupby("liga").jogos.transform("max").replace(0, np.nan)
    A["min_x_anos_rest"] = A.pct_minutos.fillna(0) * A.anos_restantes
    A["ga_x_anos_rest"] = A.ga_p90.fillna(0) * A.anos_restantes
    # força do clube/liga: valores DEFASADOS (base histórica, até jun/2026), para não
    # usar o valor atual do próprio jogador como pista do alvo
    A = A.merge(forca_defasada(), on="clube_id", how="left")
    # clubes sem histórico (ex.: recém-promovidos de divisões fora da base): mediana do
    # elenco atual sem o próprio jogador
    loo = A.groupby("clube_id").valor_mercado_eur.transform(
        lambda v: pd.Series([np.median(np.delete(v.values, i)) if len(v) > 1 else np.nan
                             for i in range(len(v))], index=v.index))
    A["forca_clube"] = A.forca_clube.fillna(np.log1p(loo))
    A["forca_liga"] = A.groupby("liga").forca_clube.transform("median")
    pais_liga = A.pais.replace({"Korea, South": "Korea, South"})
    A["estrangeiro"] = (A.nacionalidade != pais_liga).astype(int)
    A["dupla_nacionalidade"] = A.nacionalidade_2.notna().astype(int)
    if "convocacoes" not in A:
        A["convocacoes"] = np.nan
    for c in CATEG:
        A[c] = A[c].fillna("?").astype("category")
    A["y"] = np.log1p(A.valor_mercado_eur.values)
    return A


def forca_defasada():
    """Mediana do último valor (até jun/2026) dos jogadores que estavam em cada clube."""
    V = pd.read_csv(RAIZ / "data" / "raw" / "player_valuations.csv.gz", parse_dates=["date"])
    V = V[V.date >= "2025-07-01"].sort_values("date").groupby("player_id").tail(1)
    g = V.groupby("current_club_id").market_value_in_eur
    f = np.log1p(g.median()).where(g.count() >= 10)  # poucos jogadores = estimativa enviesada
    return f.rename("forca_clube").rename_axis("clube_id").reset_index()


MONOTONO = {"anos_apos_28": -1, "anos_restantes": 1, "min_x_anos_rest": 1, "ga_x_anos_rest": 1}


def params(alpha=None):
    feats = CATEG + NUM
    p = dict(n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=20,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
             random_state=SEED, verbose=-1,
             monotone_constraints=[MONOTONO.get(f, 0) for f in feats], monotone_constraints_method="advanced")
    if alpha is not None:
        p.update(objective="quantile", alpha=alpha)
    return p


def treinar(A: pd.DataFrame):
    X, y, grupos = A[CATEG + NUM], A.y, A.clube_id
    gkf = GroupKFold(n_splits=5)
    oof = pd.DataFrame(index=A.index, columns=["prev", "p10", "p90"], dtype=float)
    contrib = np.zeros((len(A), len(CATEG + NUM) + 1))
    for tr, te in gkf.split(X, y, grupos):
        m = lgb.LGBMRegressor(**params()).fit(X.iloc[tr], y.iloc[tr])
        oof.iloc[te, 0] = m.predict(X.iloc[te])
        contrib[te] = m.predict(X.iloc[te], pred_contrib=True)
    # faixa de incerteza (conformal por grupo): quantis 10% e 90% dos erros fora da amostra,
    # calculados separadamente por faixa de idade e de valor, onde o erro tem tamanhos diferentes
    res = y - oof.prev
    grupo = (pd.cut(A.idade, [0, 21, 24, 28, 31, 50]).astype(str) + "|"
             + pd.qcut(oof.prev, 4, labels=False).astype(str))
    q10 = res.groupby(grupo).transform(lambda r: r.quantile(.10))
    q90 = res.groupby(grupo).transform(lambda r: r.quantile(.90))
    oof["p10"], oof["p90"] = oof.prev + q10, oof.prev + q90
    k = 1.0
    # métricas
    err = oof.prev - y
    real, prev = np.expm1(y), np.expm1(oof.prev)
    met = {
        "n_jogadores": int(len(A)), "n_ligas": int(A.liga.nunique()),
        "r2_log": float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        "mae_log": float(err.abs().mean()),
        "erro_mediano_pct": float((np.abs(prev / real - 1)).median() * 100),
        "fator_calibracao_faixa": float(k),
        "dentro_faixa_p10_p90_pct": float(((y >= oof.p10) & (y <= oof.p90)).mean() * 100),
        "spearman": float(pd.Series(oof.prev).corr(y, method="spearman")),
    }
    met["por_continente"] = {
        k: {"n": int(g.shape[0]), "erro_mediano_pct": float((np.abs(np.expm1(oof.prev[g.index]) / np.expm1(g.y) - 1)).median() * 100)}
        for k, g in A.groupby("continente", observed=True)}
    # modelo final (todos os dados) para importância
    final = lgb.LGBMRegressor(**params()).fit(X, y)
    imp = pd.Series(final.booster_.feature_importance("gain"), index=CATEG + NUM)
    met["importancia"] = {ROTULOS.get(k, k): float(v) for k, v in (imp / imp.sum()).sort_values(ascending=False).items()}
    return oof, contrib, met


FEATS_PERFIL = ["idade", "pct_minutos", "gols_p90", "assist_p90", "titular_pct", "forca_clube", "altura_cm"]


def perfis(A):
    """Perfil padronizado (z-score dentro do grupo de posição), usado pelo filtro de parecidos do app."""
    P = A[["jogador_id", "grupo_posicao"] + FEATS_PERFIL].copy()
    for f in FEATS_PERFIL:
        g = P.groupby("grupo_posicao", observed=True)[f]
        P[f] = ((P[f] - g.transform("mean")) / g.transform("std").replace(0, 1)).fillna(0).round(4)
    return P


def similares(A, k=5):
    """Perfil parecido (mesmo grupo de posição) e valor de mercado menor."""
    feats = FEATS_PERFIL
    linhas = []
    for gp, g in A.groupby("grupo_posicao", observed=True):
        Z = g[feats].astype(float)
        Z = (Z - Z.mean()) / Z.std(ddof=0).replace(0, 1)
        Z = Z.fillna(0).values
        Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
        S = Zn @ Zn.T
        vals = g.valor_mercado_eur.values
        ids = g.jogador_id.values
        for i in range(len(g)):
            ordem = np.argsort(-S[i])
            achados = [j for j in ordem if j != i and vals[j] < vals[i]][:k]
            for r, j in enumerate(achados, 1):
                linhas.append({"jogador_id": ids[i], "rank": r, "similar_id": ids[j],
                               "similaridade": round(float(S[i, j]), 3)})
    return pd.DataFrame(linhas)


def percentis(A):
    mets = ["minutos", "pct_minutos", "gols_p90", "assist_p90", "ga_p90", "titular_pct"]
    P = A[["jogador_id", "grupo_posicao", "liga"] + mets].copy()
    for m in mets:
        P[m + "_pct"] = P.groupby(["grupo_posicao", "liga"], observed=True)[m].rank(pct=True) * 100
    return P[["jogador_id"] + [m + "_pct" for m in mets]]


def main():
    A = pd.read_csv(OUT / "jogadores_atual.csv")
    # convocações: vêm da base histórica (perfil do jogador)
    P = pd.read_csv(RAIZ / "data" / "raw" / "players.csv.gz", usecols=["player_id", "international_caps"])
    A = A.merge(P.rename(columns={"player_id": "jogador_id", "international_caps": "convocacoes"}),
                on="jogador_id", how="left")
    A = preparar(A)
    oof, contrib, met = treinar(A)
    R = A[["jogador_id"]].copy()
    R["valor_previsto_eur"] = np.expm1(oof.prev).round(-4)
    R["previsto_p10_eur"] = np.expm1(oof.p10).round(-4)
    R["previsto_p90_eur"] = np.expm1(oof.p90).round(-4)
    R["gap_pct"] = ((R.valor_previsto_eur / A.valor_mercado_eur - 1) * 100).round(1)
    R["titular_pct"] = A.titular_pct.round(3)
    nomes = CATEG + NUM
    C = pd.DataFrame(contrib[:, :-1], columns=[f"shap_{c}" for c in nomes], index=A.index).round(4)
    C["shap_base"] = contrib[:, -1].round(4)
    R = pd.concat([R, C], axis=1)
    R.to_csv(OUT / "previsoes.csv", index=False)
    similares(A).to_csv(OUT / "similares.csv", index=False)
    percentis(A).to_csv(OUT / "percentis.csv", index=False)
    perfis(A).to_csv(OUT / "perfis.csv", index=False)
    met["rotulos"] = ROTULOS
    (OUT / "metricas_modelo.json").write_text(json.dumps(met, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in met.items() if k not in ("importancia", "rotulos")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
