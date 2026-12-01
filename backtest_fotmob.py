"""Backtest com e sem as estatísticas avançadas do FotMob.

Mesmo desenho do backtest.py (coortes de julho de 2022 a 2025, valor 10-14 meses depois), agora
nas 13 ligas europeias com dados do FotMob. Para cada coorte, os jogadores do Transfermarkt são
ligados aos do FotMob da temporada anterior (ligacao.py) e treinamos dois modelos sobre os
MESMOS jogadores:
  - sem FotMob: as variáveis do backtest original;
  - com FotMob: as mesmas + as 21 estatísticas avançadas usadas no app.
A pergunta é se as estatísticas avançadas deixam o radar mais certeiro no futuro.

Entrada: data/fotmob_historico.csv (python coletor_fotmob.py --historico)
Saída:   chave "comparacao_fotmob" em data/processed/backtest.json
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import backtest as bt
from ligacao import ligar_liga
from modelo import FM
from pipeline import FM_COLS

LIGAS = [l for l in bt.LIGAS if l != "UKR1"]  # Ucrânia não tem estatísticas no FotMob


def temporada_de(t0):
    a = pd.Timestamp(t0).year
    return f"{a - 1}/{a}"


def montar_coorte(t0, V, P, A):
    """Coorte do backtest original + liga e clube da temporada (para ligar ao FotMob)."""
    D = bt.montar_coorte(t0, V, P, A)
    t = pd.Timestamp(t0)
    a = A[(A.date < t) & (A.date >= t - pd.Timedelta(days=365))]
    st = (a.groupby(["player_id", "player_club_id", "competition_id"]).minutes_played.sum()
          .reset_index().sort_values("minutes_played").groupby("player_id").tail(1).set_index("player_id"))
    D["clube_temp"] = st.player_club_id.reindex(D.index)
    D["liga_temp"] = st.competition_id.reindex(D.index)
    return D[D.liga.isin(LIGAS)]


def juntar_fotmob(D, F, t0):
    Fs = F[F.temporada == temporada_de(t0)]
    mins = (Fs[Fs.estatistica == "minutos"][["liga", "fm_jogador_id", "nome", "fm_time_id", "minutos"]]
            .drop_duplicates(["liga", "fm_jogador_id"]))
    pares = []
    for liga, fm in mins.groupby("liga"):
        tm = D[D.liga_temp == liga].reset_index()[["player_id", "name", "clube_temp", "minutos"]]
        tm.columns = ["jogador_id", "nome", "clube_id", "minutos"]
        if tm.empty:
            continue
        M, _ = ligar_liga(tm, fm)
        if len(M):
            M["liga"] = liga
            pares.append(M)
            ok = tm[tm.minutos >= 450]
            print(f"   {liga}: {ok.jogador_id.isin(M.jogador_id).mean() * 100:.0f}% dos jogadores com 450+ min ligados")
    if not pares:
        return D.assign(**{c: np.nan for c in FM})
    M = pd.concat(pares)
    piv = Fs[Fs.estatistica.isin(FM_COLS)].drop_duplicates(["liga", "fm_jogador_id", "estatistica"])
    largo = piv.pivot_table(index=["liga", "fm_jogador_id"], columns="estatistica", values="valor").reset_index()
    largo = largo.merge(mins[["liga", "fm_jogador_id", "minutos"]].rename(columns={"minutos": "fm_minutos"}),
                        on=["liga", "fm_jogador_id"], how="left")
    for est, (col, p90) in FM_COLS.items():
        if est not in largo:
            largo[col] = np.nan
            continue
        v = largo[est]
        largo[col] = v if p90 else v / (largo.fm_minutos / 90).where(largo.fm_minutos >= 270)
    X = M[["liga", "fm_jogador_id", "jogador_id"]].merge(largo[["liga", "fm_jogador_id"] + FM],
                                                         on=["liga", "fm_jogador_id"], how="left")
    X = X.drop_duplicates("jogador_id").set_index("jogador_id")[FM]
    return D.join(X, how="left")


def prever(D, num):
    feats = bt.CATEG + num
    X, y = D[feats], D.y
    params = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1,
                  monotone_constraints=[bt.MONOTONO.get(f, 0) for f in feats],
                  monotone_constraints_method="advanced")
    prev = pd.Series(index=D.index, dtype=float)
    for tr, te in GroupKFold(5).split(X, y, D.clube_id):
        m = lgb.LGBMRegressor(**params).fit(X.iloc[tr], y.iloc[tr])
        prev.iloc[te] = m.predict(X.iloc[te])
    res = y - prev
    grupo = pd.cut(D.idade, [0, 21, 24, 28, 31, 50]).astype(str) + "|" + pd.qcut(prev, 4, labels=False).astype(str)
    p10 = prev + res.groupby(grupo).transform(lambda r: r.quantile(.10))
    D = D.copy()
    D["previsto"] = np.expm1(prev)
    D["gap_pct"] = (D.previsto / D.valor0 - 1) * 100
    D["robusta"] = np.expm1(p10) > D.valor0
    D["erro_abs_log"] = (y - prev).abs()
    return D


def metricas(B):
    res, Bv = bt.resumir(B)
    q = res["quintis_total"]
    ok450 = B.minutos >= 450
    r2 = 1 - ((B.y - np.log1p(B.previsto)) ** 2).sum() / ((B.y - B.y.mean()) ** 2).sum()
    return {
        "n_jogadores": res["n_jogadores"],
        "r2_valor_atual_log": round(float(r2), 3),
        "erro_mediano_pct_450min": round(float((np.exp(B[ok450].erro_abs_log.median()) - 1) * 100), 1),
        "spearman_gap_cresc": round(float(np.mean([c["spearman_gap_cresc"] for c in res["coortes"].values()])), 3),
        "quintil5_acima_idade_pct": round(q[5]["acima_idade_pct"], 1),
        "quintil1_acima_idade_pct": round(q[1]["acima_idade_pct"], 1),
        "distancia_q5_q1": round(q[5]["acima_idade_pct"] - q[1]["acima_idade_pct"], 1),
        "robustas_n": res["total"]["robustas"]["n"],
        "robustas_pct_valorizaram": round(res["total"]["robustas"]["pct_valorizaram"], 1),
        "demais_pct_valorizaram": round(res["total"]["demais"]["pct_valorizaram"], 1),
        "efeito_robusta_controlado_pct": round(res["efeito_robusta_controlado_pct"], 1),
        "por_coorte": {t: {"spearman": round(c["spearman_gap_cresc"], 3),
                           "robustas_val": round(c["pct_robustas_valorizaram"], 1),
                           "demais_val": round(c["pct_demais_valorizaram"], 1),
                           "n_robustas": c["robustas"]["n"]} for t, c in res["coortes"].items()},
    }


def main():
    F = pd.read_csv(bt.RAIZ / "data" / "fotmob_historico.csv")
    V, P, A, C = bt.carregar()
    sem, com = [], []
    for t0 in bt.COORTES:
        print(t0, "temporada", temporada_de(t0))
        D = juntar_fotmob(montar_coorte(t0, V, P, A), F, t0)
        print(f"   {len(D)} jogadores, {D.fm_nota.notna().mean() * 100:.0f}% com dados do FotMob")
        sem.append(prever(D, bt.NUM))
        com.append(prever(D, bt.NUM + FM))
    res = {"sem_fotmob": metricas(pd.concat(sem)), "com_fotmob": metricas(pd.concat(com)),
           "ligas": LIGAS, "coortes": bt.COORTES}
    arq = bt.OUT / "backtest.json"
    tudo = json.loads(arq.read_text(encoding="utf-8"))
    tudo["comparacao_fotmob"] = res
    arq.write_text(json.dumps(tudo, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {m: v for m, v in res[k].items() if m != "por_coorte"} for k in ("sem_fotmob", "com_fotmob")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
