"""Quanto as estatísticas "inflam" em cada liga? Estimado com jogadores que trocaram de liga.

Um jogador que sai da Eredivisie para a Premier League costuma ver o xG, os dribles e a nota
caírem: é o mesmo jogador, contra adversários melhores. Usando todos os jogadores que atuaram
em duas ou mais ligas (FotMob, temporadas 2021/22 até a atual, 600+ minutos em cada uma),
estimamos para cada estatística e liga um efeito multiplicativo (ou aditivo, para notas e
percentuais) em relação à Premier League:

    log(estatística + c) = efeito do jogador + efeito da liga

Ligas com poucos jogadores em comum ficam mais perto de uma previsão feita a partir da força da
liga (mediana de valor dos clubes), para não depender de meia dúzia de casos.

Além do efeito por estatística, mede o efeito direto em cada atributo do relatório do olheiro:
o percentil (em logit) do jogador na temporada, com efeitos de jogador, liga e temporada. É esse
efeito que atributos.py usa para levar cada atributo ao "nível Premier League". Estatísticas de
contagem sozinhas variam muito com o estilo do time; o atributo combinado é mais estável.

Saída: data/processed/ajuste_liga.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import FM_COLS

RAIZ = Path(__file__).parent
OUT = RAIZ / "data" / "processed"
REF = "GB1"
MIN_MIN = 600
LAMBDA_PRIOR = 30  # quantos "jogadores em comum" vale a previsão pela força da liga
ADITIVAS = {"fm_nota", "fm_pct_defesas", "fm_gols_evitados_p90"}


def carregar():
    partes = []
    hist = RAIZ / "data" / "fotmob_historico.csv"
    if hist.exists():
        partes.append(pd.read_csv(hist, low_memory=False))
    coletas = sorted((RAIZ / "data" / "coletas").glob("*/fotmob.csv"))
    if coletas:
        partes.append(pd.read_csv(coletas[-1], low_memory=False))
    F = pd.concat(partes, ignore_index=True)
    F["temporada"] = F.temporada.astype(str)
    F = F.drop_duplicates(["liga", "temporada", "fm_jogador_id", "estatistica"])
    mins = (F[F.estatistica == "minutos"][["liga", "temporada", "fm_jogador_id", "minutos"]]
            .rename(columns={"minutos": "fm_minutos"}))
    largo = (F[F.estatistica.isin(FM_COLS)]
             .pivot_table(index=["liga", "temporada", "fm_jogador_id"], columns="estatistica", values="valor")
             .reset_index().merge(mins, on=["liga", "temporada", "fm_jogador_id"], how="left"))
    for est, (col, p90) in FM_COLS.items():
        if est not in largo:
            largo[col] = np.nan
            continue
        largo[col] = largo[est] if p90 else largo[est] / (largo.fm_minutos / 90).where(largo.fm_minutos >= 270)
    cols = [c for c, _ in FM_COLS.values()]
    largo = largo[["liga", "temporada", "fm_jogador_id", "fm_minutos"] + cols]
    largo = largo[largo.fm_minutos >= MIN_MIN]
    # quem não aparece numa lista de contagem tem zero (se a liga-temporada tiver a estatística)
    for c in cols:
        if c in ADITIVAS:
            continue
        tem = largo.groupby(["liga", "temporada"])[c].transform(lambda s: s.notna().any())
        largo.loc[tem & largo[c].isna(), c] = 0
    return largo, cols


def forca_ligas():
    J = pd.read_csv(OUT / "jogadores_atual.csv", usecols=["jogador_id", "liga"])
    P = pd.read_csv(OUT / "perfis.csv", usecols=["jogador_id", "forca_clube"])
    fl = J.merge(P, on="jogador_id").groupby("liga").forca_clube.median()
    return (fl - fl.min()) / (fl.max() - fl.min())


def efeitos(df, col, aditiva, k):
    d = df[["fm_jogador_id", "liga", col]].dropna()
    if aditiva:
        y, c = d[col].to_numpy(float), 0.0
    else:
        pos = d[col][d[col] > 0]
        if len(pos) < 50:
            return None
        c = float(0.1 * pos.median())
        y = np.log(d[col].to_numpy(float) + c)
    # só jogadores que passaram por 2+ ligas identificam diferenças entre ligas
    nlig = d.groupby("fm_jogador_id").liga.transform("nunique").to_numpy()
    d, y = d[nlig >= 2], y[nlig >= 2]
    if len(d) < 100:
        return None
    jog = pd.factorize(d.fm_jogador_id)[0]
    lig_cod, ligas = pd.factorize(d.liga)
    b = np.zeros(len(ligas))
    for _ in range(200):  # mínimos quadrados alternados (efeito do jogador, efeito da liga)
        a = np.bincount(jog, y - b[lig_cod]) / np.bincount(jog)
        r = y - a[jog]
        b_novo = np.bincount(lig_cod, r, minlength=len(ligas)) / (np.bincount(lig_cod, minlength=len(ligas)) + 2)
        if np.abs(b_novo - b).max() < 1e-6:
            b = b_novo
            break
        b = b_novo
    n = pd.Series(np.bincount(lig_cod, minlength=len(ligas)), index=ligas)
    b = pd.Series(b, index=ligas)
    b = b - b.get(REF, 0.0)
    # previsão pela força da liga (regressão ponderada pelos casos) e encolhimento em direção a ela
    kk = k.reindex(b.index)
    ok = kk.notna()
    w = n[ok].to_numpy(float)
    x = (kk[ok] - k.get(REF, 1.0)).to_numpy()
    incl = float((w * x * b[ok].to_numpy()).sum() / max((w * x * x).sum(), 1e-9))
    todas = sorted(set(k.index) | set(b.index))
    prior = pd.Series({l: incl * (k.get(l, np.nan) - k.get(REF, 1.0)) for l in todas}).fillna(0)
    final = {}
    for l in todas:
        nl = n.get(l, 0)
        final[l] = 0.0 if l == REF else float((nl * b.get(l, 0.0) + LAMBDA_PRIOR * prior[l]) / (nl + LAMBDA_PRIOR))
    return {"efeito": final, "c": c, "aditiva": aditiva, "inclinacao_forca": incl,
            "n_linhas": {l: int(n.get(l, 0)) for l in todas}}


def _als(y, fatores, ref_idx, n_iter=300, ridge=2.0):
    """y = soma de efeitos fixos (jogador, liga, temporada) por mínimos quadrados alternados."""
    codigos = [pd.factorize(f)[0] for f in fatores]
    efs = [np.zeros(c.max() + 1) for c in codigos]
    for _ in range(n_iter):
        maior = 0.0
        for i, c in enumerate(codigos):
            r = y - sum(efs[j][codigos[j]] for j in range(len(codigos)) if j != i)
            pen = 0.0 if i == 0 else ridge
            novo = np.bincount(c, r, minlength=len(efs[i])) / (np.bincount(c, minlength=len(efs[i])) + pen)
            maior = max(maior, np.abs(novo - efs[i]).max())
            efs[i] = novo
        if maior < 1e-6:
            break
    return efs, codigos


def efeitos_atributos(df, k):
    """Efeito da liga direto na escala dos atributos: para cada atributo, o percentil (em logit) de cada
    jogador na sua temporada, comparado entre as ligas por onde ele passou. Positivo = na liga o jogador
    aparece melhor do que apareceria na Premier League."""
    from atributos import ATRIB_GOL, ATRIB_LINHA
    df = df.copy()
    df["goleiro"] = df.fm_pct_defesas.notna() | df.fm_defesas_p90.gt(0)
    res = {}
    for gk, defs in ((False, ATRIB_LINHA), (True, ATRIB_GOL)):
        d = df[df.goleiro == gk].copy()
        for nome, comp in defs.items():
            partes = [c for c in comp if c in d]
            if not partes:
                continue
            pct = {c: d.groupby("temporada")[c].rank(pct=True) for c in partes}
            num = sum(pct[c].fillna(0) * comp[c] for c in partes)
            den = sum(pct[c].notna() * comp[c] for c in partes)
            bruto = num / den.replace(0, np.nan)
            p = bruto.groupby(d.temporada).rank(pct=True).clip(0.02, 0.98)
            x = d.assign(y=np.log(p / (1 - p))).dropna(subset=["y"])
            nl = x.groupby("fm_jogador_id").liga.transform("nunique")
            x = x[nl >= 2]
            if len(x) < 200:
                continue
            (a, b, c_), cods = _als(x.y.to_numpy(), [x.fm_jogador_id, x.liga, x.temporada], None)
            ligas = pd.factorize(x.liga)[1]
            b = pd.Series(b, index=ligas)
            b = b - b.get(REF, 0.0)
            n = x.groupby("liga").fm_jogador_id.nunique()
            kk = k.reindex(b.index)
            ok = kk.notna()
            w = n.reindex(b.index)[ok].to_numpy(float)
            xx = (kk[ok] - k.get(REF, 1.0)).to_numpy()
            incl = float((w * xx * b[ok].to_numpy()).sum() / max((w * xx * xx).sum(), 1e-9))
            todas = sorted(set(k.index) | set(b.index))
            final = {}
            for l in todas:
                pr = incl * (k.get(l, k.get(REF, 1.0)) - k.get(REF, 1.0))
                nl_ = n.get(l, 0)
                final[l] = 0.0 if l == REF else round(float((nl_ * b.get(l, 0.0) + LAMBDA_PRIOR * pr)
                                                             / (nl_ + LAMBDA_PRIOR)), 3)
            res[("gol:" if gk else "") + nome] = final
    return res


def main():
    df, cols = carregar()
    k = forca_ligas()
    multi = df.groupby("fm_jogador_id").liga.nunique()
    movers = df[df.fm_jogador_id.isin(multi[multi >= 2].index)]
    print(f"{df.fm_jogador_id.nunique()} jogadores, {len(multi[multi >= 2])} passaram por 2+ ligas")
    res = {"referencia": REF, "estatisticas": {}, "jogadores_em_comum": {}}
    for c in cols:
        e = efeitos(df, c, c in ADITIVAS, k)
        if e:
            res["estatisticas"][c] = e
    # quantos jogadores em comum cada liga tem com as outras
    res["jogadores_em_comum"] = {l: int(g.fm_jogador_id.nunique()) for l, g in movers.groupby("liga")}
    res["n_jogadores_trocaram"] = int(len(multi[multi >= 2]))
    res["atributos"] = efeitos_atributos(df, k)
    # resumo: quanto, em média, as estatísticas de contagem da liga caem ao converter para a referência
    mult = [c for c, e in res["estatisticas"].items() if not e["aditiva"]]
    res["reducao_media_pct"] = {l: round(float(np.mean([(1 - np.exp(-res["estatisticas"][c]["efeito"].get(l, 0)))
                                                          * 100 for c in mult])), 1) for l in sorted(k.index)}
    res["nota_ajuste"] = {l: round(res["estatisticas"]["fm_nota"]["efeito"].get(l, 0), 2) for l in sorted(k.index)} \
        if "fm_nota" in res["estatisticas"] else {}
    (OUT / "ajuste_liga.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    r = pd.DataFrame({"reducao_%": res["reducao_media_pct"], "nota": res["nota_ajuste"],
                      "em_comum": res["jogadores_em_comum"]}).sort_values("reducao_%")
    print(r.to_string())


if __name__ == "__main__":
    main()
