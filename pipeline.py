"""Junta a base histórica (transfermarkt-datasets, até jul/2026) com as coletas semanais.

Gera em data/processed/:
  jogadores_atual.csv      ficha + valor atual + estatísticas da temporada (última coleta)
  historico_valores.csv    linha do tempo de valor de mercado por jogador
  transferencias.csv       histórico + coletas, com tipo de negócio
  variacao_valor.csv       variação de valor em 30/90/180/365 dias
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).parent
RAW, COL, OUT = RAIZ / "data" / "raw", RAIZ / "data" / "coletas", RAIZ / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
HOJE = pd.Timestamp.today().normalize()


def coletas():
    """Lista as pastas de coleta (AAAA-MM-DD), da mais antiga para a mais nova."""
    return sorted(p for p in COL.glob("????-??-??") if (p / "jogadores.csv").exists())


# ------------------------------------------------------------ transferências
def tipo_historico(T):
    """A base antiga não diz se foi empréstimo: deduz pelo padrão ida e volta."""
    T = T.sort_values(["player_id", "transfer_date"]).copy()
    g = T.groupby("player_id")
    for k in ("from_club_id", "to_club_id", "transfer_date", "transfer_fee"):
        T[f"prox_{k}"] = g[k].shift(-1)
        T[f"prox2_{k}"] = g[k].shift(-2)
        T[f"ant_{k}"] = g[k].shift(1)
    fee0 = T.transfer_fee.fillna(0) == 0
    volta = ((T.prox_from_club_id == T.to_club_id) & (T.prox_to_club_id == T.from_club_id)
             & ((T.prox_transfer_date - T.transfer_date).dt.days <= 800) & fee0)
    retorno = ((T.ant_to_club_id == T.from_club_id) & (T.ant_from_club_id == T.to_club_id)
               & ((T.transfer_date - T.ant_transfer_date).dt.days <= 800)
               & (T.ant_transfer_fee.fillna(0) == 0) & fee0)
    compra = (volta & (T.prox2_from_club_id == T.from_club_id) & (T.prox2_to_club_id == T.to_club_id)
              & ((T.prox2_transfer_date - T.prox_transfer_date).dt.days.abs() <= 10)
              & (T.prox2_transfer_fee.fillna(0) > 0))
    tipo = np.select(
        [retorno, volta, T.transfer_fee > 0, T.transfer_fee.isna(), fee0],
        ["fim_emprestimo", "emprestimo", "definitiva_com_valor",
         "definitiva_valor_nao_divulgado", "definitiva_sem_custo"], "outro")
    T["tipo"] = tipo
    # a compra que vem logo depois de um empréstimo
    alvo = T[compra].index
    por_jog = {pid: grp.index.tolist() for pid, grp in T.groupby("player_id")}
    for i in alvo:
        lst = por_jog[T.at[i, "player_id"]]
        j = lst.index(i) + 2
        if j < len(lst):
            T.at[lst[j], "tipo"] = "compra_apos_emprestimo"
    T["tipo_estimado"] = T["tipo"].isin(["emprestimo", "fim_emprestimo", "compra_apos_emprestimo",
                                         "definitiva_sem_custo"])
    return T


def transferencias():
    T = pd.read_csv(RAW / "transfers.csv.gz", parse_dates=["transfer_date"])
    T = T[T.transfer_date <= HOJE]
    T = tipo_historico(T)
    hist = pd.DataFrame({
        "jogador_id": T.player_id, "nome": T.player_name, "data": T.transfer_date,
        "temporada": T.transfer_season, "de_clube_id": T.from_club_id, "de_clube": T.from_club_name,
        "para_clube_id": T.to_club_id, "para_clube": T.to_club_name, "tipo": T.tipo,
        "valor_pago_eur": T.transfer_fee, "valor_mercado_eur": T.market_value_in_eur,
        "tipo_estimado": T.tipo_estimado, "fonte": "historico"})

    novas = []
    for p in coletas():
        c = pd.read_csv(p / "transferencias.csv")
        c["data_coleta"] = p.name
        novas.append(c)
    if novas:
        N = pd.concat(novas)
        # cada transferência aparece 2x (saída de A e entrada em B) quando as duas ligas são cobertas;
        # orientamos tudo como "de -> para"
        ent = N.direcao == "entrada"
        N["de_clube_id"] = np.where(ent, N.outro_clube_id, N.clube_id)
        N["de_clube"] = np.where(ent, N.outro_clube, N.clube)
        N["para_clube_id"] = np.where(ent, N.clube_id, N.outro_clube_id)
        N["para_clube"] = np.where(ent, N.clube, N.outro_clube)
        # a mesma transferência aparece na página das duas ligas; fica o tipo mais informativo
        prio = {"emprestimo_com_taxa": 0, "emprestimo": 1, "compra_apos_emprestimo": 2,
                "definitiva_com_valor": 3, "fim_emprestimo": 4, "definitiva_sem_custo": 5,
                "definitiva_valor_nao_divulgado": 6, "sem_informacao": 7}
        N["_p"] = N.tipo.map(prio).fillna(9)
        N = N.sort_values(["data_coleta", "_p"]).drop_duplicates(
            ["jogador_id", "de_clube_id", "para_clube_id", "temporada"], keep="first")
        # a página de transferências não traz a data: na 1ª coleta usamos o início da
        # temporada; depois, a semana em que a transferência apareceu
        primeira = coletas()[0].name
        ano = N.temporada.astype(int)
        cal = N.liga.isin(["BRA1", "ARG1", "MLS1", "NO1", "SE1", "RSK1", "JAP1"])
        inicio = pd.to_datetime(np.where(cal, (ano + 1).astype(str) + "-01-01", ano.astype(str) + "-07-01"))
        N["data_est"] = np.where(N.data_coleta == primeira, inicio, pd.to_datetime(N.data_coleta))
        N = pd.DataFrame({
            "jogador_id": N.jogador_id, "nome": N.nome,
            "data": pd.to_datetime(N.fim_emprestimo_data).where(N.tipo == "fim_emprestimo",
                                                                pd.to_datetime(N.data_est)),
            "data_aproximada": N.tipo != "fim_emprestimo",
            "temporada": N.temporada.astype(str), "de_clube_id": N.de_clube_id, "de_clube": N.de_clube,
            "para_clube_id": N.para_clube_id, "para_clube": N.para_clube, "tipo": N.tipo,
            "valor_pago_eur": N.valor_pago_eur, "valor_mercado_eur": N.valor_mercado_eur,
            "tipo_estimado": False, "fonte": "coleta", "data_coleta": N.data_coleta})
        # o que já está na base histórica não entra de novo, mas o tipo informado
        # pelo site (empréstimo, taxa...) substitui o tipo que tinha sido deduzido
        chave = ["jogador_id", "de_clube_id", "para_clube_id"]
        recentes = hist.data >= "2025-01-01"
        info = N.drop_duplicates(chave, keep="last").set_index(chave)[["tipo", "valor_pago_eur"]]
        k = pd.MultiIndex.from_frame(hist.loc[recentes, chave])
        achou = k.isin(info.index)
        idx = hist.loc[recentes].index[achou]
        hist.loc[idx, "tipo"] = info.loc[k[achou], "tipo"].values
        novo_valor = info.loc[k[achou], "valor_pago_eur"].values
        hist.loc[idx, "valor_pago_eur"] = np.where(pd.isna(novo_valor), hist.loc[idx, "valor_pago_eur"], novo_valor)
        hist.loc[idx, "tipo_estimado"] = False
        N = N.merge(hist.loc[recentes, chave].drop_duplicates().assign(_h=1), on=chave, how="left")
        N = N[N._h.isna()].drop(columns="_h")
        hist = pd.concat([hist, N], ignore_index=True)
    ids = set(pd.read_csv(OUT / "jogadores_atual.csv", usecols=["jogador_id"]).jogador_id)
    hist = hist[hist.jogador_id.isin(ids) | (hist.data >= "2023-01-01")]
    hist.sort_values("data").to_csv(OUT / "transferencias.csv", index=False)
    return hist


# ------------------------------------------------------------ valores
def historico_valores():
    V = pd.read_csv(RAW / "player_valuations.csv.gz", parse_dates=["date"])
    V = V.rename(columns={"player_id": "jogador_id", "date": "data", "market_value_in_eur": "valor_eur"})
    V = V[["jogador_id", "data", "valor_eur"]]
    partes = [V]
    for p in coletas():
        J = pd.read_csv(p / "jogadores.csv", usecols=["jogador_id", "valor_mercado_eur"])
        partes.append(pd.DataFrame({"jogador_id": J.jogador_id, "data": pd.Timestamp(p.name),
                                    "valor_eur": J.valor_mercado_eur}))
    H = pd.concat(partes).dropna().sort_values(["jogador_id", "data"])
    # guarda só quando o valor muda (o Transfermarkt atualiza em ciclos)
    H = H[H.groupby("jogador_id").valor_eur.diff().fillna(1) != 0]
    ids = set(pd.read_csv(OUT / "jogadores_atual.csv", usecols=["jogador_id"]).jogador_id)
    H = H[H.jogador_id.isin(ids)]  # só quem está hoje em uma das 31 ligas (deixa o app leve)
    H.to_csv(OUT / "historico_valores.csv", index=False)
    return H


def variacao(H, atual):
    linhas = []
    ref = atual.set_index("jogador_id").valor_mercado_eur
    Hs = H.sort_values("data")
    for dias in (30, 90, 180, 365):
        corte = HOJE - pd.Timedelta(days=dias)
        antes = Hs[Hs.data <= corte].groupby("jogador_id").valor_eur.last()
        linhas.append((ref - antes).rename(f"var_{dias}d_eur"))
        linhas.append(((ref / antes - 1) * 100).rename(f"var_{dias}d_pct"))
    V = pd.concat(linhas, axis=1).reindex(ref.index)
    V.index.name = "jogador_id"
    V.reset_index().to_csv(OUT / "variacao_valor.csv", index=False)
    return V


# ------------------------------------------------------------ FotMob (estatísticas avançadas)
# estatística do FotMob -> (coluna no projeto, já vem por 90?)
FM_COLS = {
    "nota": ("fm_nota", True), "xg": ("fm_xg_p90", False), "xa": ("fm_xa_p90", False),
    "chances_criadas": ("fm_chances_p90", False), "grandes_chances_criadas": ("fm_grandes_chances_p90", False),
    "dribles_p90": ("fm_dribles_p90", True), "toques_area_p90": ("fm_toques_area_p90", True),
    "finalizacoes_p90": ("fm_finalizacoes_p90", True), "passes_certos_p90": ("fm_passes_p90", True),
    "lancamentos_p90": ("fm_lancamentos_p90", True), "passes_quebra_linha_p90": ("fm_quebra_linha_p90", True),
    "acoes_defensivas_p90": ("fm_acoes_def_p90", True), "desarmes_p90": ("fm_desarmes_p90", True),
    "interceptacoes_p90": ("fm_intercept_p90", True), "cortes_p90": ("fm_cortes_p90", True),
    "recuperacoes_p90": ("fm_recuperacoes_p90", True), "roubadas_terco_final_p90": ("fm_roubadas_p90", True),
    "bloqueios_p90": ("fm_bloqueios_p90", True), "pct_defesas": ("fm_pct_defesas", True),
    "defesas_p90": ("fm_defesas_p90", True), "gols_evitados": ("fm_gols_evitados_p90", False),
}


def fotmob(A, pasta):
    """Acrescenta as estatísticas do FotMob a cada jogador do Transfermarkt."""
    from ligacao import ligar_liga
    arq = pasta / "fotmob.csv"
    if not arq.exists():
        print("sem fotmob.csv nesta coleta")
        return A
    F = pd.read_csv(arq)
    mins = (F[F.estatistica == "minutos"][["liga", "fm_jogador_id", "nome", "fm_time_id", "minutos"]]
            .drop_duplicates(["liga", "fm_jogador_id"]))
    pares = []
    for liga, fm in mins.groupby("liga"):
        tm = A[A.liga == liga][["jogador_id", "nome", "clube_id", "minutos"]]
        if tm.empty:
            continue
        M, _ = ligar_liga(tm, fm)
        if len(M):
            M["liga"] = liga
            pares.append(M)
            ok = tm[tm.minutos.fillna(0) >= 450]
            print(f"  FotMob {liga}: {len(M)} ligados, {ok.jogador_id.isin(M.jogador_id).mean() * 100:.0f}% "
                  f"dos jogadores com 450+ min")
    if not pares:
        return A
    M = pd.concat(pares)
    M.to_csv(OUT / "ligacao_fotmob.csv", index=False)
    piv = F[F.estatistica.isin(FM_COLS)].drop_duplicates(["liga", "fm_jogador_id", "estatistica"])
    largo = piv.pivot_table(index=["liga", "fm_jogador_id"], columns="estatistica", values="valor").reset_index()
    largo = largo.merge(mins[["liga", "fm_jogador_id", "minutos"]].rename(columns={"minutos": "fm_minutos"}),
                        on=["liga", "fm_jogador_id"], how="left")
    for est, (col, p90) in FM_COLS.items():
        if est not in largo:
            largo[col] = np.nan
            continue
        v = largo[est]
        largo[col] = v if p90 else v / (largo.fm_minutos / 90).where(largo.fm_minutos >= 270)
    largo = largo[["liga", "fm_jogador_id", "fm_minutos"] + [c for c, _ in FM_COLS.values()]]
    X = M[["liga", "fm_jogador_id", "jogador_id"]].merge(largo, on=["liga", "fm_jogador_id"], how="left")
    X = X.drop(columns=["liga"]).drop_duplicates("jogador_id")
    return A.merge(X, on="jogador_id", how="left")


# ------------------------------------------------------------ foto atual
def jogadores_atual():
    cs = coletas()
    if not cs:
        raise SystemExit("Nenhuma coleta encontrada em data/coletas/")
    p = cs[-1]
    J = pd.read_csv(p / "jogadores.csv")
    E = pd.read_csv(p / "estatisticas.csv")
    C = pd.read_csv(p / "clubes.csv")
    L = pd.read_csv(RAIZ / "ligas.csv")
    # se o jogador aparece em 2 clubes na mesma coleta, fica o de maior valor/mais recente
    J = J.drop_duplicates("jogador_id", keep="last")
    E = E.groupby(["jogador_id", "clube_id", "liga"], as_index=False).sum(numeric_only=True)
    A = (J.merge(C[["clube_id", "clube", "liga"]], on="clube_id", how="left")
          .merge(E.drop(columns="liga"), on=["jogador_id", "clube_id"], how="left")
          .merge(L.rename(columns={"codigo": "liga"}), on="liga", how="left"))
    A["idade"] = ((pd.Timestamp(p.name) - pd.to_datetime(A.nascimento)).dt.days / 365.25).round(1)
    A["contrato_meses"] = ((pd.to_datetime(A.contrato_ate) - pd.Timestamp(p.name)).dt.days / 30.44).round(1)
    A = fotmob(A, p)
    A.to_csv(OUT / "jogadores_atual.csv", index=False)
    return A


if __name__ == "__main__":
    A = jogadores_atual(); print("jogadores_atual", len(A))
    H = historico_valores(); print("historico_valores", len(H))
    print("variacao", len(variacao(H, A)))
    T = transferencias(); print("transferencias", len(T)); print(T.tipo.value_counts())
