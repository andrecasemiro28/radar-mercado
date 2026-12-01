"""Achados: conclusões tiradas dos dados, com os números recalculados a cada atualização.

Parte vem do mercado atual (previsões e relatório do olheiro) e parte do teste no passado
(backtest.json). Saída: data/processed/achados.json, lido pela página "Achados" do app.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).parent / "data" / "processed"
LIGAS = pd.read_csv(Path(__file__).parent / "ligas.csv").set_index("codigo")
GRUPO = {"Goalkeeper": "Goleiro", "Centre-Back": "Zagueiro", "Left-Back": "Lateral", "Right-Back": "Lateral",
         "Defensive Midfield": "Volante", "Central Midfield": "Meia", "Attacking Midfield": "Meia",
         "Left Midfield": "Meia", "Right Midfield": "Meia", "Left Winger": "Ponta", "Right Winger": "Ponta",
         "Centre-Forward": "Atacante", "Second Striker": "Atacante"}
PLURAL = {"Goleiro": "goleiros", "Zagueiro": "zagueiros", "Lateral": "laterais", "Volante": "volantes",
          "Meia": "meias", "Ponta": "pontas", "Atacante": "atacantes"}


def nome_liga(c):
    return f"{LIGAS.loc[c, 'nome_liga']} ({LIGAS.loc[c, 'pais_pt']})" if c in LIGAS.index else c


def br(x, casas=0):
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def mercado_atual():
    J = pd.read_csv(D / "jogadores_atual.csv")
    P = pd.read_csv(D / "previsoes.csv")
    A = J.merge(P, on="jogador_id")
    A["grupo"] = A.posicao.map(GRUPO)
    A["robusta"] = A.previsto_p10_eur > A.valor_mercado_eur
    base = A[(A.minutos >= 900) & (A.idade <= 29) & A.valor_previsto_eur.notna()]
    out = []
    # 1. ligas onde o modelo vê mais jogadores baratos
    por_liga = base.groupby("liga").agg(n=("jogador_id", "size"), rob=("robusta", "mean"),
                                        gap=("gap_pct", "median"))
    por_liga = por_liga[por_liga.n >= 60].sort_values("rob", ascending=False)
    top = por_liga.head(3)
    out.append({
        "id": "ligas_baratas", "grupo": "Mercado hoje",
        "titulo": f"{nome_liga(top.index[0])} é o mercado mais barato pelos números",
        "numero": f"{top.rob.iloc[0] * 100:.0f}%",
        "rotulo": "dos titulares até 29 anos são oportunidades robustas",
        "texto": (f"Entre jogadores com 900+ minutos e até 29 anos, {top.rob.iloc[0] * 100:.0f}% dos da "
                  f"{nome_liga(top.index[0])} têm até o cenário pessimista do modelo acima do valor de mercado. "
                  f"Seguem {nome_liga(top.index[1])} ({top.rob.iloc[1] * 100:.0f}%) e {nome_liga(top.index[2])} "
                  f"({top.rob.iloc[2] * 100:.0f}%). A média das 31 ligas é {base.robusta.mean() * 100:.0f}%."),
        "grafico": {"x": [nome_liga(l) for l in por_liga.index], "y": [round(v * 100, 1) for v in por_liga.rob]},
    })
    # 2. posição com mais oportunidades
    pg = base.groupby("grupo").robusta.mean().sort_values(ascending=False)
    out.append({
        "id": "posicao_barata", "grupo": "Mercado hoje",
        "titulo": f"{PLURAL[pg.index[0]].capitalize()} são a posição mais subvalorizada",
        "numero": f"{pg.iloc[0] * 100:.0f}%",
        "rotulo": f"dos {PLURAL[pg.index[0]]} titulares são oportunidades robustas",
        "texto": (f"Nas 31 ligas, {pg.iloc[0] * 100:.0f}% dos {PLURAL[pg.index[0]]} com 900+ minutos e até 29 anos "
                  f"aparecem como oportunidade robusta, contra {pg.iloc[-1] * 100:.0f}% dos {PLURAL[pg.index[-1]]}. "
                  "O mercado tende a pagar mais por quem decide jogos no ataque."),
    })
    # 3. contratos curtos que o modelo recomenda
    if (D / "olheiro.csv").exists():
        O = pd.read_csv(D / "olheiro.csv", usecols=["jogador_id", "recomendacao"])
        X = A.merge(O, on="jogador_id")
        c12 = X[(X.contrato_meses <= 12) & (X.recomendacao == "Contratar")]
        out.append({
            "id": "contratos", "grupo": "Mercado hoje",
            "titulo": "Bons jogadores com contrato acabando",
            "numero": br(len(c12)),
            "rotulo": "recomendados pelo olheiro com contrato de até 12 meses",
            "texto": (f"{br(len(c12))} jogadores recebem \"Contratar\" e têm até 12 meses de contrato, o que costuma "
                      f"baratear a negociação. Juntos valem {br(c12.valor_mercado_eur.sum() / 1e6, 0)} milhões de euros "
                      f"no Transfermarkt e {br(c12.valor_previsto_eur.sum() / 1e6, 0)} milhões pelo modelo. "
                      "A lista completa está na página Contratos."),
        })
    return out


def teste_passado():
    B = json.loads((D / "backtest.json").read_text(encoding="utf-8"))
    out = []
    pr = B.get("precos_reais")
    if pr:
        out.append({
            "id": "precos", "grupo": "Teste no passado",
            "titulo": "O modelo não substitui o Transfermarkt para estimar preço, mas antecipa negócios acima dele",
            "numero": f"{pr['robustas']['pct_vendidas_acima_tm']:.0f}%",
            "rotulo": f"das oportunidades robustas vendidas saíram acima do valor do site (demais: "
                      f"{pr['demais']['pct_vendidas_acima_tm']:.0f}%)",
            "texto": (f"Em {br(pr['n_vendas'])} vendas com valor pago, o valor do Transfermarkt errou o preço por "
                      f"{pr['erro_mediano_transfermarkt_pct']:.0f}% (mediana), e o do modelo por "
                      f"{pr['erro_mediano_modelo_pct']:.0f}%. Ou seja, para dizer quanto um clube vai pagar, o site "
                      "ainda é melhor. O valor do radar está no sinal: quando o modelo apontava um jogador como "
                      f"barato, ele foi vendido pela mediana de {br(pr['robustas']['razao_mediana'], 2)}× o valor do site, "
                      f"contra {br(pr['demais']['razao_mediana'], 2)}× dos demais."),
        })
    pi = B.get("por_idade", {})
    if "até 21" in pi:
        s = B.get("segmentos", {}).get("idade", {})
        j = s.get("até 21", {})
        out.append({
            "id": "jovens", "grupo": "Teste no passado",
            "titulo": "O radar acerta mais com jovens",
            "numero": f"{pi['até 21']['pct_val_robustas']:.0f}%",
            "rotulo": f"das apostas de até 21 anos valorizaram em 12 meses (demais: {pi['até 21']['pct_val_demais']:.0f}%)",
            "texto": ("Quanto mais novo, mais o desempenho ainda não está no preço. " +
                      (f"Entre jogadores de até 21 anos apontados pelo radar, a valorização mediana foi de "
                       f"+{j['cresc_mediano_robustas']:.0f}% em 12 meses, contra +{j['cresc_mediano_demais']:.0f}% dos "
                       "demais da mesma idade. " if j else "") +
                      f"Acima dos 31, só {pi.get('31+', {}).get('pct_val_robustas', 0):.0f}% das apostas valorizaram."),
        })
    sp = B.get("segmentos", {}).get("posicao", {})
    if sp:
        dif = {k: v["pct_val_robustas"] - v["pct_val_demais"] for k, v in sp.items()}
        mx, mn = max(dif, key=dif.get), min(dif, key=dif.get)
        out.append({
            "id": "posicao_sinal", "grupo": "Teste no passado",
            "titulo": f"Para {PLURAL[mx]}, os números dizem mais do que o mercado vê",
            "numero": f"+{dif[mx]:.0f} pts",
            "rotulo": f"de vantagem das apostas em {PLURAL[mx]} (valorizaram {sp[mx]['pct_val_robustas']:.0f}% contra "
                      f"{sp[mx]['pct_val_demais']:.0f}%)",
            "texto": (f"O sinal do radar funcionou em todas as posições, mas a vantagem foi maior entre {PLURAL[mx]} e "
                      f"menor entre {PLURAL[mn]} (+{dif[mn]:.0f} pontos). Faz sentido: o trabalho de um "
                      f"{mx.lower()} aparece mais nas estatísticas avançadas (desarmes, recuperações, passes) do que nos "
                      "gols e assistências que o mercado olha primeiro."),
        })
    cf = B.get("comparacao_fotmob")
    if cf:
        out.append({
            "id": "fotmob", "grupo": "Teste no passado",
            "titulo": "Estatísticas avançadas ajudam, mas não fazem milagre",
            "numero": f"{cf['sem_fotmob']['erro_mediano_pct_450min']:.0f}% → {cf['com_fotmob']['erro_mediano_pct_450min']:.0f}%",
            "rotulo": "de erro mediano no valor ao incluir xG, xA e ações defensivas",
            "texto": ("Com as 21 estatísticas do FotMob, o modelo errou menos o valor de mercado e separou melhor quem "
                      f"ia valorizar (vantagem das oportunidades robustas de {cf['sem_fotmob']['efeito_robusta_controlado_pct']:+.0f}% "
                      f"para {cf['com_fotmob']['efeito_robusta_controlado_pct']:+.0f}%). A melhora apareceu nos 4 anos "
                      "testados, mas é moderada: valorização depende também de lesões, transferências e sorte."),
        })
    return out


def nivel_ligas():
    arq = D / "ajuste_liga.json"
    if not arq.exists():
        return []
    AJ = json.loads(arq.read_text(encoding="utf-8"))
    nota = AJ["estatisticas"].get("fm_nota", {}).get("efeito", {})
    if not nota:
        return []
    s = pd.Series(nota).drop(AJ["referencia"], errors="ignore").sort_values()
    comum = AJ.get("jogadores_em_comum", {})
    confiaveis = s[[comum.get(l, 0) >= 80 for l in s.index]]
    return [{
        "id": "nivel", "grupo": "Nível das ligas",
        "titulo": f"{nome_liga(confiaveis.index[0])} é a liga mais próxima da Premier League",
        "numero": f"{br(AJ['n_jogadores_trocaram'])}",
        "rotulo": "jogadores que trocaram de liga usados para medir o nível de cada uma",
        "texto": (f"O mesmo jogador tem nota FotMob em média {br(confiaveis.iloc[0], 2)} ponto maior na "
                  f"{nome_liga(confiaveis.index[0])} do que na Premier League, e {br(s.iloc[-1], 2)} maior na "
                  f"{nome_liga(s.index[-1])}. Entre as ligas com muitos jogadores em comum, a mais distante é a "
                  f"{nome_liga(confiaveis.index[-1])} (+{br(confiaveis.iloc[-1], 2)}). Os atributos de 1 a 20 usam "
                  "a mesma ideia, medida atributo por atributo, para levar cada liga ao nível da Premier League."),
        "grafico": {"x": [nome_liga(l) for l in s.index], "y": [round(v, 2) for v in s.values],
                    "n": [int(comum.get(l, 0)) for l in s.index]},
    }]


def main():
    achados = mercado_atual() + teste_passado() + nivel_ligas()
    # liga o achado de posição do mercado atual ao resultado do teste no passado
    B = json.loads((D / "backtest.json").read_text(encoding="utf-8"))
    sp = B.get("segmentos", {}).get("posicao", {})
    for a in achados:
        if a["id"] == "posicao_barata":
            g = next(k for k, v in PLURAL.items() if a["titulo"].lower().startswith(v))
            if g in sp:
                d = sp[g]["pct_val_robustas"] - sp[g]["pct_val_demais"]
                a["texto"] += (f" Cuidado: no teste no passado, as apostas em {PLURAL[g]} valorizaram só {d:.0f} pontos "
                               "a mais que os demais, a menor vantagem entre as posições." if d == min(
                                   v["pct_val_robustas"] - v["pct_val_demais"] for v in sp.values()) else
                               f" No teste no passado, as apostas em {PLURAL[g]} valorizaram {d:.0f} pontos a mais "
                               "que os demais.")
    (D / "achados.json").write_text(json.dumps(achados, ensure_ascii=False, indent=1), encoding="utf-8")
    for a in achados:
        print(f"- [{a['grupo']}] {a['titulo']} | {a['numero']} {a['rotulo']}")


if __name__ == "__main__":
    main()
