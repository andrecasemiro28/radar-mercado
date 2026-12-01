"""Coleta estatísticas avançadas (dados Opta) do FotMob para as ligas de ligas.csv.

Para cada liga: página da liga (lista de estatísticas da temporada atual) e, para cada
estatística escolhida, a lista completa de jogadores.

Uso:
    python coletor_fotmob.py            # todas as ligas
    python coletor_fotmob.py BRA1 GB1   # só as ligas informadas

Saída: data/coletas/AAAA-MM-DD/fotmob.csv (formato longo: uma linha por jogador e estatística)
"""
import datetime as dt
import random
import sys
import time
from pathlib import Path

import pandas as pd
import requests

RAIZ = Path(__file__).parent
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"}
PAUSA = (1.5, 3.0)
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

# chave no FotMob -> nome usado no projeto
STATS = {
    "mins_played": "minutos",
    "rating": "nota",
    "expected_goals": "xg",
    "expected_assists": "xa",
    "expected_goals_per_90": "xg_p90",
    "expected_assists_per_90": "xa_p90",
    "total_att_assist": "chances_criadas",
    "big_chance_created": "grandes_chances_criadas",
    "won_contest": "dribles_p90",
    "touches_in_opp_box": "toques_area_p90",
    "total_scoring_att": "finalizacoes_p90",
    "accurate_pass": "passes_certos_p90",
    "accurate_long_balls": "lancamentos_p90",
    "lbp_total": "passes_quebra_linha_p90",
    "defensive_contributions": "acoes_defensivas_p90",
    "total_tackle": "desarmes_p90",
    "interception": "interceptacoes_p90",
    "effective_clearance": "cortes_p90",
    "ball_recovery": "recuperacoes_p90",
    "poss_won_att_3rd": "roubadas_terco_final_p90",
    "outfielder_block": "bloqueios_p90",
    "_save_percentage": "pct_defesas",
    "saves": "defesas_p90",
    "_goals_prevented": "gols_evitados",
}


def get_json(url, tentativas=3):
    for i in range(tentativas):
        time.sleep(random.uniform(*PAUSA))
        try:
            r = SESSION.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            print(f"  ! {r.status_code} em {url}")
        except (requests.RequestException, ValueError) as e:
            print(f"  ! {e} em {url}")
        time.sleep(8 * (i + 1))
    return None


def coletar_liga(codigo, fotmob_id):
    print(f"\n== {codigo} (FotMob {fotmob_id})")
    liga = get_json(f"https://www.fotmob.com/api/data/leagues?id={int(fotmob_id)}")
    if not liga:
        return []
    temporada = liga.get("details", {}).get("selectedSeason")
    links = {x.get("name"): x.get("fetchAllUrl") for x in liga.get("stats", {}).get("players", [])}
    faltando = [k for k in STATS if k not in links]
    if faltando:
        print(f"  sem no FotMob: {', '.join(faltando)}")
    linhas = []
    for chave, nome in STATS.items():
        url = links.get(chave)
        if not url:
            continue
        d = get_json(url)
        if not d or not d.get("TopLists"):
            continue
        for x in d["TopLists"][0].get("StatList", []):
            linhas.append({
                "liga": codigo, "temporada": temporada, "fm_jogador_id": x.get("ParticiantId"),
                "nome": x.get("ParticipantName"), "fm_time_id": x.get("TeamId"), "time": x.get("TeamName"),
                "estatistica": nome, "valor": x.get("StatValue"), "subvalor": x.get("SubStatValue"),
                "minutos": x.get("MinutesPlayed"), "jogos": x.get("MatchesPlayed"),
                "posicoes": "|".join(str(p) for p in (x.get("Positions") or [])),
            })
    print(f"  {len({l['fm_jogador_id'] for l in linhas})} jogadores, {len(linhas)} linhas, temporada {temporada}")
    return linhas


def main():
    ligas = pd.read_csv(RAIZ / "ligas.csv")
    if len(sys.argv) > 1:
        ligas = ligas[ligas.codigo.isin(sys.argv[1:])]
    saida = RAIZ / "data" / "coletas" / dt.date.today().isoformat()
    saida.mkdir(parents=True, exist_ok=True)
    arq = saida / "fotmob.csv"
    if len(sys.argv) > 1 and arq.exists():  # recoleta parcial: tira só as ligas pedidas
        antigo = pd.read_csv(arq)
        antigo[~antigo.liga.isin(ligas.codigo)].to_csv(arq, index=False)
    elif arq.exists():
        arq.unlink()
    for k, (_, l) in enumerate(ligas.iterrows(), 1):
        linhas = coletar_liga(l.codigo, l.fotmob_id)
        if linhas:
            pd.DataFrame(linhas).to_csv(arq, mode="a", header=not arq.exists(), index=False)
        print(f"  [{k}/{len(ligas)}] {l.codigo} salvo")
    print(f"\nConcluído. Salvo em {arq}")


if __name__ == "__main__":
    main()
