"""Coleta estatísticas avançadas (dados Opta) do FotMob para as ligas de ligas.csv.

Para cada liga: página da liga (lista de estatísticas da temporada atual) e, para cada
estatística escolhida, a lista completa de jogadores.

Uso:
    python coletor_fotmob.py              # todas as ligas, temporada atual
    python coletor_fotmob.py BRA1 GB1     # só as ligas informadas
    python coletor_fotmob.py --historico  # temporadas 2021/22 a 2024/25 das ligas do backtest
    python coletor_fotmob.py --anteriores # 2 temporadas anteriores de todas as ligas (ajuste de liga)

Saída: data/coletas/AAAA-MM-DD/fotmob.csv (formato longo: uma linha por jogador e estatística)
       data/fotmob_historico.csv (modo --historico; retoma de onde parou)

Desde dez/2026 a API /api/data/leagues pede autenticação. As temporadas (e o id de cada uma)
vêm da página pública de estatísticas da liga, e as listas de jogadores dos arquivos públicos
em data.fotmob.com/stats/{liga}/season/{temporada}/{estatistica}.json.
"""
import datetime as dt
import json
import random
import re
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


def get_json(url, tentativas=3, pausa=None):
    for i in range(tentativas):
        time.sleep(random.uniform(*(pausa or PAUSA)))
        try:
            r = SESSION.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (403, 404):  # estatística que a liga não tem
                return None
            print(f"  ! {r.status_code} em {url}")
        except (requests.RequestException, ValueError) as e:
            print(f"  ! {e} em {url}")
        time.sleep(8 * (i + 1))
    return None


def _procura(o, chave):
    if isinstance(o, dict):
        if chave in o:
            return o[chave]
        o = list(o.values())
    if isinstance(o, list):
        for v in o:
            x = _procura(v, chave)
            if x is not None:
                return x
    return None


def temporadas(fotmob_id):
    """[(nome da temporada, id do torneio)] da mais recente para a mais antiga, lidas da página pública."""
    for i in range(3):
        time.sleep(random.uniform(*PAUSA))
        try:
            r = SESSION.get(f"https://www.fotmob.com/leagues/{int(fotmob_id)}/stats", timeout=30)
            m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, re.S)
            if r.status_code == 200 and m:
                links = _procura(json.loads(m.group(1)), "seasonStatLinks") or []
                return [(l["Name"], l["TournamentId"]) for l in links]
            print(f"  ! {r.status_code} na página da liga {fotmob_id}")
        except (requests.RequestException, ValueError) as e:
            print(f"  ! {e}")
        time.sleep(8 * (i + 1))
    return []


def coletar_liga(codigo, fotmob_id, temporada=None, pausa=None):
    """Coleta uma temporada (a atual, se `temporada` for None) de uma liga."""
    print(f"\n== {codigo} (FotMob {fotmob_id}) {temporada or ''}")
    ts = temporadas(fotmob_id)
    if not ts:
        return []
    alvo = [t for t in ts if t[0] == temporada] if temporada else ts[:1]
    if not alvo:
        print(f"  temporada {temporada} não existe no FotMob")
        return []
    temporada, tid = alvo[0]
    linhas = []
    for chave, nome in STATS.items():
        url = f"https://data.fotmob.com/stats/{int(fotmob_id)}/season/{tid}/{chave}.json"
        d = get_json(url, pausa=pausa)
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


LIGAS_BACKTEST = ["GB1", "ES1", "IT1", "L1", "FR1", "PO1", "NL1", "TR1", "BE1", "RU1", "SC1", "GR1", "DK1"]
TEMPORADAS_BACKTEST = ["2021/2022", "2022/2023", "2023/2024", "2024/2025"]


def historico():
    ligas = pd.read_csv(RAIZ / "ligas.csv").set_index("codigo")
    arq = RAIZ / "data" / "fotmob_historico.csv"
    feitos = set()
    if arq.exists():
        h = pd.read_csv(arq, usecols=["liga", "temporada"]).drop_duplicates()
        feitos = set(zip(h.liga, h.temporada))
    tarefas = [(l, t) for l in LIGAS_BACKTEST for t in TEMPORADAS_BACKTEST if (l, t) not in feitos]
    print(f"{len(tarefas)} liga-temporadas a coletar ({len(feitos)} já feitas)")
    for k, (liga, temp) in enumerate(tarefas, 1):
        linhas = coletar_liga(liga, ligas.loc[liga, "fotmob_id"], temp, pausa=(0.6, 1.4))
        if linhas:
            pd.DataFrame(linhas).to_csv(arq, mode="a", header=not arq.exists(), index=False)
        print(f"  [{k}/{len(tarefas)}] {liga} {temp} salvo")
    print(f"\nConcluído. Salvo em {arq}")


def anteriores(n=2):
    """As n temporadas anteriores à atual de cada liga, para medir a diferença de nível entre ligas
    com jogadores que trocaram de liga. Vai para o mesmo data/fotmob_historico.csv (retoma de onde parou)."""
    ligas = pd.read_csv(RAIZ / "ligas.csv")
    arq = RAIZ / "data" / "fotmob_historico.csv"
    feitos = set()
    if arq.exists():
        h = pd.read_csv(arq, usecols=["liga", "temporada"]).drop_duplicates()
        feitos = set(zip(h.liga, h.temporada.astype(str)))
    for k, (_, l) in enumerate(ligas.iterrows(), 1):
        if l.codigo == "UKR1":
            continue
        ts = temporadas(l.fotmob_id)[1:1 + n]
        for nome, _ in ts:
            if (l.codigo, str(nome)) in feitos:
                continue
            linhas = coletar_liga(l.codigo, l.fotmob_id, nome, pausa=(0.6, 1.4))
            if linhas:
                pd.DataFrame(linhas).to_csv(arq, mode="a", header=not arq.exists(), index=False)
        print(f"  [{k}/{len(ligas)}] {l.codigo} ok")
    print(f"\nConcluído. Salvo em {arq}")


def main():
    if "--historico" in sys.argv:
        return historico()
    if "--anteriores" in sys.argv:
        return anteriores()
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
