"""Liga os jogadores do FotMob aos do Transfermarkt (as fontes usam códigos diferentes).

1. Times: cada time do FotMob é ligado ao clube do Transfermarkt com quem mais divide
   jogadores de nome parecido (mais robusto do que comparar nomes de clubes).
2. Jogadores: dentro do mesmo time, o par com nome mais parecido; minutos jogados
   parecidos desempatam. Pares com semelhança baixa ficam de fora.
"""
import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]+", " ", s).split()


def sim_nome(a, b):
    ta, tb = norm(a), norm(b)
    if not ta or not tb:
        return 0.0
    sa, sb = " ".join(ta), " ".join(tb)
    r = SequenceMatcher(None, sa, sb).ratio()
    # um nome contido no outro ("Pedro" x "Pedro Guilherme"), sobrenome igual
    menor, maior = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    contido = sum(t in maior for t in menor) / len(menor)
    ult = 1.0 if ta[-1] == tb[-1] else 0.0
    # iniciais ("K. Viveros")
    return max(r, 0.6 * contido + 0.4 * ult, 0.85 * ult if len(ta[-1]) > 3 else 0)


def ligar_liga(tm, fm):
    """tm: jogadores TM da liga (jogador_id, nome, clube_id, minutos); fm: jogadores FotMob da liga
    (fm_jogador_id, nome, fm_time_id, minutos). Retorna DataFrame jogador_id <-> fm_jogador_id."""
    # 1) times
    votos = {}
    for fid, g in fm.groupby("fm_time_id"):
        nomes_fm = g.nome.tolist()
        for cid, h in tm.groupby("clube_id"):
            n = sum(max((sim_nome(a, b) for b in h.nome), default=0) >= 0.9 for a in nomes_fm)
            votos[(fid, cid)] = n
    pares = sorted(votos.items(), key=lambda kv: -kv[1])
    time_map, usados_f, usados_c = {}, set(), set()
    for (fid, cid), n in pares:
        if n < 3 or fid in usados_f or cid in usados_c:
            continue
        time_map[fid] = cid
        usados_f.add(fid); usados_c.add(cid)
    # 2) jogadores dentro de cada par de times
    linhas = []
    for fid, cid in time_map.items():
        f = fm[fm.fm_time_id == fid]
        t = tm[tm.clube_id == cid]
        cand = []
        for fr in f.itertuples():
            for tr in t.itertuples():
                s = sim_nome(fr.nome, tr.nome)
                if s < 0.75:
                    continue
                dm = abs((fr.minutos or 0) - (tr.minutos or 0)) / max(fr.minutos or 0, tr.minutos or 0, 90)
                if dm > 0.5 and s < 0.95:  # nomes só parecidos e minutos muito diferentes: outra pessoa
                    continue
                cand.append((s - 0.15 * dm, fr.fm_jogador_id, tr.jogador_id, s))
        cand.sort(key=lambda c: -c[0])
        uf, ut = set(), set()
        for score, a, b, s in cand:
            if a in uf or b in ut:
                continue
            uf.add(a); ut.add(b)
            linhas.append({"fm_jogador_id": a, "jogador_id": b, "fm_time_id": fid, "clube_id": cid,
                           "semelhanca_nome": round(s, 3)})
    # 3) segunda passada na liga toda, para quem trocou de clube ou tem apelido diferente:
    #    minutos quase iguais (até 3% de diferença) e nome razoavelmente parecido
    uf = {l["fm_jogador_id"] for l in linhas}
    ut = {l["jogador_id"] for l in linhas}
    f_rest = fm[~fm.fm_jogador_id.isin(uf) & (fm.minutos > 0)]
    t_rest = tm[~tm.jogador_id.isin(ut) & (tm.minutos.fillna(0) > 0)]
    cand = []
    for tr in t_rest.itertuples():
        perto = f_rest[(f_rest.minutos - tr.minutos).abs() <= max(0.03 * tr.minutos, 10)]
        for fr in perto.itertuples():
            s = sim_nome(fr.nome, tr.nome)
            if s >= 0.55:
                cand.append((s, fr.fm_jogador_id, tr.jogador_id, fr.fm_time_id, tr.clube_id))
    for s, a, b, fid, cid in sorted(cand, key=lambda c: -c[0]):
        if a in uf or b in ut:
            continue
        uf.add(a); ut.add(b)
        linhas.append({"fm_jogador_id": a, "jogador_id": b, "fm_time_id": fid, "clube_id": cid,
                       "semelhanca_nome": round(s, 3)})
    return pd.DataFrame(linhas), time_map
