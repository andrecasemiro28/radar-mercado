"""Coletor semanal do Transfermarkt para o projeto de valor de mercado.

Para cada liga: lista de clubes -> elenco detalhado (valores, contratos) +
estatísticas na liga (minutos, gols, assistências) + transferências da temporada.

Uso:
    python coletor.py               # todas as ligas de ligas.csv
    python coletor.py BRA1 GB1      # só as ligas informadas

Saída: data/coletas/AAAA-MM-DD/{clubes,jogadores,estatisticas,transferencias}.csv
"""
import csv
import datetime as dt
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://www.transfermarkt.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
PAUSA = (2.0, 3.5)  # segundos entre requisições (educado com o site)
RAIZ = Path(__file__).parent
SESSION = requests.Session()
SESSION.headers.update(HEADERS)


# ----------------------------------------------------------------- utilidades
def baixar(path: str, tentativas: int = 3) -> BeautifulSoup:
    url = path if path.startswith("http") else BASE + path
    for i in range(tentativas):
        time.sleep(random.uniform(*PAUSA))
        try:
            r = SESSION.get(url, timeout=30)
            if r.status_code == 200 and "Human Verification" not in r.text[:3000]:
                return BeautifulSoup(r.text, "lxml")
            print(f"  ! {r.status_code} em {url} (tentativa {i + 1})")
        except requests.RequestException as e:
            print(f"  ! erro {e} em {url} (tentativa {i + 1})")
        time.sleep(10 * (i + 1))
    raise RuntimeError(f"Falhou: {url}")


def valor_eur(txt: str):
    """'€12.50M' -> 12500000 ; '€450.0K' -> 450000 ; '-' -> None"""
    m = re.search(r"€\s*([\d.,]+)\s*(bn|m|k)?", txt or "", re.I)
    if not m:
        return None
    n = float(m.group(1).replace(",", ""))
    mult = {"bn": 1e9, "m": 1e6, "k": 1e3}.get((m.group(2) or "").lower(), 1)
    return round(n * mult)


def data_br(txt: str):
    """'21/08/1995 (31)' -> '1995-08-21'"""
    m = re.search(r"(\d{2})/(\d{2})/(\d{4})", txt or "")
    return f"{m.group(3)}-{m.group(2)}-{m.group(1)}" if m else None


def inteiro(txt: str):
    t = (txt or "").replace(".", "").replace("'", "").strip()
    return int(t) if t.isdigit() else 0


def id_de(href: str, tipo: str):
    m = re.search(rf"/{tipo}/(\d+)", href or "")
    return int(m.group(1)) if m else None


def tds(tr):
    return tr.find_all("td", recursive=False)


# ----------------------------------------------------------------- parsers
def parse_clubes(soup):
    """Página da liga -> [(clube_id, nome, slug, saison_id)]"""
    clubes = []
    for tr in soup.select("table.items > tbody > tr"):
        a = tr.select_one("td.hauptlink a[href*='/verein/']")
        if not a:
            continue
        href = a["href"]
        m = re.match(r"/([^/]+)/startseite/verein/(\d+)(?:/saison_id/(\d+))?", href)
        if m:
            clubes.append({"clube_id": int(m.group(2)), "clube": a.get_text(strip=True),
                           "slug": m.group(1), "saison_id": m.group(3)})
    vistos, unicos = set(), []
    for c in clubes:
        if c["clube_id"] not in vistos:
            vistos.add(c["clube_id"]); unicos.append(c)
    return unicos


def parse_elenco(soup, clube_id):
    """Elenco detalhado (kader/plus/1) -> ficha + valor de mercado."""
    tab = soup.select_one("table.items")
    head = [th.get_text(" ", strip=True) for th in tab.select("thead th")]
    idx = {h: i for i, h in enumerate(head)}
    linhas = []
    for tr in tab.select(":scope > tbody > tr"):
        c = tds(tr)
        if len(c) < len(head):
            continue
        a = tr.select_one("td.posrela a[href*='/spieler/']") or tr.select_one("a[href*='/spieler/']")
        pos = [x.get_text(strip=True) for x in tr.select("td.posrela tr")]
        nats = [i.get("title") for i in c[idx["Nat."]].select("img")] if "Nat." in idx else []
        vindo = c[idx["Signed from"]].select_one("img") if "Signed from" in idx else None
        linhas.append({
            "jogador_id": id_de(a["href"], "spieler"),
            "nome": pos[0] if pos else a.get_text(strip=True),
            "posicao": pos[1] if len(pos) > 1 else None,
            "clube_id": clube_id,
            "nascimento": data_br(c[idx["Date of birth/Age"]].get_text()),
            "nacionalidade": nats[0] if nats else None,
            "nacionalidade_2": nats[1] if len(nats) > 1 else None,
            "altura_cm": inteiro(c[idx["Height"]].get_text().replace(",", "").replace("m", "")) or None,
            "pe": c[idx["Foot"]].get_text(strip=True) or None,
            "no_clube_desde": data_br(c[idx["Joined"]].get_text()),
            "veio_de": vindo.get("title") if vindo else None,
            "contrato_ate": data_br(c[idx["Contract"]].get_text()),
            "valor_mercado_eur": valor_eur(c[idx["Market value"]].get_text()),
        })
    return linhas


def parse_estatisticas(soup, clube_id, liga):
    """Estatísticas da liga (leistungsdaten/plus/1?reldata=LIGA&ano)."""
    tab = soup.select_one("table.items")
    linhas = []
    for tr in tab.select(":scope > tbody > tr"):
        c = tds(tr)
        a = tr.select_one("a[href*='/spieler/']")
        if not a or len(c) < 15:
            continue
        nao_usado = "Not used" in c[5].get_text()
        linhas.append({
            "jogador_id": id_de(a["href"], "spieler"), "clube_id": clube_id, "liga": liga,
            "relacionado": inteiro(c[4].get_text()),
            "jogos": 0 if nao_usado else inteiro(c[5].get_text()),
            "gols": inteiro(c[6].get_text()), "assistencias": inteiro(c[7].get_text()),
            "amarelos": inteiro(c[8].get_text()), "vermelhos": inteiro(c[10].get_text()),
            "entrou": inteiro(c[11].get_text()), "saiu": inteiro(c[12].get_text()),
            "minutos": inteiro(c[14].get_text()),
        })
    return linhas


def tipo_transferencia(txt: str):
    """Classifica o texto da coluna 'Fee'."""
    t = (txt or "").strip()
    low = t.lower()
    if low.startswith("end of loan"):
        return "fim_emprestimo", None
    if low.startswith("loan fee"):
        return "emprestimo_com_taxa", valor_eur(t)
    if low == "loan transfer":
        return "emprestimo", 0
    if low == "free transfer":
        return "definitiva_sem_custo", 0
    if t == "?":
        return "definitiva_valor_nao_divulgado", None
    if t in ("-", ""):
        return "sem_informacao", None
    if valor_eur(t) is not None:
        return "definitiva_com_valor", valor_eur(t)
    return "outro", None


def parse_transferencias(soup, liga, temporada):
    linhas = []
    for box in soup.select("div.box"):
        h = box.select_one("h2 a[href*='/verein/']")
        if not h:
            continue
        clube_id, clube = id_de(h["href"], "verein"), box.select_one("h2").get_text(" ", strip=True)
        for tab in box.select("table"):
            th = tab.select_one("thead th")
            direcao = (th.get_text(strip=True) if th else "").lower()
            if direcao not in ("in", "out"):
                continue
            for tr in tab.select(":scope > tbody > tr"):
                c = tds(tr)
                a = tr.select_one("a[href*='/spieler/']")
                if not a or len(c) < 9:
                    continue
                outro = c[-2].select_one("a[href*='/verein/']")
                fee_txt = c[-1].get_text(" ", strip=True)
                tipo, valor = tipo_transferencia(fee_txt)
                linhas.append({
                    "liga": liga, "temporada": temporada, "clube_id": clube_id, "clube": clube,
                    "direcao": "entrada" if direcao == "in" else "saida",
                    "jogador_id": id_de(a["href"], "spieler"), "nome": a.get_text(strip=True),
                    "idade": inteiro(c[1].get_text()), "posicao": c[3].get_text(strip=True),
                    "valor_mercado_eur": valor_eur(c[5].get_text()),
                    "outro_clube_id": id_de(outro["href"], "verein") if outro else None,
                    "outro_clube": c[-2].get_text(" ", strip=True) or None,
                    "tipo": tipo, "valor_pago_eur": valor, "texto_original": fee_txt,
                    "fim_emprestimo_data": data_br(fee_txt) if tipo == "fim_emprestimo" else None,
                })
    return linhas


# ----------------------------------------------------------------- execução
def coletar_liga(codigo, slug, codigo_stats=None):
    codigo_stats = codigo_stats or codigo
    print(f"\n== {codigo} ({slug})")
    soup = baixar(f"/{slug}/startseite/wettbewerb/{codigo}")
    clubes = parse_clubes(soup)
    temporada = clubes[0]["saison_id"] if clubes else None
    print(f"  {len(clubes)} clubes, temporada {temporada}")
    jog, est = [], []
    for c in clubes:
        try:
            s = baixar(f"/{c['slug']}/kader/verein/{c['clube_id']}/saison_id/{temporada}/plus/1")
            jog += parse_elenco(s, c["clube_id"])
            s = baixar(f"/{c['slug']}/leistungsdaten/verein/{c['clube_id']}/plus/1"
                       f"?reldata={codigo_stats}%26{temporada}")
            est += parse_estatisticas(s, c["clube_id"], codigo)
            print(f"  ok {c['clube']}")
        except Exception as e:  # um clube com problema não derruba a coleta
            print(f"  ! {c['clube']}: {e}")
    # Temporada atual e anterior: Brasil/Ásia (ano civil) e Europa numeram diferente
    tra = []
    if temporada:
        for temp in (int(temporada), int(temporada) - 1):
            try:
                s = baixar(f"/{slug}/transfers/wettbewerb/{codigo}/saison_id/{temp}")
                tra += parse_transferencias(s, codigo, str(temp))
            except Exception as e:
                print(f"  ! transferências {temp}: {e}")
    for c in clubes:
        c["liga"] = codigo
    return clubes, jog, est, tra


def main():
    ligas = pd.read_csv(RAIZ / "ligas.csv")
    if len(sys.argv) > 1:
        ligas = ligas[ligas.codigo.isin(sys.argv[1:])]
    hoje = dt.date.today().isoformat()
    saida = RAIZ / "data" / "coletas" / hoje
    saida.mkdir(parents=True, exist_ok=True)
    nomes = ["clubes", "jogadores", "estatisticas", "transferencias"]
    if len(sys.argv) > 1 and (saida / "clubes.csv").exists():
        # recoleta de ligas específicas: tira só as linhas dessas ligas do arquivo do dia
        cl = pd.read_csv(saida / "clubes.csv")
        ids = set(cl[cl.liga.isin(ligas.codigo)].clube_id)
        for n in nomes:
            arq = saida / f"{n}.csv"
            if arq.exists():
                df = pd.read_csv(arq)
                df = df[~df.liga.isin(ligas.codigo)] if "liga" in df else df[~df.clube_id.isin(ids)]
                df.to_csv(arq, index=False)
    else:
        for n in nomes:  # coleta completa: começa do zero
            (saida / f"{n}.csv").unlink(missing_ok=True)
    inicio = time.time()
    for k, (_, l) in enumerate(ligas.iterrows(), 1):
        try:
            partes = coletar_liga(l.codigo, l.slug, l.get("codigo_stats"))
        except Exception as ex:
            print(f"  ! liga {l.codigo} falhou: {ex}")
            continue
        # salva liga a liga: se cair no meio, o que já veio fica guardado
        for nome, linhas in zip(nomes, partes):
            df = pd.DataFrame(linhas)
            if df.empty:
                continue
            if nome == "jogadores":
                df["data_coleta"] = hoje
            if nome == "transferencias":
                df = df.drop_duplicates(["clube_id", "jogador_id", "direcao", "tipo", "outro_clube_id"])
            arq = saida / f"{nome}.csv"
            df.to_csv(arq, mode="a", header=not arq.exists(), index=False, quoting=csv.QUOTE_MINIMAL)
        print(f"  [{k}/{len(ligas)}] {l.codigo} salvo · {(time.time() - inicio) / 60:.0f} min")
    print(f"\nConcluído. Salvo em {saida}")


if __name__ == "__main__":
    main()
