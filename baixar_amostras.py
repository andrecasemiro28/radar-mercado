"""Baixa 4 páginas de amostra do Transfermarkt (Brasileirão) para desenvolver o parser."""
import time, pathlib, requests

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
     "Accept-Language": "en-US,en;q=0.9"}
BASE = "https://www.transfermarkt.com"
PAGES = {
    "liga_clubes": "/campeonato-brasileiro-serie-a/startseite/wettbewerb/BRA1",
    "clube_elenco": "/flamengo/kader/verein/614/plus/1",
    "clube_stats": "/flamengo/leistungsdaten/verein/614/plus/1",
    "liga_transferencias": "/campeonato-brasileiro-serie-a/transfers/wettbewerb/BRA1",
}
out = pathlib.Path(__file__).parent / "amostras"
out.mkdir(exist_ok=True)
for name, path in PAGES.items():
    r = requests.get(BASE + path, headers=H, timeout=30)
    (out / f"{name}.html").write_text(r.text, encoding="utf-8")
    print(name, r.status_code, len(r.text), r.url)
    time.sleep(3)
