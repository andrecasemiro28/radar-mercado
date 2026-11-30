"""Baixa (uma vez) a base histórica transfermarkt-datasets, congelada em jul/2026."""
from pathlib import Path
import requests

URL = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/{}.csv.gz"
TABELAS = ["players", "player_valuations", "transfers", "clubs", "competitions", "appearances"]
destino = Path(__file__).parent / "data" / "raw"
destino.mkdir(parents=True, exist_ok=True)
for t in TABELAS:
    arq = destino / f"{t}.csv.gz"
    if arq.exists():
        print("já existe:", arq.name); continue
    r = requests.get(URL.format(t), timeout=120)
    r.raise_for_status()
    arq.write_bytes(r.content)
    print(f"{arq.name}: {len(r.content) / 1e6:.1f} MB")
