<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_empilhado.png">
    <img src="assets/logo_empilhado_claro.png" alt="Radar de Mercado" width="380">
  </picture>
</p>

# Radar de Mercado: valor de mercado e monitoramento em 31 ligas

App de **valor de mercado** e **monitoramento de mercado** para contratações, cobrindo **31 ligas em 5 continentes** (Europa, América do Sul, América do Norte, Ásia e Oceania). Os dados se atualizam toda semana.

**🔗 App:** https://radar-mercado.streamlit.app

Inspirado na parte de mercado do Football Manager (olheiros, atributos, lista de observação, contratos acabando), mas com tudo calculado a partir de dados reais.

## O que o app responde

| Página | Pergunta |
|---|---|
| **Radar de oportunidades** | Quais jogadores valem mais, pelos números, do que o mercado diz? |
| **Análise do jogador** | Por que o modelo acha que ele vale isso? Como o valor evoluiu? Quem é parecido e mais barato? |
| **Relatório do olheiro** | Atributos de 1 a 20 feitos com dados reais, pontos fortes e fracos, recomendação (contratar, observar, preço justo, caro) e potencial de valor nos próximos 4 anos |
| **Transferências** | Quem foi para onde, em definitivo ou por empréstimo, e quem pagou caro ou barato? |
| **Variação de valor** | Quem mais valorizou e desvalorizou em 30, 90, 180 dias e em 1 ano? |
| **Contratos** | Quem fica livre nos próximos 6, 12 ou 18 meses, e quanto vale pelo modelo? |
| **Favoritos** | Sua lista de jogadores, por posição, salva no navegador |
| **Achados** | O que os dados dizem: mercados e posições mais baratos hoje, onde o radar funcionou melhor no passado e o nível de cada liga |
| **O radar funciona?** | Teste no passado: os jogadores apontados como baratos valorizaram mais? |
| **Sobre o modelo** | Como o modelo funciona, qual o erro e o que mais pesa no valor |

## Como funciona

```
SEU PC (1x por semana · Agendador de Tarefas)
  coletor.py  → Transfermarkt: elencos, valores, contratos, estatísticas e transferências (31 ligas)
  coletor_fotmob.py → FotMob (dados Opta): xG, xA, ações defensivas, passes, dribles, goleiros...
  ligacao.py  → liga os jogadores das duas fontes (99-100% dos que jogaram 450+ min)
  pipeline.py → junta com a base histórica (até jul/2026) e classifica as transferências
  modelo.py   → LightGBM + validação agrupada por clube + quantis + SHAP
  ajuste_liga.py → nível de cada liga, medido com jogadores que trocaram de liga
  atributos.py → atributos 1-20, relatório de olheiro e potencial (histórico 2013-2022)
  achados.py  → conclusões com os números da semana
  git push    → data/processed/
                    │
STREAMLIT CLOUD ◄───┘  app.py lê os dados publicados
```

### Modelo

- **Alvo:** log do valor de mercado.
- **Idade com peso de contratação:** "anos até os 28" e "anos acima dos 28" com restrição monotônica (depois do auge, mais velho nunca vale mais) e interações de minutos e produção com os anos de carreira pela frente.
- **Estatísticas avançadas (FotMob/Opta):** nota, xG e xA por 90, chances criadas, dribles, toques na área, passes certos, lançamentos, passes que quebram linhas, ações defensivas, desarmes, interceptações, cortes, recuperações e, para goleiros, % de defesas e gols evitados.
- **Variáveis:** idade, posição, altura, pé, liga, continente, força do clube e da liga (defasada, sem usar o valor atual do próprio jogador), minutos, % dos minutos do time, gols e assistências por 90, % como titular, contrato restante, estrangeiro na liga, dupla nacionalidade e jogos pela seleção.
- **Validação:** `GroupKFold` por **clube**. Cada jogador é previsto por um modelo que não viu nenhum colega de clube dele, por isso a diferença entre o valor previsto e o de mercado é uma informação fora da amostra.
- **Incerteza:** faixa de 80% a partir dos erros fora da amostra, separada por idade e faixa de valor. A oportunidade só é considerada **robusta** quando até o p10 supera o valor de mercado.
- **Explicação:** contribuições SHAP nativas do LightGBM (`pred_contrib`).

### Teste no passado (backtest)

O modelo foi recriado em julho de 2022, 2023, 2024 e 2025, só com o que se sabia em cada data, em 14 ligas europeias (31.661 casos). Nos 12 meses seguintes:

- Os **20% mais baratos** segundo o modelo valorizaram, em média, **21% acima do esperado para a idade**. Os 20% mais caros ficaram em **−3%**.
- As **oportunidades robustas** valorizaram **27% a mais** que os demais jogadores, comparando mesma idade, liga e ano. A vantagem aparece em todas as faixas de idade e nos quatro anos testados.

`python backtest.py` refaz o teste (gera `data/processed/backtest.json`).

### Tipos de transferência

Definitiva (com valor, valor não divulgado ou sem custo), empréstimo, empréstimo com taxa, fim de empréstimo e compra após empréstimo. Nas coletas próprias, o tipo vem direto do site. No histórico anterior a jul/2026, empréstimo e transferência gratuita não são separados na base, então o tipo é **estimado** pelo padrão ida e volta e marcado como tal no app.

## Rodar

```powershell
pip install -r requirements-pipeline.txt
python baixar_base_historica.py   # 1x, base histórica
python coletor.py BRA1            # coleta (todas as ligas: sem argumento)
python pipeline.py
python modelo.py
pip install -r requirements.txt
streamlit run app.py
```

## Estrutura

```
├── app.py                   # app Streamlit
├── coletor.py               # coleta semanal (Transfermarkt)
├── coletor_fotmob.py        # estatísticas avançadas (FotMob)
├── ligacao.py               # cruza jogadores Transfermarkt x FotMob
├── pipeline.py              # histórico + coletas → data/processed
├── modelo.py                # modelo, previsões, SHAP, similares, percentis
├── backtest.py              # teste no passado (2022-2025)
├── atualizar.ps1            # rotina semanal (coleta → modelo → git push)
├── ligas.csv                # as 31 ligas monitoradas
├── assets/                  # logo (SVG e PNG)
└── data/processed/          # o que o app lê
```

## Limitações

- O alvo é o valor do Transfermarkt, que é uma estimativa e não o preço de uma venda. Testado contra 3.191 vendas reais, o valor do site acerta mais o preço pago (erro mediano de 67%) do que o do modelo (95%). O radar serve como sinal: quem ele aponta como barato foi vendido acima do valor do site em 49% dos casos, contra 40% dos demais. Lesões, potencial e vídeo continuam sendo trabalho do scout.
- As estatísticas cobrem só a liga nacional (sem copas e torneios continentais).
- A coleta é feita para fins de estudo e não comerciais, com pausas entre as requisições.

---

**Fontes:** Transfermarkt e FotMob (coleta própria; estatísticas avançadas da Opta) e [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets) (histórico).
**Autor:** André Casemiro, estudante de Ciência de Dados e IA (IBMEC RJ).
