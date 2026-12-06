# Auditoria de Proxies e Equidade em Redes Neurais

## Estrutura

- `notebooks/`: `01_dados.ipynb`, que prepara os dados e gera o split; `02_auditoria_proxies.ipynb`, que descobre os proxies
- `data/`: `treino.csv`, `validacao.csv` e `teste.csv`, o split final; `proxies.json`, as colunas dos cenários B e C
- `docs/`: `ficha_dataset.md`, a ficha do dataset com os números de referência; `auditoria_proxies.md`, o resultado da auditoria
- `figures/`: `fig_classes.png`, `fig_sexo.png`, `fig_shap_sexo.png`, `fig_shap_raca.png` e `fig_curva_proxies.png`

## Dataset

- Adult Income (censo dos EUA de 1994, via `fairlearn.datasets.fetch_adult`), com 48842 linhas
- Y: renda > 50 mil dólares por ano (coluna `y`); 23.9% de positivos
- Atributos protegidos: `sex` e `race`

## Decisões

- `fnlwgt` e `education` foram removidas
- `workclass` foi mantida
- Valores ausentes viraram a categoria `"desconhecido"`
- Linhas repetidas foram mantidas

## Split

- 60/20/20, estratificado por `y` e `sex`, seed 42
- Treino: 29305 linhas; validação: 9768; teste: 9769

## Como usar

- Todos leem os CSVs de `data/`. Não refaça o split.
- A coluna `id` nunca entra no modelo.
- `sex` e `race` entram no treino só no cenário A.
- As colunas de X dos cenários B e C estão em `data/proxies.json` (`X_cenario_B` e `X_cenario_C`).

## Proxies (cenário C)

- Proxies: `relationship`, `marital-status`, `occupation` e `native-country`
- X do cenário C: `age`, `workclass`, `education-num`, `capital-gain`, `capital-loss` e `hours-per-week`
- Critério: uma variável vira proxy quando tirá-la derruba em pelo menos 2 p.p. o AUC de um modelo auxiliar que prevê o sexo ou a raça
- Detalhes e números em [`docs/auditoria_proxies.md`](docs/auditoria_proxies.md)

## Como rodar o notebook

No Colab, use "Executar tudo". O notebook salva os arquivos na pasta da sessão e
baixa `01_dados.zip`. Ele não grava direto em `data/`, `docs/` ou
`figures/`.

O `02_auditoria_proxies.ipynb` lê `treino.csv` e `validacao.csv`. No Colab, ele pede
o envio desses dois arquivos e baixa `02_auditoria.zip`.

Os números do dataset e do split estão em [`docs/ficha_dataset.md`](docs/ficha_dataset.md).


## Baselines: Regressão Logística e LightGBM (Pessoa 1)

Notebook: `notebooks/03b_baselines_lr_lgbm.ipynb`. Saída: `results/scores/`.

**Cenários** (variáveis em `data/proxies.json`)
- A: todas as variáveis
- B: sem `sex` e `race`
- C: B sem os proxies (relationship, marital-status, occupation, native-country)

**Modelos**
- LR: StandardScaler + OneHotEncoder ajustados só no treino. O C é escolhido na validação.
- LightGBM: grade de 12 combinações, parada antecipada na validação, 5 seeds (0 a 4).

**Formato dos scores**
`results/scores/scores_{cenario}_{modelo}_seed{seed}.csv`, com as colunas `id`, `particao` (validacao ou teste) e `score` (probabilidade de renda > 50k). Os scores não têm limiar aplicado. Os nomes são provisórios, até o grupo fechar o contrato com a Pessoa 4. A LR é determinística, então tem uma única execução (`seed0`).

**Como rodar** (cerca de 4 min)
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/03b_baselines_lr_lgbm.ipynb
```

**Notas**
- As seeds do LightGBM variam por `subsample` e `colsample_bytree` = 0,8, e também pela combinação da grade escolhida na validação.
- Os scores da validação são levemente otimistas, porque hiperparâmetros e parada antecipada foram escolhidos nela.