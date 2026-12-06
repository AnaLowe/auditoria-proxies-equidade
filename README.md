# Auditoria de Proxies e Equidade em Redes Neurais

## Estrutura

- `notebooks/`: `01_dados.ipynb`, que prepara os dados e gera o split; `02_auditoria_proxies.ipynb`, que descobre os proxies; `04_shap_mlp.ipynb`, o SHAP da MLP nos cenários A–D e o valor informacional com a MLP
- `data/`: `treino.csv`, `validacao.csv` e `teste.csv`, o split final; `proxies.json`, as colunas dos cenários B e C
- `docs/`: `ficha_dataset.md`, a ficha do dataset com os números de referência; `auditoria_proxies.md`, o resultado da auditoria; `shap_mlp.md`, o SHAP da MLP
- `figures/`: `fig_classes.png`, `fig_sexo.png`, `fig_shap_sexo.png`, `fig_shap_raca.png`, `fig_curva_proxies.png` , `fig_valor_informacional.png` e `fig_shap_mlp.png`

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
- Valor informacional (Hellman, 2025, seção 5.3): 72% do custo de tirar os proxies é informação própria deles, e não o sexo ou a raça disfarçados (73% com a MLP)
- Detalhes e números em [`docs/auditoria_proxies.md`](docs/auditoria_proxies.md)

## Como rodar o notebook

No Colab, use "Executar tudo". O notebook salva os arquivos na pasta da sessão e
baixa `01_dados.zip`. Ele não grava direto em `data/`, `docs/` ou
`figures/`.

O `02_auditoria_proxies.ipynb` lê `treino.csv` e `validacao.csv`. No Colab, ele pede
o envio desses dois arquivos e baixa `02_auditoria.zip`.

Os números do dataset e do split estão em [`docs/ficha_dataset.md`](docs/ficha_dataset.md).
