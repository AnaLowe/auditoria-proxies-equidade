# Auditoria de Proxies e Equidade em Redes Neurais

## Estrutura

- `notebooks/`: `01_dados.ipynb`, que prepara os dados e gera o split
- `data/`: `treino.csv`, `validacao.csv` e `teste.csv`, o split final
- `docs/`: `ficha_dataset.md`, a ficha do dataset com os números de referência
- `figures/`: `fig_classes.png` e `fig_sexo.png`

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

## Como rodar o notebook

No Colab, use "Executar tudo". O notebook salva os arquivos na pasta da sessão e
baixa `01_dados.zip`. Ele não grava direto em `data/`, `docs/` ou
`figures/`.

Os números do dataset e do split estão em [`docs/ficha_dataset.md`](docs/ficha_dataset.md).
