# Auditoria de proxies

- Modelo auxiliar: LightGBM, treinado no treino, avaliado na validação
- Alvos: sexo (1 = Female) e raça (1 = não-branca)
- X: as 10 variáveis do cenário B
- AUC do modelo auxiliar com o X do cenário B: sexo 0.929, raça 0.767 (0,5 = não revela nada)

## Proxies para o cenário C
`relationship`, `marital-status`, `occupation`, `native-country`

X do cenário C: age, workclass, education-num, capital-gain, capital-loss, hours-per-week

## Critério do corte
- Candidatas: relationship, marital-status, occupation, education-num, workclass, native-country
- Variáveis diretas (age, hours-per-week, capital-gain, capital-loss) não são candidatas
- Remoção passo a passo: sai a candidata que mais derruba o AUC auxiliar
- Para quando a maior queda fica abaixo de 2 p.p. (ruído entre seeds: sexo 0.03 p.p., raça 0.13 p.p.)

| alvo | remove | queda (p.p.) | AUC depois | é proxy? |
|---|---|---|---|---|
| sexo | relationship | 5.8 | 0.871 | sim |
| sexo | marital-status | 6.1 | 0.81 | sim |
| sexo | occupation | 10.5 | 0.706 | sim |
| sexo | workclass | 1.5 | 0.691 | não (parou) |
| raca | native-country | 8.0 | 0.687 | sim |
| raca | occupation | 1.3 | 0.673 | não (parou) |

## % do SHAP por variável
|                |   sexo |   raca |
|:---------------|-------:|-------:|
| relationship   |   73.6 |   16.9 |
| occupation     |   11.4 |   13.7 |
| marital-status |    4.7 |    8.9 |
| hours-per-week |    3.6 |   13.9 |
| age            |    2.2 |    9.6 |
| workclass      |    1.4 |    7.6 |
| education-num  |    1.3 |    8.7 |
| native-country |    0.9 |   18.5 |
| capital-gain   |    0.6 |    1.3 |
| capital-loss   |    0.3 |    0.8 |

## Prévia do custo para prever renda (LightGBM, não é o resultado oficial)
- AUC B: 0.9325; AUC C: 0.8844; diferença 4.8 p.p.

## Limitações
- SHAP mostra associação, não causa
- Mesmo sem os proxies o X ainda revela parte do sexo e da raça (as variáveis diretas carregam informação)
- Raça foi binarizada (branca vs. não-branca)
