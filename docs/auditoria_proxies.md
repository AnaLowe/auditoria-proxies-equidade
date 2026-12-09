# Auditoria de proxies

- Modelo auxiliar: LightGBM, treinado no treino, avaliado na validação
- Alvos: sexo (1 = Female) e raça (1 = não-branca)
- X: as 10 variáveis do cenário B
- AUC do modelo auxiliar com o X do cenário B: sexo 0.929, raça 0.767 (0,5 = não revela nada)
- AUC do modelo auxiliar com o X do cenário C: sexo 0.704, raça 0.633

## Proxies para o cenário C
`relationship`, `marital-status`, `occupation`, `native-country`

X do cenário C: age, workclass, education-num, capital-gain, capital-loss, hours-per-week

## Critério do corte
- Candidatas: relationship, marital-status, occupation, education-num, workclass, native-country
- Variáveis diretas (age, hours-per-week, capital-gain, capital-loss) não são candidatas
- Remoção passo a passo: sai a candidata que mais derruba o AUC auxiliar
- Para quando a maior queda fica abaixo de 2 p.p. (ruído entre seeds: sexo 0.03 p.p., raça 0.13 p.p.)
- IC 95% da queda por bootstrap na validação (200 reamostragens)

| alvo | remove | queda (p.p.) | IC 95% | AUC depois | é proxy? |
|---|---|---|---|---|---|
| sexo | relationship | 5.8 | [5.3; 6.3] | 0.871 | sim |
| sexo | marital-status | 6.1 | [5.4; 6.7] | 0.81 | sim |
| sexo | occupation | 10.5 | [9.6; 11.4] | 0.706 | sim |
| sexo | workclass | 1.5 | [1.0; 2.0] | 0.691 | não (parou) |
| raca | native-country | 8.0 | [6.8; 9.1] | 0.687 | sim |
| raca | occupation | 1.3 | [0.5; 2.2] | 0.673 | não (parou) |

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

## Valor informacional (Hellman, SEP 2025, seção 5.3; Prince e Schwarcz, 2020)
P é proxy de T, por esse critério, se P prevê a renda só por causa da correlação com T.

| proxy          | atributo   |   AUC renda só com P |   AUC renda só com o atributo | ganho de P sobre o atributo (p.p.)   |   AUC de P dentro do grupo 0 |   AUC de P dentro do grupo 1 |
|:---------------|:-----------|---------------------:|------------------------------:|:-------------------------------------|-----------------------------:|-----------------------------:|
| relationship   | mulher     |                0.775 |                         0.618 | 16.1 [14.9; 17.4]                    |                        0.714 |                        0.803 |
| marital-status | mulher     |                0.763 |                         0.618 | 14.9 [14.1; 16.0]                    |                        0.708 |                        0.77  |
| occupation     | mulher     |                0.733 |                         0.618 | 15.3 [14.2; 16.6]                    |                        0.734 |                        0.731 |
| native-country | nao_branca |                0.529 |                         0.534 | 2.9 [2.2; 3.6]                       |                        0.525 |                        0.586 |

- Grupo 0 = homens (ou brancos); grupo 1 = mulheres (ou não-brancos). AUC dentro do grupo perto de 0,5 indicaria proxy puro.
- Custo de tirar os 4 proxies com sexo e raça no modelo: 3.5 [3.0; 4.0] p.p.; sem eles (B -> C): 4.8 [4.3; 5.3] p.p.
- 72% do custo é informação própria dos proxies; 28% é o que o sexo e a raça repõem
- IC 95% por bootstrap na validação (200 reamostragens)
- Com a MLP o resultado é o mesmo: 73% (ver `04_shap_mlp.ipynb` e `docs/shap_mlp.md`)
- Estes números são do LightGBM na validação. O custo oficial do cenário C (6,1 p.p. de AUC) é da MLP no teste, no `05_avaliacao_equidade.ipynb`
- Informação própria não quer dizer legítima: pela seção 5.4 da Hellman (concepção explicativa), a ocupação também prevê a renda por causa da segregação histórica de profissões por sexo. Manter ou tirar um proxy é uma escolha normativa

## Limitações
- SHAP mostra associação, não causa
- Mesmo sem os proxies o X ainda revela parte do sexo e da raça (as variáveis diretas carregam informação)
- Raça foi binarizada (branca vs. não-branca)
- As paradas ficam perto do corte: o IC de `workclass` (sexo) vai até 2,0 p.p. e o de `occupation` (raça) até 2,2 p.p. `occupation` já é proxy do sexo; `workclass` é o único caso de fronteira
