# SHAP da MLP nos cenários A–D

- Modelo: a MLP do `03_pipeline.ipynb`, retreinada com a mesma função e as seeds 42, 123 e 999
- AUC na validação igual ao `results.csv`: A 0.917, B 0.916, C 0.861
- SHAP por variável original (somando as colunas do one-hot), 500 pessoas da validação, fundo de 100 pessoas do treino
- O cenário D usa o score do B e só muda o limiar por grupo, então o SHAP do score em D é o mesmo do B

## % do SHAP por variável (média das 3 seeds)

| variável | A | B | C |
|---|---:|---:|---:|
| marital-status (proxy) | 20.0 | 21.1 | — |
| education-num | 14.5 | 15.7 | 26.7 |
| age | 12.3 | 12.3 | 27.8 |
| capital-gain | 12.3 | 12.6 | 19.0 |
| occupation (proxy) | 10.9 | 10.9 | — |
| relationship (proxy) | 9.1 | 10.8 | — |
| hours-per-week | 7.9 | 8.0 | 16.5 |
| sex | 4.1 | — | — |
| workclass | 3.3 | 4.0 | 5.8 |
| capital-loss | 3.0 | 2.9 | 4.2 |
| native-country (proxy) | 1.5 | 1.7 | — |
| race | 1.0 | — | — |

## Por grupo de variáveis

| cenário | sexo e raça | proxies | outras |
|---|---:|---:|---:|
| A | 5.2 (4.5 a 5.8) | 41.5 (41.4 a 41.5) | 53.3 |
| B | — | 44.5 (43.7 a 45.3) | 55.5 |
| C | — | — | 100 |

Entre parênteses, o menor e o maior valor entre as 3 seeds.

## Leitura

- Em A, a MLP usa pouco o sexo e a raça diretamente: 5% do SHAP
- Sem eles (B), os proxies sobem de 41.5% para 44.5%. A subida aparece nas 3 seeds (o menor valor em B é maior que o maior em A), e é mais da metade do peso que o sexo e a raça tinham
- Sem os proxies (C), o peso vai para age, education-num, capital-gain e hours-per-week
- Cada variável sozinha varia bastante entre seeds (até 8.7 p.p.), porque `marital-status` e `relationship` carregam a mesma informação e as seeds dividem o crédito de formas diferentes. A soma dos proxies é estável

## Limitações

- SHAP mostra associação, não causa
- Calculado na validação, com uma amostra de 500 pessoas

## Valor informacional com a MLP (Hellman, SEP 2025, seção 5.3)

O mesmo teste do `02_auditoria_proxies.ipynb`, agora com a MLP (score médio das 3 seeds, IC 95% por bootstrap na validação):

| custo de tirar os 4 proxies | p.p. de AUC |
|---|---:|
| com sexo e raça no modelo (A → A sem proxies) | 4.0 [3.6; 4.6] |
| sem sexo e raça no modelo (B → C) | 5.5 [5.0; 6.1] |

- 73% do custo é informação própria dos proxies (LightGBM: 72%)
- A conclusão não depende do modelo: a maior parte do valor dos proxies não vem do sexo nem da raça
- Estes números são da validação. O custo oficial do cenário C (6,1 p.p. de AUC) é da MLP no teste, no `05_avaliacao_equidade.ipynb`; a diferença para os 5,5 p.p. vem da partição
- Informação própria não quer dizer legítima: pela seção 5.4 da Hellman (concepção explicativa), a ocupação também prevê a renda por causa da segregação histórica de profissões por sexo. Manter ou tirar um proxy é uma escolha normativa
