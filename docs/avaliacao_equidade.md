# Avaliação Oficial de Equidade (Cenários A–D) — Pessoa 4

> Gerado automaticamente por `notebooks/05_avaliacao_equidade.ipynb` sobre a partição oficial de **teste** (9.769 pessoas; limiares do Cenário D congelados na **validação**).

## 1. Resultados da MLP (Modelo Principal) — Teste (IC 95%)

Convenção: `Δ = grupo 0 − grupo 1` (`Male − Female` para sexo; `White − Non-White` para raça).

### 1.1 Sexo (Male vs. Female)

| Cenário | AUC | TPR (M) | TPR (F) | ΔTPR | FPR (M) | FPR (F) | ΔFPR | PPV (M) | PPV (F) | ΔPPV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | 0.910 [0.903, 0.915] | 0.645 [0.624, 0.664] | 0.565 [0.517, 0.614] | 0.080 [0.029, 0.130] | 0.111 [0.103, 0.120] | 0.024 [0.019, 0.030] | 0.087 [0.077, 0.097] | 0.716 [0.696, 0.736] | 0.741 [0.692, 0.791] | -0.025 [-0.078, 0.030] |
| **B** | 0.909 [0.902, 0.914] | 0.616 [0.595, 0.636] | 0.549 [0.499, 0.598] | 0.067 [0.016, 0.118] | 0.100 [0.092, 0.108] | 0.025 [0.019, 0.030] | 0.075 [0.066, 0.085] | 0.729 [0.709, 0.749] | 0.731 [0.679, 0.783] | -0.002 [-0.056, 0.053] |
| **C** | 0.848 [0.839, 0.856] | 0.426 [0.405, 0.447] | 0.367 [0.320, 0.415] | 0.059 [0.009, 0.112] | 0.049 [0.043, 0.055] | 0.042 [0.035, 0.049] | 0.007 [-0.002, 0.016] | 0.791 [0.767, 0.814] | 0.518 [0.455, 0.578] | 0.272 [0.209, 0.339] |
| **D** | 0.909 [0.902, 0.914] | 0.616 [0.595, 0.636] | 0.610 [0.561, 0.659] | 0.006 [-0.044, 0.056] | 0.100 [0.092, 0.108] | 0.033 [0.027, 0.040] | 0.067 [0.057, 0.077] | 0.729 [0.709, 0.749] | 0.693 [0.643, 0.743] | 0.037 [-0.016, 0.091] |

### 1.2 Raça (White vs. Non-White)

| Cenário | AUC | TPR (W) | TPR (NW) | ΔTPR | FPR (W) | FPR (NW) | ΔFPR | PPV (W) | PPV (NW) | ΔPPV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | 0.910 [0.903, 0.915] | 0.637 [0.618, 0.657] | 0.581 [0.515, 0.644] | 0.057 [-0.009, 0.123] | 0.083 [0.077, 0.090] | 0.047 [0.036, 0.059] | 0.037 [0.023, 0.050] | 0.723 [0.704, 0.743] | 0.679 [0.613, 0.745] | 0.044 [-0.025, 0.113] |
| **B** | 0.909 [0.902, 0.914] | 0.609 [0.589, 0.628] | 0.571 [0.502, 0.635] | 0.038 [-0.027, 0.108] | 0.076 [0.069, 0.082] | 0.045 [0.034, 0.057] | 0.030 [0.017, 0.043] | 0.734 [0.714, 0.754] | 0.681 [0.613, 0.749] | 0.053 [-0.016, 0.123] |
| **C** | 0.848 [0.839, 0.856] | 0.419 [0.399, 0.439] | 0.396 [0.332, 0.460] | 0.023 [-0.044, 0.089] | 0.048 [0.044, 0.053] | 0.036 [0.027, 0.047] | 0.012 [0.000, 0.022] | 0.748 [0.725, 0.771] | 0.650 [0.561, 0.726] | 0.098 [0.020, 0.189] |
| **D-raça (limiar por raça, exploratório)** | 0.909 [0.902, 0.914] | 0.609 [0.589, 0.628] | 0.553 [0.482, 0.619] | 0.056 [-0.010, 0.127] | 0.076 [0.069, 0.082] | 0.043 [0.032, 0.055] | 0.033 [0.019, 0.045] | 0.734 [0.714, 0.754] | 0.685 [0.614, 0.753] | 0.049 [-0.020, 0.121] |

## 2. Teste das Hipóteses (H1, H2 e H3)

Regra de veredito (explicitada em 8/12, depois da auditoria independente; os limites não mudaram): cada condição é julgada pelo IC 95% pareado. *Sustentada* se o IC inteiro fica do lado da hipótese, *contrariada* se fica do outro lado, *inconclusiva* se contém o limite. Condições ligadas por "e" são contrariadas se uma delas for contrariada. "O IC de ΔTPR_D inclui 0" indica que não se detectou diferença; não prova que o TPR ficou igual.

| Hipótese | Critério (README) | Resultado MLP (Sexo) | Resultado MLP (Raça) | Veredito (Sexo / Raça) |
|---|---|---|---|---|
| **H1** (A → B) | Queda relativa de \|ΔTPR\| < 20% | Queda de **16.0%**, IC [-2.2%; 48.1%] | Queda de **32.7%**, IC [-252.3%; 91.2%] | **INCONCLUSIVA** / **INCONCLUSIVA** |
| **H2** (B → C) | Queda de \|ΔTPR\| ≥ 50% **e** custo de AUC ≤ 2,0 p.p. | Queda de \|ΔTPR\| = **12.3%**, IC [-181.5%; 80.3%] (inconclusiva); perda de AUC = **6.08 p.p.**, IC [5.46; 6.71] (contrariada) | Queda de \|ΔTPR\| = **39.6%**, IC [-1000.0%; 95.8%] (inconclusiva); perda de AUC = **6.08 p.p.**, IC [5.46; 6.71] (contrariada) (o custo de AUC é o mesmo para os dois atributos) | **CONTRARIADA** / **CONTRARIADA** |
| **H3** (B → D) | IC 95% de ΔTPR_D inclui 0 **e** \|ΔPPV\| ou \|ΔFPR\| sobe ≥ 0,05 | ΔTPR_D = +0.006 [-0.044; +0.056] (IC inclui 0); Δ\|PPV\| = **+0.035 [-0.045; +0.052]** (inconclusiva); Δ\|FPR\| = **-0.008 [-0.011; -0.006]** (contrariada); queda pareada de ΔTPR de B para D (com sinal) = +0.061 [+0.043; +0.081] | D-raça, exploratório: ΔTPR_D = +0.056 [-0.010; +0.127] (IC inclui 0); Δ\|PPV\| = **-0.004 [-0.016; +0.007]** (contrariada); Δ\|FPR\| = **+0.002 [+0.001; +0.004]** (contrariada); queda pareada de ΔTPR de B para D (com sinal) = -0.018 [-0.031; -0.006] | **INCONCLUSIVA** / contrariada (D-raça, exploratório) |

Reamostragens com denominador nulo nas razões de H1 e H2, excluídas do IC: LR/raca: 1.

## 3. Comparação entre Modelos (Sexo, Teste)

| Modelo | Cenário | AUC | ΔTPR | ΔFPR | ΔPPV |
|---|---|---:|---:|---:|---:|
| MLP | A | 0.910 [0.903, 0.915] | +0.080 [+0.029, +0.130] | +0.087 [+0.077, +0.097] | -0.025 [-0.078, +0.030] |
| MLP | B | 0.909 [0.902, 0.914] | +0.067 [+0.016, +0.118] | +0.075 [+0.066, +0.085] | -0.002 [-0.056, +0.053] |
| MLP | C | 0.848 [0.839, 0.856] | +0.059 [+0.009, +0.112] | +0.007 [-0.002, +0.016] | +0.272 [+0.209, +0.339] |
| MLP | D | 0.909 [0.902, 0.914] | +0.006 [-0.044, +0.056] | +0.067 [+0.057, +0.077] | +0.037 [-0.016, +0.091] |
| LR | A | 0.905 [0.899, 0.911] | +0.095 [+0.042, +0.149] | +0.087 [+0.077, +0.098] | -0.041 [-0.099, +0.016] |
| LR | B | 0.903 [0.897, 0.909] | +0.087 [+0.033, +0.140] | +0.084 [+0.074, +0.094] | -0.023 [-0.084, +0.035] |
| LR | C | 0.827 [0.818, 0.836] | +0.034 [-0.019, +0.089] | +0.009 [-0.001, +0.019] | +0.267 [+0.201, +0.331] |
| LR | D | 0.903 [0.897, 0.909] | -0.018 [-0.069, +0.037] | +0.065 [+0.054, +0.076] | +0.065 [+0.011, +0.119] |
| LGBM | A | 0.926 [0.921, 0.931] | +0.072 [+0.022, +0.124] | +0.067 [+0.058, +0.077] | -0.015 [-0.067, +0.038] |
| LGBM | B | 0.926 [0.920, 0.931] | +0.071 [+0.018, +0.124] | +0.064 [+0.055, +0.074] | -0.005 [-0.057, +0.050] |
| LGBM | C | 0.874 [0.866, 0.882] | +0.061 [+0.010, +0.116] | +0.008 [-0.000, +0.016] | +0.224 [+0.162, +0.288] |
| LGBM | D | 0.926 [0.920, 0.931] | +0.014 [-0.037, +0.065] | +0.056 [+0.046, +0.066] | +0.041 [-0.012, +0.093] |

## 4. Limiares Escolhidos na Validação (Cenário D)

| Modelo | Atributo | Limiar Grupo 0 (`t_g0`) | Limiar Médio Grupo 1 (`t_g1`) | TPR Grupo 0 (Val.) | TPR Grupo 1 (Val.) |
|---|---|---:|---:|---:|---:|
| LGBM | raca | 0.5000 | 0.5059 | 0.6591 | 0.6592 |
| LGBM | sexo | 0.5000 | 0.4246 | 0.6683 | 0.6678 |
| LR | raca | 0.5000 | 0.4480 | 0.6023 | 0.6019 |
| LR | sexo | 0.5000 | 0.3725 | 0.6154 | 0.6158 |
| MLP | raca | 0.5000 | 0.5095 | 0.6082 | 0.6084 |
| MLP | sexo | 0.5000 | 0.4169 | 0.6216 | 0.6224 |

## 5. Calibração da MLP por Grupo (Teste)

| Cenário | Atributo | Grupo | N | Taxa Real (y=1) | Média Prevista | Viés (Prev − Real) | IC 95% do viés | Brier | ECE (10 bins) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | sexo | Male | 6530 | 0.3037 | 0.3083 | +0.0047 | [-0.0037; +0.0131] | 0.1246 | 0.0105 |
| A | sexo | Female | 3239 | 0.1093 | 0.1145 | +0.0052 | [-0.0027; +0.0130] | 0.0513 | 0.0114 |
| A | raca | White | 8379 | 0.2548 | 0.2590 | +0.0042 | [-0.0024; +0.0107] | 0.1055 | 0.0080 |
| A | raca | Non-White | 1390 | 0.1453 | 0.1540 | +0.0086 | [-0.0056; +0.0229] | 0.0690 | 0.0171 |
| B | sexo | Male | 6530 | 0.3037 | 0.2950 | -0.0086 | [-0.0169; -0.0003] | 0.1248 | 0.0134 |
| B | sexo | Female | 3239 | 0.1093 | 0.1166 | +0.0073 | [-0.0004; +0.0149] | 0.0519 | 0.0101 |
| B | raca | White | 8379 | 0.2548 | 0.2491 | -0.0057 | [-0.0123; +0.0010] | 0.1058 | 0.0090 |
| B | raca | Non-White | 1390 | 0.1453 | 0.1560 | +0.0107 | [-0.0038; +0.0247] | 0.0692 | 0.0208 |
| C | sexo | Male | 6530 | 0.3037 | 0.2560 | -0.0477 | [-0.0567; -0.0388] | 0.1429 | 0.0477 |
| C | sexo | Female | 3239 | 0.1093 | 0.1737 | +0.0644 | [+0.0546; +0.0740] | 0.0850 | 0.0644 |
| C | raca | White | 8379 | 0.2548 | 0.2362 | -0.0186 | [-0.0263; -0.0113] | 0.1290 | 0.0186 |
| C | raca | Non-White | 1390 | 0.1453 | 0.1833 | +0.0379 | [+0.0211; +0.0544] | 0.0919 | 0.0388 |

No C, o viés é +0.0644 [+0.0546; +0.0740] nas mulheres e -0.0477 [-0.0567; -0.0388] nos homens: sem os proxies, o modelo superestima a probabilidade de renda > 50k das mulheres e a subestima nos homens.

Esta seção usa o score médio das seeds (ensemble); as seções 1 a 3 usam a média das métricas de cada seed. Para o viés médio as duas formas coincidem (é linear); para Brier e ECE, não. Viés perto de zero (A e B) não prova calibração em toda a escala.

## 6. Decisões Metodológicas e Justificativas Científicas

1. **Limiar fixo `0,5` nos cenários A, B e C:** é um ponto de operação uniforme, o mesmo de `notebooks/results.csv` (Bruno). Os resultados dependem dele: com o limiar 0,5, o C aprova bem menos gente que o B, e o tamanho (às vezes o sinal) das mudanças de ΔTPR entre cenários muda com outro limiar. O treino sem pesos de classe não garante calibração; ela foi medida na seção 5.
2. **Escolha do limiar por grupo no Cenário D (apenas na validação):** o grupo de referência (`Male` / `White`) mantém `t_g0 = 0,5`, fixando um alvo de sensibilidade (`TPR_alvo`). Para o grupo 1 (`Female` / `Non-White`), escolhemos na **validação** o limiar `t_g1` que minimiza `|TPR(g1, t) - TPR_alvo|`. Isso busca *Equality of Opportunity* (Hardt et al., 2016) sem vazar informação do conjunto de teste. **O D usa o sexo na hora da decisão.** O plano do grupo de 4/12 previa "B + ThresholdOptimizer" (fairlearn), que otimiza os dois limiares e pode sortear entre eles; aqui o limiar do grupo 0 fica fixo em 0,5 e não há sorteio. A linha D de raça aplica a mesma regra com limiar por raça: é outra política (D-raça), exploratória.
3. **Partição única de avaliação oficial (`teste`):** a validação foi usada pelos modelos de referência (o `C` da LR; a grade e a parada antecipada do LightGBM) e pela seleção de `t_g1` no Cenário D. A MLP faz a parada antecipada numa fração de 10% do próprio treino (`validation_fraction=0.1`) e não usa a validação oficial. Reportar todas as métricas oficiais e hipóteses exclusivamente no `teste` evita otimismo estatístico.
4. **Bootstrap pareado com 2.000 reamostragens (`seed=42`):** como o grupo positivo feminino no teste tem apenas `n = 354` pessoas, estimativas pontuais variam bastante. Sortear os mesmos 2.000 conjuntos de índices para A, B, C e D preserva a correlação entre cenários avaliados nas mesmas pessoas e dá IC percentis aproximados, pareados, tanto para métricas isoladas quanto para diferenças (`A−B`, `B−C`, `D−B`). Esses IC medem só a variação da amostra de teste, condicional aos modelos já treinados: não incluem a variação entre seeds (em `std_seeds` e em `avaliacao_por_seed.csv`), nem a de novos treinos ou splits.
5. **Tratamento de seeds (LR vs. MLP/LightGBM):** MLP possui 3 seeds (`42, 123, 999`), LightGBM possui 5 seeds (`0..4`) e LR é determinística (`seed0`). Em cada reamostragem bootstrap calculamos a média entre seeds do modelo; `std_seeds` mede a variabilidade estocástica do treinamento (`NaN` na LR).
6. **Binarização de `race` (`White` vs. `Non-White`):** consistente com `docs/auditoria_proxies.md`. Na partição de teste existem grupos pequenos (`Amer-Indian-Eskimo`: 97 pessoas; `Other`: 79 pessoas), nos quais métricas condicionadas a positivos/negativos não teriam poder estatístico isoladamente.
7. **Contrato de saída em `results/avaliacao.csv`:** colunas `modelo, cenario, particao, atributo, metrica, valor, ic_inf, ic_sup, std_seeds`, separado de `notebooks/results.csv` (Bruno) para preservar o histórico anterior. O arquivo traz também linhas da validação, como diagnóstico do ajuste (no D, a validação é onde o limiar foi escolhido, então lá o ΔTPR é ~0 por construção). **Para slides e gráficos, use `results/avaliacao_teste.csv`**, que só tem o teste.