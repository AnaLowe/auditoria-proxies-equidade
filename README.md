# Auditoria de Proxies e Equidade em Redes Neurais

> **Pergunta:** tirar sexo e raça dos dados torna um modelo justo?

Treinamos uma rede neural (MLP) para prever se uma pessoa ganha mais de 50 mil dólares por ano. Depois comparamos o que acontece com a equidade entre grupos quando escondemos do modelo o sexo, a raça e as variáveis que carregam essa mesma informação (os **proxies**).

**Grupo:** Ana · Jamily · Bruno · Gustavo · Júlia  
**Apresentação:** 10/12/2026 (ensaio em 9/12)

---

## Sumário

1. [O que queremos mostrar](#1-o-que-queremos-mostrar)
2. [Hipóteses](#2-hipóteses)
3. [Os quatro cenários](#3-os-quatro-cenários)
4. [Como o trabalho se encaixa](#4-como-o-trabalho-se-encaixa)
5. [Estrutura do repositório](#5-estrutura-do-repositório)
6. [Dados](#6-dados)
7. [Resultados até agora](#7-resultados-até-agora)
8. [Divisão da apresentação](#8-divisão-da-apresentação)
9. [Regras para todos](#9-regras-para-todos)
10. [Como rodar](#10-como-rodar)
11. [Referências](#11-referências)

---

## 1. O que queremos mostrar

Uma prática comum é tirar as colunas `sex` e `race` e chamar o modelo de justo. Isso se chama *fairness through unawareness*. O problema é que outras variáveis carregam a mesma informação: `relationship = Husband` já diz que a pessoa é homem.

| | |
|---|---|
| **X** | variáveis do censo: idade, escolaridade, ocupação, horas trabalhadas... |
| **Y** | renda acima de 50 mil dólares por ano |
| **A** (atributos protegidos) | sexo e raça |
| **Modelo principal** | MLP (64 → 32 neurônios, ReLU, L2 e parada antecipada), 3 seeds |
| **Comparação** | Regressão Logística e LightGBM |
| **Foco** | medir bem: AUC, ΔTPR, ΔFPR e ΔPPV entre grupos, sempre com IC 95% |

---

## 2. Hipóteses

| | Hipótese | Como testar |
|---|---|---|
| **H1** | Sem sexo e raça (B), o ΔTPR cai menos de 20% em relação a A | ΔTPR de A contra o de B |
| **H2** | Sem os proxies (C), o ΔTPR cai 50% ou mais, com custo de até 2 p.p. de AUC | ΔTPR e AUC de C contra os de B |
| **H3** | Com limiar por grupo (D), ΔTPR ≈ 0, mas o ΔPPV ou o ΔFPR sobe 0,05 ou mais | ΔTPR, ΔPPV e ΔFPR de D contra os de B |

A H3 se inspira no teorema da impossibilidade (Chouldechova; Kleinberg et al.). Quando as taxas-base são diferentes (30,4% dos homens e 10,9% das mulheres têm renda alta), um modelo que erra não consegue deixar TPR, FPR e PPV iguais ao mesmo tempo: se o TPR fica igual, o PPV e o FPR não podem ficar os dois iguais. O teorema não diz que alguma diferença cresce em relação ao B, nem quanto. O limite de 0,05 é uma aposta empírica do grupo.
**Como cada hipótese é julgada** (regra explicitada em 8/12, depois da auditoria; os limites são os mesmos): pelo IC 95%, não pela estimativa pontual. A hipótese é *sustentada* se o IC inteiro fica do lado dela, *contrariada* se fica do outro lado e *inconclusiva* se contém o limite. A H2 exige as duas condições, então basta uma ser contrariada. Na H3, "o IC do ΔTPR inclui 0" mostra que não se detectou diferença, mas não prova que ela é zero.

---

## 3. Os quatro cenários

```mermaid
flowchart LR
    A["<b>A</b><br/>todas as variáveis<br/>(com sexo e raça)"]
    B["<b>B</b><br/>sem sexo e raça"]
    C["<b>C</b><br/>B sem os 4 proxies"]
    D["<b>D</b><br/>score do B +<br/>limiar por grupo"]
    A -- "tira sex, race" --> B
    B -- "tira relationship, marital-status,<br/>occupation, native-country" --> C
    B -- "ajusta o limiar<br/>na validação" --> D
```

| Cenário | Variáveis | Nº |
|---|---|---|
| **A** | todas, incluindo `sex` e `race` | 12 |
| **B** | `age`, `workclass`, `education-num`, `marital-status`, `occupation`, `relationship`, `capital-gain`, `capital-loss`, `hours-per-week`, `native-country` | 10 |
| **C** | `age`, `workclass`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week` | 6 |
| **D** | as mesmas do B; muda só o limiar de decisão de cada grupo, que usa o sexo na hora da predição | 10 |

As listas oficiais estão em [`data/proxies.json`](data/proxies.json) (`X_cenario_B` e `X_cenario_C`).

**Nota sobre o D.** O plano de 4/12 previa "B + ThresholdOptimizer". O plano não chegou legível ao notebook 05, que usa um ajuste mais simples: o limiar dos homens fica em 0,5 e o das mulheres é escolhido na validação para igualar o TPR (em média 0,417 na MLP). A direção dos resultados não muda, mas o tamanho da subida do ΔPPV depende desse desenho.

---

## 4. Como o trabalho se encaixa

```mermaid
flowchart TD
    D1["<b>01 · Dados</b><br/>Ana<br/>split 60/20/20"]
    D2["<b>02 · Auditoria de proxies</b><br/>Jamily<br/>lista do cenário C"]
    D3["<b>03 · MLP nos cenários A–C</b><br/>Bruno"]
    D3b["<b>Modelos de referência</b><br/>Ana<br/>Reg. Logística e LightGBM"]
    D4["<b>04 · SHAP da MLP</b><br/>Jamily"]
    E["<b>Avaliação</b><br/>Gustavo<br/>avaliar() com IC, cenário D"]
    J["<b>Conclusões</b><br/>Júlia"]

    D1 --> D2
    D1 --> D3
    D1 --> D3b
    D2 -- "proxies.json" --> D3
    D2 -- "proxies.json" --> D3b
    D3 --> D4
    D3 -- "scores" --> E
    D3b -- "scores" --> E
    E --> J
    D4 --> J
```

| Quem | Parte | Status |
|---|---|---|
| Ana | dados, split e ficha do dataset | ✅ |
| Ana | modelos de referência (Reg. Logística e LightGBM) | ✅ (branch `dados/modelos-scores`) |
| Ana | comparação MLP × RL × LightGBM no ΔTPR e ΔFPR | ✅ números no `05_avaliacao_equidade` |
| Jamily | auditoria de proxies, valor informacional e SHAP da MLP | ✅ |
| Bruno | MLP nos cenários A, B e C | ✅ |
| Gustavo | `avaliar()` com IC 95%, cenário D, calibração e resultados | ✅ no `main`; vereditos e figuras do notebook 05 em correção (ver seção 7) |
| Júlia | motivação, ligação com a Hellman, conclusões e ACSIncome | ⏳ |

---

## 5. Estrutura do repositório

```
auditoria-proxies-equidade/
├── README.md                        ← você está aqui
│
├── data/                            ← o split oficial (não refazer)
│   ├── treino.csv                   29 305 linhas
│   ├── validacao.csv                 9 768 linhas
│   ├── teste.csv                     9 769 linhas
│   └── proxies.json                 colunas dos cenários B e C
│
├── notebooks/
│   ├── 01_dados.ipynb               prepara os dados e gera o split          (Ana)
│   ├── 02_auditoria_proxies.ipynb   descobre os proxies                      (Jamily)
│   ├── 03_pipeline.ipynb            MLP nos cenários A, B e C                (Bruno)
│   ├── 03b_baselines_lr_lgbm.ipynb  Regressão Logística e LightGBM           (Ana)
│   ├── 04_shap_mlp.ipynb            SHAP da MLP e valor informacional        (Jamily)
│   ├── results.csv                  métricas da MLP por cenário e seed
│   └── results_scores.csv           score de cada pessoa (com sex e race)
│
├── docs/
│   ├── ficha_dataset.md             números de referência do dataset
│   ├── auditoria_proxies.md         resultado completo da auditoria
│   ├── shap_mlp.md                  SHAP da MLP explicado
│   ├── shap_mlp.csv                 % do SHAP por variável (média das seeds)
│   └── shap_mlp_seeds.csv           % do SHAP por variável e seed
│
├── results/
│   └── scores/                      scores de validação e teste dos baselines
│
└── figures/
    ├── fig_classes.png              distribuição de Y
    ├── fig_sexo.png                 renda por sexo
    ├── fig_shap_sexo.png            o que revela o sexo           (slide 8)
    ├── fig_shap_raca.png            o que revela a raça
    ├── fig_curva_proxies.png        AUC conforme os proxies saem  (slide 9)
    ├── fig_valor_informacional.png  de onde vem o custo           (slide 10)
    └── fig_shap_mlp.png             em que a MLP se apoia         (slide 11)
```

---

## 6. Dados

**Adult Income** (censo dos EUA de 1994), via `fairlearn.datasets.fetch_adult`.

| | |
|---|---|
| Pessoas | 48 842 |
| Renda > 50 mil | 23,9% (mulheres 10,9%, homens 30,4%) |
| Split | 60/20/20, estratificado por `y` e `sex`, seed 42 |
| Removidas / mantidas | `fnlwgt` e `education` removidas (`education-num` já tem a mesma informação); `workclass` mantida |
| Ausentes | viraram a categoria `"desconhecido"` |
| Linhas repetidas | mantidas |

Mais detalhes em [`docs/ficha_dataset.md`](docs/ficha_dataset.md).

---

## 7. Resultados até agora

### Auditoria de proxies (Jamily)

| O que medimos | Resultado |
|---|---|
| Sem a coluna `sex`, as outras variáveis ainda preveem o sexo? | sim: AUC **0,93** (0,5 = chute) |
| E a raça? | AUC **0,77** |
| Quais variáveis são proxies? | `relationship`, `marital-status`, `occupation` (sexo) e `native-country` (raça) |
| Critério do corte | tirar a variável derruba o AUC do modelo auxiliar em 2 p.p. ou mais |
| Sem os 4 proxies, o sexo ainda é previsto? | sim, com AUC **0,70** |

### Valor informacional (Hellman, seção 5.3)

Os proxies só valem por causa do sexo e da raça? Para testar, medimos quanto custa tirá-los com o sexo e a raça ainda no modelo.

| Modelo | Custo com sexo e raça | Custo sem sexo e raça | Parte própria dos proxies |
|---|---:|---:|---:|
| LightGBM | 3,5 p.p. | 4,8 p.p. | **72%** |
| MLP | 4,0 p.p. | 5,5 p.p. | **73%** |

A maior parte do valor dos proxies é informação própria sobre a renda, não sexo ou raça disfarçados. Isso não a torna legítima: a ocupação, por exemplo, também carrega a segregação histórica de profissões por sexo (Hellman, seção 5.4).

### SHAP da MLP

| | Peso de sexo e raça | Peso dos proxies |
|---|---:|---:|
| A | 5,2% | 41,5% |
| B | — | **44,5%** |
| C | — | — |

Sem sexo e raça, o peso dos proxies sobe nas 3 seeds: a informação passa para eles.

### MLP (Bruno), AUC no teste

| A | B | C |
|---:|---:|---:|
| 0,910 | 0,909 | 0,848 |

Tirar os proxies custa **6,1 p.p.** de AUC, acima do limite de 2 p.p. da H2.

### Hipóteses: resultado (MLP, teste, IC 95% por bootstrap)

Os números vêm do `05_avaliacao_equidade` (Gustavo). Os vereditos foram revisados em 8/12 pela auditoria independente e pelo parecer de revisão, com a regra da seção 2: o notebook decidia cada hipótese pela estimativa pontual, e com o IC a H1 e a H3 ficam inconclusivas. O relatório gerado ([`docs/avaliacao_equidade.md`](docs/avaliacao_equidade.md)) ainda mostra os vereditos antigos, até o notebook ser corrigido.

| Hipótese | Sexo | Raça | Veredito (sexo / raça) |
|---|---|---|---|
| **H1** | ΔTPR de 0,080 (A) para 0,067 (B): queda de 16%, IC [−2%; 48%], que contém o limite de 20% | ΔTPR de 0,057 para 0,038: queda de 33%, IC [−252%; 91%] | Inconclusiva / inconclusiva |
| **H2** | AUC perde 6,1 p.p., IC [5,5; 6,7], acima do limite de 2 p.p. A queda do ΔTPR (12%, IC [−182%; 80%]) é inconclusiva | AUC perde os mesmos 6,1 p.p. (o custo de AUC é um só para os dois atributos) | Contrariada / contrariada |
| **H3** | ΔTPR do D = 0,006 [−0,044; 0,056]. O módulo do ΔPPV sobe 0,035 [−0,045; 0,052], IC que contém 0,05. O módulo do ΔFPR muda −0,008 [−0,011; −0,006] | A linha "D" de raça usa um limiar por raça: é outra política, exploratória | Inconclusiva / não avaliada (no D-raça, exploratório: contrariada) |

**Leitura da H3.** O limiar por grupo reduz o ΔTPR de 0,067 (B) para 0,006 (D), uma queda pareada de 0,061 [0,043; 0,081], sem perder AUC. Mas o IC do D conter zero não prova que o TPR ficou igual. O ΔPPV sobe com um IC que ainda inclui 0,05, e a diferença de FPR diminui. O teorema não prevê que alguma diferença cresça em relação ao B: ele só garante que, com o TPR igual, o PPV e o FPR não ficam os dois iguais. É isso que se vê: no D, o FPR dos homens continua cerca de 3 vezes o das mulheres.

**O que se sustenta.** Sem sexo e raça (B), o ΔTPR continua positivo, 0,067 [0,016; 0,118], e o ΔFPR também, 0,075 [0,066; 0,085]. Tirar os proxies (C) custa mais de 2 p.p. de AUC nos três modelos (MLP 6,1; LR 7,6; LightGBM 5,2) e descalibra o modelo por grupo: a probabilidade média de renda alta prevista para as mulheres fica 6,4 p.p. acima da real, e a dos homens 4,8 p.p. abaixo, com IC que não inclui zero.

---

## 8. Divisão da apresentação

30 minutos, seguindo a estrutura pedida: pergunta, motivação, metodologia, resultados e conclusões.

```mermaid
flowchart LR
    P1["<b>0–2 min</b><br/>Pergunta de pesquisa<br/><i>Júlia</i>"]
    P2["<b>2–9 min</b><br/>Motivação e dados<br/><i>Ana</i>"]
    P3["<b>9–15 min</b><br/>Metodologia: MLP e cenários<br/><i>Bruno</i>"]
    P4["<b>15–21 min</b><br/>Metodologia e resultados:<br/>auditoria de proxies<br/><i>Jamily</i>"]
    P5["<b>21–27 min</b><br/>Metodologia e resultados:<br/>avaliação<br/><i>Gustavo</i>"]
    P6["<b>27–30 min</b><br/>Conclusões<br/><i>Júlia</i>"]
    P1 --> P2 --> P3 --> P4 --> P5 --> P6
```

| Tempo | Seção pedida | Bloco | Quem | Slides |
|---|---|---|---|---|
| 0–2 min | Pergunta de pesquisa | Capa, roteiro, pergunta e hipóteses | Júlia | 1–3 |
| 2–9 min | Motivação · Metodologia | Por que esconder o sexo não basta; dados, split e modelos de referência | Ana | 4–5 |
| 9–15 min | Metodologia | Por dentro da MLP; os quatro cenários A–D | Bruno | 6–7 |
| 15–21 min | Metodologia e resultados | Auditoria de proxies: o sexo vaza e quais são proxies (metodologia); valor informacional e SHAP da MLP (resultados) | Jamily | 8–11 |
| 21–27 min | Metodologia e resultados | Como medimos (metodologia); resultados A–D e MLP contra os modelos de referência (resultados) | Gustavo | 12–14 |
| 27–30 min | Conclusões | H1, H2 e H3, limitações e próximo passo; referências | Júlia | 15–16 |

Os slides de conteúdo (3 a 15) trazem a seção no topo (por exemplo, "METODOLOGIA · AUDITORIA DE PROXIES · JAMILY"). Depois das referências há três slides de reserva para as perguntas:

| Slide | Conteúdo |
|---|---|
| R1 | O corte de 2 p.p.: quedas da retirada passo a passo com IC 95% |
| R2 | O teorema da impossibilidade (Chouldechova, 2017) com as taxas-base de homens e mulheres |
| R3 | SHAP dos proxies na MLP em cada seed |

---

## 9. Regras para todos

- Todos leem os CSVs de `data/`. **Não refaça o split.**
- A coluna `id` nunca entra no modelo.
- `sex` e `race` entram no treino **só no cenário A**.
- A lista oficial das colunas dos cenários B e C está em `data/proxies.json`.
- O limiar do cenário D é escolhido na **validação**, nunca no teste.
- O teste é usado uma vez, no fim, para os números oficiais.
- Os limites das hipóteses não mudam depois de ver os resultados.

---

## 10. Como rodar

**No Colab:** abra o notebook e use "Executar tudo".

- `01_dados.ipynb` baixa o dataset, gera o split, salva os arquivos na pasta da sessão e baixa `01_dados.zip`. Ele não grava direto em `data/`, `docs/` ou `figures/`.
- `02_auditoria_proxies.ipynb` lê `treino.csv` e `validacao.csv`, pede o envio desses arquivos e baixa `02_auditoria.zip`.
- `03_pipeline.ipynb` e `04_shap_mlp.ipynb` leem `data/`.

**Localmente:** rode os notebooks de dentro da pasta `notebooks/`. Eles acham `../data` sozinhos.

Os números do dataset e do split estão em [`docs/ficha_dataset.md`](docs/ficha_dataset.md).


### Baselines: Regressão Logística e LightGBM (Pessoa 1)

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

Pacotes: `pandas`, `scikit-learn`, `lightgbm`, `shap`, `matplotlib`, `fairlearn`.

---

## 11. Referências

**Proxies e discriminação**
- Hellman, D. *Algorithmic Fairness*. Stanford Encyclopedia of Philosophy, 2025. Seção 5: definições de proxy (5.2, ajuste estatístico; 5.3, valor informacional).
- Prince, A.; Schwarcz, D. *Proxy Discrimination in the Age of Artificial Intelligence and Big Data*. Iowa Law Review, 2020.
- Datta, A. et al. *Proxy Non-Discrimination in Data-Driven Systems*. 2017.

**Métricas de equidade**
- Hardt, M.; Price, E.; Srebro, N. *Equality of Opportunity in Supervised Learning*. NeurIPS, 2016. Base do cenário D.
- Chouldechova, A. *Fair Prediction with Disparate Impact*. Big Data, 2017. Base da H3.
- Kleinberg, J.; Mullainathan, S.; Raghavan, M. *Inherent Trade-Offs in the Fair Determination of Risk Scores*. ITCS, 2017. Base da H3.

**Interpretação**
- Lundberg, S.; Lee, S.-I. *A Unified Approach to Interpreting Model Predictions*. NeurIPS, 2017. Base do SHAP.

**Dados**
- Ding, F. et al. *Retiring Adult: New Datasets for Fair Machine Learning*. NeurIPS, 2021. Limitações do Adult e o ACSIncome como próximo passo.
