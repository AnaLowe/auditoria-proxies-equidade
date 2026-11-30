# Ficha do dataset: Adult Income

- Origem: censo dos EUA (1994), via fairlearn.datasets.fetch_adult
- Total: 48842 linhas (uma pessoa por linha)
- Y: renda > 50 mil dólares por ano; positivos: 23.9%
- A (protegidos): sex, race
- X: age, workclass, education-num, marital-status, occupation, relationship, capital-gain, capital-loss, hours-per-week, native-country
- No cenário A, sex e race também entram
- Removidas: fnlwgt, education
- Ausentes: categoria "desconhecido"
- Split 60/20/20, estratificado por y e sex, seed 42
- Treino 29305, validação 9768, teste 9769

## % > 50k por sexo
- Female: 10.9% (n = 16192)
- Male: 30.4% (n = 32650)

## % > 50k por raça
- Amer-Indian-Eskimo: 11.7% (n = 470)
- Asian-Pac-Islander: 26.9% (n = 1519)
- Black: 12.1% (n = 4685)
- Other: 12.3% (n = 406)
- White: 25.4% (n = 41762)

## Limitações
- Dados antigos e corte de 50 mil arbitrário
- Alguns grupos raciais têm poucos exemplos
