# Desafio Itaú Asset Quant AI 2026 — Robô Quantitativo

## O que é este projeto

Este projeto constrói um modelo de **aprendizado supervisionado** que prevê a
**direção** (subida, descida ou estabilidade) de ações da B3 — não o valor
futuro do preço. A previsão é usada como base para uma estratégia de
investimento que será testada por backtest e comparada ao CDI.

**Entrega do pré-relatório: 31/07/2026** (faltam 3 semanas!)

---

## Hipótese central do robô

Indicadores técnicos calculados em múltiplos horizontes temporais, variáveis
macroeconômicas (Ibovespa, câmbio, Selic) e o regime de volatilidade do
mercado, combinados em um modelo supervisionado, aumentam a capacidade de
prever a direção de eventos financeiros rotulados pelo método da **Tríplice
Barreira** — porque o mercado não se comporta de forma homogênea ao longo do
tempo, e um modelo que só olha o preço passado de um único ativo perde
informação de contexto que já está disponível, mas ainda não totalmente
refletida no preço.

Em resumo: a aposta não é "o preço prevê o preço", é "o contexto (macro +
regime + múltiplos horizontes técnicos) ajuda a prever a direção melhor do
que o preço isolado prevê".

---

## Estrutura de pastas

```
pipeline/
├── main.py              <- orquestrador: roda o pipeline inteiro do início ao fim
├── requirements.txt      <- lista de bibliotecas necessárias
├── Series/               <- preços brutos baixados (1 CSV por ativo)
├── Labels/                <- rótulos gerados pela Tríplice Barreira (1 CSV por ativo + 1 combinado)
├── processed_data/        <- dataset final pronto para treinar o modelo (X_train, X_test, y_train, y_test)
├── src/
│   ├── data_loader.py     <- baixa os preços das ações
│   ├── labeling.py        <- calcula os rótulos (Tríplice Barreira)
│   ├── features.py        <- calcula os indicadores técnicos
│   ├── macro.py           <- baixa e junta Ibovespa, câmbio e Selic
│   ├── regime.py          <- classifica cada dia em regime de alta/baixa volatilidade
│   ├── dataset.py         <- monta as janelas de tempo (matriz X) e o vetor de rótulos (y)
│   └── validation.py      <- separa treino/teste no tempo, sem vazamento de informação
└── README.md              <- este arquivo
```

Pensa nisso como uma esteira de produção: cada módulo em `src/` faz **uma
única coisa bem definida**, recebe o resultado do módulo anterior, e entrega
um pouco mais processado para o próximo. O `main.py` só chama essas peças na
ordem certa — ele não tem lógica própria, só orquestra.

---

## O que cada arquivo faz (em termos simples)

### `main.py`
O "botão de play" do projeto. Executa, em ordem: baixar preços → gerar
rótulos → baixar dados macro → calcular features → juntar tudo → separar
treino/teste → salvar o dataset final. Roda com `python main.py`.

### `src/data_loader.py`
Busca o histórico diário (abertura, máxima, mínima, fechamento, volume) de
cada ação na B3 via Yahoo Finance e salva um CSV por ativo em `Series/`. É o
dado bruto, sem nenhum processamento.

### `src/labeling.py`
Implementa a **Tríplice Barreira** (López de Prado): para cada dia
relevante, desenha três limites ao redor do preço —

- **Barreira superior → rótulo `+1`** (o preço subiu o suficiente: "compra
  teria dado certo")
- **Barreira inferior → rótulo `-1`** (o preço caiu o suficiente: "compra
  teria dado errado")
- **Barreira de tempo (meio) → rótulo `0`** (nenhuma das duas foi tocada
  dentro do prazo: "estabilidade")

O rótulo é qual dessas três barreiras o preço tocou primeiro. Isso substitui
uma decisão arbitrária de "isso foi alta ou baixa?" por um critério objetivo
e testável — é o `y` (saída) do nosso modelo supervisionado.

### `src/features.py`
Calcula ~20 indicadores técnicos (RSI, MACD, EMA, ATR, Bandas de Bollinger,
Estocástico, OBV, Volume relativo, etc.) a partir do preço bruto — em
**múltiplos horizontes temporais** (curto e médio prazo), que é justamente o
que a hipótese central do robô propõe explorar. Todos os indicadores foram
colocados em escala relativa (percentuais, razões), nunca em preço absoluto,
para o modelo não "quebrar" quando o preço da ação varia muito ao longo dos
anos.

### `src/macro.py`
Busca Ibovespa, câmbio (USD/BRL) e Selic, e junta com os dados de cada ativo
pela data — garantindo que cada dia só "veja" o dado macro mais recente
disponível até aquele momento, nunca um valor do futuro.

### `src/regime.py`
Classifica cada dia como "regime de alta volatilidade" ou "regime de baixa
volatilidade", comparando a volatilidade atual contra o histórico daquele
mesmo ativo até aquele ponto no tempo. Isso dá ao modelo uma pista de
*contexto* — a mesma feature técnica pode significar coisas diferentes em
regimes diferentes.

### `src/dataset.py`
Pega tudo (features + macro + regime + rótulo) e monta "janelas" de dias —
o modelo olha um período de histórico de cada indicador para prever a
direção do próximo evento. É aqui que a tabela vira o formato 3D
(`amostras × dias × indicadores`) que os modelos sequenciais (LSTM,
Transformer) esperam como entrada — essa é a **matriz X**.

### `src/validation.py`
A parte mais crítica do projeto: separa treino e teste **no tempo** (nunca
aleatoriamente), com **purge + embargo**. Isso existe porque o rótulo de um
dia "olha para a frente" até algumas semanas — sem esse cuidado, um evento de
treino poderia vazar informação do período de teste, inflando artificialmente
a performance do modelo de um jeito que não se sustentaria com dinheiro real.
Essa é a garantia de que **não existe look-ahead bias** em nenhuma etapa.

---

## Linha de trabalho (do que já foi feito ao que falta)

| Etapa | Status | Onde está |
|---|---|---|
| 1. Baixar 10 ativos, extrair preços, salvar em `Series/` | ✅ Feito | `data_loader.py` |
| 2. Rotular com Tríplice Barreira (definir limiar/altura/largura) | ✅ Feito | `labeling.py` |
| 3. Calcular autocorrelação → decidir LSTM ou Transformer | 🔲 A fazer | novo módulo |
| 4. Estruturação e backtesting (treino/validação/teste vs. CDI) | 🔲 A fazer | próxima etapa |

---

## Próximos passos técnicos

### Passo 3 — Autocorrelação (decidir entre LSTM e Transformer)

A ata propõe calcular a **autocorrelação** dos retornos (ou dos rótulos) de
cada ativo antes de escolher a arquitetura. A lógica por trás disso:

- **Se a autocorrelação é forte e decai suavemente ao longo do tempo** (o
  passado recente influencia bastante o presente, de forma gradual): uma
  **LSTM** tende a captar bem essa dependência sequencial "local", com custo
  computacional menor.
- **Se a autocorrelação é fraca no curto prazo mas existem dependências mais
  distantes/não-lineares** (ex: um evento de 20 dias atrás ainda importa tanto
  quanto um de 3 dias atrás): um **Transformer** (com mecanismo de atenção)
  tende a captar melhor essas relações de longo alcance, ao custo de precisar
  de mais dados para não overfitar.

Dado que o projeto já trabalha em **frequência baixa/média** (diária, não
intraday) e o dataset tem ordem de ~10 mil amostras (não é um volume gigante
para deep learning), a expectativa razoável é que a autocorrelação de curto
prazo domine — o que favoreceria LSTM como ponto de partida mais seguro,
com Transformer como comparação caso a autocorrelação mostre padrões mais
longos ou não-lineares. Mas essa é uma decisão que deve ser **baseada no
resultado do teste de autocorrelação nos seus dados**, não definida a priori.

### Passo 4 — Estruturação e Backtesting

Sequência definida na ata:
1. **Treinar** o modelo com dados de 2024
2. **Validar** com dados de 2025
3. **Testar** com dados de 2026, comparando o retorno da estratégia contra o
   **CDI** (benchmark de referência do mercado brasileiro)

Isso é compatível com o `validation.py` que já existe — a diferença é que,
em vez de um split percentual (80/20), o corte agora será por ano
calendário, o que também precisa de purge/embargo na fronteira entre os
períodos, pela mesma razão de sempre: o rótulo da Tríplice Barreira olha
para a frente, então um evento de dezembro/2024 pode se resolver já em
janeiro/2025, e isso precisa ser tratado explicitamente para não vazar
informação de 2025 (validação) para dentro do treino de 2024.

---

## Sobre o uso de IA Generativa no projeto (exigência do edital)

O edital exige que a equipe descreva, de forma objetiva, em que etapa a IA
foi usada e qual foi sua contribuição prática. Neste projeto, até aqui, o
uso de IA Generativa (Claude) contribuiu em:

- **Apoio na codificação**: reestruturação do notebook original (código
  monolítico) em módulos `src/` organizados por responsabilidade.
- **Identificação e correção de bugs metodológicos**: detecção de um erro de
  indexação que faria o rótulo do modelo ser preenchido incorretamente, e de
  um split treino/teste que não respeitava a ordem cronológica corretamente
  entre ativos.
- **Mitigação de vieses de validação**: implementação de purge + embargo
  (AFML, cap. 7) para eliminar look-ahead bias entre treino e teste — um
  requisito explícito do critério "Backtest (rigor e mitigação de vieses)"
  do edital.
- **Estruturação e revisão de conteúdo**: organização deste README e da
  documentação do pipeline para comunicação com o time.
