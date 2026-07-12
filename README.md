Aqui está a versão consolidada e atualizada do seu `README.md`. O documento foi estruturado como uma verdadeira "esteira de produção", combinando o conteúdo original com as novas seções técnicas. A linguagem foi refinada para garantir que **qualquer pessoa (desde um desenvolvedor até um avaliador de negócios)** consiga entender o fluxo, o propósito das variáveis e o que deve ser feito em seguida.

---

# Desafio Itaú Asset Quant AI 2026 — Robô Quantitativo

## O que é este projeto

Este projeto constrói um modelo de **aprendizado supervisionado** que prevê a **direção** (subida, descida ou estabilidade) de ações da B3 — não o valor futuro do preço. A previsão é usada como base para uma estratégia de investimento que será testada por *backtest* e comparada ao CDI.

**Entrega do pré-relatório: 31/07/2026** (faltam 3 semanas!)

---

## Hipótese central do robô

Indicadores técnicos calculados em múltiplos horizontes temporais, variáveis macroeconômicas (Ibovespa, câmbio, Selic) e o regime de volatilidade do mercado, combinados em um modelo supervisionado, aumentam a capacidade de prever a direção de eventos financeiros rotulados pelo método da **Tríplice Barreira** — porque o mercado não se comporta de forma homogênea ao longo do tempo, e um modelo que só olha o preço passado de um único ativo perde informação de contexto que já está disponível, mas ainda não totalmente refletida no preço.

Em resumo: a aposta não é "o preço prevê o preço", é "o contexto (macro + regime + múltiplos horizontes técnicos) ajuda a prever a direção melhor do que o preço isolado prevê".

---

## Estrutura de pastas

```
pipeline/
├── main.py              <- Orquestrador: roda o pipeline inteiro do início ao fim
├── requirements.txt      <- Lista de bibliotecas necessárias
├── Series/               <- Preços brutos baixados (1 CSV por ativo)
├── Labels/               <- Rótulos gerados pela Tríplice Barreira (1 CSV por ativo + 1 combinado)
├── processed_data/        <- Dataset final pronto para treinar o modelo (X_train, X_test, y_train, y_test)
├── src/
│   ├── data_loader.py     <- Baixa os preços das ações
│   ├── labeling.py        <- Calcula os rótulos (Tríplice Barreira)
│   ├── features.py        <- Calcula os indicadores técnicos
│   ├── macro.py           <- Baixa e junta Ibovespa, câmbio e Selic
│   ├── regime.py          <- Classifica cada dia em regime de alta/baixa volatilidade
│   ├── dataset.py         <- Monta as janelas de tempo (matriz X) e o vetor de rótulos (y)
│   └── validation.py      <- Separa treino/teste no tempo, sem vazamento de informação
└── README.md              <- Este arquivo

```

Pensa nisso como uma esteira de produção: cada módulo em `src/` faz **uma única coisa bem definida**, recebe o resultado do módulo anterior, e entrega o dado um pouco mais processado para o próximo. O `main.py` só chama essas peças na ordem certa — ele não tem lógica própria, só orquestra.

---

## O que cada arquivo faz (em termos simples)

### `main.py`

O "botão de play" do projeto. Executa, em ordem: baixar preços → gerar rótulos → baixar dados macro → calcular *features* → juntar tudo → separar treino/teste → salvar o dataset final. Roda com `python main.py`.

### `src/data_loader.py`

Busca o histórico diário (abertura, máxima, mínima, fechamento, volume) de cada ação na B3 via Yahoo Finance e salva um CSV por ativo em `Series/`. É o dado bruto, sem nenhum processamento.

### `src/labeling.py`

Implementa a **Tríplice Barreira** (López de Prado): para cada dia relevante, desenha três limites ao redor do preço:

* **Barreira superior → rótulo `+1**` (o preço subiu o suficiente: "compra teria dado certo")
* **Barreira inferior → rótulo `-1**` (o preço caiu o suficiente: "compra teria dado errado")
* **Barreira de tempo (meio) → rótulo `0**` (nenhuma das duas foi tocada dentro do prazo: "estabilidade")

O rótulo indica qual dessas três barreiras o preço tocou primeiro. Isso substitui uma decisão arbitrária de "isso foi alta ou baixa?" por um critério objetivo e testável — é o $y$ (alvo/saída) do nosso modelo supervisionado.

### `src/features.py`

Calcula dezenas de *features* técnicas a partir do preço bruto em **múltiplos horizontes temporais** (curto, médio e longo prazo). Todas as *features* são normalizadas ou transformadas em razões/variações para evitar o uso de preços absolutos, permitindo a comparação direta entre diferentes ativos.

As variáveis geradas são organizadas por categorias:

1. **Retornos e comportamento do preço:**
* `Log_Return`: Retorno logarítmico diário do ativo.
* `HL_Spread`: Amplitude (distância) entre a máxima (*High*) e a mínima (*Low*) do dia.
* `CO_Return`: Retorno medido do fechamento (*Close*) de um dia para a abertura (*Open*) do dia seguinte.


2. **Volatilidade:**
* `Rolling_Vol`, `Rolling_Vol_60`, `Rolling_Vol_120`: Desvio padrão móvel dos retornos (volatilidade histórica) calculado em janelas de 14, 60 e 120 dias.
* `Close_to_Vol`, `Close_to_Vol_60`, `Close_to_Vol_120`: Razão entre o preço de fechamento e a volatilidade móvel da respectiva janela.
* *Significado:* Representam a volatilidade e o retorno ajustado ao risco em horizontes distintos, ajudando o modelo a entender o nível de estresse do mercado.


3. **Momentum:**
* **RSI (`RSI_14`, `RSI_50`, `RSI_100`):** Índice de Força Relativa que mede a força e a velocidade dos movimentos de preço no curto, médio e longo prazo.
* **MACD (`MACD`, `MACD_Signal`, `MACD_Hist`):** Diferença entre médias móveis exponenciais e seu histograma, capturando acelerações de preço.
* **ROC (`ROC_10`, `ROC_30`, `ROC_60`):** Taxa de variação percentual do preço atual em relação a períodos anteriores.
* **Estocástico (`Stoch_K`, `Stoch_D`):** Oscilador que compara o preço de fechamento atual com a variação de preço ao longo de um período.


4. **Tendência:**
* `EMA20_50_Diff` e `EMA50_200_Diff`: Diferença entre médias móveis exponenciais, rastreando cruzamentos e distanciamentos de tendências.
* `Close_to_EMA20`, `Close_to_EMA100`, `Close_to_EMA200`: Distância percentual do preço atual em relação às suas médias móveis.
* `ADX_14`, `ADX_50`: Índice de Movimento Direcional Médio, usado para mensurar a força e a intensidade de uma tendência, independentemente se ela é de alta ou de baixa.


5. **Volatilidade baseada em amplitude:**
* **ATR (`ATR_Pct`, `ATR50_Pct`, `ATR100_Pct`):** Média de Amplitude Verdadeira calculada de forma percentual para diferentes horizontes.
* **Bandas de Bollinger (`BB_Width`, `BB_Position`, `BB50_Width`, `BB50_Position`):** Largura das bandas (medindo expansão/contração de volatilidade) e a posição exata do preço atual dentro delas.


6. **Volume:**
* **OBV (`OBV_ROC`, `OBV_ROC_30`, `OBV_ROC_60`):** Taxa de variação do *On-Balance Volume*, associando o fluxo financeiro negociado à direção do preço.
* **Volume Relativo (`Relative_Volume`, `Relative_Volume_60`):** Volume financeiro atual comparado à sua média histórica de curto e médio prazo.
* *Significado:* Representam fluxo de negociação e a presença de volumes anormais (entrada de grandes participantes).



### `src/macro.py`

Busca e integra variáveis de contexto macroeconômico global ao modelo. Um ativo individual não se movimenta de forma isolada; as condições gerais da economia alteram dinamicamente o comportamento dos preços.

* `Ibov_Return`: Retorno diário do Ibovespa, capturando o comportamento geral e o sentimento do mercado de ações brasileiro.
* `USD_Return`: Variação diária do dólar contra o real, capturando impactos cambiais e aversão ao risco global.
* `Selic_Diff`: Mudanças diárias na taxa Selic básica, capturando flutuações no ambiente de juros e custo de oportunidade.

*Aviso de Causalidade:* O processo de fusão (*merge*) destes dados garante estrita causalidade temporal. Cada dia histórico só utiliza informações macroeconômicas disponíveis até aquele exato momento, eliminando qualquer risco de *look-ahead bias* (vazamento do futuro).

### `src/regime.py`

Classifica cada dia como "regime de alta volatilidade" ou "regime de baixa volatilidade", comparando a volatilidade atual contra o histórico daquele mesmo ativo até aquele ponto no tempo. Isso dá ao modelo uma pista de *contexto* — a mesma *feature* técnica pode significar coisas diferentes em regimes diferentes.

### `src/dataset.py`

Pega tudo (*features* + macro + regime + rótulo) e monta "janelas" de dias — o modelo olha um período de histórico de cada indicador para prever a direção do próximo evento. É aqui que a tabela vira o formato 3D (`amostras × dias × indicadores`) que os modelos sequenciais (LSTM, Transformer) esperam como entrada — essa é a **matriz X**.

### `src/validation.py`

A parte mais crítica do projeto: separa treino e teste **no tempo** (nunca aleatoriamente), utilizando a técnica de **purge + embargo** (Marcos López de Prado, *Advances in Financial Machine Learning*, Cap. 7). Como o rótulo de um dia "olha para a frente" até algumas semanas para verificar se o preço tocou as barreiras, um evento de treino poderia conter informações que transbordam para o período de teste. O *purge* remove os dados de treinamento que se sobrepõem ao teste, e o *embargo* impede que dados imediatamente posteriores ao treino influenciem o modelo. Essa é a garantia de que **não existe look-ahead bias** em nenhuma etapa.

---

## Como utilizar os dados gerados

A esteira de processamento de dados do projeto segue um fluxo lógico de dependências:

```
  Series/ (Preços Brutos de Entrada)
     ↓
  Labels/ (Alvo 'y' gerado pela Tríplice Barreira)
     ↓
  src/features.py (Cálculo de Indicadores Técnicos)
     ↓
  src/macro.py (Injeção de Contexto Macroeconômico)
     ↓
  src/regime.py (Classificação de Volatilidade)
     ↓
processed_data/ (Matrizes Finais: X_train, X_test, y_train, y_test)

```

1. **Entrada Bruta (`Series/`):** Contém os arquivos originais com os preços históricos das ações.
2. **Rótulos de Destino (`Labels/`):** Contém o resultado da Tríplice Barreira, representando o **alvo ($y$)** do modelo (`+1` para alta, `0` para estabilidade e `-1` para queda).
3. **Variáveis Explicativas ($X$):** O resultado combinado dos scripts `features.py`, `macro.py` e `regime.py` forma o conjunto de dados preditivos.
4. **Dataset Final (`processed_data/`):** Concentra as matrizes fatiadas prontas para uso imediato pelo algoritmo (`X_train`, `X_test`, `y_train`, `y_test`).

A partir do momento em que os arquivos estão salvos na pasta `processed_data/`, a etapa de engenharia e preparação de dados está concluída. O foco do projeto passa a ser a análise estatística, escolha do modelo, treinamento e execução do *backtest*.

---

## Linha de trabalho (do que já foi feito ao que falta)

| Etapa | Status | Onde está |
| --- | --- | --- |
| 1. Baixar 10 ativos, extrair preços, salvar em `Series/` | ✅ Feito | `data_loader.py` |
| 2. Rotular com Tríplice Barreira (definir limiar/altura/largura) | ✅ Feito | `labeling.py` |
| 3. Análise Estatística (EDA e ACF) | 🔲 A fazer | Novo módulo / Notebook |
| 4. Decidir arquitetura (LSTM ou Transformer) | 🔲 A fazer | Definição pós-ACF |
| 5. Estruturação e backtesting (treino/validação/teste vs. CDI) | 🔲 A fazer | Próxima etapa |

---

## Próximos passos técnicos

Antes de inicializar o treinamento de modelos profundos de *Machine Learning*, o fluxo metodológico correto exige realizar duas análises analíticas essenciais. Elas servem para garantir a viabilidade estatística do projeto e definir o modelo de forma matemática (e não por intuição).

### Análise Exploratória dos Dados (EDA)

**Objetivo:** Entender se as matrizes geradas possuem sinal preditivo e qualidade técnica antes de alimentar modelos complexos.

1. **Distribuição dos Rótulos (*Labels*):** Analisar detalhadamente a contagem de amostras classificadas em `-1`, `0` e `+1`. Esta etapa identifica a presença de desbalanceamento de classes. Se uma classe for excessivamente majoritária, o modelo pode "aprender" que basta prever sempre a classe mais frequente para obter uma acurácia alta, invalidando a utilidade do robô.
2. **Correlação entre Features e Labels:** Avaliar matematicamente se indicadores como o RSI, a volatilidade móvel ou o retorno do Ibovespa possuem relação com a direção futura dos preços gerada pelas barreiras. Embora correlação não implique causalidade, este passo ajuda a compreender quais variáveis carregam os sinais preditivos mais fortes.

### Autocorrelação (ACF) e Escolha do Modelo

**Objetivo:** Verificar a existência e a extensão da dependência temporal nos dados. A análise responde de forma direta: *"O comportamento passado do ativo contém informação relevante para prever a sua direção futura?"*

A Função de Autocorrelação (ACF) mede o nível de relação de uma série temporal com seus próprios valores passados (*lags*):

* **Lag 1:** Influência do dia anterior imediato.
* **Lag 5:** Janela de uma semana de negociação.
* **Lag 20:** Janela de aproximadamente um mês.
* **Lag 60:** Janela de aproximadamente um trimestre.

A ACF será aplicada principalmente sobre os **retornos dos ativos** e sobre os **rótulos (*labels*)** da Tríplice Barreira. O comportamento observado ditará a escolha da arquitetura:

* **Se a autocorrelação estiver concentrada em lags curtos e decair rapidamente:** Significa que o passado recente domina o comportamento. Arquiteturas com foco em memória local e sequencial de curto alcance, como as **LSTMs**, tendem a ser mais eficientes e apresentam menor custo computacional.
* **Se existirem dependências estatísticas relevantes em lags longos:** Significa que eventos antigos (ex: uma grande variação ocorrida há 30 dias) ainda influenciam o comportamento atual de forma não-linear. Nesse caso, modelos baseados em mecanismos de atenção, como **Transformers**, possuem maior capacidade de capturar relações de longo alcance, embora exijam maior cuidado contra o *overfitting*.

### Estruturação e Backtesting

Sequência definida com base nos critérios do edital:

1. **Treinar:** Ajustar o modelo com dados históricos do ano de **2024**.
2. **Validar:** Ajustar hiperparâmetros e monitorar a performance com dados de **2025**.
3. **Testar:** Executar o *backtest* final simulando operações reais no ano de **2026**, medindo o retorno acumulado da estratégia contra o **CDI** (benchmark livre de risco do mercado nacional).

*Nota sobre a validação:* O corte temporal por ano calendário respeitará rigidamente o script `validation.py`. Aplicaremos as travas de *purge* e *embargo* nas fronteiras entre os anos (dezembro de 2024 para janeiro de 2025). Como a barreira olha semanas à frente, um evento iniciado no final de 2024 pode se resolver em 2025; o tratamento rigoroso dessa transição impede o vazamento de dados de validação para o treinamento.

---

## Sobre o uso de IA Generativa no projeto (exigência do edital)

O edital exige que a equipe descreva, de forma objetiva, em que etapa a IA foi usada e qual foi sua contribuição prática. Neste projeto, até aqui, o uso de IA Generativa (Claude) contribuiu em:

* **Apoio na codificação:** Reestruturação do notebook original (código monolítico) em módulos `src/` organizados por responsabilidade única.
* **Identificação e correção de bugs metodológicos:** Detecção de um erro de indexação que faria o rótulo do modelo ser preenchido incorretamente, e de um split treino/teste que não respeitava a ordem cronológica corretamente entre ativos.
* **Mitigação de vieses de validação:** Implementação de *purge* + *embargo* (AFML, cap. 7) para eliminar *look-ahead bias* entre treino e teste — um requisito explícito do critério "Backtest (rigor e mitigação de vieses)" do edital.
* **Estruturação e revisão de conteúdo:** Organização deste README e da documentação do pipeline para comunicação clara e padronizada com o time e avaliadores.
