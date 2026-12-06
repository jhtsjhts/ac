# Objetivo (b) — Previsão das equipas que vão mudar de treinador

## 1. Definição do problema

O objetivo é prever, na véspera do primeiro jogo de uma época, o conjunto de equipas que vão mudar de treinador. Nessa data, o treinador que inicia a época já é conhecido, porque as contratações de verão já aconteceram. A mudança que ainda é incerta é, por isso, a que acontece **durante a época**.

Definimos o alvo, para cada equipa e época, a partir da tabela `Coaches`:

> **Há mudança (1)** se nenhum dos treinadores que iniciaram a época (primeiro *stint*) é treinador no fim da época (último *stint*); caso contrário, **não há mudança (0)**.

Os treinadores são tratados como conjuntos, o que resolve dois casos especiais:

- **co-treinadores** que partilham o mesmo *stint* contam como um único conjunto;
- **interinos que devolvem o lugar** não contam como mudança. Por exemplo, em Ottawa 2001/02 a sequência Martin → Neilson (2 jogos) → Martin não é uma mudança, porque quem começou a época também a terminou.

Os *stints* com zero jogos são ignorados.

Na NHL, entre 1967 e 2009, **20,3 %** das equipas mudaram de treinador durante a época (190 de 938). A taxa varia muito de época para época, entre 8 % e 44 % (Figura 1). O problema é, portanto, **desequilibrado** (cerca de 1 positivo para 4 negativos) e tem **muito ruído**: um despedimento depende de fatores que não constam dos dados, como decisões da direção, lesões ou o arranque da própria época.

> **Figura 1** — Proporção de equipas que mudaram de treinador durante a época, por época (1967–2009). Ficheiro: `plots/coach_change/in_season/known/change_rate_by_season.png`

## 2. Dados e variáveis

### 2.1 Tabelas utilizadas

| Tabela | Utilização |
|---|---|
| `Teams` | Resultados das épocas anteriores (pontos, golos, playoffs, divisão) |
| `Coaches` | Definição do alvo; treinador que inicia a época; carreira de cada treinador |
| `TeamSplits` | Forma da equipa no fim da época anterior (fevereiro a abril) |
| `SeriesPost` | Séries de playoff ganhas na época anterior |
| `AwardsCoaches` | Prémios do treinador em épocas anteriores |
| `Master` | Indicação de que o treinador foi jogador antes da época |

Usamos apenas a NHL. Os exemplos de treino começam em **1967**, o início da era de expansão; antes disso a liga tinha só seis equipas. As épocas anteriores continuam a ser usadas para calcular o histórico, por exemplo a carreira de um treinador. A época 2004/05 não existe (*lockout*), por isso trabalhamos sempre com a "última época disponível" e não com "ano − 1".

### 2.2 Variáveis de pré-época

Cada linha (equipa, época *t*) só usa informação disponível na véspera do primeiro jogo de *t*:

- os resultados das épocas anteriores a *t*;
- a **identidade** do treinador que inicia *t*.

Não usamos nada dos jogos da época *t*. As estatísticas da equipa são calculadas **relativamente à liga** (z-score ou percentil dentro da época), para serem comparáveis entre eras com calendários e médias de golos diferentes. No total há **33 variáveis**, em três grupos.

| Grupo | N.º | Variáveis |
|---|---|---|
| **Equipa** (épocas anteriores) | 17 | % de pontos, % de vitórias, golos marcados, sofridos e diferença por jogo (absolutos e em z-score), posição na liga e na divisão, presença e séries ganhas nos playoffs, forma no fim da época, variação de rendimento entre as duas últimas épocas, média das últimas três épocas, épocas seguidas sem playoffs, n.º de épocas da franquia |
| **Organização** | 5 | Mudança a meio da época anterior, n.º de mudanças nas últimas 3 e 5 épocas, n.º de treinadores diferentes nas últimas 5 épocas, treinador novo contratado no verão |
| **Treinador que inicia a época** | 11 | Épocas seguidas na equipa, interino promovido a efetivo, épocas e jogos na carreira, % de pontos e % de vitórias em playoffs na carreira, n.º de equipas treinadas, n.º e taxa de despedimentos anteriores a meio da época, prémios, ex-jogador |

Duas variáveis da liga (taxa de mudanças nas cinco épocas anteriores e número de equipas) foram testadas e retiradas, porque não melhoravam a lista prevista (secção 5.5).

### 2.3 Análise exploratória

Os dados mostram relações claras com o alvo antes de qualquer modelo (Figura 2):

- **Rendimento da época anterior.** Nos dois quintis mais fracos de pontos, a taxa de mudança é de 26 %. Nos três restantes fica entre 15 % e 17 %.
- **Registo de carreira do treinador.** No quintil mais baixo, 31 % dos treinadores são substituídos durante a época. No quintil mais alto, só 12 %. É a relação mais forte de uma única variável.
- **Contratação de verão.** Um treinador contratado no verão é substituído menos vezes (17 % contra 21 %), o que sugere um "período de graça".
- **Antiguidade na equipa.** A relação não é linear:

| Épocas do treinador na equipa | 0 | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|---|
| Taxa de mudança | 16,8 % | 18,4 % | 25,9 % | 28,5 % | 12,2 % |

O risco aumenta quando acaba o período de graça (2–4 épocas) e desce nos treinadores já consolidados. Um modelo linear não consegue representar esta forma; os modelos baseados em árvores conseguem.

> **Figura 2** — Taxa de mudança por quintil de pontos na época anterior, por quintil do registo de carreira do treinador e consoante o treinador foi contratado no verão. Ficheiro: `plots/coach_change/in_season/known/change_rate_by_feature.png`

## 3. Modelos

Comparámos quatro classificadores de famílias diferentes. Todos usam `class_weight="balanced"` para compensar o desequilíbrio das classes.

| Modelo | Tipo | Hiperparâmetros afinados |
|---|---|---|
| Regressão Logística | Linear (L2) | `C` ∈ {0,003; 0,01; 0,03; 0,1; 0,3; 1} |
| Random Forest | *Bagging* de árvores (300 árvores) | `max_depth` ∈ {3, 6, sem limite}, `min_samples_leaf` ∈ {5, 20} |
| Gradient Boosting (`HistGradientBoosting`) | *Boosting* de árvores | `learning_rate` ∈ {0,03; 0,1}, `max_depth` ∈ {2, 3}, `max_iter` ∈ {100, 250} |
| SVM (kernel RBF) | Margem máxima, não linear | `C` ∈ {0,1; 0,3; 1; 3}, `gamma` ∈ {scale; 0,01} |

O pré-processamento é ajustado **apenas nos dados de treino** de cada divisão temporal:

- os valores em falta são preenchidos com a mediana e é acrescentado um indicador de falta. Um treinador estreante, por exemplo, não tem registo de carreira, e essa falta é informativa;
- a Regressão Logística e a SVM recebem também padronização das variáveis.

Usamos ainda duas **baselines** sem treino:

- **"Ninguém muda"**: lista vazia. Teria 83 % de *accuracy*, o que mostra que a *accuracy* não serve para este problema.
- **"Piores equipas"**: as *k* equipas com menos pontos na época anterior. Corresponde à heurística "despede-se quem perde".

## 4. Metodologia de avaliação

### 4.1 Validação temporal (*walk-forward*)

Os dados são temporais, por isso uma divisão aleatória entre treino e teste usaria informação do futuro. Avaliámos os modelos época a época, reproduzindo a situação real de previsão. Para cada época de validação *T* entre 1990 e 2009 (19 épocas):

1. O treino usa as épocas de 1967 a *T* − 1.
2. Os hiperparâmetros são escolhidos numa **validação interna também temporal**. Cada uma das 5 últimas épocas de treino é prevista por um modelo treinado nas épocas anteriores a ela, e escolhe-se a combinação com maior *Average Precision*.
3. Nessas mesmas previsões internas aprendem-se os limiares de decisão e uma **calibração de Platt** das probabilidades (secção 4.3).
4. O modelo é reajustado com todas as épocas até *T* − 1 e prevê a época *T*.

A época *T* não é usada em nenhuma decisão anterior à sua previsão. No total obtêm-se **522 previsões fora da amostra**, com **89 mudanças** (taxa de 17,0 %).

### 4.2 Métricas

| Métrica | O que mede |
|---|---|
| **Average Precision (AP)** | Qualidade da ordenação das equipas por risco. O valor aleatório é igual à taxa de mudanças (0,17) |
| ROC AUC | Probabilidade de uma equipa que muda receber mais risco do que uma que não muda (0,5 = aleatório) |
| Brier | Erro das probabilidades (calibração). Prever sempre a taxa média dá ≈ 0,141 |
| Precisão, recall e **F1** | Qualidade da **lista** de equipas, que é o que o objetivo pede |

### 4.3 Da probabilidade à lista de equipas

Com `class_weight="balanced"`, o risco bruto dos modelos fica inflacionado. Por isso, em cada divisão temporal, ajusta-se nas previsões da validação interna uma **calibração de Platt**: probabilidade = sigmoide(*a* · logit(risco) + *b*). A transformação é monótona e não altera a ordem das equipas; apenas torna os valores interpretáveis como probabilidades.

O risco de cada equipa é convertido numa lista por uma de cinco regras:

| Regra | Definição |
|---|---|
| `top_k` | As *k* equipas de maior risco, com *k* = taxa de mudanças das últimas 10 épocas × n.º de equipas (4 a 6 por época) |
| `threshold_f1` | Risco ≥ limiar que maximizou o F1 na validação interna |
| `threshold_f05` | Risco ≥ limiar que maximizou o F0,5 (mais peso à precisão) na validação interna |
| `p50` | Risco bruto ≥ 0,50 |
| `expected_count` | As *n* equipas de maior risco, com *n* = soma das probabilidades calibradas da época (n.º de mudanças esperado pelo modelo) |

### 4.4 Análise estatística

Com tão poucas mudanças por época, é preciso verificar se as diferenças entre modelos são reais. Usámos três instrumentos:

- **Intervalos de confiança de 95 % por *bootstrap*.** Reamostram-se épocas inteiras (1000 repetições), porque as equipas da mesma época não são independentes.
- **Comparações emparelhadas por *bootstrap*.** Calcula-se a diferença entre dois modelos nas mesmas épocas reamostradas.
- **Teste de Friedman** sobre a AP por época.

A importância das variáveis foi medida por **permutação fora da amostra**: em cada época de validação baralha-se uma variável, ou um grupo inteiro, e mede-se a descida da AP. Fizemos também uma **ablação**, que repete toda a validação sem as variáveis do treinador.

Por fim, como a configuração final é a melhor de 20 pares modelo–regra, estimámos o seu desempenho sem viés de seleção com uma **seleção aninhada**: em cada época *T* a partir de 1995, o par é escolhido apenas com as épocas de validação anteriores a *T* e aplicado a *T* (secção 5.3).

## 5. Resultados na validação (1990–2009)

### 5.1 Comparação dos quatro modelos

Para comparar os modelos de forma justa, usamos a AP, que não depende de nenhuma regra, e o F1 com `top_k`, em que todos os modelos assinalam o mesmo número de equipas.

| Modelo | AP | ROC AUC | Brier bruto | Brier calibrado | F1 (`top_k`) | Acertos / alertas |
|---|---|---|---|---|---|---|
| Regressão Logística | 0,234 | 0,595 | 0,228 | 0,140 | 0,197 | 18 / 94 |
| Random Forest | 0,251 | 0,606 | 0,172 | 0,140 | 0,295 | 27 / 94 |
| **Gradient Boosting** | **0,315** | **0,631** | 0,187 | **0,137** | **0,328** | **30 / 94** |
| SVM (RBF) | 0,270 | 0,589 | 0,140 | 0,140 | 0,262 | 24 / 94 |
| Baseline "piores equipas" | 0,222 | 0,578 | – | – | 0,262 | 24 / 94 |
| Baseline "ninguém muda" | 0,170 | 0,500 | – | – | 0 | 0 / 0 |

Intervalos de confiança de 95 % para o Gradient Boosting: AP [0,222; 0,411], ROC AUC [0,541; 0,723], F1 (`top_k`) [0,223; 0,415].

**O Gradient Boosting é o melhor modelo a ordenar o risco.** A sua AP (0,315) é quase o dobro da taxa aleatória (0,17). As comparações emparelhadas mostram onde a diferença é consistente (★ = o intervalo de confiança não inclui 0):

| Diferença face ao Gradient Boosting | AP [IC 95 %] | F1 `top_k` [IC 95 %] |
|---|---|---|
| Regressão Logística | −0,080 [−0,139; −0,017] ★ | −0,132 [−0,221; −0,043] ★ |
| Random Forest | −0,061 [−0,107; −0,016] ★ | −0,035 [−0,102; 0,034] |
| SVM | −0,044 [−0,107; 0,015] | −0,067 [−0,160; 0,011] |
| Baseline "piores equipas" | −0,091 [−0,166; −0,012] ★ | −0,068 [−0,165; 0,043] |

O Gradient Boosting ordena o risco significativamente melhor do que a Regressão Logística, o Random Forest e a baseline. Contra a SVM, a diferença não é significativa.

Na **lista** (F1), a vantagem sobre a baseline não é significativa nas 19 épocas. É-o, porém, nas cinco épocas mais recentes (2005–2009): F1 de 0,491 contra 0,226, diferença de +0,264 [0,113; 0,407].

O teste de Friedman sobre a AP por época dá χ² = 8,50 e p = 0,075. Os ranks médios mantêm a mesma ordem (1 = melhor): Gradient Boosting 2,40; Random Forest 2,68; SVM 2,84; Regressão Logística 3,40; baseline 3,68. Época a época, a variância é muito grande (Figura 5). Em 1992, por exemplo, nenhum modelo acertou qualquer mudança; em 1994, todos obtiveram F1 de 0,57.

> **Figura 3** — AP, ROC AUC e F1 de cada modelo, com intervalos de confiança de 95 %. Ficheiro: `plots/coach_change/in_season/known/metrics_with_ci.png`
>
> **Figura 4** — Curvas precisão-recall agregadas. Ficheiro: `plots/coach_change/in_season/known/pr_curves.png`
>
> **Figura 5** — F1 por época de validação. Ficheiro: `plots/coach_change/in_season/known/f1_per_season.png`

### 5.2 Escolha da regra de decisão

Comparámos as cinco regras em todos os modelos. A melhor combinação por F1 agregado foi **Gradient Boosting com `p50`**:

| Gradient Boosting | Alertas | Acertos | Falsos positivos | Precisão | Recall | F1 |
|---|---|---|---|---|---|---|
| **`p50`** | 134 | 38 | 96 | 28,4 % | 42,7 % | **0,341** |
| `threshold_f1` | 181 | 45 | 136 | 24,9 % | 50,6 % | 0,333 |
| `expected_count` | 91 | 30 | 61 | 33,0 % | 33,7 % | 0,333 |
| `top_k` | 94 | 30 | 64 | 31,9 % | 33,7 % | 0,328 |
| `threshold_f05` | 38 | 13 | 25 | 34,2 % | 14,6 % | 0,205 |

As quatro primeiras regras estão praticamente empatadas. A diferença de F1 entre `p50` e `threshold_f1` é de +0,007 [−0,030; 0,048]. Escolhemos `p50` por ter o maior F1 agregado na validação. Nos outros modelos, a melhor regra foi `threshold_f1` na SVM (F1 0,302), `top_k` no Random Forest (0,295) e `p50` na Regressão Logística (0,285).

**Calibração.** Sem calibração, quando o Gradient Boosting atribui ≈ 0,65, a frequência observada de mudanças é de ≈ 0,33 (Figura 6, à esquerda). Depois da calibração de Platt, as curvas ficam próximas da diagonal (Figura 6, à direita): a probabilidade média prevista pelo Gradient Boosting é 0,173 para uma taxa real de 0,170 e o Brier desce de 0,187 para 0,137, abaixo do valor de prever sempre a taxa média (0,141). As probabilidades calibradas nunca ultrapassam ≈ 0,35, ou seja, **nenhuma equipa tem mais de um terço de probabilidade de mudar de treinador** antes de a época começar.

Por isso, o limiar 0,50 da regra `p50` deve ser lido como uma fronteira na escala bruta do modelo e **não** como "50 % de probabilidade". As regras que dependem dessa escala variam muito entre modelos (com `p50`, a SVM nunca assinala nenhuma equipa); a regra `expected_count`, que usa as probabilidades calibradas, é estável nos quatro modelos (87 a 91 alertas para 89 mudanças).

> **Figura 6** — Curvas de calibração antes e depois da calibração de Platt. Ficheiro: `plots/coach_change/in_season/known/calibration.png`
>
> **Figura 7** — F1 de cada modelo com cada regra de decisão. Ficheiro: `plots/coach_change/in_season/known/decision_rules.png`

### 5.3 Estimativa sem viés de seleção

O F1 de 0,341 é o máximo de 20 pares modelo–regra avaliados nas mesmas épocas e, por isso, é otimista. Na seleção aninhada, o par de cada época *T* (de 1995 a 2009) é escolhido só com as épocas de validação anteriores a *T*; as épocas de 1990 a 1994 servem apenas de histórico inicial.

| 1995–2009 (14 épocas, 74 mudanças) | Alertas | Acertos | Precisão | Recall | F1 [IC 95 %] |
|---|---|---|---|---|---|
| **Seleção aninhada** | 144 | 31 | 21,5 % | 41,9 % | **0,284** [0,212; 0,355] |
| Gradient Boosting + `p50`, escolhido com todas as épocas | 100 | 28 | 28,0 % | 37,8 % | 0,322 [0,221; 0,422] |
| Baseline "piores equipas" | 70 | 18 | 25,7 % | 24,3 % | 0,250 [0,163; 0,340] |

O otimismo da seleção é de cerca de 0,04 no F1 (diferença −0,037 [−0,097; 0,021]): o desempenho a esperar em épocas novas é **F1 ≈ 0,28**. A seleção aninhada supera a baseline em +0,034, mas sem significância estatística ([−0,058; 0,120]). Nas primeiras épocas, com pouco histórico, a escolha alterna entre a SVM e o Gradient Boosting; a partir de 2006 é sempre o Gradient Boosting (com `p50` em 2006, 2007 e 2009), o que coincide com a configuração final.

### 5.4 Importância das variáveis e ablação

A importância por permutação do Gradient Boosting está concentrada em dois grupos de variáveis:

| Grupo | Descida da AP ao baralhar |
|---|---|
| Equipa | 0,116 |
| Treinador | 0,105 |
| Organização | −0,006 |

As variáveis mais importantes são:

- **antiguidade do treinador na equipa**: 0,067, a relação não linear da secção 2.3;
- **% de vitórias na época anterior**: 0,043;
- **golos sofridos por jogo**: 0,031;
- **variação de pontos entre as duas últimas épocas**: 0,025;
- **prémios do treinador**: 0,013.

A Regressão Logística apoia-se sobretudo em efeitos lineares simples: contratação de verão, presença nos playoffs e % de vitórias.

> **Figura 8** — Importância por permutação das variáveis e dos grupos no Gradient Boosting. Ficheiro: `plots/coach_change/in_season/known/importance_gradient_boosting.png`

Para confirmar o papel das variáveis do treinador, repetimos toda a validação sem elas:

| Modelo | AP com todas | AP sem treinador | ROC AUC (com → sem) |
|---|---|---|---|
| Regressão Logística | 0,234 | 0,221 | 0,595 → 0,559 |
| Random Forest | 0,251 | 0,220 | 0,606 → 0,557 |
| **Gradient Boosting** | **0,315** | **0,191** | 0,631 → 0,537 |
| SVM | 0,270 | 0,208 | 0,589 → 0,561 |

Sem as variáveis do treinador, todos os modelos descem para o nível da baseline "piores equipas" (AP 0,222). **Saber quem é o treinador que inicia a época é o principal contributo da solução**: o rendimento da equipa no ano anterior, por si só, não chega.

### 5.5 Experiências de seleção

Todas as experiências desta secção foram decididas com épocas anteriores a 2010/11.

| Experiência | Resultado (1990–2009) | Decisão |
|---|---|---|
| Retirar as 2 variáveis da liga (35 → 33) | AP 0,301 → 0,315; F1 `top_k` 0,306 → 0,328 | **Adotada** |
| Acrescentar 2 variáveis do histórico do treinador no clube (35 → 37) | F1 0,306 → 0,328, mas AP 0,301 → 0,294 | Não adotada (resultado misto) |
| Calcular *k* com 5 épocas em vez de 10 | F1 0,306 → 0,322; IC da diferença [−0,016; 0,049] | Mantidas 10 épocas |
| Esconder o treinador inicial (cenário "desconhecido") | F1 0,453 → 0,264 em 2005–2009 (versão com 35 variáveis) | O treinador inicial é essencial |

As variáveis da liga tinham importância por permutação nula. A causa era serem constantes dentro de cada época, o que impede a permutação de as avaliar. Por isso, a sua remoção foi avaliada reajustando o modelo.

## 6. Avaliação na época de teste (2010/11)

O modelo final é o **Gradient Boosting com `p50`**:

- treinado com as épocas de 1967 a 2009 (938 equipas-época);
- hiperparâmetros escolhidos na validação interna de 2005 a 2009: `learning_rate = 0,1`, `max_depth = 2`, `max_iter = 100`;
- aplicado às 30 equipas da época de teste, com os treinadores iniciais fornecidos.

| Equipa | Treinador inicial | Risco bruto | Probabilidade calibrada | Mudou? |
|---|---|---|---|---|
| ATL — Atlanta Thrashers | Craig Ramsay | 0,587 | 0,336 | Não |
| **NYI — New York Islanders** | Scott Gordon | 0,579 | 0,322 | **Sim** (Jack Capuano) |
| FLO — Florida Panthers | Peter DeBoer | 0,576 | 0,318 | Não |
| AND — Anaheim Ducks | Randy Carlyle | 0,560 | 0,290 | Não |
| NAS — Nashville Predators | Barry Trotz | 0,548 | 0,271 | Não |
| TOR — Toronto Maple Leafs | Ron Wilson | 0,533 | 0,248 | Não |
| **NJD — New Jersey Devils** | John MacLean | 0,527 | 0,239 | **Sim** (Jacques Lemaire) |
| CAR — Carolina Hurricanes | Paul Maurice | 0,502 | 0,206 | Não |
| OTT — Ottawa Senators | Cory Clouston | 0,501 | 0,205 | Não |

Em 2010/11 houve **duas mudanças**, nos New York Islanders e nos New Jersey Devils. O modelo assinalou **9 equipas e acertou as duas**: 2 acertos, 7 falsos positivos e 0 mudanças falhadas, ou seja, **precisão de 22,2 %, recall de 100 % e F1 de 0,364**.

As probabilidades calibradas permitem verificar se este resultado era o esperado. Somando as probabilidades, o modelo previa ≈ 3,6 mudanças nas 30 equipas e ≈ 2,4 entre as 9 assinaladas (precisão esperada ≈ 27 %). Ocorreram 2, todas dentro da lista.

| Lista para 2010/11 | Alertas | Acertos | F1 |
|---|---|---|---|
| **Gradient Boosting, `p50`** (modelo final) | 9 | **2** | **0,364** |
| Gradient Boosting, `expected_count` (n = 4) | 4 | 1 | 0,333 |
| Gradient Boosting, `top_k` (k = 5) | 5 | 1 | 0,286 |
| Baseline "piores equipas" (k = 5: EDM, TOR, FLO, CBS, NYI) | 5 | 1 | 0,286 |
| Escolha aleatória de 9 equipas (valor esperado) | 9 | 0,6 | – |

Uma escolha aleatória de 9 equipas apanharia as duas mudanças com probabilidade de apenas 8,3 %.

Este resultado deve ser lido com cautela:

- Com só duas mudanças, a diferença entre o modelo final e o `top_k` ou a baseline é **uma única equipa**: a NJD, que ficou em 7.º lugar no risco.
- Os resultados reais de 2010/11 já eram públicos quando a configuração final foi fixada. A escolha do modelo, das variáveis e da regra seguiu apenas o F1 e a AP da validação 1990–2009; a avaliação em 2010/11 é retrospetiva.

## 7. Discussão e limitações

- **O sinal existe, mas é fraco.** Com ROC AUC ≈ 0,63, o modelo ordena melhor do que o acaso e do que a heurística das piores equipas, mas a maioria dos despedimentos depende de fatores fora dos dados: decisões da direção, lesões, conflitos internos e, sobretudo, o rendimento no início da própria época, que por definição não pode ser usado.
- **Poucas mudanças por época.** Com ≈ 5 mudanças por época, o F1 de uma época isolada é muito instável, porque uma equipa a mais ou a menos altera-o bastante. As conclusões devem apoiar-se nos resultados agregados e nos intervalos de confiança.
- **Otimismo na seleção.** O F1 de 0,341 é o melhor de 20 pares modelo–regra avaliados nas mesmas épocas. A seleção aninhada estima o desempenho real em F1 ≈ 0,28, e a vantagem no F1 sobre a baseline "piores equipas" não é estatisticamente significativa (secção 5.3).
- **Calibração com poucos dados.** A calibração é aprendida em 5 épocas (≈ 150 equipas e 25 a 35 mudanças). É fiável no agregado, mas cada probabilidade individual tem incerteza considerável.
- **Dependência do treinador inicial.** A qualidade da previsão depende de conhecer quem inicia a época. Sem essa informação, o F1 cai de forma acentuada (secção 5.5).

## 8. Conclusões

1. Os quatro modelos superam a baseline trivial. O **Gradient Boosting** é o melhor a ordenar o risco (AP 0,315, ROC AUC 0,631), significativamente melhor do que a Regressão Logística, o Random Forest e a heurística "piores equipas".
2. A lista final é formada com a regra `p50`, que teve o maior F1 na validação (0,341). As regras `top_k`, `threshold_f1` e `expected_count` obtiveram resultados equivalentes. Descontado o viés de seleção, o F1 esperado em épocas novas é ≈ 0,28.
3. Depois de calibradas, as probabilidades são realistas (Brier 0,137) e mostram o limite do problema: antes de a época começar, **nenhuma equipa tem mais de ≈ 35 % de probabilidade** de mudar de treinador.
4. O principal fator preditivo é o **perfil do treinador que inicia a época**: antiguidade no clube, historial e contratação recente. O risco é máximo na 3.ª e 4.ª épocas do treinador na equipa, uma relação não linear que favorece os modelos de árvores.
5. Na época de teste 2010/11, o modelo assinalou 9 equipas e identificou as **duas** mudanças que ocorreram (NYI e NJD), com F1 de 0,364, em linha com as ≈ 2,4 mudanças que esperava entre essas equipas.
