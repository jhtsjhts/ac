# Normalization and Model Explanation

## 1. Purpose of the project

The project uses historical hockey data to answer two questions:

1. How can teams, players, goalies, and coaches be compared fairly across seasons?
2. Can recent team performance provide a useful prediction of the next season's ranking or coaching changes?

The raw data contains totals from seasons with very different schedules, league sizes, rules, and scoring environments. The normalization scripts transform those totals into comparable variables. The model then uses a small selection of the normalized team variables to create simple historical predictions.

The implementation described here is in [`normalization_scripts/`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/normalization_scripts>) and [`model.py`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/model.py>).

---

## 2. Data normalization

### 2.1 What normalization means here

In this project, normalization does not mean splitting the data into database tables under 1NF, 2NF, or 3NF. It means cleaning the CSV data and deriving rates that make historical records more comparable.

For example, comparing a team's total goals in a 22-game season with a team's total goals in an 82-game season would be misleading. Dividing by games played produces a per-game statistic that is easier to compare.

The scripts:

1. Read files from `raw_data/`.
2. Interpret empty values and common missing-value strings as missing data.
3. Convert selected columns to numeric types.
4. Calculate rates and derived statistics.
5. Write new files to `normalized_data/`.

The raw files are not modified.

### 2.2 Shared utility functions

The common functions are defined in [`normalization_scripts/common.py`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/normalization_scripts/common.py>).

#### Loading CSV files

`load_csv()` reads a CSV from the `raw_data` directory. Empty strings, spaces, `NA`, and `N/A` are converted to pandas missing values (`NaN`).

#### Numeric conversion

`convert_numeric_columns()` converts specified columns with `pandas.to_numeric()`. Invalid numeric text is converted to missing data rather than causing the whole process to fail.

#### Safe division

`safe_divide()` replaces zero denominators with missing values before dividing. Therefore, a statistic such as `wins / games` is missing when the number of games is zero instead of producing an infinite value.

#### Saving output

`save_normalized()` creates the `normalized_data` directory if necessary and writes the result as a CSV without including the pandas index.

---

## 3. Team normalization

The team script is [`normalization_scripts/normalize_teams.py`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/normalization_scripts/normalize_teams.py>). It reads `raw_data/Teams.csv` and writes `normalized_data/teams.csv`.

### 3.1 Basic team statistics

| Statistic | Formula | Interpretation |
|---|---|---|
| `points_per_game` | `Pts / G` | Average standings points obtained per game |
| `win_rate` | `W / G` | Proportion of games won |
| `goals_for_per_game` | `GF / G` | Average goals scored per game |
| `goals_against_per_game` | `GA / G` | Average goals conceded per game |
| `goal_differential` | `GF - GA` | Total goals scored minus goals conceded |
| `goal_differential_per_game` | `(GF - GA) / G` | Average scoring margin per game |

The original identifiers and totals are retained together with these derived values:

```text
year, lgID, tmID, rank, G, W, Pts, GF, GA
```

The definitions are also listed in [`normalized_glossary.md`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/normalized_glossary.md>).

### 3.2 Why these statistics are useful

- `points_per_game` adjusts points for different season lengths.
- `win_rate` adjusts wins for different numbers of games.
- `goals_for_per_game` measures offensive production.
- `goals_against_per_game` measures defensive performance.
- `goal_differential_per_game` combines offense and defense into one scoring-margin measure.

The model uses `points_per_game` and `goal_differential_per_game` because they provide a compact description of team quality.

---

## 4. Coach normalization

The coach script is [`normalization_scripts/normalize_coaches.py`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/normalization_scripts/normalize_coaches.py>). It reads `raw_data/Coaches.csv` and writes `normalized_data/coaches.csv`.

It converts the season, stint, game, win, loss, tie, and postseason columns to numeric values and calculates:

| Statistic | Formula | Interpretation |
|---|---|---|
| `win_rate` | `w / g` | Regular-season wins per game coached |
| `postseason_win_rate` | `postw / postg` | Postseason wins per postseason game coached |

The coach output also retains:

```text
coachID, year, tmID, lgID, stint, g, w, postg, postw
```

The coach statistics are not used to calculate the team ranking in the current model. They are used to identify whether the coach changed between two seasons.

---

## 5. Historical context

The current model in `ac/model.py` uses the simpler normalized files from `ac/`. The more extensive historical-context functions are implemented in the separate [`ac_2/normalization_scripts/`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac_2/normalization_scripts>) version.

That newer pipeline adds:

- Era labels such as `early_league`, `expansion`, `dead_puck`, and `post_lockout`
- Indicators for ties, overtime losses, and shootouts
- The expected number of NHL games in each season
- The number of teams qualifying for the playoffs
- Within-season and within-league z-scores
- Normalized player and goalie statistics

These features are useful because the league changed substantially over time. For example, schedules ranged from fewer than 20 games to 82 games, and the number of playoff teams also changed. The historical mappings are documented in [`changes.md`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/changes.md>).

---

## 6. What the model does

The implementation is a **simple baseline comparison and historical backtest**, not a fitted machine-learning model. It does not train a regression, classification, or neural-network model.

The model is implemented in [`model.py`](</home/koikoikoikoi/Documents/uni/meic/1ºs/ac/ac/model.py>).

It evaluates each target season using only seasons that occurred before it. This avoids using future information when constructing a prediction.

### 6.1 Input data

`load_data()` loads:

```text
normalized_data/teams.csv
normalized_data/coaches.csv
```

The default league is `NHL`, although another league can be selected with `--league`.

### 6.2 Historical window

For a target season, `available_history()` selects up to the three most recent seasons before that target year.

For example, if the target season is 2009 and the available previous seasons are 2008, 2007, and 2006, the history is ordered as:

```text
[2008, 2007, 2006]
```

The intended weights are:

```text
most recent season: 0.6
second most recent: 0.3
third most recent: 0.1
```

If a team is missing one of those seasons, the available weights are renormalized so that they still sum to one.

### 6.3 Actual and baseline rankings

`season_rank()` creates a consistent ranking by sorting teams in this order:

1. `Pts`, descending
2. `GF - GA`, descending
3. `GF`, descending

The resulting sequential positions are assigned as ranks from 1 onward.

The model calculates:

- `actual_rank`: ranking created from the target season
- `baseline_rank`: ranking from the immediately preceding season
- `simple_rank`: ranking from the model's weighted recent-performance score

This ranking is deliberately reconstructed from points and goal statistics rather than relying directly on the historical `rank` column. The historical meaning of `rank` changed across eras, so it is not always comparable between seasons.

### 6.4 Weighted team score

For each team and each available historical season, the model calculates:

```text
season_score =
    0.7 * points_per_game
  + 0.3 * goal_differential_per_game
```

The season scores are then combined using the recency weights:

```text
simple_score =
    0.6 * most_recent_score
  + 0.3 * second_recent_score
  + 0.1 * third_recent_score
```

The team with the largest `simple_score` receives `simple_rank = 1`.

The score gives more importance to points per game than to goal differential per game:

- 70% of each season's score comes from points per game.
- 30% comes from goal differential per game.

The model therefore assumes that recent results are more informative than older results and that standings performance is more important than scoring margin.

---

## 7. Coaching-change prediction

> **Note:** this section describes the early heuristic in `model.py`. The full machine-learning solution for task (b) — four models, walk-forward evaluation and analysis — is explained in **Parte B** at the end of this document.

The model compares the first and final coach recorded for each team-season using `coach_at_season()`.

### 7.1 Actual coaching change

The actual label is calculated as:

```text
actual_coach_change = 1
```

when the final coach of the previous season is different from the first coach of the target season.

Otherwise:

```text
actual_coach_change = 0
```

This represents whether a team began the target season with a different coach from the one who finished the previous season.

### 7.2 Baseline prediction

The baseline always predicts no coaching change:

```text
baseline_coach_change = 0
```

This is a deliberately simple reference point. A more sophisticated rule must perform better than this baseline to be useful.

### 7.3 Simple prediction rule

The simple rule predicts a coaching change when the team's previous-season `points_per_game` is below the median points per game of all teams in that previous season:

```text
simple_coach_change =
    1 if previous_team_points_per_game < previous_season_median
    0 otherwise
```

This tests the hypothesis that teams performing below the previous season's middle point are more likely to change coaches.

It is a heuristic, not a causal claim. Poor performance may be associated with coaching changes, but this model does not prove that poor performance causes them.

---

## 8. Statistics printed by the model

For each evaluable season, `report()` prints four sections.

### 8.1 Ranking table

The ranking table contains:

| Column | Meaning |
|---|---|
| `tmID` | Team identifier |
| `actual_rank` | Rank reconstructed from the target season's results |
| `baseline_rank` | Previous-season rank |
| `simple_rank` | Rank produced by the weighted recent-performance score |

The table is sorted by `actual_rank`, so the strongest actual team appears first.

### 8.2 Coaching-change lists

The model prints:

- `Actual`: teams for which a coaching change really occurred
- `Predicted`: teams selected by the simple below-median rule
- `Baseline`: always an empty list because the baseline predicts no changes

These lists show exactly which teams are counted as positive cases for the coaching-change metrics.

### 8.3 Ranking MAE

`Ranking MAE` means **mean absolute error** between predicted and actual ranks:

```text
MAE = mean(abs(actual_rank - predicted_rank))
```

Interpretation:

- `0` means perfect rank predictions.
- A value of `2` means predictions are, on average, two ranking positions away from the actual rank.
- Lower is better.

The model reports MAE for:

- `baseline_rank`
- `simple_rank`

### 8.4 Spearman rank correlation

`Ranking Spearman` is Spearman's rank correlation between predicted and actual rankings.

Interpretation:

- `1` means the order is identical.
- `0` means there is no monotonic relationship.
- `-1` means the order is reversed.
- Higher is better.

This metric evaluates whether the model identifies the ordering of teams, even when individual positions are not exact.

### 8.5 Precision

Precision answers:

> Of the teams predicted to change coaches, how many actually changed coaches?

```text
precision = true positives / (true positives + false positives)
```

High precision means the model's coaching-change alerts are usually correct.

### 8.6 Recall

Recall answers:

> Of all teams that actually changed coaches, how many did the model identify?

```text
recall = true positives / (true positives + false negatives)
```

High recall means the model misses relatively few actual changes.

### 8.7 F1 score

The F1 score combines precision and recall using their harmonic mean:

```text
F1 = 2 * precision * recall / (precision + recall)
```

Interpretation:

- `1` means perfect precision and recall.
- `0` means the model has no useful positive predictions.
- Higher is better.

F1 is useful here because coaching changes may be less frequent than non-changes. Accuracy alone could look high simply by predicting no change every time.

---

## 9. Overall results

When the program is run without `--year`, it evaluates every season for which enough previous data exists.

It then concatenates all per-season prediction tables and prints an `Overall results` section. The same ranking and coaching metrics are recalculated over all evaluated team-season rows.

This gives an aggregate view, but it should be interpreted carefully:

- Each season can have a different number of teams.
- Historical rules and schedules changed.
- Rows from different seasons are not completely independent.
- The model is intentionally simple and should be treated as a baseline for comparison.

## 10. Running the model

Evaluate every possible NHL season:

```bash
python model.py
```

Evaluate one season:

```bash
python model.py --year 2009
```

Evaluate another league:

```bash
python model.py --league WNBA
```

The selected league must exist in the normalized team and coach CSV files.

## 11. Main limitations

The current implementation is useful as a transparent baseline, but it has several limitations:

1. It uses only two team features: points per game and goal differential per game.
2. It does not train model parameters from data.
3. The coaching-change rule uses only the previous season's points per game.
4. It does not account for injuries, payroll, player quality, ownership, or other contextual factors.
5. The historical `rank` field is not used directly because its meaning changes across eras.
6. Missing seasons or missing team records can cause a team to be excluded from a prediction table.
7. Historical changes in league rules and schedules can still affect comparability, even after per-game normalization.

The main value of this implementation is therefore interpretability: every prediction and every metric can be traced directly to a small number of explicit formulas.

---
---

# Parte B — Tarefa (b): prever que equipas vão mudar de treinador

Esta parte explica a solução da tarefa (b): a definição do problema, as variáveis, os **4 modelos** comparados, o protocolo de avaliação, os resultados, a escolha da configuração final e a previsão para a época de teste 2010/11.

## Resumo

| | |
|---|---|
| **Objetivo** | Na véspera do primeiro jogo, prever o conjunto de equipas que vão mudar de treinador **durante** a época |
| **Dados de treino** | Épocas NHL 1967–2009 (938 equipas-época, 20,3 % com mudança) |
| **Variáveis** | 33 de pré-época: equipa (17), organização (5), treinador que começa a época (11) |
| **Modelos** | Regressão Logística, Random Forest, Gradient Boosting, SVM (RBF) + 2 baselines |
| **Validação** | *Walk-forward* em 19 épocas (1990–2009): 522 equipas-época, 89 mudanças |
| **Configuração final** | **Gradient Boosting + limiar fixo de 0,50** (`--rule p50`), escolhida pelo maior F1 na validação (0,341) |
| **Estimativa sem viés** | Seleção aninhada (escolher o par só com épocas anteriores): F1 **0,284** em 1995–2009, contra 0,250 da baseline "piores" |
| **Probabilidades** | Calibradas (Platt) dentro do walk-forward: Brier do GB 0,187 → 0,137; em 2010 o modelo espera 3,6 mudanças |
| **Teste 2010/11** | 9 equipas assinaladas; as **2** mudanças reais (NYI, NJD) estão entre elas. Precisão 22,2 %, recall 100 %, F1 0,364 |

Código:

| Ficheiro | Função |
|---|---|
| [`predict_coach_changes.py`](predict_coach_changes.py) | Script principal: validação, comparação, relatório, gráficos e previsão final |
| [`coach_change/data.py`](coach_change/data.py) | Lê as tabelas e constrói uma linha por equipa-época, com o alvo |
| [`coach_change/features.py`](coach_change/features.py) | Constrói as 33 variáveis de pré-época (só passado) |
| [`coach_change/models.py`](coach_change/models.py) | Os 4 modelos, as grelhas de hiper-parâmetros e as 2 baselines |
| [`coach_change/evaluation.py`](coach_change/evaluation.py) | *Walk-forward*, regras de decisão, métricas, bootstrap, Friedman, importância |
| [`coach_change/report.py`](coach_change/report.py) | Gráficos e tabelas do relatório automático |
| [`coach_change_experiments.md`](coach_change_experiments.md) | Registo das experiências que levaram à configuração final |

Esta versão substitui a primeira versão (`coach_model.py` / `coach_experiment.py`), que continua disponível no histórico do git. As diferenças estão na secção B.12.

---

## B.1 O problema

O enunciado pede "o conjunto de equipas que vão mudar de treinador" na época de teste, assumindo que a previsão é feita **na véspera do primeiro jogo**.

Nessa altura, o treinador que vai começar a época **já é conhecido** (as contratações de verão já aconteceram). Por isso, a única mudança que ainda é incerta é uma **mudança durante a época**: o treinador que começa a época sai antes do fim.

### Definição do alvo (`in_season`, definição principal)

Para cada equipa e época `t`, usando a tabela `Coaches`:

```text
treinadores_iniciais = treinadores com o menor stint da época
treinadores_finais   = treinadores com o maior stint da época

mudança = 1  se  treinadores_iniciais ∩ treinadores_finais = ∅
mudança = 0  caso contrário
```

Ou seja: **o treinador que começou a época não é o que a acabou.** Detalhes importantes:

- **Co-treinadores** partilham o mesmo stint, por isso são tratados como conjuntos (ex.: DET 1998).
- **Interinos que devolvem o lugar não contam.** OTT 2001: Martin → Neilson (2 jogos) → Martin. O treinador que começa é o que acaba, logo `mudança = 0`.
- Linhas com `g = 0` (stints sem jogos) são ignoradas.

### Definições alternativas

| Opção | Definição | Uso |
|---|---|---|
| `--label any_in_season` | Qualquer diferença entre os conjuntos de treinadores dos stints, incluindo um interino que depois devolve o lugar | Para adaptar o alvo, se o docente contar as substituições temporárias |
| `--label turnover` | O treinador que começa `t` não é o que começa `t+1` (sai durante **ou** depois da época) | Análise de sensibilidade (B.9). Não é a principal porque inclui decisões tomadas depois do fim da época |

### Quão frequente é?

![Taxa de mudanças por época](plots/coach_change/in_season/known/change_rate_by_season.png)

Desde 1967 (início da era de expansão da NHL), **20,3 %** das equipas mudaram de treinador durante a época (190 em 938). O valor varia muito de época para época (de 8 % a 44 %). É um problema **desequilibrado** (1 positivo para 4 negativos) e **com muito ruído**: um despedimento depende de fatores que não estão nos dados (lesões, dono do clube, balneário, mercado).

---

## B.2 Dados usados

| Tabela | Para quê |
|---|---|
| `Teams` | Resultados da época anterior (pontos, golos, playoffs, divisão) |
| `Coaches` | Alvo; quem começa a época; carreira de cada treinador (todas as ligas) |
| `TeamSplits` | Forma no fim da época anterior (fev.–abr.) |
| `SeriesPost` | Séries de playoff ganhas na época anterior |
| `AwardsCoaches` | Prémios do treinador antes da época |
| `Master` | Saber se o treinador foi jogador (tem `playerID` e `coachID`) |

O modelo usa apenas a liga **NHL**. A carreira dos treinadores conta todas as ligas (ex.: WHA), porque essa experiência também é conhecida antes da época.

**Épocas de treino:** de **1967** em diante. Antes de 1967 a liga tinha só 6 equipas e o contexto é muito diferente. As épocas antigas continuam a ser usadas para calcular o *histórico* (ex.: carreira de um treinador), mas não como exemplos de treino. A época 2004 não existe (lockout); o código trabalha com "época anterior disponível", não com "ano − 1".

**Época de teste:** a pasta `hockey_test_season/` tem as 30 equipas de 2010 (`Teams.csv`) e o treinador que começa a época em cada uma (`Coaches.csv`), sem resultados.

---

## B.3 Variáveis (33)

**Regra de ouro:** cada variável da linha (equipa, época `t`) só pode usar informação que existe **na véspera do primeiro jogo da época `t`**. Isto significa: resultados das épocas `< t` e a **identidade** do treinador que começa a época `t`. Nada dos jogos da época `t` é usado: nem `g`/`w` do treinador nessa época, nem quantos stints teve. No código isto é garantido por construção: todas as consultas ao histórico filtram `year < t` (ver `CoachHistory.as_of` e `build_features` em [features.py](coach_change/features.py)).

Todas as estatísticas de equipa são **relativas à liga** (z-score ou percentil dentro da época), para serem comparáveis entre eras com calendários e médias de golos diferentes.

### Equipa — época anterior (17)

| Variável | Significado |
|---|---|
| `prev_points_pct`, `prev_win_rate` | % de pontos possíveis e % de vitórias |
| `prev_gf_pg`, `prev_ga_pg`, `prev_gd_pg` | Golos marcados / sofridos / diferença por jogo |
| `prev_points_z`, `prev_gf_z`, `prev_ga_z` | Os mesmos valores em z-score dentro da época |
| `prev_league_rank_pct`, `prev_div_rank_pct` | Posição na liga e na divisão (0 = 1.º, 1 = último) |
| `prev_made_playoffs`, `prev_playoff_series_won` | Foi aos playoffs? Quantas séries ganhou? |
| `prev_late_form` | % de vitórias em fev.–abr. menos % de vitórias da época (acabou bem ou mal?) |
| `points_z_change` | Variação do z-score de pontos entre as duas últimas épocas (a equipa está a piorar?) |
| `mean_points_z_last3` | Média das últimas 3 épocas (nível "estrutural") |
| `playoff_drought` | Épocas seguidas sem playoffs |
| `franchise_seasons` | Número de épocas anteriores da franquia (equipas de expansão) |

### Organização (5)

| Variável | Significado |
|---|---|
| `prev_in_season_change` | Mudou de treinador durante a época anterior? |
| `in_season_changes_last3`, `..._last5` | Quantas mudanças a meio da época nas últimas 3/5 épocas (instabilidade do clube) |
| `distinct_coaches_last5` | Treinadores diferentes nas últimas 5 épocas |
| `offseason_change` | O treinador que começa a época é novo (contratado no verão)? |

### Treinador que começa a época (11)

| Variável | Significado |
|---|---|
| `coach_team_tenure` | Épocas seguidas que já leva nesta equipa |
| `coach_promoted_interim` | Era o interino que acabou a época anterior e ficou com o lugar? |
| `coach_career_seasons`, `coach_career_games` | Experiência como treinador principal |
| `coach_career_points_pct` | % de pontos na carreira |
| `coach_career_playoff_win_rate` | % de vitórias nos playoffs na carreira |
| `coach_prior_teams` | Número de equipas diferentes que já treinou |
| `coach_prior_dismissals`, `coach_dismissal_rate` | Quantas vezes (e em que proporção) começou uma época e não a acabou |
| `coach_awards` | Prémios de treinador (ex.: Jack Adams) antes da época |
| `coach_former_player` | Foi jogador profissional? |

### Variáveis testadas e não incluídas

As decisões abaixo foram tomadas com o Gradient Boosting, a regra `top_k` e as mesmas 19 épocas de validação. O detalhe está no [registo das experiências](coach_change_experiments.md).

| Experiência | Resultado na validação 1990–2009 | Decisão |
|---|---|---|
| Retirar `league_change_rate_last5` e `league_teams` (35 → 33 variáveis). São constantes dentro de cada época, por isso não ajudam a distinguir equipas da mesma época | F1 0,306 → **0,328**; AP 0,301 → **0,315**. Em 2005–2009: F1 0,453 → 0,491, AP 0,442 → 0,416 | Retiradas |
| Acrescentar `coach_team_games` e `coach_team_win_rate` (histórico do treinador no clube), sobre a base de 35 | F1 0,306 → 0,328; AP 0,301 → 0,294. Em 2005–2009: F1 igual, AP desce | Não incluídas (a AP desceu e o ganho de F1 é de 2 acertos) |

### O que os dados mostram antes de qualquer modelo

![Taxa de mudança por variável](plots/coach_change/in_season/known/change_rate_by_feature.png)

- Equipas que terminaram na metade de baixo da tabela mudam mais (≈26 % nos dois quintis de baixo, contra 15–17 % nos restantes).
- Treinadores com pior registo de carreira são despedidos muito mais vezes (31 % no quintil mais baixo contra 12 % no mais alto). É a relação mais forte com uma só variável.
- Um treinador contratado no verão tem um pequeno "período de graça" (17 % contra 21 %).
- O efeito da **antiguidade** não é linear:

| Épocas na equipa | 0 | 1 | 2 | 3–4 | 5+ |
|---|---|---|---|---|---|
| Taxa de mudança | 16,8 % | 18,4 % | 25,9 % | 28,5 % | 12,2 % |

O risco sobe quando acaba o período de graça (2–4 épocas) e cai para os treinadores que já estão bem estabelecidos. Um modelo linear não consegue representar esta forma em "U invertido". Os modelos de árvores conseguem, e isto explica parte da vantagem do Gradient Boosting (B.7).

### Pré-processamento

Dentro de cada modelo há um `Pipeline` que é **ajustado só nos dados de treino** de cada divisão:

1. `SimpleImputer(strategy="median", add_indicator=True)`: os valores em falta (ex.: um treinador estreante não tem `coach_career_points_pct`) são preenchidos com a mediana do treino e é criada uma coluna indicadora "estava em falta". Ser estreante é informação útil.
2. `StandardScaler` para a Regressão Logística e a SVM (sensíveis à escala). As árvores não precisam.

---

## B.4 Modelos e baselines

Os quatro classificadores recebem as mesmas 33 variáveis de pré-época e
aprendem a estimar o risco de mudança de treinador por equipa. Cada um combina
essas variáveis de uma forma diferente. A regra de decisão (B.5) transforma
depois os valores de risco na lista prevista.

- **Regressão logística.** Aprende um peso para cada variável, soma as
  contribuições e transforma a soma numa estimativa entre 0 e 1 com a função
  logística. Os coeficientes ajudam a interpretar o modelo, mas descrevem
  associações nos dados. [Documentação do scikit-learn](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
- **Random Forest.** Treina 300 árvores com amostras aleatórias dos dados e
  considera subconjuntos aleatórios de variáveis em cada divisão. O risco é
  a média das estimativas das árvores. Uma árvore pode aprender, por exemplo,
  que uma queda de rendimento pesa de forma diferente consoante o tempo que
  o treinador já leva na equipa. [Documentação do scikit-learn](https://scikit-learn.org/stable/modules/ensemble.html#random-forests)
- **Gradient Boosting.** Constrói árvores pequenas em sequência. Cada nova
  árvore corrige o erro do conjunto das anteriores. A implementação usada,
  `HistGradientBoostingClassifier`, agrupa valores numéricos em intervalos
  para procurar as divisões das árvores com menos cálculos. [Documentação do scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html)
- **SVM com kernel RBF.** Aprende uma fronteira não linear entre as classes
  «muda» e «mantém» com base nos exemplos mais relevantes para essa separação
  (vetores de suporte). A probabilidade é estimada a partir do valor de
  decisão (calibração de Platt). [Documentação do scikit-learn](https://scikit-learn.org/stable/modules/svm.html#scores-and-probabilities)

| Modelo | Hiper-parâmetros comparados na validação interna |
|---|---|
| Regressão logística | `C` ∈ {0.003, 0.01, 0.03, 0.1, 0.3, 1}. Controla a força da regularização. |
| Random Forest | `max_depth` ∈ {3, 6, sem limite} e `min_samples_leaf` ∈ {5, 20}. O número de árvores é fixo em 300. |
| Gradient Boosting | `learning_rate` ∈ {0.03, 0.1}, `max_depth` ∈ {2, 3} e `max_iter` ∈ {100, 250}. |
| SVM com kernel RBF | `C` ∈ {0.1, 0.3, 1, 3} e `gamma` ∈ {scale, 0.01}. O `gamma` controla a influência de cada exemplo. |

Para dar mais peso à classe rara, os modelos usam `class_weight="balanced"`
(na Random Forest, `"balanced_subsample"`, que calcula os pesos por amostra de
cada árvore). Isto ajuda a ordenar, mas **inflaciona as probabilidades**.
Por isso, em cada treino, o risco bruto é corrigido por uma **calibração de
Platt** (ver B.5 e B.7). [Implementação](coach_change/models.py)

### Baselines

| Baseline | Regra | O que permite verificar |
|---|---|---|
| **Ninguém muda** (`no_change`) | Atribui risco zero a todas as equipas e devolve uma lista vazia. | Mostra que a exatidão pode ser alta (≈83 %) mesmo falhando todas as mudanças. Por isso a exatidão não é usada. |
| **Piores da época anterior** (`worst_teams`) | Ordena pelo negativo de `prev_points_z` e escolhe as `k` equipas com pior registo. | Mede se os modelos fazem melhor do que a heurística "despede-se quem perdeu". |

---

## B.5 Protocolo de avaliação

### *Walk-forward*

Os dados são **temporais**. Uma divisão aleatória treino/teste deixaria o modelo "ver o futuro" (ex.: treinar com 2008 e testar em 2003), por isso não é válida. Usamos uma **avaliação walk-forward** (rolling origin), que simula a situação real, época a época:

```text
Para cada época de teste T = 1990, 1991, …, 2009   (19 épocas, 522 equipas-época, 89 mudanças)

  treino = épocas 1967 … T-1
  ┌──────────────────────────────────────────────────────────┐
  │ 1) Afinação (validação interna, também walk-forward)     │
  │    para cada combinação de hiper-parâmetros:             │
  │      prever T-5 com modelo treinado até T-6              │
  │      …                                                   │
  │      prever T-1 com modelo treinado até T-2              │
  │    escolher a combinação com maior Average Precision     │
  │ 2) Aprender os limiares de decisão nessas previsões      │
  │ 3) Re-treinar com TODAS as épocas até T-1                │
  │ 4) Prever a época T  (só agora se olha para T)           │
  └──────────────────────────────────────────────────────────┘
```

- **Nenhuma decisão** (hiper-parâmetros, limiar, pré-processamento) usa a época que está a ser avaliada.
- O modelo é re-treinado 19 vezes e os hiper-parâmetros podem mudar de época para época (no Gradient Boosting foram escolhidas 5 combinações diferentes; ver `fold_details.csv`).
- As 19 épocas dão 522 previsões fora da amostra. É uma estimativa muito mais estável do que avaliar numa só época (2009 tem apenas 3 mudanças).

### Métricas

| Métrica | O que mede | Nota |
|---|---|---|
| **Average Precision (AP, PR-AUC)** | Qualidade da ordenação do risco, com foco nos positivos | Usada para afinar os hiper-parâmetros. Valor aleatório = taxa base (0,17) |
| ROC AUC | Probabilidade de uma equipa que muda ter risco maior do que uma que não muda | 0,5 = aleatório |
| Brier score | Erro quadrático das probabilidades (calibração) | Menor é melhor. Prever sempre 0,17 dá ≈0,141 |
| Precision / Recall / **F1** | Qualidade do **conjunto** de equipas previsto | É o que o enunciado pede. Usado para escolher a configuração final |

### Do risco ao conjunto de equipas: regras de decisão

### Calibração das probabilidades

O risco bruto que sai dos modelos está inflacionado pelo `class_weight="balanced"`. Em cada treino (para cada época T), ajusta-se uma **calibração de Platt** nas previsões da validação interna (as mesmas épocas T-5 … T-1 usadas para afinar):

```text
probabilidade calibrada = sigmoide(a · logit(risco bruto) + b)
```

Como `a > 0`, a transformação é **monótona**: não muda a ordem das equipas, por isso a AP, o ROC AUC e as regras `top_k`, `threshold_f1` e `threshold_f05` ficam iguais. Muda o significado dos números: uma probabilidade calibrada de 0,30 quer dizer "≈30 % das equipas com este valor mudam de treinador". Se a validação interna não tiver sinal (`a ≤ 0`), a probabilidade passa a ser a taxa base.

### Do risco ao conjunto de equipas: regras de decisão

O modelo dá um risco por equipa, mas o enunciado pede um **conjunto**. Foram comparadas cinco regras:

| Regra | Definição |
|---|---|
| `top_k` | As *k* equipas com maior risco, com *k* = taxa de mudanças das últimas 10 épocas × n.º de equipas (k entre 4 e 6; k = 5 em 2010) |
| `threshold_f1` | Risco ≥ limiar que maximizou o F1 na validação interna |
| `threshold_f05` | Risco ≥ limiar que maximizou o F0,5 (dá mais peso à precisão) |
| `p50` | Risco **bruto** (não calibrado) ≥ 0,50 |
| `expected_count` | As *n* equipas com maior risco, com *n* = soma das probabilidades calibradas da época (número de mudanças que o modelo espera). Ao contrário da `top_k`, *n* adapta-se à época: se há muitas equipas em risco, assinala mais |

Todas as regras são calculadas só com épocas anteriores à época avaliada. A `top_k` usa o mesmo *k* para todos os modelos e para a baseline, por isso o seu F1 compara diretamente a **capacidade de ordenar**. Atenção: o "0,50" da `p50` está na escala bruta do modelo e **não** significa 50 % de probabilidade (na escala calibrada, 0,50 bruto do GB em 2010 corresponde a ≈0,21).

O par modelo + regra final é escolhido pelo F1 agregado das 19 épocas (B.8). Como essa escolha olha para todas as épocas, a sua qualidade real é estimada à parte, com **seleção aninhada** (B.8).

---

## B.6 Análise estatística

Com tão poucos positivos por época, é preciso saber se as diferenças entre modelos são reais ou ruído:

1. **Intervalos de confiança de 95 % por bootstrap**: reamostram-se **épocas inteiras** (não linhas, porque as equipas da mesma época não são independentes) 1000 vezes.
2. **Bootstrap emparelhado** contra o melhor modelo: em cada reamostragem calcula-se a diferença entre dois modelos **nas mesmas épocas**. Se o intervalo da diferença não contém 0, a diferença é consistente.
3. **Teste de Friedman** sobre a AP de cada época, com o rank médio de cada modelo.
4. **Importância por permutação, fora da amostra**: em cada época de teste baralha-se uma variável (ou um grupo inteiro) e mede-se quanto desce a AP.
5. **Ablação**: repete-se toda a experiência **sem as variáveis do treinador**.

---

## B.7 Resultados da validação (1990–2009)

Todos os números são previsões **fora da amostra** em 1990–2009 (19 épocas, 522 equipas-época, 89 mudanças, taxa base 17,0 %), com 33 variáveis e o treinador inicial conhecido. Relatório gerado automaticamente: [`outputs/coach_change/in_season/known/report.md`](outputs/coach_change/in_season/known/report.md).

### Tabela principal (ordenação + regra `top_k`, igual para todos)

| Modelo | Avg. Precision | ROC AUC | Brier (bruto) | Brier (calibrado) | **F1 (top-k)** | Acertos / previstos |
|---|---|---|---|---|---|---|
| Regressão Logística | 0,234 | 0,595 | 0,228 | 0,140 | 0,197 | 18 / 94 |
| Random Forest | 0,251 | 0,606 | 0,172 | 0,140 | 0,295 | 27 / 94 |
| **Gradient Boosting** | **0,315** | **0,631** | 0,187 | **0,137** | **0,328** | **30 / 94** |
| SVM (RBF) | 0,270 | 0,589 | 0,140 | 0,140 | 0,262 | 24 / 94 |
| Baseline: ninguém muda | 0,170 | 0,500 | – | – | 0 | 0 / 0 |
| Baseline: piores da época anterior | 0,222 | 0,578 | – | – | 0,262 | 24 / 94 |

Intervalos de 95 % do Gradient Boosting: AP [0,222; 0,411], ROC AUC [0,541; 0,723], F1 top-k [0,223; 0,415].

![Métricas com intervalos de confiança](plots/coach_change/in_season/known/metrics_with_ci.png)

![Curvas precision-recall](plots/coach_change/in_season/known/pr_curves.png)

![Curvas ROC](plots/coach_change/in_season/known/roc_curves.png)

### Interpretação

**1. O Gradient Boosting é o melhor a ordenar o risco.** Tem a maior AP (0,315, quase o dobro da taxa base de 0,17) e o maior ROC AUC. O bootstrap emparelhado (diferença = outro − GB):

| Comparação | Diferença na AP | IC 95 % | Diferença no F1 top-k | IC 95 % |
|---|---|---|---|---|
| Regressão Logística | −0,080 | [−0,139; −0,017] | −0,132 | [−0,221; −0,043] |
| Random Forest | −0,061 | [−0,107; −0,016] | −0,035 | [−0,102; 0,034] |
| SVM | −0,044 | [−0,107; 0,015] | −0,067 | [−0,160; 0,011] |
| Baseline "piores" | −0,091 | [−0,166; −0,012] | −0,068 | [−0,165; 0,043] |

- Na **ordenação (AP)**, o GB é consistentemente melhor do que a LR, a RF e a baseline. Face à SVM a diferença não é significativa.
- No **conjunto (F1 top-k)**, o GB só é significativamente melhor do que a LR. Com ≈5 mudanças por época, 19 épocas não chegam para separar as restantes diferenças de F1 do ruído.

**2. As diferenças por época são grandes.** No teste de Friedman sobre a AP por época, χ² = 8,50 e p = 0,075 (não significativo a 5 %). Ranks médios (1 = melhor): GB 2,40, RF 2,68, SVM 2,84, LR 3,40, baseline 3,68. A ordem é a mesma das métricas agregadas.

![F1 por época](plots/coach_change/in_season/known/f1_per_season.png)

Há épocas em que todos os modelos falham (1992, F1 = 0) e outras em que todos acertam bastante (1994, F1 ≈ 0,57). Uma parte grande dos despedimentos não é previsível com estes dados.

**3. Calibração: o risco bruto está inflacionado; depois da calibração fica realista.**

![Calibração](plots/coach_change/in_season/known/calibration.png)

- **Antes (painel da esquerda):** por causa do `class_weight="balanced"`, a LR e as árvores atribuem riscos acima da frequência real: quando o GB diz ≈0,65, a taxa observada é ≈0,33. A SVM já tem uma calibração de Platt interna, mas comprime tudo perto de 0,17 (nunca chega a 0,5).
- **Depois (painel da direita):** com a calibração de Platt aprendida na validação interna, os pontos ficam perto da diagonal. A probabilidade média prevista pelo GB é 0,173 para uma taxa real de 0,170, e o Brier desce de 0,187 para **0,137**. É o único modelo abaixo de prever sempre a taxa base (≈0,141), embora por pouco.
- As probabilidades calibradas nunca passam de ≈0,35: **nenhuma equipa tem mais de um terço de probabilidade de mudar**. Este é o limite do que os dados permitem prever.
- O limiar de 0,50 da regra `p50` está na escala bruta. Não significa "50 % de probabilidade": na validação, as equipas assinaladas mudaram em 28 % dos casos.

### Regras de decisão

![Regras de decisão](plots/coach_change/in_season/known/decision_rules.png)

F1 agregado em 1990–2009 (19 épocas, 89 mudanças):

| Modelo | `top_k` | `threshold_f1` | `threshold_f05` | `p50` | `expected_count` |
|---|---|---|---|---|---|
| Regressão Logística | 0,197 | 0,281 | 0,226 | 0,285 | 0,222 |
| Random Forest | 0,295 | 0,293 | 0,217 | 0,205 | 0,271 |
| **Gradient Boosting** | 0,328 | 0,333 | 0,205 | **0,341** | 0,333 |
| SVM | 0,262 | 0,302 | 0,260 | 0,000 | 0,295 |
| Baseline "piores" (top-k) | 0,262 | | | | |

Detalhe do Gradient Boosting:

| Regra | Alertas | Acertos | Precisão | Recall | F1 |
|---|---|---|---|---|---|
| **`p50`** | 134 | 38 | 28,4 % | 42,7 % | **0,341** |
| `threshold_f1` | 181 | 45 | 24,9 % | 50,6 % | 0,333 |
| `expected_count` | 91 | 30 | 33,0 % | 33,7 % | 0,333 |
| `top_k` | 94 | 30 | 31,9 % | 33,7 % | 0,328 |
| `threshold_f05` | 38 | 13 | 34,2 % | 14,6 % | 0,205 |

- `top_k` e `expected_count` preveem um número de mudanças parecido com o real (94 e 91 para 89) e têm a melhor precisão entre as regras com recall razoável. A `expected_count` faz o mesmo que a `top_k` com menos alertas, porque o número de equipas vem do próprio modelo.
- `p50` e `threshold_f1` dão mais alertas: ganham recall à custa de precisão.
- O `threshold_f05` aprende limiares altos com poucos exemplos e acaba por assinalar muito poucas equipas.
- As regras que dependem da escala bruta comportam-se de forma muito diferente consoante o modelo (ex.: `p50` na SVM nunca assinala ninguém). A `expected_count`, que usa as probabilidades calibradas, é estável nos 4 modelos (87–91 alertas).

### O que o modelo aprendeu (importância por permutação)

![Importância — Gradient Boosting](plots/coach_change/in_season/known/importance_gradient_boosting.png)

Descida da AP ao baralhar cada grupo de variáveis:

| Grupo de variáveis | GB | LR | RF | SVM |
|---|---|---|---|---|
| Equipa | 0,116 | 0,035 | 0,070 | 0,092 |
| **Treinador** | 0,105 | 0,008 | 0,030 | 0,035 |
| Organização | −0,006 | 0,016 | 0,000 | 0,014 |

- O GB baseia-se em **duas** fontes de informação: o rendimento da equipa e o perfil do treinador.
- A variável mais importante do GB é **`coach_team_tenure`** (0,067), a antiguidade na equipa. É a relação não-linear da secção B.3, que a LR não consegue usar.
- Seguem-se `prev_win_rate` (0,043), `prev_ga_pg` (0,031), `points_z_change` (0,025), `prev_ga_z` (0,020), `prev_gd_pg` (0,017) e `coach_awards` (0,013).
- A LR apoia-se em efeitos lineares simples: `offseason_change`, `prev_made_playoffs`, `prev_win_rate`.

### Ablação: sem as variáveis do treinador

| Modelo | AP (todas → sem treinador) | ROC AUC (todas → sem treinador) |
|---|---|---|
| Regressão Logística | 0,234 → 0,221 | 0,595 → 0,559 |
| Random Forest | 0,251 → 0,220 | 0,606 → 0,557 |
| **Gradient Boosting** | **0,315 → 0,191** | 0,631 → 0,537 |
| SVM | 0,270 → 0,208 | 0,589 → 0,561 |

Sem as variáveis do treinador **todos os modelos pioram** e ficam ao nível (ou abaixo) da baseline "piores da época anterior" (AP 0,222). **Saber quem é o treinador que começa a época é o principal contributo desta solução.** Saber só como a equipa jogou no ano anterior não chega.

---

## B.8 Escolha da configuração final

**Critério:** o par modelo + regra com maior **F1 agregado** nas 19 épocas de validação, porque o F1 avalia diretamente o conjunto de equipas pedido no enunciado. A AP serve para comparar a ordenação.

**Escolha:** **Gradient Boosting + `p50`** (F1 0,341). Melhor regra de cada modelo:

| Modelo ou baseline | Melhor regra | Alertas | Acertos | Precisão | Recall | F1 |
|---|---|---|---|---|---|---|
| **Gradient Boosting** | `p50` | 134 | 38 | 28,4 % | 42,7 % | **0,341** |
| SVM | `threshold_f1` | 209 | 45 | 21,5 % | 50,6 % | 0,302 |
| Random Forest | `top_k` | 94 | 27 | 28,7 % | 30,3 % | 0,295 |
| Regressão logística | `p50` | 206 | 42 | 20,4 % | 47,2 % | 0,285 |
| Piores da época anterior | `top_k` | 94 | 24 | 25,5 % | 27,0 % | 0,262 |

Cuidados na interpretação:

- A diferença entre `p50` e as outras regras do GB é pequena: `p50` − `threshold_f1` = +0,007, IC 95 % [−0,030; 0,048]. A escolha da regra é quase indiferente; o que importa é o modelo.
- Face à baseline "piores", o GB + `p50` tem +0,079 de F1, IC 95 % [−0,025; 0,180]: em 19 épocas a vantagem no F1 não é significativa, embora a vantagem na AP seja (B.7).
- Nas 5 épocas mais recentes (2005–2009), o GB com `top_k` teve F1 0,491, o `p50` 0,471 e a baseline "piores" 0,226 (diferença GB top-k − baseline +0,264, IC 95 % [0,113; 0,407]).
- A opção `--rule auto` escolhe entre as 5 regras dos 4 modelos (20 pares) e, com estes dados, chega a GB + `p50`. A previsão final pode ser obtida com ou sem `--rule p50`.

### Estimativa sem viés: seleção aninhada

O F1 de 0,341 é o **melhor de 20 pares** avaliados nas mesmas épocas, por isso é otimista: parte do valor vem de ter escolhido, com o resultado à vista, o par que teve mais sorte. Para medir quanto vale de facto o procedimento "escolher o melhor par e prever", repetiu-se a escolha **dentro** do walk-forward:

```text
Para cada época T = 1995, …, 2009:
  escolher o par modelo + regra com maior F1 nas épocas de validação 1990 … T-1
  aplicar esse par à época T
```

As previsões das épocas anteriores já tinham sido feitas sem ver T, por isso a época T nunca influencia a escolha. As 5 primeiras épocas (1990–1994) servem só de histórico inicial.

| Procedimento (1995–2009, 14 épocas, 74 mudanças) | Alertas | Acertos | Precisão | Recall | **F1** | IC 95 % |
|---|---|---|---|---|---|---|
| **Seleção aninhada** (estimativa honesta) | 144 | 31 | 21,5 % | 41,9 % | **0,284** | [0,212; 0,355] |
| GB + `p50` escolhido no fim, com todas as épocas (otimista) | 100 | 28 | 28,0 % | 37,8 % | 0,322 | [0,221; 0,422] |
| Baseline "piores" (`top_k`) | 70 | 18 | 25,7 % | 24,3 % | 0,250 | [0,163; 0,340] |

- O **otimismo da seleção** é de ≈0,04 de F1 (0,322 → 0,284; diferença −0,037, IC [−0,097; 0,021]). O valor que se deve esperar em épocas novas é ≈0,28, não 0,34.
- A seleção aninhada fica acima da baseline "piores" (+0,034), mas sem significância (IC [−0,058; 0,120]).
- As escolhas mudam ao longo do tempo: o GB é escolhido em 8 das 14 épocas (1996–1997, 1999–2000 e 2006–2009) e a SVM nas outras 6 (1995, 1998 e 2001–2005, com `expected_count` ou `threshold_f1`). Com poucas épocas de histórico, a escolha é instável e por isso perde F1. A partir de 2006 o procedimento escolhe sempre o GB, com `p50` em 2006, 2007 e 2009, o que coincide com a escolha final.

[Escolha por época](outputs/coach_change/in_season/known/nested_selection.csv) · [Resumo](outputs/coach_change/in_season/known/nested_summary.csv)

### Treinador inicial conhecido vs. desconhecido

Se o treinador que começa a época não for fornecido, o script usa o treinador que acabou a época anterior (`--coach-mode unknown` oculta essa informação também no treino, para a validação ser justa). Numa comparação feita com a versão anterior de 35 variáveis, em 2005–2009:

| Alvo | Treinador inicial | Melhor par | F1 |
|---|---|---|---:|
| `in_season` | Conhecido | Gradient Boosting, `top_k` | 0,453 |
| `in_season` | Desconhecido | SVM, `threshold_f05` | 0,326 |
| `any_in_season` | Conhecido | Gradient Boosting, `top_k` | 0,407 |
| `any_in_season` | Desconhecido | Random Forest, `threshold_f05` | 0,326 |

Com o mesmo GB + `top_k`, o F1 caía de 0,453 para 0,264 ao ocultar o treinador inicial. Isto confirma a ablação: **fornecer o treinador que começa a época é importante** (é o que a pasta `hockey_test_season/` faz).

---

## B.9 Análise de sensibilidade: alvo `turnover`

Com `turnover` (sai durante **ou** depois da época), a taxa base sobe para 35 %. Teste em 1990–2008 (18 épocas; 2009 não tem rótulo porque precisaria de 2010). Esta corrida foi feita com a versão anterior de 35 variáveis:

| Modelo | Avg. Precision | ROC AUC | F1 (top-k) |
|---|---|---|---|
| Regressão Logística | 0,426 | 0,580 | 0,420 |
| Random Forest | 0,403 | 0,551 | 0,426 |
| Gradient Boosting | 0,394 | 0,545 | 0,415 |
| SVM | **0,432** | 0,578 | 0,426 |
| Baseline "piores" | 0,358 | 0,494 | 0,358 |
| Baseline "ninguém" (taxa base) | 0,352 | 0,500 | 0 |

Os 4 modelos continuam a bater as baselines, mas o sinal é mais fraco (AUC ≈ 0,55–0,58) e os modelos mais simples ficam ligeiramente à frente. Os F1 absolutos são maiores só porque há mais positivos; o ganho face à taxa base é **menor** do que na definição principal. Relatório: [`outputs/coach_change/turnover/report.md`](outputs/coach_change/turnover/report.md).

---

## B.10 Previsão final para a época de teste (2010/11)

O Gradient Boosting é re-treinado com todas as épocas de 1967 a 2009 (938 equipas-época), com hiper-parâmetros afinados nas épocas 2005–2009 (`learning_rate=0.1, max_depth=2, max_iter=100`). As variáveis de 2010 usam as 30 equipas e os **treinadores iniciais reais** de `hockey_test_season/` (nenhum treinador assumido).

**Equipas previstas (risco ≥ 0,50), por ordem de risco:**

| Equipa | Risco bruto (GB) | Probabilidade calibrada | Mudou em 2010/11? |
|---|---|---|---|
| ATL — Atlanta Thrashers | 0,587 | 0,336 | não |
| NYI — New York Islanders | 0,579 | 0,322 | **sim** (Gordon → Capuano) |
| FLO — Florida Panthers | 0,576 | 0,318 | não |
| AND — Anaheim Ducks | 0,560 | 0,290 | não |
| NAS — Nashville Predators | 0,548 | 0,271 | não |
| TOR — Toronto Maple Leafs | 0,533 | 0,248 | não |
| NJD — New Jersey Devils | 0,527 | 0,239 | **sim** (MacLean → Lemaire) |
| CAR — Carolina Hurricanes | 0,502 | 0,206 | não |
| OTT — Ottawa Senators | 0,501 | 0,205 | não |

**Resultado:** 2 acertos, 7 falsos positivos, 0 mudanças falhadas → precisão 22,2 %, recall 100 %, **F1 0,364**.

As probabilidades calibradas permitem ler a previsão de forma direta:
- O modelo esperava **≈3,6 mudanças** em toda a liga (soma das 30 probabilidades); houve 2.
- Entre as 9 equipas assinaladas esperava **≈2,4 mudanças** (soma das 9 probabilidades), ou seja, uma precisão esperada de ≈27 %; houve 2 (22 %).
- Nenhuma equipa passa de 34 %: mesmo a equipa de maior risco tinha 2 em 3 hipóteses de **não** mudar.

| Regra / referência | Lista | Acertos | F1 |
|---|---|---|---|
| **GB + `p50`** (final) | 9 equipas acima | **2 / 2** | **0,364** |
| GB + `expected_count` (n = 4) | ATL, NYI, FLO, AND | 1 / 2 | 0,333 |
| GB + `top_k` (k = 5) | ATL, NYI, FLO, AND, NAS | 1 / 2 | 0,286 |
| Baseline "piores" (k = 5) | EDM, TOR, FLO, CBS, NYI | 1 / 2 | 0,286 |
| Escolha aleatória de 9 equipas | – | 0,6 esperados | P(apanhar as 2) = 8,3 % |

Cuidados na interpretação:

- Com só **2 mudanças reais**, um acerto a mais ou a menos muda o F1 de 0,36 para 0,18. O resultado é coerente com a validação (precisão ≈28 %, F1 esperado ≈0,28 pela seleção aninhada), mas uma época não chega para provar nada.
- Os riscos estão todos entre 0,50 e 0,59: o modelo vê várias equipas com risco parecido, e o corte em 0,50 é o que decide quantas entram.
- Os resultados reais de 2010/11 já eram públicos quando a configuração foi fixada, mas a escolha (modelo, regra, variáveis) baseou-se apenas na validação 1990–2009. A comparação com a NHL é uma verificação retrospetiva.

Ficheiros: [previsão](outputs/coach_change/official_test/2010/p50_33/final_predictions_2010.csv) · [verificação](outputs/coach_change/official_test/2010/p50_33/coach_change_evaluation_2010.csv) · [métricas](outputs/coach_change/official_test/2010/p50_33/test_metrics_2010.json).

### B.10.1 A época de teste pode ser qualquer ano depois de 2009

A pipeline não está presa a 2010. Funciona para **qualquer época de teste** e garante sempre a mesma regra: **nada da época de teste, nem de épocas posteriores, é usado** para treinar, afinar ou avaliar.

- Por omissão, o ano a prever é a época **a seguir à última época com resultados**.
- Se os CSV incluírem as linhas da época de teste (equipas e treinadores, sem resultados), o script **deteta sozinho** que é essa a época a prever.
- Pode também indicar-se o ano à mão: `--predict-year 2012`.

| Cenário | O que o script faz |
|---|---|
| CSV com as linhas da época de teste (sem resultados) | Usa os resultados até à época anterior e lê o **treinador que começa** a época (primeiro stint). Os rótulos dessa época são ignorados, mesmo que existam |
| Equipas e treinadores em ficheiros à parte (como `hockey_test_season/`) | `--roster Teams.csv --start-coaches Coaches.csv` |
| Só os dados atuais (até 2009) e um ano mais à frente (ex.: 2013) | Avisa que faltam épocas (2010–2012), usa 2009 como "época anterior" e assume que os treinadores de 2009 se mantêm |
| Um ano passado (ex.: `--predict-year 2008`) | Simula a previsão na véspera dessa época e, no fim, mostra quantas acertou |
| Treinador inicial em falta numa equipa | Usa o treinador que acabou a época anterior (`start_coach_assumed = 1`). Sem nenhum treinador inicial, passa para `--coach-mode unknown` |

Se faltarem épocas entre os dados e o ano de teste, as variáveis de "época anterior" ficam desatualizadas e a previsão perde qualidade. O script avisa quando isso acontece.

---

## B.11 Funcionamento do programa

```mermaid
flowchart TD
    A["CSV históricos"] --> B["Uma linha por equipa e época<br/>Alvo histórico: houve mudança?"]
    B --> C{"Treinador inicial disponível?"}
    C -->|Sim| D["Usar a identidade conhecida"]
    C -->|Não| E["Usar o treinador final da época anterior"]
    D --> F["Construir 33 variáveis de pré-época<br/>Equipa, organização e treinador"]
    E --> F
    F --> G["Validação walk-forward<br/>Treinar no passado e prever cada época histórica"]
    G --> H["Comparar modelos e regras<br/>(F1 agregado)"]
    H --> I["Re-treinar com as épocas anteriores à época alvo"]
    I --> J["Estimar o risco por equipa e aplicar a regra"]
    J --> K["Guardar a lista prevista e o risco por equipa"]
```

1. **Preparar os dados.** Cruza `Teams`, `Coaches`, `TeamSplits`, `SeriesPost`, `AwardsCoaches` e `Master` e calcula o alvo de cada equipa-época.
2. **Simular a informação da véspera.** Cada linha usa resultados, experiência e mudanças de épocas anteriores à sua, mais a identidade do treinador inicial.
3. **Treinar e comparar.** Para cada época histórica, os 4 modelos treinam com as épocas anteriores, afinam os hiper-parâmetros por AP e aprendem os limiares na validação interna.
4. **Prever a época alvo.** O modelo escolhido é re-treinado com todos os dados anteriores à época alvo. O CSV final guarda o risco e a decisão `predicted_change` de cada equipa; o JSON regista a lista, a regra, os hiper-parâmetros e as épocas de treino.

Com `--predict-only`, o programa salta a comparação histórica e usa o modelo (`--model`) e a regra (`--rule`) indicados. Continua a afinar os hiper-parâmetros e os limiares nas épocas anteriores à previsão.

---

## B.12 Melhorias face à primeira versão

| Aspeto | Versão anterior | Versão atual |
|---|---|---|
| Definição do alvo | "≥2 stints e ≥2 treinadores" (contava interinos que devolvem o lugar, ex.: OTT 2001) | Treinador inicial ≠ treinador final (conjuntos, trata co-treinadores) |
| Treinador | Treinador que **acabou a época anterior** | Treinador que **começa a época** (conhecido na véspera): carreira, antiguidade, despedimentos anteriores, prémios, ex-jogador, contratação de verão |
| Variáveis | 19, valores absolutos | 33, relativas à liga (z-scores/percentis), forma no fim da época, playoffs, seca de playoffs |
| Avaliação | Uma única época de teste (2009, só **3** mudanças) | Walk-forward em **19 épocas** (89 mudanças), com afinação interna também temporal |
| Treino | Desde 1917 | Desde 1967 (era moderna), com o histórico antigo usado só nas variáveis |
| Comparação | 3 algoritmos sem afinação | 4 modelos, cada um afinado em cada época, mais 2 baselines |
| Conjunto previsto | Limiar escolhido em 3 épocas | 5 regras comparadas em 19 épocas; escolha por F1 de validação, com estimativa sem viés por seleção aninhada |
| Probabilidades | Inflacionadas pelo `class_weight` | Calibração de Platt dentro do walk-forward (Brier do GB 0,187 → 0,137) |
| Análise | Métricas pontuais | IC por bootstrap de épocas, bootstrap emparelhado, Friedman, calibração, importância fora da amostra, ablação, seleção aninhada, sensibilidade ao alvo |
| Época de teste | Treinadores de 2010 assumidos | Treinadores iniciais reais de `hockey_test_season/` |

---

## B.13 Limitações e conclusões

**Limitações**

- **O problema é intrinsecamente difícil.** ROC AUC ≈ 0,63 significa que há sinal, mas a maior parte dos despedimentos depende de fatores fora dos dados: dono do clube, salários, lesões, balneário e, sobretudo, o **início da época atual**, que por definição não podemos usar.
- **Poucos positivos.** ≈5 mudanças por época: o F1 de uma época é muito instável. As conclusões devem apoiar-se nos resultados agregados e nos intervalos de confiança, não numa época isolada (incluindo 2010/11, com 2 mudanças).
- **Seleção otimista.** O F1 de 0,341 é o melhor de 20 pares na mesma validação. A seleção aninhada mostra que o valor a esperar em épocas novas é ≈0,28, e que a vantagem no F1 sobre a baseline "piores" não é significativa.
- **Calibração com poucos dados.** A calibração de Platt é aprendida em 5 épocas (≈150 equipas, ≈25–35 mudanças). Funciona bem no agregado, mas cada probabilidade individual tem incerteza.
- **Mudanças de regime.** A liga e a taxa de mudanças variaram ao longo do tempo; as variáveis relativas à liga atenuam, mas não eliminam, este efeito.

**Conclusões**

1. Os 4 modelos batem a baseline trivial e, na ordenação, a heurística "despede-se quem perdeu".
2. O **Gradient Boosting** é o melhor a ordenar o risco (AP 0,315, significativamente melhor do que a LR, a RF e a heurística) e tem o maior F1 (0,341 com `p50`). A estimativa sem viés do procedimento de seleção é F1 ≈0,28.
3. Depois de calibradas, as probabilidades são realistas e mostram o limite do problema: **nenhuma equipa passa de ≈35 % de probabilidade** de mudar de treinador antes de a época começar.
4. A maior parte do ganho vem de **saber quem é o treinador que começa a época**: o seu historial, há quanto tempo está no clube e se é uma contratação nova. Sem essas variáveis, os modelos não fazem melhor do que olhar para a tabela do ano anterior.
5. A relação entre antiguidade e despedimento **não é linear** (risco máximo à 3.ª–4.ª época), o que favorece modelos de árvores.
6. Na época de teste 2010/11, o modelo final assinalou 9 equipas e apanhou as 2 mudanças reais (F1 0,364). O modelo esperava ≈2,4 mudanças entre essas 9 equipas, o que está em linha com o resultado.

---

## B.14 Como correr

```powershell
# Experiência completa (≈7 min): validação 1990–2009, comparação, seleção aninhada, estatística,
# gráficos e previsão para 2010 (a regra automática escolhe GB + p50)
python predict_coach_changes.py --predict-year 2010 --roster hockey_test_season/Teams.csv --start-coaches hockey_test_season/Coaches.csv --coach-mode known

# Só a previsão final (rápido): configuração escolhida para a apresentação
python predict_coach_changes.py --data-dir raw_data --predict-year 2010 --roster hockey_test_season/Teams.csv --start-coaches hockey_test_season/Coaches.csv --coach-mode known --predict-only --model gradient_boosting --rule p50 --output-dir outputs/coach_change/official_test/2010/p50_33

# Análise de sensibilidade com a definição alternativa
python predict_coach_changes.py --label turnover --no-final --skip-ablation
```

Outras opções: `--data-dir`, `--label {in_season,any_in_season,turnover}`, `--predict-year`, `--predict-only`, `--model`, `--roster`, `--start-coaches`, `--coach-mode {auto,known,unknown}`, `--compare-coach-modes`, `--rule {auto,top_k,threshold_f1,threshold_f05,p50,expected_count}`, `--selection-metric {f1,f0.5}`, `--nested-burn-in`, `--test-from`, `--test-to`, `--output-dir`.

| Saída (`outputs/coach_change/<label>/<modo>/`) | Conteúdo |
|---|---|
| `report.md` | Relatório com todas as tabelas e figuras |
| `comparison.csv`, `per_season.csv`, `decision_comparison.csv` | Métricas agregadas (incluindo Brier bruto e calibrado), por época e por par modelo–regra |
| `nested_selection.csv`, `nested_summary.csv` | Par escolhido em cada época pela seleção aninhada e a sua avaliação |
| `bootstrap_ci.csv`, `paired_vs_best.csv` | Intervalos de confiança e comparações emparelhadas |
| `permutation_importance.csv`, `ablation_no_coach_features.csv` | Importância das variáveis e ablação |
| `backtest_predictions.csv`, `fold_details.csv` | Todas as previsões do walk-forward e os hiper-parâmetros/limiares de cada época |
| `final_predictions_<ano>.csv`, `final_selection_<ano>.json`, `final_model_<ano>.joblib` | Previsão final (risco bruto `p_*` e probabilidade calibrada `prob_*` de cada modelo), resumo (equipas, regra, k, calibração, n.º esperado de mudanças, épocas de treino) e modelo treinado |
| `dataset.csv` | Matriz de variáveis completa |

Os gráficos ficam em `plots/coach_change/<label>/<modo>/` (ex.: `plots/coach_change/in_season/known/`).
