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

## Protocolo atual para o objetivo b)

### Pipeline de treino e previsão

O programa estima, na véspera do primeiro jogo, o risco de cada equipa
mudar de treinador durante a época alvo. O diagrama mostra a execução normal
de `python predict_coach_changes.py`.

```mermaid
flowchart TD
    A["CSV históricos"] --> B["Uma linha por equipa e época<br/>Alvo histórico: houve mudança?"]
    B --> C{"Treinador inicial disponível?"}
    C -->|Sim| D["Usar a identidade conhecida"]
    C -->|Não| E["Usar o treinador final da época anterior, se disponível"]
    D --> F["Construir 35 variáveis de pré-época<br/>Equipa, organização, treinador e liga"]
    E --> F
    F --> G["Validação temporal<br/>Treinar no passado e prever cada época histórica"]
    G --> H["Selecionar o modelo e a regra<br/>F1 por omissão ou F0,5"]
    H --> I["Reajustar com as épocas anteriores à época alvo"]
    I --> J["Estimar o risco por equipa e aplicar a regra escolhida"]
    J --> K["Guardar a lista prevista e o risco por equipa"]
```

1. **Preparar os dados.** O código cruza `Teams`, `Coaches`, `TeamSplits`,
   `SeriesPost`, `AwardsCoaches` e `Master`. O alvo histórico padrão vale
   `1` quando nenhum treinador que iniciou a época continua no fim. Com
   `--label any_in_season`, também contam as substituições temporárias.
2. **Simular a informação da véspera.** Em modo automático, havendo algum nome
   inicial na época alvo, escolhe-se `known` e usa-se o treinador anterior nas
   equipas sem nome. Se todos os nomes iniciais estiverem em falta, usa-se
   `unknown`, que oculta os nomes iniciais também no histórico. Cada linha
   usa resultados, experiência e mudanças de épocas anteriores à sua.
3. **Treinar e comparar.** Para prever uma época histórica, cada um dos quatro
   classificadores (regressão logística, Random Forest, Gradient Boosting e
   SVM) treina com épocas anteriores. Em cada treino, os valores em falta são
   imputados pela mediana e, na regressão logística e no SVM, as variáveis são
   padronizadas. A validação interna escolhe os hiperparâmetros por *average
   precision* e ajusta os limiares por F1 e F0,5.
4. **Escolher como formar a lista.** O programa compara as decisões nas épocas
   históricas e escolhe, por omissão, o par modelo e regra com maior F1
   agregado. `top_k` escolhe as `k` equipas de maior risco, com `k` estimado
   pela frequência histórica de mudanças. As regras por limiar incluem as
   equipas cujo risco estimado atinge o valor ajustado.
5. **Prever a época alvo.** O programa volta a ajustar o modelo e os limiares
   com os dados elegíveis anteriores à época alvo. O CSV final guarda o risco
   estimado e a decisão `predicted_change` por equipa. O JSON regista a lista
   escolhida, a regra e as épocas usadas no treino.

Com `--predict-only`, o programa salta a comparação histórica entre modelos
e usa o modelo e a regra indicados. Continua a afinar os hiperparâmetros e os
limiares nas épocas anteriores à previsão.

### Cenários e resultados

A execução normal escolhe um modelo e uma regra para obter a lista de equipas
com base no **F1 da validação temporal**. `--selection-metric f0.5` dá mais peso
à precisão. A comparação inclui as regras `top_k`, `threshold_f1` e
`threshold_f05`. Os limiares são escolhidos nas previsões de validação interna
de cada divisão temporal. A época pedida em `--predict-year` fica reservada para
a previsão final.

- `--coach-mode known` usa o treinador inicial disponível. Os IDs do primeiro
  `stint` são ordenados para resolver empates sem recorrer a jogos disputados.
  Também se pode fornecer um CSV `tmID,coachID` com `--start-coaches`.
- `--coach-mode unknown` oculta o treinador inicial em cada época, incluindo
  no treino e na validação. Usa-se o treinador que terminou a última época
  disponível da equipa como aproximação. As variáveis sobre a troca entre épocas e a promoção de um
  interino ficam em falta quando se usa essa aproximação.
- Em modo automático, se houver algum treinador inicial da época alvo, usa-se
  o cenário `known` com a aproximação nas equipas em falta. Sem treinadores
  iniciais disponíveis, usa-se o cenário `unknown`.
- `--label in_season` exige que nenhum dos treinadores iniciais termine a época.
  `--label any_in_season` conta qualquer alteração entre os conjuntos de
  treinadores dos stints, incluindo uma substituição temporária seguida de
  regresso. Esta opção permite adaptar o alvo à definição do docente.

Para comparar os dois cenários nas mesmas cinco épocas históricas disponíveis
entre 2005 e 2009, reservando 2010:

```powershell
python predict_coach_changes.py --compare-coach-modes --predict-year 2010 --test-from 2005
python predict_coach_changes.py --compare-coach-modes --label any_in_season --predict-year 2010 --test-from 2005
```

Cada comparação guarda as métricas de todos os pares modelo–regra em
`outputs/coach_change/<label>/coach_modes/2010/coach_modes.csv`. O relatório
`coach_modes_report.md` mostra os vencedores por F1 e F0,5, bem como os
falsos positivos e as mudanças falhadas. São resultados de validação usados
para escolher o modelo e a regra.

Na execução com os dados do projeto (150 pares equipa–época ao longo das
cinco épocas), os melhores pares por F1 foram:

| Alvo | Treinador inicial | Modelo e regra | F1 | Mudanças detetadas | Falsos positivos | Mudanças falhadas |
|---|---|---|---:|---:|---:|---:|
| Mantém-se até ao fim | Conhecido | Gradient Boosting, top-k | 0,453 | 12 | 18 | 11 |
| Mantém-se até ao fim | Desconhecido | SVM, limiar F0,5 | 0,326 | 7 | 13 | 16 |
| Inclui temporárias | Conhecido | Gradient Boosting, top-k | 0,407 | 11 | 19 | 13 |
| Inclui temporárias | Desconhecido | Random Forest, limiar F0,5 | 0,326 | 7 | 12 | 17 |

Com a definição principal e o mesmo Gradient Boosting com top-k, o F1 passou
de 0,453 para 0,264 ao ocultar o treinador inicial. No cenário sem treinador
conhecido, o SVM com limiar F0,5 detetou as mesmas sete mudanças que esse
Gradient Boosting e reduziu os falsos positivos de 23 para 13. Na janela
avaliada, incluir as substituições temporárias aumentou de 23 para 24 as
mudanças observadas. O desempenho destes pares na época reservada é desconhecido.

Ao aplicar a 2010 o SVM com limiar F0,5 do cenário sem treinador inicial
conhecido, nenhuma das 30 equipas atingiu o limiar. A lista vazia e a ordenação
completa estão registadas em `outputs/coach_change/in_season/unknown/`.

Para gerar a previsão usando a validação do cenário selecionado:

```powershell
python predict_coach_changes.py --predict-year 2010 --test-from 2005 --skip-ablation
```

`--predict-only` usa o modelo indicado em `--model` (Gradient Boosting por
omissão) e a regra `top_k` por omissão. Usa `--rule` para aplicar outra regra
numa previsão rápida. As previsões e os relatórios ficam nas subpastas
`known` ou `unknown` de `outputs/coach_change/<label>/`, salvo se for indicada
outra pasta com `--output-dir`.

As secções B.1 a B.12 documentam a experiência original e os respetivos
resultados. O protocolo acima descreve a execução atual.

Esta parte explica a solução completa da tarefa (b): a definição do problema, as variáveis, os **4 modelos** comparados, o protocolo de avaliação, os resultados e a sua análise, e a previsão final.

Código:

| Ficheiro | Função |
|---|---|
| [`predict_coach_changes.py`](predict_coach_changes.py) | Script principal: corre a experiência completa, gera relatório, gráficos e previsão final |
| [`coach_change/data.py`](coach_change/data.py) | Lê as tabelas e constrói uma linha por equipa-época, com o alvo |
| [`coach_change/features.py`](coach_change/features.py) | Constrói as variáveis de pré-época (só passado) |
| [`coach_change/models.py`](coach_change/models.py) | Os 4 modelos, as grelhas de hiper-parâmetros e as 2 baselines |
| [`coach_change/evaluation.py`](coach_change/evaluation.py) | Avaliação *walk-forward*, regras de decisão, métricas, bootstrap, testes estatísticos, importância |
| [`coach_change/report.py`](coach_change/report.py) | Gráficos e tabelas do relatório |
| [`tests/test_coach_change.py`](tests/test_coach_change.py) | Testes da definição do alvo e da ausência de fuga de informação |

Esta versão substitui a primeira versão (`coach_model.py` / `coach_experiment.py`), que continua disponível no histórico do git. As diferenças principais estão na secção B.10.

---

## B.1 O problema

O enunciado pede "o conjunto de equipas que vão mudar de treinador" na época de teste, assumindo que a previsão é feita **na véspera do primeiro jogo**.

Na véspera do primeiro jogo, o treinador que vai começar a época **já é conhecido** (as contratações de verão já aconteceram). Por isso, a única mudança que ainda é incerta é uma **mudança durante a época**: o treinador que começa a época é despedido (ou sai) antes do fim.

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
- **Interinos que devolvem o lugar não contam.** OTT 2001: Martin → Neilson (2 jogos) → Martin. O treinador que começa é o que acaba, logo `mudança = 0`. A versão anterior contava isto como mudança.
- Linhas com `g = 0` (stints sem jogos) são ignoradas.

Estes três casos estão cobertos por testes unitários.

### Definição alternativa (`turnover`, análise de sensibilidade)

`turnover = 1` se o treinador que começa a época `t` **não é** o que começa a época `t+1` (despedido durante a época **ou** no final). É uma interpretação mais larga de "mudar de treinador". Não é a principal porque inclui decisões tomadas depois do fim da época. Foi usada só para verificar se as conclusões se mantêm (secção B.8).

### Quão frequente é?

![Taxa de mudanças por época](plots/coach_change/in_season/change_rate_by_season.png)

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

---

## B.3 Variáveis (35)

**Regra de ouro:** cada variável da linha (equipa, época `t`) só pode usar informação que existe **na véspera do primeiro jogo da época `t`**. Isto significa: resultados das épocas `< t` e a **identidade** do treinador que começa a época `t`. Nada dos jogos da época `t` é usado: nem `g`/`w` do treinador nessa época, nem quantos stints teve.

Isto é verificado por um teste: apagam-se os resultados e as mudanças de treinador de 2008 e 2009 e confirma-se que as variáveis de 2008 ficam **exatamente iguais**.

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

### Liga (2)

| Variável | Significado |
|---|---|
| `league_change_rate_last5` | Taxa de mudanças na liga nas 5 épocas anteriores (tendência da época) |
| `league_teams` | Número de equipas na liga |

### O que os dados mostram antes de qualquer modelo

![Taxa de mudança por variável](plots/coach_change/in_season/change_rate_by_feature.png)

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

## B.4 Os 4 modelos

Escolhemos quatro famílias de modelos com pressupostos diferentes, para que a comparação seja informativa:

| Modelo | Tipo | Porquê | Hiper-parâmetros afinados |
|---|---|---|---|
| **Regressão Logística** | Linear, probabilístico | Referência simples e interpretável. Os coeficientes dão o efeito de cada variável | `C` ∈ {0.003, 0.01, 0.03, 0.1, 0.3, 1} (regularização L2) |
| **Random Forest** | Ensemble de árvores (*bagging*) | Captura não-linearidades e interações; robusto a ruído | `max_depth` ∈ {3, 6, ∞}, `min_samples_leaf` ∈ {5, 20}; 300 árvores |
| **Gradient Boosting** (`HistGradientBoosting`) | Ensemble de árvores (*boosting*) | Normalmente o melhor em dados tabulares; trata valores em falta | `learning_rate` ∈ {0.03, 0.1}, `max_depth` ∈ {2, 3}, `max_iter` ∈ {100, 250} |
| **SVM (kernel RBF)** | Margem máxima, não-linear | Abordagem geométrica diferente das árvores; probabilidades calibradas por Platt | `C` ∈ {0.1, 0.3, 1, 3}, `gamma` ∈ {scale, 0.01} |

Todos usam `class_weight="balanced"` por causa do desequilíbrio (≈20 % de positivos): os erros na classe rara pesam mais no treino.

### Baselines (não são modelos treinados, servem de referência)

| Baseline | Regra |
|---|---|
| **Ninguém muda** | Prevê sempre "sem mudança". Accuracy de ≈83 % mas F1 = 0, o que mostra que a accuracy não serve aqui |
| **Piores da época anterior** | As *k* equipas com menos pontos na época anterior. É a heurística "despede-se quem perde" |

Um modelo só é útil se for claramente melhor do que a segunda baseline.

---

## B.5 Protocolo de avaliação: *walk-forward*

Os dados são **temporais**. Uma divisão aleatória treino/teste deixaria o modelo "ver o futuro" (ex.: treinar com 2008 e testar em 2003), por isso não é válida. Usamos uma **avaliação walk-forward** (rolling origin), que simula exatamente a situação real, época a época:

```text
Para cada época de teste T = 1990, 1991, …, 2009   (19 épocas, 522 equipas-época, 89 mudanças)

  treino = épocas 1967 … T-1
  ┌──────────────────────────────────────────────────────────┐
  │ 1) Afinação (validação interna, também walk-forward)     │
  │    para cada combinação de hiper-parâmetros:             │
  │      prever T-5 com modelo treinado até T-6              │
  │      prever T-4 com modelo treinado até T-5              │
  │      …                                                   │
  │      prever T-1 com modelo treinado até T-2              │
  │    escolher a combinação com maior Average Precision     │
  │ 2) Aprender o limiar de decisão nessas previsões         │
  │ 3) Re-treinar com TODAS as épocas até T-1                │
  │ 4) Prever a época T  (só agora se olha para T)           │
  └──────────────────────────────────────────────────────────┘
```

Consequências:

- **Nenhuma decisão** (hiper-parâmetros, limiar, pré-processamento) usa a época que está a ser avaliada.
- O modelo é re-treinado 19 vezes. Os hiper-parâmetros podem mudar de época para época (o relatório mostra quais foram escolhidos e quantas vezes).
- As 19 épocas dão 522 previsões fora da amostra. É uma estimativa muito mais estável do que avaliar numa só época (2009 tem apenas 3 mudanças).

### Métricas

| Métrica | O que mede | Nota |
|---|---|---|
| **Average Precision (PR-AUC)** | Qualidade da ordenação do risco, com foco nos positivos | **Métrica principal** para escolher o modelo. Valor aleatório = taxa base (0,17) |
| ROC AUC | Probabilidade de uma equipa que muda ter score maior do que uma que não muda | 0,5 = aleatório |
| Brier score | Erro quadrático das probabilidades (calibração) | Menor é melhor. Prever sempre 0,17 dá ≈0,141 |
| Precision / Recall / **F1** | Qualidade do **conjunto** de equipas previsto | É o que o enunciado pede |

### Do risco ao conjunto de equipas: regras de decisão

O modelo dá uma probabilidade, mas o enunciado pede um **conjunto**. Comparámos três regras:

| Regra | Definição |
|---|---|
| **top-k** (escolhida) | As *k* equipas com maior risco, com *k* = taxa histórica das últimas 10 épocas × n.º de equipas (≈5 em 30) |
| limiar-F1 | Probabilidade ≥ limiar que maximizou o F1 na validação interna |
| p ≥ 0,5 | Limiar fixo de 0,5 |

A regra **top-k** foi fixada por desenho e não escolhida pelos resultados do teste, por três razões:

1. Não depende da calibração das probabilidades. Com `class_weight="balanced"` as probabilidades estão inflacionadas, e a SVM (calibrada por Platt) nunca passa de 0,5.
2. Prevê um número realista de mudanças.
3. Usa o mesmo *k* para todos os modelos, por isso o F1 compara apenas a **capacidade de ordenar** as equipas.

---

## B.6 Análise estatística

Com tão poucos positivos por época, é preciso saber se as diferenças entre modelos são reais ou ruído. Usámos três ferramentas:

1. **Intervalos de confiança de 95 % por bootstrap**: reamostram-se **épocas inteiras** (não linhas, porque as equipas da mesma época não são independentes) 1000 vezes.
2. **Bootstrap emparelhado** contra o melhor modelo: em cada reamostragem calcula-se a diferença entre dois modelos **nas mesmas épocas**. Se o intervalo da diferença não contém 0, a diferença é consistente.
3. **Teste de Friedman** sobre a AP de cada época (teste não-paramétrico clássico para comparar vários classificadores em vários conjuntos de dados), com o rank médio de cada modelo.

Além disso:

- **Importância por permutação, fora da amostra**: em cada época de teste baralha-se uma variável (ou um grupo inteiro) e mede-se quanto desce a AP. Mede o que cada modelo realmente usa para prever dados novos.
- **Ablação**: repete-se toda a experiência **sem as variáveis do treinador**.

---

## B.7 Resultados

Todos os números são previsões **fora da amostra** em 1990–2009 (19 épocas, 522 equipas-época, 89 mudanças, taxa base 17,0 %). Relatório completo gerado automaticamente: `outputs/coach_change/in_season/report.md`.

### Tabela principal

| Modelo | Avg. Precision | ROC AUC | Brier | Precision (top-k) | Recall (top-k) | **F1 (top-k)** | Acertos / previstos |
|---|---|---|---|---|---|---|---|
| Regressão Logística | 0.232 | **0.603** | 0.208 | 0.245 | 0.258 | 0.251 | 23 / 94 |
| Random Forest | 0.244 | 0.567 | 0.179 | 0.255 | 0.270 | 0.262 | 24 / 94 |
| **Gradient Boosting** | **0.301** | 0.591 | 0.187 | 0.298 | 0.315 | 0.306 | 28 / 94 |
| SVM (RBF) | 0.264 | 0.592 | **0.140** | **0.309** | **0.326** | **0.317** | 29 / 94 |
| Baseline: ninguém muda | 0.170 | 0.500 | – | 0 | 0 | 0 | 0 / 0 |
| Baseline: piores da época anterior | 0.222 | 0.578 | – | 0.255 | 0.270 | 0.262 | 24 / 94 |

![Métricas com intervalos de confiança](plots/coach_change/in_season/metrics_with_ci.png)

![Curvas precision-recall](plots/coach_change/in_season/pr_curves.png)

### Interpretação

**1. O Gradient Boosting é o melhor a ordenar o risco.** Tem a maior Average Precision (0.301, quase o dobro da taxa base de 0.17). O bootstrap emparelhado confirma que é melhor do que:

| Comparação (AP) | Diferença | IC 95 % | Conclusão |
|---|---|---|---|
| GB − Regressão Logística | +0.070 | [+0.013, +0.133] | GB melhor |
| GB − Random Forest | +0.059 | [+0.008, +0.116] | GB melhor |
| GB − baseline "piores" | +0.081 | [+0.002, +0.169] | GB melhor (por pouco) |
| GB − SVM | +0.040 | [−0.020, +0.106] | Sem diferença clara |

A curva PR mostra de onde vem a vantagem: entre as equipas de **maior risco** (recall baixo), o GB atinge precisões de 40–60 %. Ou seja, quando o modelo está "muito convencido", acerta bastante mais do que a média.

**2. Ao nível do conjunto (F1 top-k), GB e SVM estão empatados.** A SVM acerta em 29 mudanças e o GB em 28, de 94 previsões cada. A diferença (+0.010, IC [−0.054, +0.077]) não é significativa. Ambos são melhores do que a baseline "piores" (24 acertos), mas os intervalos sobrepõem-se.

**3. As diferenças por época não são significativas.** No teste de Friedman sobre a AP por época, p = 0.196. Ranks médios (1 = melhor): GB 2.55, SVM 2.60, RF 2.95, LR 3.32, baseline 3.58. A ordem é a mesma das métricas agregadas, mas com 19 épocas e ≈5 mudanças por época a variância é enorme:

![F1 por época](plots/coach_change/in_season/f1_per_season.png)

Há épocas em que todos os modelos falham (1992) e outras em que todos acertam metade (1993, 1994, 2006). Uma parte grande dos despedimentos não é previsível com estes dados.

**4. Calibração: só a SVM dá probabilidades realistas.**

![Calibração](plots/coach_change/in_season/calibration.png)

O Brier da SVM (0.140) é igual ao de prever sempre a taxa base (≈0.141). Os outros são piores porque `class_weight="balanced"` desloca as probabilidades para cima: o GB diz "60 %" a equipas cujo risco real é ≈30 %. Por isso as probabilidades devem ser lidas como **ordenação do risco** e não como probabilidades literais. Por isso também a regra top-k é a mais adequada.

**5. Regras de decisão.**

![Regras de decisão](plots/coach_change/in_season/decision_rules.png)

- O **limiar-F1** dá F1 parecido ou ligeiramente superior (0.30–0.33), mas fá-lo prevendo **muitas** mudanças: a LR prevê 253 (para 89 reais), com recall alto e precisão baixa. Os limiares aprendidos também são instáveis (no GB variam entre 0.06 e 0.64 de época para época).
- **p ≥ 0,5** é imprevisível: a SVM nunca prevê nenhuma mudança e a LR prevê 158.
- O **top-k** é estável e dá um conjunto com o tamanho certo.

### O que o modelo aprendeu (importância por permutação)

![Importância — Gradient Boosting](plots/coach_change/in_season/importance_gradient_boosting.png)

| Grupo de variáveis | GB | LR | RF | SVM |
|---|---|---|---|---|
| Equipa | 0.106 | 0.038 | 0.049 | 0.072 |
| **Treinador** | 0.098 | 0.027 | 0.046 | 0.037 |
| Organização | 0.002 | 0.021 | 0.012 | 0.034 |
| Liga | 0.000 | 0.000 | 0.000 | 0.000 |

- O GB baseia-se em **duas** fontes de informação: o rendimento da equipa e o perfil do treinador.
- A variável mais importante do GB é **`coach_team_tenure`** (antiguidade na equipa). É precisamente a relação não-linear da secção B.3, que a LR não consegue usar.
- Seguem-se `points_z_change` (a equipa piorou?), `prev_win_rate`, `prev_ga_z` (defesa fraca) e `coach_awards` (treinadores premiados são mais protegidos).
- A LR apoia-se em `prev_made_playoffs`, `offseason_change` e `coach_career_points_pct`, que são efeitos lineares simples.
- As variáveis de liga não ajudam nenhum modelo.

### Ablação: sem as variáveis do treinador

| Modelo | AP (todas) | AP (sem treinador) | ROC AUC (todas → sem) |
|---|---|---|---|
| Regressão Logística | 0.232 | 0.209 | 0.603 → 0.573 |
| Random Forest | 0.244 | 0.200 | 0.567 → 0.556 |
| **Gradient Boosting** | **0.301** | **0.195** | 0.591 → 0.529 |
| SVM | 0.264 | 0.221 | 0.592 → 0.565 |

Sem as variáveis do treinador **todos os modelos pioram**, e ficam ao nível da baseline "piores da época anterior" (AP 0.222). **As variáveis sobre o treinador que começa a época são o principal contributo desta solução.** Saber só como a equipa jogou no ano anterior não chega.

---

## B.8 Análise de sensibilidade: definição alternativa do alvo (`turnover`)

Com `turnover` (despedido durante **ou** depois da época), a taxa base sobe para 35 %. Teste em 1990–2008 (18 épocas; a 2009 não tem rótulo porque precisa de 2010):

| Modelo | Avg. Precision | ROC AUC | F1 (top-k) |
|---|---|---|---|
| Regressão Logística | 0.426 | 0.580 | 0.420 |
| Random Forest | 0.403 | 0.551 | 0.426 |
| Gradient Boosting | 0.394 | 0.545 | 0.415 |
| SVM | **0.432** | 0.578 | 0.426 |
| Baseline "piores" | 0.358 | 0.494 | 0.358 |
| Baseline "ninguém" (taxa base) | 0.352 | 0.500 | 0 |

As conclusões gerais mantêm-se: os 4 modelos batem as baselines e o sinal é moderado (AUC ≈ 0.55–0.58). Com esta definição, os modelos mais simples (LR, SVM) ficam ligeiramente à frente. Os números absolutos de F1 são maiores só porque há mais positivos; o ganho relativo face à taxa base é **menor** do que na definição principal. Relatório: `outputs/coach_change/turnover/report.md`.

---

## B.9 Previsão final para a época de teste (2010)

**Modelo escolhido: Gradient Boosting** (maior Average Precision no walk-forward, que era o critério definido à partida) com a **regra top-k**. É re-treinado com todas as épocas de 1967 a 2009 (938 equipas-época), com hiper-parâmetros afinados nas épocas 2005–2009 (`learning_rate=0.03, max_depth=3, max_iter=100`). k = 5 (taxa das últimas 10 épocas × 30 equipas).

**Equipas previstas para mudar de treinador durante a época 2010:**

| Equipa | Risco (GB) |
|---|---|
| ATL — Atlanta Thrashers | 0.68 |
| NYI — New York Islanders | 0.66 |
| TBL — Tampa Bay Lightning | 0.66 |
| CAR — Carolina Hurricanes | 0.65 |
| TOR — Toronto Maple Leafs | 0.64 |

(Os riscos estão inflacionados pelo `class_weight`, ver B.7 ponto 4. O que interessa é a ordem.) A lista completa, com a probabilidade de cada um dos 4 modelos, está em `outputs/coach_change/in_season/final_predictions_2010.csv`.

**Pressuposto importante:** os dados acabam em 2009, por isso não sabemos quem começa 2010 em cada equipa. Por omissão assume-se que o treinador que terminou 2009 continua (`start_coach_assumed = 1`).

### B.9.1 A época de teste pode ser qualquer ano depois de 2009

A pipeline não está presa a 2010. Funciona para **qualquer época de teste** e garante sempre a mesma regra: **nada da época de teste, nem de épocas posteriores, é usado** para treinar, afinar ou avaliar.

**Como é escolhido o ano a prever**

- Por omissão é a época **a seguir à última época com resultados** (equipas com jogos e vitórias preenchidos).
- Se o professor juntar aos CSV as linhas da época de teste (equipas e treinadores, mas sem resultados), o script **deteta sozinho** que é essa a época a prever.
- Pode também indicar-se o ano à mão: `--predict-year 2012`.

**O que acontece em cada cenário**

| Cenário | O que o script faz |
|---|---|
| Dados novos com as linhas da época de teste (sem resultados) | Usa os resultados até à época anterior. Lê de `Coaches.csv` o **treinador que começa** a época (primeiro stint) de cada equipa. Os rótulos dessa época são ignorados, mesmo que existam |
| Dados novos com todas as épocas até à anterior ao teste | Tudo é usado normalmente: treino até à época anterior, afinação nas 5 últimas |
| Só os dados atuais (até 2009) e um ano mais à frente (ex.: 2013) | Avisa que faltam épocas (2010–2012). Usa 2009 como "época anterior" e assume que os treinadores e as equipas de 2009 se mantêm |
| Um ano passado (ex.: `--predict-year 2008`) | Simula a previsão como se fosse a véspera dessa época e mostra no fim quantas acertou (ex.: 2008 → 4 certas em 6) |

Testes feitos a esta funcionalidade:

- Simulámos que o professor dava 2009 como época de teste: tirámos os resultados de 2009 e deixámos só o treinador inicial de cada equipa.
- O script detetou 2009 como alvo, usou os treinadores reais e deu **exatamente a mesma previsão** que a simulação de 2009 feita com os dados completos.
- Isto confirma que a previsão não depende de nada da própria época de teste.

**Opções úteis quando chegarem os dados de teste**

```powershell
# Pasta com os CSV novos (mesmo formato de raw_data/); deteta o ano automaticamente
python predict_coach_changes.py --data-dir dados_teste

# Previsão rápida (≈30 s): só treina o modelo escolhido (Gradient Boosting) e prevê, sem backtest
python predict_coach_changes.py --data-dir dados_teste --predict-only

# Ano explícito; treinadores iniciais e equipas, se não vierem nos CSV
python predict_coach_changes.py --predict-year 2012 --start-coaches treinadores.csv   # colunas: tmID,coachID
python predict_coach_changes.py --predict-year 2012 --roster equipas.csv              # colunas: tmID[,franchID,name]
```

Saber os treinadores reais é importante: as variáveis `offseason_change` e `coach_*` (contratações de verão, antiguidade, carreira) são das mais informativas (ver a ablação em B.7). Se faltarem épocas entre os dados e o ano de teste, as variáveis de "época anterior" ficam desatualizadas e a previsão perde qualidade. O script avisa quando isso acontece.

---

## B.10 Melhorias face à primeira versão

| Aspeto | Versão anterior | Versão atual |
|---|---|---|
| Definição do alvo | "≥2 stints e ≥2 treinadores" (contava interinos que devolvem o lugar, ex.: OTT 2001) | Treinador inicial ≠ treinador final (conjuntos, trata co-treinadores) |
| Treinador | Treinador que **acabou a época anterior** | Treinador que **começa a época** (conhecido na véspera): carreira, antiguidade, despedimentos anteriores, prémios, ex-jogador, contratação de verão |
| Variáveis | 19, valores absolutos | 35, relativas à liga (z-scores/percentis), forma no fim da época, playoffs, seca de playoffs |
| Avaliação | Uma única época de teste (2009, só **3** mudanças) | Walk-forward em **19 épocas** (89 mudanças), com afinação interna também temporal |
| Treino | Desde 1917 | Desde 1967 (era moderna), com o histórico antigo usado só nas variáveis |
| Comparação | 3 algoritmos sem afinação dos hiper-parâmetros | 4 modelos, cada um afinado em cada época, mais 2 baselines |
| Conjunto previsto | Limiar escolhido em 3 épocas | Regra top-k estável, comparada com limiar-F1 e p ≥ 0,5 |
| Análise | Métricas pontuais | IC por bootstrap de épocas, bootstrap emparelhado, Friedman, calibração, importância fora da amostra, ablação, sensibilidade ao alvo |
| Fuga de informação | Não testada | Testes unitários |

---

## B.11 Limitações e conclusões

**Limitações**

- **O problema é intrinsecamente difícil.** ROC AUC ≈ 0.6 significa que há sinal, mas a maior parte dos despedimentos depende de fatores fora dos dados: dono do clube, salários, lesões, conflitos no balneário e, sobretudo, o **início da época atual**, que por definição não podemos usar.
- **Poucos positivos.** ≈5 mudanças por época: o F1 de uma época individual é muito instável (vale 0 ou 0.5 com um acerto de diferença). As conclusões devem apoiar-se nos resultados agregados e nos intervalos de confiança, não numa época isolada.
- **Probabilidades não calibradas** (exceto SVM). Se forem precisas probabilidades realistas, seria preciso calibrá-las (ex.: `CalibratedClassifierCV` ou regressão isotónica dentro do walk-forward).
- **Mudanças de regime.** A taxa de mudanças e a liga mudaram ao longo do tempo. A variável `league_change_rate_last5` tentava captar isto, mas não ajudou.
- **2010 assume a continuidade dos treinadores**, até serem fornecidos os dados reais.

**Conclusões**

1. Os 4 modelos batem a baseline trivial e, em média, a heurística "despede-se quem perdeu".
2. O **Gradient Boosting** é o melhor a ordenar o risco (AP 0.301, significativamente melhor do que a LR, a RF e a heurística). A **SVM** é estatisticamente equivalente no conjunto final e é a única bem calibrada.
3. A maior parte do ganho vem de **saber quem é o treinador que começa a época**: o seu historial, há quanto tempo está no clube e se é uma contratação nova. Sem essas variáveis, os modelos não fazem melhor do que olhar para a tabela do ano anterior.
4. A relação entre antiguidade e despedimento **não é linear** (o risco é máximo à 3.ª–4.ª época), o que favorece modelos de árvores.

---

## B.12 Como correr

```powershell
# Experiência completa (≈6 min): backtest, comparação, estatística, gráficos e previsão para 2010
python predict_coach_changes.py

# Análise de sensibilidade com a definição alternativa
python predict_coach_changes.py --label turnover --no-final --skip-ablation

# Testes (definição do alvo e ausência de fuga de informação)
python -m unittest discover -s tests -v
```

Outras opções: `--data-dir`, `--predict-year`, `--predict-only`, `--model`, `--start-coaches`, `--roster`, `--test-from`, `--test-to`, `--first-train-season`, `--inner-seasons`, `--rule {top_k,threshold_f1,p50}`, `--bootstrap`, `--n-jobs` (ver B.9.1).

| Saída (`outputs/coach_change/<label>/`) | Conteúdo |
|---|---|
| `report.md` | Relatório com todas as tabelas e figuras |
| `comparison.csv`, `per_season.csv` | Métricas agregadas e por época |
| `bootstrap_ci.csv`, `paired_vs_best.csv` | Intervalos de confiança e comparações emparelhadas |
| `permutation_importance.csv`, `ablation_no_coach_features.csv` | Importância das variáveis e ablação |
| `backtest_predictions.csv`, `fold_details.csv` | Todas as previsões do walk-forward e os hiper-parâmetros/limiares de cada época |
| `final_predictions_<ano>.csv`, `final_selection_<ano>.json`, `final_model_<ano>.joblib` | Previsão final, resumo (equipas, k, épocas em falta, acertos se o ano já for conhecido) e modelo treinado |
| `dataset.csv` | Matriz de variáveis completa |

Os gráficos ficam em `plots/coach_change/<label>/`.
