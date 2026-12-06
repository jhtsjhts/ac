# Registo de experiências — mudanças de treinador (objetivo b)

## Versão para apresentar

**Configuração escolhida:** Gradient Boosting, 33 variáveis de pré-época,
treinador inicial conhecido e limiar fixo de **0,50** para selecionar as equipas.

**Critério de escolha:** maior F1 agregado nas 19 épocas de validação, de
1990/91 a 2009/10. O F1 dá o mesmo peso à precisão e ao recall, o que se
ajusta à avaliação da lista pedida no objetivo b). A Average Precision
complementa a análise da ordenação por risco.

Na validação, a configuração escolhida obteve **F1 de 0,341**, **precisão de
28,4%** e **recall de 42,7%**. Acertou 38 das 89 mudanças reais. O `top_k`
obteve F1 de 0,328 no período completo e de 0,491 nas cinco épocas mais
recentes, face a 0,471 do limiar fixo nesse recorte. A diferença entre as
duas regras no período completo é pequena. O intervalo de 95% da diferença
de F1, por reamostragem das mesmas épocas, é aproximadamente
**[−0,023, 0,048]**.

## Condições da comparação

O objetivo é prever, antes do primeiro jogo, o conjunto de equipas que vão
mudar de treinador durante a época. Na definição padrão (`in_season`), há
mudança se nenhum dos treinadores iniciais continuar como treinador no fim.

As três primeiras experiências usam **Gradient Boosting**, e a quarta
compara os quatro classificadores. Todas usam o cenário com
**treinadores iniciais conhecidos** e validação temporal. Para cada época
avaliada, o modelo é treinado e afinado com épocas anteriores. O período
completo, **1990/91 a 2009/10**, tem 19 épocas, 522 pares equipa–época e 89
mudanças observadas. O recorte mais recente, **2005/06 a 2009/10**, tem 5
épocas, 150 pares equipa–época e 23 mudanças. O recorte está incluído no
período completo.

**F1** avalia a lista produzida pela regra de decisão, combinando a precisão
dos alertas e a proporção de mudanças reais detetadas. **Average Precision**
(AP) resume a qualidade da ordenação das equipas por risco, sem fixar
quantas são assinaladas. As tabelas agregam as previsões de cada período.
Os resultados observados de **2010/11** são apresentados separadamente.

## 1. Janela de 5 vs. 10 épocas para calcular `k`

Com as 35 variáveis da versão de referência, mantiveram-se as mesmas
estimativas de risco e a mesma ordenação por época. Só mudou a janela usada
pela regra `top_k` para estimar quantas equipas assinalar:

```text
k = máximo(1, arredondar(taxa histórica de mudanças × número de equipas da época alvo))
```

| Épocas de validação | Janela para `k` | Alertas | Acertos | Falsos positivos | Precisão | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1990–2009 | 10 épocas | 94 | 28 | 66 | 29,8% | 31,5% | 0,306 |
| 1990–2009 | 5 épocas | 91 | 29 | 62 | 31,9% | 32,6% | **0,322** |
| 2005–2009 | 10 épocas | 30 | 12 | 18 | 40,0% | 52,2% | 0,453 |
| 2005–2009 | 5 épocas | 29 | 12 | 17 | 41,4% | 52,2% | **0,462** |

A janela de 5 épocas obteve um ganho de F1 de 0,016 no período completo.
O intervalo de 95% da diferença, estimado por reamostragem das épocas em
pares, foi aproximadamente **[−0,016, 0,049]**. Nas cinco épocas mais
recentes, a única alteração em `k` ocorreu em 2009/10, quando a lista
passou de seis para cinco equipas e perdeu um falso positivo.

**Decisão:** manter 10 épocas na configuração principal e apresentar a
janela de 5 como análise de sensibilidade. Em 2010/11, as duas janelas
resultam em `k = 5` e, para a mesma ordenação, selecionam as mesmas equipas.

[Métricas agregadas](outputs/coach_change/in_season/k_window_analysis/summary.csv) · [Resultados por época](outputs/coach_change/in_season/k_window_analysis/by_season.csv)

## 2. Histórico do treinador no clube

Compararam-se as 35 variáveis de referência com uma versão de 37 que
acrescentava duas medidas do treinador que inicia a época:

- `coach_team_games` conta os jogos da fase regular que já orientou naquela
  franquia em épocas anteriores, incluindo períodos em que usava outro
  código de equipa.
- `coach_team_win_rate` calcula a proporção de vitórias nesses jogos quando
  há resultados registados. Para um treinador com zero jogos na equipa,
  a taxa fica em falta.

As variantes foram avaliadas nas mesmas épocas, com a mesma grelha de
afinação e o mesmo `k` em cada época.

| Épocas de validação | Variáveis | Alertas | Acertos | Falsos positivos | AP | F1 |
|---|---|---:|---:|---:|---:|---:|
| 1990–2009 | 35 de referência | 94 | 28 | 66 | **0,301** | 0,306 |
| 1990–2009 | 37, com histórico no clube | 94 | 30 | 64 | 0,294 | **0,328** |
| 2005–2009 | 35 de referência | 30 | 12 | 18 | **0,442** | 0,453 |
| 2005–2009 | 37, com histórico no clube | 30 | 12 | 18 | 0,425 | 0,453 |

As duas variáveis acrescentaram dois acertos no período completo. Nas cinco
épocas mais recentes, os totais de acertos e falsos positivos ficaram iguais.
A AP desceu nos dois períodos. O intervalo de 95% da diferença de F1 no
período completo foi aproximadamente **[0,000, 0,054]**.

**Decisão:** manter estas duas variáveis como experiência separada. Os
resultados da tabela foram obtidos com a base antiga de 35 variáveis. A
combinação das duas variáveis novas com a base atual de 33 ainda não foi
avaliada neste registo. O comando abaixo usa a base instalada no código
no momento da execução, pelo que agora compara **33 vs. 35**.

```powershell
python compare_coach_team_features.py
```

[Comparação original de 35 vs. 37](outputs/coach_change/in_season/coach_team_experiment/comparison.csv) · [Intervalos das diferenças](outputs/coach_change/in_season/coach_team_experiment/paired_intervals.csv)

## 3. Remoção das duas variáveis da liga

Foram retiradas `league_change_rate_last5` (taxa de mudanças da liga nas
cinco épocas anteriores) e `league_teams` (número de equipas na liga). A
importância por permutação destas variáveis era zero, mas eram constantes
entre equipas da mesma época. O baralhamento dentro de uma época mantinha
os valores iguais. Por isso, a remoção foi avaliada voltando a treinar
o modelo, nas mesmas épocas e com a mesma regra `top_k`.

| Épocas de validação | Variáveis | Alertas | Acertos | Falsos positivos | AP | F1 |
|---|---|---:|---:|---:|---:|---:|
| 1990–2009 | 35, com as variáveis da liga | 94 | 28 | 66 | 0,301 | 0,306 |
| 1990–2009 | 33, sem as variáveis da liga | 94 | 30 | 64 | **0,315** | **0,328** |
| 2005–2009 | 35, com as variáveis da liga | 30 | 12 | 18 | **0,442** | 0,453 |
| 2005–2009 | 33, sem as variáveis da liga | 30 | 13 | 17 | 0,416 | **0,491** |

**Decisão:** manter as **33 variáveis**. A lista obteve um F1 histórico
superior nos dois períodos, com ganhos modestos. A AP melhorou no período
completo e desceu nas cinco épocas mais recentes. As medidas da equipa
relativas à liga, como `prev_points_z`, continuam na pipeline.

[Comparação de 35 vs. 33](outputs/coach_change/in_season/no_league/comparison.csv) · [Resultados por época com 33 variáveis](outputs/coach_change/in_season/no_league/per_season.csv)

## 4. Comparação dos quatro modelos e das regras com 33 variáveis

Os quatro classificadores foram novamente avaliados nas mesmas 19 épocas,
com as 33 variáveis e os treinadores iniciais conhecidos. Para cada modelo
compararam-se `top_k`, o limiar fixo de 0,50 (`p50`) e os limiares
ajustados por F1 e por F0,5. Os limiares ajustados foram aprendidos nas
divisões internas, antes da respetiva época de validação. Em cada tabela,
as duas baselines foram avaliadas nas mesmas equipas e épocas.

| Modelo ou baseline | Melhor regra por F1 em 1990–2009 | Alertas | Acertos | Falsos positivos | Precisão | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | Limiar fixo de 0,50 | 134 | 38 | 96 | 28,4% | 42,7% | **0,341** |
| SVM | Limiar ajustado por F1 | 209 | 45 | 164 | 21,5% | 50,6% | 0,302 |
| Random Forest | `top_k` | 94 | 27 | 67 | 28,7% | 30,3% | 0,295 |
| Regressão logística | Limiar fixo de 0,50 | 206 | 42 | 164 | 20,4% | 47,2% | 0,285 |
| Piores equipas da época anterior | `top_k` | 94 | 24 | 70 | 25,5% | 27,0% | 0,262 |
| Ninguém muda | Lista vazia | 0 | 0 | 0 | 0,0% | 0,0% | 0,000 |

O Gradient Boosting também teve a maior AP nas 19 épocas (**0,315**).
Com o limiar de 0,50, o F1 foi 0,341, ligeiramente acima do limiar ajustado
por F1 (0,333) e do `top_k` (0,328). Face a `top_k`, o limiar de 0,50
detetou mais oito mudanças e produziu mais 32 falsos positivos. O intervalo
de 95% da diferença de F1 entre o limiar de 0,50 e o limiar ajustado por F1
foi aproximadamente **[−0,030, 0,048]**, por reamostragem das mesmas épocas.

No recorte de **2005–2009**, o Gradient Boosting com `top_k` teve o melhor
F1, **0,491**, com 13 acertos e 17 falsos positivos. O limiar de 0,50
obteve **0,471**, com 16 acertos e 29 falsos positivos. A baseline das
piores equipas obteve F1 de **0,226** no mesmo recorte.

**Decisão:** apresentar Gradient Boosting com limiar fixo de 0,50, a
combinação com maior F1 agregado nas 19 épocas. O `top_k` é uma alternativa
com menos alertas e maior F1 no recorte mais recente. A opção automática
(`--rule auto`) considera agora as cinco regras e, com estes dados, também
escolhe Gradient Boosting com `p50`.

[Todas as combinações](outputs/coach_change/in_season/comparison_33/comparison.csv) · [Melhor regra por modelo](outputs/coach_change/in_season/comparison_33/best_by_model.csv) · [Resultados por época](outputs/coach_change/in_season/comparison_33/per_season.csv) · [Intervalos das diferenças](outputs/coach_change/in_season/comparison_33/paired_intervals.csv)

## 5. Calibração das probabilidades e regra `expected_count`

Em cada divisão temporal ajustou-se uma calibração de Platt nas previsões
da validação interna (as cinco épocas anteriores, já usadas para afinar).
A transformação é monótona, por isso a AP, o ROC AUC e as regras
`top_k`, `threshold_f1`, `threshold_f05` e `p50` ficaram exatamente iguais.

| Modelo | Brier bruto | Brier calibrado | Probabilidade média |
|---|---:|---:|---:|
| Regressão logística | 0,228 | 0,140 | 0,174 |
| Random Forest | 0,172 | 0,140 | 0,171 |
| Gradient Boosting | 0,187 | **0,137** | 0,173 |
| SVM | 0,140 | 0,140 | 0,166 |

A taxa real nas 19 épocas é 0,170 e prever sempre essa taxa dá Brier 0,141.
Acrescentou-se a regra `expected_count`, que assinala as *n* equipas de
maior risco, com *n* igual à soma das probabilidades calibradas da época.
Com o Gradient Boosting obteve F1 de 0,333 (91 alertas, 30 acertos), contra
0,328 do `top_k` e 0,341 do `p50`.

**Decisão:** manter a calibração em todas as execuções, guardar as
probabilidades calibradas (`prob_*`) no CSV final e manter `p50` como regra
apresentada.

## 6. Seleção aninhada

O F1 de 0,341 é o melhor de 20 pares modelo–regra nas mesmas épocas. Para
estimar o desempenho do procedimento sem viés de seleção, em cada época
de 1995 a 2009 escolheu-se o par com as épocas de validação anteriores.

| 1995–2009 (14 épocas, 74 mudanças) | Alertas | Acertos | Precisão | Recall | F1 [IC 95%] |
|---|---:|---:|---:|---:|---:|
| Seleção aninhada | 144 | 31 | 21,5% | 41,9% | **0,284** [0,212; 0,355] |
| Gradient Boosting + `p50`, escolhido no fim | 100 | 28 | 28,0% | 37,8% | 0,322 [0,221; 0,422] |
| Piores equipas da época anterior | 70 | 18 | 25,7% | 24,3% | 0,250 [0,163; 0,340] |

O otimismo da seleção é de cerca de 0,04 no F1. A seleção aninhada fica
+0,034 acima da baseline, com intervalo [−0,058; 0,120]. A partir de 2006 o
procedimento escolhe sempre o Gradient Boosting.

[Escolha por época](outputs/coach_change/in_season/known/nested_selection.csv) · [Resumo](outputs/coach_change/in_season/known/nested_summary.csv)

## Época de teste 2010/11

Usaram-se as 30 equipas e os treinadores iniciais fornecidos em
`hockey_test_season/`. O Gradient Boosting foi ajustado com épocas até
2009/10. A regra escolhida para a apresentação assinala equipas com risco
estimado maior ou igual a 0,50.

| Versão e regra | Equipas previstas, por ordem de risco | Acertos | Falsos positivos | Mudanças falhadas | F1 |
|---|---|---:|---:|---:|---:|
| 35 variáveis, `top_k` | NYI, CAR, TOR, FLO, AND | 1 | 4 | 1 | 0,286 |
| 33 variáveis, `top_k` | ATL, NYI, FLO, AND, NAS | 1 | 4 | 1 | 0,286 |
| **33 variáveis, limiar de 0,50** | **ATL, NYI, FLO, AND, NAS, TOR, NJD, CAR, OTT** | **2** | 7 | **0** | **0,364** |

As mudanças observadas foram **NYI** e **NJD**. O limiar de 0,50 detetou
ambas em nove alertas, com **22,2% de precisão**, **100% de recall** e
**F1 de 0,364**. O `top_k` com as mesmas 33 variáveis detetou uma
mudança em cinco alertas. As duas regras receberam os mesmos valores de
risco nesta época. Com apenas duas mudanças reais, o recall de 100%
corresponde a dois acertos.

Os resultados reais de 2010/11 já eram conhecidos quando esta versão foi
gerada. A escolha do limiar de 0,50 baseou-se no F1 da validação anterior
a 2010/11. A comparação com a NHL é uma avaliação retrospetiva, feita
separadamente do treino.

Para repetir a previsão selecionada para a apresentação:

```powershell
python predict_coach_changes.py --data-dir raw_data --predict-year 2010 --roster hockey_test_season/Teams.csv --start-coaches hockey_test_season/Coaches.csv --coach-mode known --predict-only --model gradient_boosting --rule p50 --output-dir outputs/coach_change/official_test/2010/p50_33
```

[Previsão escolhida](outputs/coach_change/official_test/2010/p50_33/final_predictions_2010.csv) · [Verificação com os resultados da NHL](outputs/coach_change/official_test/2010/p50_33/coach_change_evaluation_2010.csv) · [Métricas de 2010/11](outputs/coach_change/official_test/2010/p50_33/test_metrics_2010.json) · [Arquivo oficial da NHL](https://records.nhl.com/site/api/franchise-detail)

## Verificações do código

- [Histórico do treinador no clube](tests/test_coach_team_features.py).
  Confirma que entram apenas os jogos de épocas anteriores do mesmo
  treinador na mesma franquia. Verifica também a mudança de código da equipa
  e o tratamento de jogos ou treinadores sem resultados disponíveis.
- [Retirada das variáveis da liga](tests/test_preseason_features.py).
  Confirma que as duas variáveis retiradas deixam de sair no conjunto de treino,
  que ficam 33 entradas e que a normalização relativa à liga permanece.

```powershell
python -m unittest discover -s tests -v
```

Os resultados em `outputs/` são gerados localmente. Só os ficheiros
referidos neste registo e no `model_explanation.md` estão no Git (ver
`.gitignore`); os modelos `.joblib` e as matrizes `dataset.csv` não estão,
porque se regeneram com os comandos indicados.
