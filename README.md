# Projeto AC — Hóquei no gelo (NHL)

Previsões sobre a liga NHL a partir dos dados históricos em `raw_data/`.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `raw_data/` | Dados originais (CSV) fornecidos para o projeto |
| `hockey_test_season/` | Época de teste 2010: equipas e treinadores iniciais, sem resultados |
| `normalization_scripts/`, `normalized_data/`, `normalized_glossary.md` | Normalização das tabelas de equipas e treinadores |
| `model.py` | Modelo simples de referência (classificação e mudanças de treinador) |
| `coach_change/`, `predict_coach_changes.py` | **Tarefa (b):** prever que equipas vão mudar de treinador durante a época |
| `compare_coach_team_features.py` | Experiência auxiliar da tarefa (b) |
| `tests/` | Testes das variáveis da tarefa (b) |
| `plots/` | Gráficos (os da tarefa (b) estão em `plots/coach_change/in_season/known/`) |
| `outputs/` | Resultados gerados. Só os ficheiros citados na documentação estão no Git |
| `model_explanation.md` | Explicação dos modelos (Parte 1: normalização e modelo simples; Parte B: tarefa (b)) |
| `relatorio_objetivo_b.md` | Texto da tarefa (b) para o relatório |
| `coach_change_experiments.md` | Registo das experiências da tarefa (b) |

## Requisitos

Python 3.11+ com `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib` e `joblib`:

```bash
pip install pandas numpy scikit-learn scipy matplotlib joblib
```

## Como correr

```bash
# Normalização dos dados e modelo simples
python normalization_scripts/run_normalization.py
python model.py --year 2009

# Tarefa (b): previsão para a época de teste 2010 (≈30 s)
python predict_coach_changes.py --predict-year 2010 --roster hockey_test_season/Teams.csv --start-coaches hockey_test_season/Coaches.csv --coach-mode known --predict-only --model gradient_boosting --rule p50

# Tarefa (b): experiência completa, com validação, comparação dos 4 modelos, relatório e gráficos (≈7 min)
python predict_coach_changes.py --predict-year 2010 --roster hockey_test_season/Teams.csv --start-coaches hockey_test_season/Coaches.csv --coach-mode known
```

## Tarefa (b): mudanças de treinador

O modelo prevê, na véspera do primeiro jogo, que equipas vão mudar de treinador **durante** a época. A configuração final é Gradient Boosting com 33 variáveis de pré-época e a regra `p50`. Os detalhes estão na Parte B de `model_explanation.md`.

### Prever outra época

Qualquer época pode ser prevista com `--predict-year`. O modelo treina só com as épocas anteriores.

```bash
# Época 2012, com as equipas e os treinadores que começam essa época
python predict_coach_changes.py --predict-year 2012 --roster equipas_2012.csv --start-coaches treinadores_2012.csv --coach-mode known --predict-only --model gradient_boosting --rule p50

# Pasta com CSV novos no formato de raw_data/; a época a prever é detetada automaticamente
python predict_coach_changes.py --data-dir dados_novos --predict-only --model gradient_boosting --rule p50
```

- `--roster`: CSV com a coluna `tmID` (e, opcionalmente, `franchID` e `name`). Os ficheiros `Teams.csv` e `Coaches.csv` de `hockey_test_season/` servem como exemplo.
- `--start-coaches`: CSV com as colunas `tmID,coachID` dos treinadores que começam a época. Sem este ficheiro, assume-se o treinador que acabou a época anterior, e a previsão perde qualidade.
- Se faltarem épocas entre os dados e o ano pedido, o script avisa e usa a última época com resultados.

### Onde ficam os resultados

| Caminho | Conteúdo |
|---|---|
| `outputs/coach_change/in_season/known/final_predictions_<ano>.csv` | Previsão por equipa. Com `--output-dir` vai para a pasta indicada |
| `outputs/coach_change/in_season/known/final_selection_<ano>.json` | Resumo: equipas previstas, modelo, regra, hiperparâmetros e número esperado de mudanças |
| `outputs/coach_change/in_season/known/report.md` | Relatório da experiência completa (comparação dos 4 modelos, estatística, seleção aninhada) |
| `plots/coach_change/in_season/known/` | Gráficos da experiência completa |

### Como ler `final_predictions_<ano>.csv`

| Coluna | Significado |
|---|---|
| `tmID`, `name` | Equipa |
| `start_coachID` | Treinador que começa a época |
| `start_coach_assumed` | `1` se o treinador não foi fornecido e se assumiu o da época anterior |
| `p_<modelo>` | Risco bruto do modelo. Serve para ordenar as equipas, mas está inflacionado e não é uma probabilidade real. A regra `p50` assinala as equipas com risco ≥ 0,50 |
| `prob_<modelo>` | Probabilidade calibrada de a equipa mudar de treinador durante a época. A soma da coluna dá o número de mudanças esperado |
| `predicted_change` | `1` se a equipa faz parte da lista prevista |
| `actual_change` | Só aparece ao prever uma época passada: `1` se houve mudança, para comparar com a previsão |

As equipas estão ordenadas da de maior para a de menor risco.
