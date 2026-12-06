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

A tarefa (b) pode prever qualquer época (`--predict-year`). Os detalhes estão na Parte B de `model_explanation.md`.
