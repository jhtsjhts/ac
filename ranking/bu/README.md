# Business understanding

## 1. Analysis of requirements with the end user

The end user is a hockey analytics department asking for pre-season forecasts for better decision making prior/during the target season.

Requirements stated by the end user:
- Predictions are for one target season, 2010
- Predictions are made the day before the first game of that season, so only information from seasons before 2010 is used
- Three prediction tasks are requested:
  - (a) the final regular season ranking of the teams
  - (b) the set of teams that will change coaches
  - (c) the penalty minutes (PIM) each player will accumulate in the regular season

Constraints and assumptions
- Data is historical and covers several leagues and eras, so rules and team sets change over time
- The final ranking of the 2010 season is unknown at prediction time
- Ranking, coach changes and PIM are related. A team that ranks badly is more likely to fire its coach, and a team's penalty profile may relate to its results.


## 2. Business goals

General goal: anticipate how the 2010 season will unfold, using history up to 2009. 

- Goal (a), ranking: estimate where each team will finish in the regular season standings, so that management can set expectations, plan budgets and recognise which teams are likely to reach the playoffs
- Goal (b), coaches: identify the teams most likely to change their coach, so that the market for coaches can be anticipated
- Goal (c), PIM: estimate how many penalty minutes each player will serve, since penalties give the opponent power plays and affect the team's results and the players' discipline profile

Business success criteria for goal (a)
- The predicted order of teams should be close to the real order
- The model should beat the naive approach of assuming that every team finishes where it finished last season
- Predictions must be explainable, so that a manager can see which factors drive a forecast (e.g. goal difference or points of previous seasons)

Business success criteria for goal (b)
- The model should identify most of the teams that really change coach, even if some predicted changes do not happen (missing a real change is worse than a false alarm for someone anticipating the coach market)
- The model should beat the naive approach of assuming that the teams that changed coach last season are the ones that change again, and the approach of assuming that nobody changes
- Predictions must be explainable, so that a manager can see which factors (for example a poor recent rank, a short coach tenure or a declining win rate) drive the risk of a change

Business success criteria for goal (c)
- The predicted penalty minutes should be close to the real ones, with special attention to the players who accumulate many minutes, since they are the ones that hurt a team the most
- The model should beat the naive approach of assuming that each player repeats the PIM of last season, and the approach of assuming the average PIM of the player's position
- Predictions must be explainable, so that a manager can see which factors (for example position, age, games played or the player's past PIM) drive a forecast


## 3. Translation into data mining goals

**Data mining goal for (a)**
- Problem: ranking, solved as regression/ordinal prediction of the `rank` attribute of the `Teams` table, followed by ordering the teams
- Unit of analysis: one team in one season
- Target: final regular season rank in 2010
- Inputs: information available before 2010, mainly the Teams table (points, wins, goals for and against, previous ranks), plus aggregated information from Coaches, Scoring, Goalies and Master (e.g. roster quality, coach experience)
- Training and validation: temporal split, always training on earlier seasons and validating on later ones, never the reverse
- Baseline: previous season rank (and, as a secondary reference, the team's average rank over recent seasons)
- Models: 4 models of different families to be compared against the baseline
- Evaluation measures
  - Spearman rank correlation between predicted and real ranks (checks the order itself)
  - Mean absolute error of the rank (average distance in positions)
  - Both are computed within the groups where ranks are comparable
- Success: a model is useful when it beats the baseline on these measures in several validation seasons

## Tools

Python (pandas, scikit-learn), git for collaboration

## Content for the slides (domain and problem definition)

- Domain: ice hockey, regular season then playoffs, points decide the standings
- Problem: before the 2010 season starts, predict each team's final rank
- Data mining task: team-season regression with temporal validation
- Success: beat the previous-season-rank baseline in Spearman correlation and MAE