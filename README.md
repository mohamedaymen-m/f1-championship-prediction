# F1 Championship Prediction

Predicting Formula 1 podiums and world championships with XGBoost, on eight seasons
of race data (2018-2025, 3455 driver-race entries).

Two models, two questions:

| | Question | Speaks | Features |
|---|---|---|---|
| **Podium model** | Will this driver finish in the top 3 tomorrow? | Saturday evening, after qualifying | 11 |
| **Title model** | Who will be world champion in December? | Any time | 8 |

**[Open the dashboard](https://mohamedaymen-m.github.io/f1-championship-prediction/)**
(a single self-contained page, 13 sections, no install) for the full set of results, including
a race-by-race explorer of all 114 test races. It is `index.html` at the site root, served by
GitHub Pages. From a local clone, double-click the file.

The page reads in **English or French**. It opens in the language of the visitor's browser and
a button switches it, with the choice remembered. Decimal separators follow the language, so
the same measurement reads `0.9521` in English and `0,9521` in French. A floating contents
button lists the sections and scrolls to the one picked; its entries are read from the headings
the page actually rendered, so a section added or renamed carries over on its own.

---

## What these numbers say about Formula 1

The scores are a means. Seven claims about the sport, each one measured, each one
produced by a run of the code in this repository.

| Claim | The number | Where it comes from |
|---|---|---|
| **The race is decided on Saturday** | 53.5% of the model's decision; grid position alone reaches 0.9304 AUC in 2025 | `apprentissage.py` (SHAP) |
| **The car weighs 1.9 times the driver** | team ELO rank 12.3% of the decision, driver ELO rank 6.4% | SHAP, 2025 |
| **The title is settled before it is raced** | an oracle handed the season's real hierarchy names the champion 15 times out of 20; reading the current standings gets 14 | `plafond.py` |
| **Surprise has a measurable size** | between 8.3% and 21.2% of podiums are taken by a driver starting beyond P5 | `plafond.py` |
| **Retirements cannot be predicted** | second-to-last of the 11 features at 0.4%, and the 5 other formulations tested are all worse | `experiences.py` |
| **Raw talent resists measurement** | `elo_teammate`, the same-car duel, costs 0.0115 of average precision | `experiences.py` |
| **The sport changes faster than data accumulates** | 1 season learned gives 0.9501 AUC; 6 seasons give 0.9522 | learning curve |

The claim that holds the others together, and the only one to state carefully:

> The Saturday-evening model (0.9521 AUC in 2025) **beats an oracle that is handed the
> hierarchy the season actually produced** (0.894 to 0.925). Knowing *who is fast* is
> worth less than knowing *where they start*.

That oracle knows the final hierarchy. It is a reference point, and it does not bound the
set of possible models. The sentence above is the exact claim; this project never says
"it beats the best possible model".

---

## Headline result

Season 2025 is the test season. The model speaks on Saturday evening, once the grid is set.

| 2025 | Model | Grid position alone |
|---|---|---|
| ROC-AUC | **0.9521** | 0.9304 |
| Average precision | **0.8047** | 0.7358 |
| Podiums found (+/- 2 of seed noise) | 55/72 | 54/72 |

AUC per season, model against grid:

| Season | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| Model | 0.9417 | 0.9304 | 0.9361 | 0.9359 | **0.9521** |
| Grid only | 0.9033 | 0.9190 | 0.8990 | 0.9206 | 0.9304 |

![AUC per season, model against grid position](figures/auc_by_season.png)

**Pooled over the 5 test seasons (114 races), the AUC gap against the grid is +0.0251,
95% CI [+0.0133, +0.0380], which excludes zero.** On 2025 alone the interval still
contains zero ([-0.004, +0.052]): 24 races are not enough to measure a gap this size.

Average precision tells the same story on 2021-2024: +0.0499, CI [+0.0205, +0.0796],
excludes zero.

Seed-to-seed spread of the AUC runs from 0.0005 to 0.0019 depending on the season, more
than ten times smaller than the gap against the grid. The gain is larger than seed noise.

*Caveat: 2021-2024 were used to choose the features, so the pooled figure is not entirely
out of sample.*

---

## Does XGBoost earn its complexity?

Same walk-forward split, same features, a logistic regression as the intermediate
reference. Averages over 2021-2024:

| Model | AUC | Average precision | Podiums |
|---|---|---|---|
| Grid position alone | 0.9105 | 0.6472 | 178 |
| **XGBoost** | **0.9360** | 0.6839 | 174 |
| Logistic, 11 features | 0.9306 | 0.7045 | 178 |
| Logistic, 3 features | 0.9278 | 0.7038 | 174 |

Gap against XGBoost, 86 races resampled 5000 times:

| | AUC | Average precision |
|---|---|---|
| Logistic, 3 features | -0.0081 [-0.0162, -0.0003] **excludes zero** | +0.0012 [-0.0287, +0.0311] contains zero |
| Grid alone | -0.0250 [-0.0391, -0.0121] **excludes zero** | -0.0499 [-0.0796, -0.0205] **excludes zero** |

**This verdict changed on 17 December 2026, and the change is worth stating plainly.**
For most of this project's life, XGBoost's AUC did not separate from a three-feature
straight line, and its average precision trailed. The three strength features were then
recoded as **ranks inside the race**, replacing the absolute values they carried until
then. The AUC advantage now clears the margin of error, and the average-precision deficit
is gone.

The reason is intelligible. A logistic regression is a straight line, so it reads a
monotone variable like a rank naturally, while XGBoost had to cut its own thresholds in
ELO values whose scale drifts from season to season. Handing ranks to both removes the
straight line's advantage of shape.

The per-season detail is the real result:

| Test season | Seasons learned | Average-precision gap (logistic 3 features minus XGBoost) |
|---|---|---|
| 2021 | 2 | +0.036 |
| 2022 | 3 | +0.051 |
| 2023 | 4 | -0.012 |
| 2024 | 5 | +0.004 |
| 2025 | 6 | -0.042 |

The simple model's advantage shrinks steadily and then flips. On 2025, XGBoost wins on
both measures (AUC 0.9521 against 0.9355; average precision 0.8047 against 0.7623).
Honest reading: XGBoost earns its complexity once it is fed, and the tuning seasons are
the ones where it was fed least. Caveat: 5 seasons means 5 points. The trend is visible
and it is not a test.

---

## Can it predict the champion? No.

20 cases: 5 seasons x 4 forecast moments (before the season, after 6, 12 and 18 races).

| | Model | Naive (current leader) | Oracle ceiling |
|---|---|---|---|
| Right name | 13/20 | **14/20** | 15/20 |
| Brier score on the true champion | **0.296** | 0.300 | 0.171 |
| Mean absolute error on final points | 28.4 | **26.0** | n/a |

**The model gives the same name as the naive answer in 18 cases out of 20.**

The constructors' title, run with the same code and the same settings, with no tuning of
its own, says the same thing: 14/20 right, naive 15/20, **same name 19 times out of 20**,
Brier 0.2216 against 0.2500.

This is the sport, as much as the model. An oracle that is told the hierarchy the season
actually produced finds the champion 15 times out of 20. Between "read the standings" (14)
and "know the future" (15) there is a single case. The measure is saturated by common sense.

There is a structural reason too: the title forecast drops grid position and gap to pole,
which carry **53.5% of the podium model's decision**. It gives up more than half of the
model by construction.

---

## Where the model looks

SHAP importance, 2025 season, averaged over 5 seeds.

| Feature | Share | Known from |
|---|---|---|
| **Grid position** | **42.0%** | Saturday |
| Points rank this season | 17.7% | before the weekend |
| Team ELO rank | 12.3% | before the weekend |
| Gap to pole | 11.5% | Saturday |
| Driver ELO rank | 6.4% | before the weekend |
| Positions gained recently | 4.3% | before the weekend |
| Driver experience | 2.9% | before the weekend |
| Circuit overtaking difficulty | 1.2% | a year ahead |
| Race number | 0.9% | a year ahead |
| Recent retirement rate | 0.4% | before the weekend |
| 2022+ era flag | 0.3% | a year ahead |

![SHAP feature importance, 2025 season](figures/shap_importance.png)

The error bars are the spread across the 5 seeds. Team ELO rank and gap to pole overlap,
so their order is undecided at this sample size. The chart reads
`figures/apprentissage.json`, the same file the table above comes from.

The first three strength features are **ranks within the race**, computed per `year`/`round`.
Grid position, the strongest feature in the model, is already a rank; ELO and points totals
were absolute values on a scale that drifts between seasons.

---

## Is it overfitting? No, and it is not hungry for data

| Test season | Train AUC | Test AUC | Gap | Trees kept / 300 |
|---|---|---|---|---|
| 2021 | 0.9799 | 0.9410 | +0.0390 | 68 |
| 2022 | 0.9755 | 0.9307 | +0.0448 | 84 |
| 2023 | 0.9731 | 0.9359 | +0.0371 | 97 |
| 2024 | 0.9717 | 0.9354 | +0.0363 | 108 |
| 2025 | 0.9652 | 0.9522 | +0.0130 | 81 |

The gap narrows as training grows, and early stopping cuts well short of 300 trees.

*Test AUC in this table is the mean of the 5 per-seed AUCs, which is what a train-against-test
comparison needs. The season table higher up reports the AUC of the averaged score, the
project's published metric. The two differ by at most 0.0008 and answer different questions.*

**Learning curve (test 2025):** 1 season learned gives 0.9501 AUC, 6 seasons give 0.9522,
and the whole curve fits inside 0.0045 of AUC. It is close to flat. Collecting 2014-2017
would change nothing; what is missing is better features.

---

## What was tried and rejected

Every idea was measured on 2021-2024 with a seed-paired comparison, and kept only if it
improved. 2025 served as the confirmation step.

| Family | Script | Tested | Kept |
|---|---|---|---|
| New features | `experiences.py` | 15 | **1** (circuit overtaking difficulty) |
| Problem representation | `leviers.py` | 5 | **1** (ranks within the race) |
| Model form and hyperparameters | `variantes_modele.py` | 2 | 0 |
| Per-race probability normalisation | `references.py` | 1 | 0 |

Five independent attacks land in the same place:

1. the logistic regression beat XGBoost by a wide margin in 2021-2022 (+0.036, +0.051),
   holds a residual +0.004 in 2024 and falls to -0.042 in 2025;
2. blending the two helps on the tuning seasons and hurts on 2025;
3. simplifying and regularising XGBoost helps on 2021-2024 and hurts on 2025;
4. monotonic constraints, the largest average-precision gain ever measured here on
   2021-2024, turn negative on 2025;
5. per-race normalisation shows a clear effect on 2021-2024 and none on 2025.

Everything that simplifies or constrains the model helps while data is short and stops
helping once there is enough.

**The one representation lever that was kept**, ranks within the race, is the only change in
this project that improves both measures at both stages: +0.0020 +/- 0.0006 AUC and
+0.0187 +/- 0.0041 average precision on 2021-2024, then +0.0035 +/- 0.0013 and
+0.0181 +/- 0.0073 on 2025. Published figures moved from 0.9506 to 0.9521 AUC and from
0.7933 to 0.8047 average precision.

A method detail worth keeping: an unpaired reading at 5 seeds showed the tuned
hyperparameters winning on 2025. The seed-paired test at 12 seeds reverses it
(-0.0061 +/- 0.0050 average precision, worse). **A gap of that size can only be read seed by
seed.** Without pairing, a configuration that degrades the model would have been adopted.

---

## Method rules

- No feature may use information unknown before the race starts. Weather measured during a
  race is a leak; only a forecast issued beforehand would qualify.
- Features and settings are chosen on 2021-2024. 2025 is the confirmation season.
- Every result is compared against a naive answer (grid position, current leader).
- A limit caused by the code gets fixed. A limit belonging to Formula 1 gets documented.
- Walk-forward split: to test season N, train on everything before N-1 and early-stop on N-1.
- Published totals reproduce the official 2018-2025 standings to the decimal, half points
  included, checked on every run by `check_champions`.

### Four controls, and what each one catches

| Control | What it catches |
|---|---|
| `verifie_fuites.py` | a feature that looks at the result of a race still to come (19 features, 3 mid-season cut-offs) |
| `verifie_chiffres.py` | a published number that no longer matches the output files |
| `verifie_dashboard.py` | a page that fails to run, lost accents, an empty chart, sideways scrolling on a phone, content that never becomes visible, French text left in the English version |
| `verifie_palette.py` | colours a colour-blind reader cannot tell apart, contrast too low |

They run under pytest (`pytest tests/`) and as standalone scripts.

Both languages are checked. `verifie_dashboard.py` renders the page twice, once with
`--lang=fr-FR` and once with `--lang=en-US`, and requires each run to produce nine filled
charts, the race explorer, thirteen sections and the matching `<html lang>`. The English run
additionally rejects any French word or any accented letter outside an explicit list of proper
nouns (Sao Paulo, Montreal, Portimao). That second test is what caught five occurrences of
`saisons` sitting untranslated inside two chart tooltips, which carried no accent and so passed
the accent test unnoticed. `verifie_chiffres.py` likewise sweeps both rendered pages for the
banned rhetorical figures, in French and in English.

`verifie_dashboard.py` also renders the page inside a 320, 390 and 414 pixel frame and
requires `scrollWidth` to equal `clientWidth`. The five tables used to drag the whole page
sideways on a phone, 481 pixels of content for a 375 pixel viewport; each table now scrolls
on its own. A final step photographs the page and counts pixels that differ from the
background below the header: a healthy page reaches 8.2%, a page whose content stays at
`opacity: 0` reaches 3.0%, and the threshold sits at 5%. Counting shapes in the DOM cannot
tell those two apart, because a shape at zero opacity is still a shape.

`verifie_fuites.py` carries its own witness: three known leaks are injected into the
feature set, and the control has to flag all three while a strictly backward-looking
feature passes untouched. Its cut-offs fall mid-season, so the remainder of that season
is shuffled along with every later one. Season-level cut-offs left the compared season
intact, and two of the three injected leaks stayed invisible under them.

`verifie_chiffres.py` and `verifie_dashboard.py` read the page **after its JavaScript has
run**, in headless Chrome. The dashboard computes its numbers at render time, so they are
absent from the source file. This control exists because the page once shipped blank: the
embedded JSON contained three `NaN` values, which Python's `json.dumps` writes happily and
JavaScript's `JSON.parse` refuses. It had been validated with `json.loads`, which accepts
`NaN`. Reading the source would have given the same false assurance.

---

## Limits

- **The fastest-lap point is not simulated.** It existed from 2019 to 2024, went to its
  author only when they were classified in the top ten, and was worth 18.8 points per
  season on average. 63.7% of those points went to a driver on the podium
  of the same race, and 14 drivers took them all, two of whom hold 47.8%. Ignoring them
  removes points from exactly the drivers contesting the title. How much the gap between
  two title contenders would move is **not measured**, and this project does not claim it.
- **Free practice and weather are unavailable.** Since October 2026 the F1 timing archive
  answers unauthenticated requests with HTTP 401, and reading it needs an F1 TV Access
  account ([FastF1 issue 978](https://github.com/theOehrly/Fast-F1/issues/978),
  [FastF1 3.9.0 release notes](https://github.com/theOehrly/Fast-F1/releases/tag/v3.9.0)).
  Lap data and session weather sit behind that same wall. No announcement from Formula 1
  or the FIA was found. The evidence is the collection library's own tickets and release
  notes: a first-hand, reproducible technical observation, weaker than an editorial source.
- **Team strategy cannot be measured.** Pit-stop quality needs lap data, which is now paid,
  and no structured public source exists for team radio instructions. The one measurable
  translation that was tried, each driver's share of their team's points, landed in the noise.
- **Circuit overtaking difficulty lost its proof.** Removing it used to cost
  -0.0060 +/- 0.0045 of average precision, outside the margin. The same line now gives
  -0.0022 +/- 0.0068, inside the noise: the ranks probably absorbed part of what it carried.
  It is kept, and the caveat stands as written: going back to 2025 to settle the case would
  read the confirmation season one more time in order to save a feature.
- **2025 has been read several times** during the corrections, so it is no longer a clean
  out-of-sample season. 2026 is the only season on which nothing has ever been tuned, and it
  is reserved for a single final test.
- **Podiums found reads as an order of magnitude.** It is an integer count
  over 24 races and carries +/- 2 of seed noise.

---

## Reproduce

```bash
git clone https://github.com/mohamedaymen-m/f1-championship-prediction.git
cd f1-championship-prediction

python -m venv .venv
.venv/Scripts/activate          # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt

python src/model.py              # figures/results.json, champion_forecast.csv   (~1 min)
python src/plafond.py            # figures/plafond.json
python src/apprentissage.py      # figures/apprentissage.json
python src/experiences.py        # figures/experiences.json        (~8 min)
python src/references.py         # figures/references.json         (~3 min)
python src/constructeurs.py      # figures/constructeurs.json
python src/diagnostic.py         # figures/diagnostic/
python src/make_figures.py       # README charts
python src/variantes_modele.py   # figures/variantes_modele.json   (~15 min)
python src/leviers.py            # figures/leviers.json            (~1 min)
python src/predictions_courses.py # figures/predictions_courses.json
python src/make_dashboard.py     # index.html

pytest tests/                    # the four controls (~20 s)
pytest tests/ -m "not lent"      # the two that need no browser
```

Default paths are resolved from each script's own location, so `python src/model.py` works
from any working directory.

Library versions are pinned in `requirements.txt`. XGBoost builds its trees differently
between versions **even at equal seed**, so without pinning the figures above are not
reproducible.

---

## Repository layout

```
.
├── index.html          the deliverable: one self-contained page, 13 sections
├── requirements.txt    pinned versions
├── src/                13 scripts
├── data/               results, qualifying and sprints, 2018-2025
├── figures/            output of the last run, JSON and PNG
└── tests/              the four controls, runnable under pytest
```

| Script | Role |
|---|---|
| `model.py` | features, model, evaluation, championship forecast |
| `plafond.py` | cheating oracles: how high a model could reach |
| `apprentissage.py` | SHAP importance, overfitting, learning curve |
| `experiences.py` | tests each candidate feature, seed-paired comparison |
| `references.py` | logistic baseline, per-race probability normalisation |
| `constructeurs.py` | constructors' title: same model, same simulation, other target |
| `diagnostic.py` | 5 diagnostic charts of the title forecast |
| `make_figures.py` | README charts |
| `make_dashboard.py` | builds `index.html` |
| `variantes_modele.py` | blending with the logistic model, hyperparameter search |
| `leviers.py` | relative features, `XGBRanker` per race, monotonic constraints |
| `predictions_courses.py` | exports the prediction for every driver of every race |
| `collecte.py` | downloads race, qualifying and sprint data (FastF1) |

---

## How the model works

- **Target:** finishing on the podium. Binary classification, one row per driver per race.
- **Features (11):** driver ELO rank, team ELO rank, season points rank, experience, grid
  position, gap to pole, recent retirement rate, positions gained recently, 2022+ era flag,
  race number, circuit overtaking difficulty.
- **ELO** is tracked for drivers and for teams, with a K factor that decays with the number
  of races. Renamed teams keep their rating through a `LINEAGE` table, so Renault/Alpine and
  Toro Rosso/AlphaTauri/Racing Bulls are continuous.
- **Championship simulation:** 5000 Plackett-Luce draws with Gumbel noise, strengths frozen
  at forecast time, retirements simulated, sprints included. `SIGMA = 1.5` and `ALPHA = 2.0`
  are fitted by `fit_sigma_alpha` on 2021-2024 only.
- **The title forecast uses 8 features**, dropping the two qualifying features and circuit
  overtaking difficulty, and using absolute values in place of ranks. Each removal has a
  measured reason, written in the docstring of `features_titre`.

One trap found the hard way: with `colsample_bytree = 0.8`, XGBoost samples its columns at
random, so **changing the ORDER of the columns changes the model at equal seed**. Rebuilding
a feature list in a different order moved the title Brier from 0.2959 to 0.3034 with no
feature changed. Feature lists are built by substitution in place.

---

## Data

Race results, qualifying and sprints for 2018-2025, collected with
[FastF1](https://github.com/theOehrly/Fast-F1) and stored as CSV in `data/`. 2020 has 17
races, the season shortened by the pandemic. Sprint races are included, with the points
scales that actually applied: top 3 in 2021, top 8 from 2022. The fastest-lap bonus point
existed from 2019 to 2024 and is reflected in the points totals, though the simulator does
not award it.

---

## License

MIT, see [LICENSE](LICENSE).

Author: Mohamed Aymen Mirouh. Formula 1 data belongs to its rights holders; this repository
stores derived results for research purposes.
