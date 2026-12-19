# Does a GRU beat the current order at predicting F1 results?

Introduction to Machine Learning, final project (Ashoka University, Nov 2026).

**Authors:** Mohammad Quayim Qadri and Rizwan G. Mir

A GRU (gated recurrent unit) reads a driver's laps in order and predicts the driver's final finishing position. We compare it with a simple baseline, "the current race order is the final order", at 10%, 25%, 50% and 75% of race distance.

- **Data:** 68 Grand Prix races (2022-2024), 74,605 driver-lap observations, 1,354 driver sequences, 28 features per lap
- **Split by season:** train on 2022, validate on 2023, test on the unseen 2024 season

## Result

Mean absolute error in finishing positions on the 2024 test season (lower is better):

| Race progress | Current-order baseline | GRU  |
| ------------- | ---------------------- | ---- |
| 10%           | 2.52                   | 2.56 |
| 25%           | 2.61                   | 2.56 |
| 50%           | 1.87                   | 1.81 |
| 75%           | 1.17                   | 1.20 |

The GRU was marginally better at 25% and 50% and slightly worse at 10% and 75%. **None of the differences on the test season were statistically significant** (Wilcoxon tests). On the 2023 validation season the GRU beat the baseline at all four stages, so the result is better read as "roughly on par with a strong baseline" than as a clear win.

## Method

- **Features (28 per lap):** grid and current position, race progress, gap to the leader, lap and sector times relative to the leader, team, tyre compound and age, stint number, pit-in/pit-out flags and missing-lap indicators.
- **Model:** a GRU (hidden size 128, chosen on the validation season) over each driver's lap sequence. Variable-length sequences are padded and packed with `pack_padded_sequence` so padding is never read as race data.
- **Residual prediction:** the model predicts the *change* from the current position, so it learns a correction to an already strong baseline:
  `predicted position = current position + d`
- **Training:** 23,577 samples built from prefixes of driver sequences, L1 loss (mean absolute error), Adam (learning rate 0.001), batch size 256, gradient clipping, dropout and early stopping. The final model is an ensemble of three random seeds.
- **Evaluation:** mean absolute position error against the current-order baseline, with Wilcoxon signed-rank tests.

Also examined: the effect of tyre and pit-stop features, the full race history versus the last five laps, front-runners versus back-of-field drivers, and the effect of retirements after the prediction point.

## Limitations

- Team performance changes between seasons, so a model trained on 2022 faces a different field in 2024.
- Weather and safety-car information are not model inputs.
- Each driver is modelled independently, so interactions between drivers are not captured.

## Files

| File / folder                | What it is                                                          |
| ---------------------------- | ------------------------------------------------------------------- |
| `f1_race_prediction.ipynb`   | The whole project, top to bottom, already run (outputs included)    |
| `F1_GRU_Project_Report.pdf`  | Full report: method, results and limitations                        |
| `make_diagrams.py`           | Draws the concept diagrams in `figures/diag_*.png`                  |
| `data/`                      | Cached data (`laps_raw.csv`, `results.csv`). Delete it to re-download |
| `figures/`                   | All plots and concept diagrams                                      |
| `Results/`                   | Result tables (CSV), key numbers (JSON) and saved model weights     |
| `requirements.txt`           | Python packages                                                     |

## Setup and run

```
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook f1_race_prediction.ipynb     # then: Run All
```

Or run it without opening Jupyter:

```
jupyter nbconvert --to notebook --execute --inplace f1_race_prediction.ipynb
```

- Runs on a normal laptop CPU, no GPU needed. A full run takes about 15-20 minutes (16 training runs: a hidden-size sweep, then 4 configurations x 3 seeds).
- With the cached `data/` folder it needs no internet. Without it, the first cell of section 1 downloads about 25 MB from GitHub.
- Results are reproducible: fixed seeds (0, 1, 2) and data pinned to fixed git commits. Small differences in the last decimal can appear on different CPUs or PyTorch versions.

## Data sources

FastF1's live-timing server now requires a paid F1TV login, so this project uses public archives of the same data:

- **Lap tables:** the [TracingInsights](https://github.com/TracingInsights) archive (MIT licence), which stores the FastF1 `session.laps` table for every race. Columns are renamed back to the FastF1 names.
- **Official results and grid:** [F1DB](https://github.com/f1db/f1db) (CC BY 4.0).

With an F1TV subscription, the same columns come straight from `fastf1.get_session(year, event, "R").load(); session.laps`.

## Main settings

Set in section 0 of the notebook:

`STAGES = [0.10, 0.25, 0.50, 0.75]`, `SEEDS = [0, 1, 2]`, `HIDDEN_CHOICES = [32, 64, 128]`, `SHORT_WINDOW = 5`, `EPOCHS = 25`, `PATIENCE = 4`, `BATCH = 256`, `LR = 1e-3`
