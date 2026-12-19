# F1 race outcome prediction with a GRU

Introduction to Machine Learning, final project (Option 1).
Rizwan G. Mir (5020251045) and Quayim (1020241774).

A GRU (gated recurrent neural network) reads a driver's laps in order and predicts the driver's
final finishing position. We compare it with the simple baseline "the current race order is the final order"
at 10 %, 25 %, 50 % and 75 % of the race. Train on 2022, validate on 2023, test on 2024 (68 races).

## Files

| File / folder | What it is |
|---|---|
| `f1_race_prediction.ipynb` | The whole project, top to bottom, already run (outputs included) |
| `F1_GRU_Project_Report.pdf` | Detailed report: what, how, why, results, limitations, viva Q&A |
| `F1_GRU_Presentation.pptx` | Slides (speaker notes included) |
| `F1_GRU_Presentation_Script.pdf` | The presentation script, slide by slide |
| `make_diagrams.py` | Draws the concept diagrams in `figures/diag_*.png` |
| `data/` | Cached data (`laps_raw.csv`, `results.csv`). Delete it to download again |
| `figures/` | All plots (`fig_*`) and concept diagrams (`diag_*`) |
| `results/` | Result tables (CSV), key numbers (JSON), saved model weights (`.pt`) |
| `requirements.txt` | Python packages |

## Setup and run

```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook f1_race_prediction.ipynb     # then: Run All
```

Or run it without opening Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace f1_race_prediction.ipynb
```

* Runs on a normal laptop CPU, no GPU needed. A full run takes about 15–20 minutes
  (16 training runs: a hidden-size sweep, then 4 configurations × 3 seeds).
* With the cached `data/` folder it needs no internet. Without it, the first cell of
  section 1 downloads about 25 MB from GitHub (raw.githubusercontent.com).
* Results are reproducible: fixed seeds (0, 1, 2), data pinned to fixed git commits.
  Small differences in the last decimal can appear on different CPUs or PyTorch versions.

## Data sources (and why not FastF1 directly)

The project brief names the FastF1 package. Since 2025, the F1 live-timing server behind FastF1 answers
`401 Unauthorized` without a paid F1TV login (FastF1 3.10 added `fastf1 auth f1tv` for this). We therefore use:

* **Lap tables:** [TracingInsights](https://github.com/TracingInsights) archive (MIT licence), which stores the
  FastF1 `session.laps` table of every race (`session_laptimes.json`). We rename the columns back to the FastF1 names.
* **Official results and grid:** [F1DB](https://github.com/f1db/f1db) (CC BY 4.0).

If you have an F1TV subscription, the same columns come straight from
`fastf1.get_session(year, event, "R").load(); session.laps`.

## Main settings (section 0 of the notebook)

`STAGES = [0.10, 0.25, 0.50, 0.75]`, `SEEDS = [0, 1, 2]`, `HIDDEN_CHOICES = [32, 64, 128]`,
`SHORT_WINDOW = 5`, `EPOCHS = 25`, `PATIENCE = 4`, `BATCH = 256`, `LR = 1e-3`.
