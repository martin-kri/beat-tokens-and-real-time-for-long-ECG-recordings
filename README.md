# Beat tokens and real time for long ECG recordings

Foundation Models project, University of Trento, 2026.

We turn a long ECG into tokens of one heartbeat, merge runs of calm beats into one token,
and give a state space model the real duration of each token as its step size.
The goal is to detect short episodes of atrial fibrillation (AF) with hours of context.

## Documents

- `docs/ecg_v3.pdf`: the full plan. This is a copy, we edit the shared Claude Doc.
- `docs/ecg_related_work.md`: related work.
- `docs/shape_spread_card.md`: optional idea (step 4c). The first test is in section 6.3 of the plan.

## Data

The data is not in this repository. Download it and keep it outside this folder.

| Dataset | Use | Download |
|---|---|---|
| LTAFDB | training | https://physionet.org/content/ltafdb/ |
| IRIDIA-AF | training | https://zenodo.org/records/8405941 |
| SHDB-AF | final test only | https://physionet.org/content/shdb-af/ |
| AFDB | final test only | https://physionet.org/content/afdb/ |

## Setup

Python 3.11 or newer.

```
pip install -r requirements.txt
```

## S4ECG baseline (step 0)

This needs the [S4ECG code](https://github.com/AI4HealthUOL/s4ecg) and its own environment.
Install `resampy` there too: S4ECG imports it, but its `environment.yml` does not list it.
S4ECG asks for Python 3.9, while `requirements.txt` here needs 3.11 or newer.

Prepare the data. The output folder must be new or empty:

```
python scripts/prepare_ltafdb.py --raw path/to/ltafdb/1.0.0 --out path/to/new/folder --s4ecg path/to/s4ecg
```

Then run `cluster/smoke.pbs` (does it run?) and `cluster/train_ltafdb.pbs` (the training).
The commands are at the top of each file. Add `DATA=path/to/new/folder` to the `-v` list
if the data is not in `~/beat-tokens/data/ltafdb`.

Reading the results:

- S4ECG swaps two file names: `scores_val.pkl` holds the **test** scores and `scores_test.pkl`
  the **validation** scores. `preds_val.npz` and `preds_test.npz` are correct.
- A class that is missing from the data counts as 0.5 in the macro AUROC. The test patient of the
  smoke test has no SVTA, so its macro AUROC cannot be higher than 0.83.

## Tests

```
pip install pytest
python -m pytest tests
```

## Merging test

This is step 2b of the plan, option A. It needs no GPU.

```
python scripts/merge_test.py "path/to/ltafdb/1.0.0"
```

With LTAFDB it must print 1.7 times fewer tokens and 11 of 7,358 AF episodes lost
(section 6.3 of the plan).
