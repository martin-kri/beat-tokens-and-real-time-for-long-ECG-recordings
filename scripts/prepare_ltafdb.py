"""Build the LTAFDB dataset in the format that S4ECG reads.

One record = one patient. Each patient gets a random fold 1 to 5
(3:1:1 split: folds 1-3 train, 4 validation, 5 test).

Each recording is cut after its last annotated beat. Many LTAFDB files go on for
hours after that with the electrodes off, and that noise must not get a rhythm label.

The output folder must be new or empty. This script never deletes existing files.

Usage:
    python scripts/prepare_ltafdb.py --raw path/to/ltafdb/1.0.0 --out data/ltafdb --s4ecg path/to/s4ecg-main
"""
import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

FS = 128                      # LTAFDB is sampled at 128 Hz, no resampling needed
N_FOLDS = 5
SEED = 42

# Class ids. S4ECG reads lbl_itos[id] for the name of each class.
RHYTHMS = {"(N": 0, "(AFIB": 1, "(AFL": 2, "(SVTA": 3}
BEAT_SYMBOLS = ["N", "A", "V", "Q"]
OTHER = 4                     # every other rhythm (SBR, AB, B, T, VT, IVR, ...) and no rhythm yet
LBL_ITOS = np.array(["(N", "(AFIB", "(AFL", "(SVTA", "other"])


def read_atr(record_path):
    if hasattr(wfdb, "read_annotations"):          # wfdb 5 and newer
        return wfdb.read_annotations(str(record_path), annotator="atr")
    return wfdb.rdann(str(record_path), "atr")     # older wfdb


def end_of_beats(ann, n_samples):
    """Number of samples to keep: everything up to and including the last annotated beat."""
    beats = ann.sample[np.isin(ann.symbol, BEAT_SYMBOLS)]
    if len(beats) == 0:
        raise ValueError("no annotated beats")
    return min(int(beats[-1]) + 1, n_samples)


def rhythm_labels(ann, n_samples):
    """One label per sample. A rhythm note holds until the next rhythm note."""
    labels = np.full(n_samples, OTHER, dtype=np.int64)
    notes = [note.strip("\x00 ") for note in ann.aux_note]    # some notes end with a null character
    idx = [i for i, note in enumerate(notes) if note.startswith("(")]
    for k, i in enumerate(idx):
        start = int(ann.sample[i])
        end = int(ann.sample[idx[k + 1]]) if k + 1 < len(idx) else n_samples
        labels[start:min(end, n_samples)] = RHYTHMS.get(notes[i], OTHER)
    return labels


def load_s4ecg_writer(s4ecg_dir):
    """Load reformat_as_memmap from the S4ECG file directly.
    The package __init__ imports torch, which this script does not need."""
    path = Path(s4ecg_dir) / "clinical_ts" / "data" / "time_series_dataset_utils.py"
    spec = importlib.util.spec_from_file_location("s4ecg_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.reformat_as_memmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder with the LTAFDB .hea/.dat/.atr files")
    ap.add_argument("--out", required=True, help="output folder, e.g. data/ltafdb")
    ap.add_argument("--s4ecg", required=True, help="folder of the S4ECG code")
    args = ap.parse_args()

    # check everything before writing anything
    records = sorted(p.stem for p in Path(args.raw).glob("*.hea"))
    if not records:
        sys.exit(f"No .hea files in {args.raw}")
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        sys.exit(f"{out} already exists and is not empty. Choose a new folder, or delete it yourself first.")
    reformat_as_memmap = load_s4ecg_writer(args.s4ecg)
    tmp = out / "_tmp"
    tmp.mkdir(parents=True)

    rng = np.random.default_rng(SEED)
    folds = rng.permutation(np.arange(len(records)) % N_FOLDS + 1)

    rows = []
    cut = 0
    counts = np.zeros(len(LBL_ITOS), dtype=np.int64)
    for rec, fold in zip(records, folds):
        record = wfdb.rdrecord(str(Path(args.raw) / rec), channels=[0])
        assert record.fs == FS, f"{rec}: expected {FS} Hz, got {record.fs}"
        signal = record.p_signal[:, :1].astype(np.float32)   # first channel only
        ann = read_atr(Path(args.raw) / rec)
        end = end_of_beats(ann, len(signal))
        cut += len(signal) - end
        signal = signal[:end]
        labels = rhythm_labels(ann, end)
        np.save(tmp / f"{rec}_data.npy", signal)
        np.save(tmp / f"{rec}_label.npy", labels)
        counts += np.bincount(labels, minlength=len(LBL_ITOS))
        rows.append({"data": f"{rec}_data.npy", "label": f"{rec}_label.npy",
                     "strat_fold": int(fold), "record": rec})

    df = pd.DataFrame(rows)
    reformat_as_memmap(df, out / "memmap.npy", fs=FS, channel_itos=np.array(["ECG"]),
                       fs_annotation=FS, annotation=True, data_folder=tmp,
                       delete_npys=True, df_as_parquet=False)
    np.save(out / "lbl_itos.npy", LBL_ITOS)
    shutil.rmtree(tmp)

    print(f"Records: {len(records)}  fold sizes: {np.bincount(folds, minlength=N_FOLDS + 1)[1:].tolist()}")
    for name, c in zip(LBL_ITOS, counts):
        print(f"  {name:8s} {c:>12,d} samples")
    print(f"Cut after the last beat: {cut / FS / 3600:.1f} hours")
    print("Config: train_fold_ids [1,2,3]  val_fold_ids [4]  test_fold_ids [5]  label_filter [0,1,3]")


if __name__ == "__main__":
    main()
