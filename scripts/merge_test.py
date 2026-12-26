"""Merging test (step 2b, option A).

Merge runs of calm beats into tokens, then count how many tokens we save
and how many AF episodes disappear. It reads only the labels, not the ECG signal.

Usage:
    python scripts/merge_test.py PATH_TO_DATABASE

PATH_TO_DATABASE is the unpacked PhysioNet folder of LTAFDB, AFDB or SHDB-AF.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

BEAT_SYMBOLS = ["N", "A", "V", "Q"]


def load_beats(record):
    """Return one row per beat, with its time in seconds and its rhythm label."""
    record = str(record)
    fs = wfdb.read_header(record).fs
    ann = wfdb.read_annotations(record, annotator="atr")

    # A rhythm label looks like "(AFIB" and holds until the next label.
    notes = [note.strip("\x00 ") for note in ann.aux_note]
    starts = [i for i, note in enumerate(notes) if note.startswith("(")]
    label_samples = ann.sample[starts]
    labels = np.array([notes[i][1:] for i in starts])

    # LTAFDB and SHDB-AF have the beats in the .atr file. AFDB has them in .qrs,
    # and two AFDB records have a corrected version in .qrsc.
    beats = ann.sample[np.isin(ann.symbol, BEAT_SYMBOLS)]
    if len(beats) == 0:
        extension = "qrsc" if Path(record + ".qrsc").exists() else "qrs"
        beats = wfdb.read_annotations(record, annotator=extension).sample

    label_of_beat = np.searchsorted(label_samples, beats, side="right") - 1
    rhythm = np.where(label_of_beat >= 0, labels[label_of_beat], "none")
    return pd.DataFrame({"time": beats / fs, "rhythm": rhythm})


def add_rr_change(beats):
    """Add the duration of each beat and how much its RR intervals differ from their neighbours."""
    rr = beats["time"].diff()
    usual = rr.rolling(11, center=True, min_periods=3).median()
    before = ((rr - usual).abs() / usual).fillna(1)
    after = ((rr.shift(-1) - usual).abs() / usual).fillna(1)
    beats["rr_change"] = np.maximum(before, after)
    beats["duration"] = rr.shift(-1).fillna(rr).clip(upper=5)
    return beats


def merge(calm, max_beats):
    """Give each beat a token number. Calm beats in a row share a token, all others stay single."""
    calm = pd.Series(calm)
    run = (~calm | ~calm.shift(fill_value=False)).cumsum()
    position = calm.groupby(run).cumcount()
    return (position % max_beats == 0).cumsum().to_numpy() - 1


def count_lost_episodes(is_af, token, duration):
    """An AF episode is lost if no token inside it is mostly AF."""
    af_time = np.bincount(token, is_af * duration)
    all_time = np.bincount(token, duration)
    token_is_af = (af_time > all_time / 2)[token]
    episode = np.cumsum(np.diff(is_af, prepend=is_af[0]) != 0)
    found = pd.Series(token_is_af)[is_af].groupby(episode[is_af]).any()
    return len(found), int((~found).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("database", type=Path)
    parser.add_argument("--limit", type=float, default=0.10, help="largest RR change of a calm beat")
    parser.add_argument("--max-beats", type=int, default=60, help="largest number of beats in a token")
    args = parser.parse_args()

    records = sorted(path.with_suffix("") for path in args.database.glob("*.atr"))
    if not records:
        raise SystemExit(f"No .atr files in {args.database}")

    n_beats = n_tokens = n_episodes = n_lost = 0
    for record in records:
        beats = add_rr_change(load_beats(record))
        beats = beats[beats["rhythm"] != "none"].reset_index(drop=True)
        token = merge(beats["rr_change"] < args.limit, args.max_beats)
        is_af = (beats["rhythm"] == "AFIB").to_numpy()
        episodes, lost = count_lost_episodes(is_af, token, beats["duration"].to_numpy())
        n_beats += len(beats)
        n_tokens += token[-1] + 1
        n_episodes += episodes
        n_lost += lost

    print(f"Records:            {len(records)}")
    print(f"Beats:              {n_beats:,}")
    print(f"Tokens:             {n_tokens:,} ({n_beats / n_tokens:.1f} times fewer)")
    print(f"AF episodes lost:   {n_lost:,} of {n_episodes:,}")


if __name__ == "__main__":
    main()
