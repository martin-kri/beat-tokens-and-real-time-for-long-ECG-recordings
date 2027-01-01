"""Checks for the scripts, on small made-up data. No download and no GPU needed."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import merge_test
import prepare_ltafdb


def annotations(*rows):
    sample, symbol, note = zip(*rows)
    return SimpleNamespace(sample=np.array(sample), symbol=list(symbol), aux_note=list(note))


ANN = annotations((0, "N", ""), (10, "+", "(N"), (20, "N", ""), (30, "+", "(AFIB\x00"), (40, "N", ""),
                  (50, "+", "(SBR"), (60, "V", ""), (90, '"', "M"))


def test_recording_is_cut_after_the_last_beat():
    assert prepare_ltafdb.end_of_beats(ANN, 1000) == 61      # the note at 90 is not a beat
    assert prepare_ltafdb.end_of_beats(ANN, 50) == 50


def test_recording_without_beats_is_an_error():
    with pytest.raises(ValueError):
        prepare_ltafdb.end_of_beats(annotations((5, "+", "(N")), 100)


def test_rhythm_labels():
    labels = prepare_ltafdb.rhythm_labels(ANN, 61)
    assert len(labels) == 61
    assert set(labels[:10]) == {prepare_ltafdb.OTHER}        # before the first label
    assert set(labels[10:30]) == {0}
    assert set(labels[30:50]) == {1}
    assert set(labels[50:]) == {prepare_ltafdb.OTHER}


def run_prepare(raw, out):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_ltafdb.py"),
                           "--raw", str(raw), "--out", str(out), "--s4ecg", "unused"],
                          capture_output=True, text=True)


def test_prepare_never_deletes_files(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    raw = tmp_path / "raw"
    assert run_prepare(raw, out).returncode != 0             # wrong --raw
    raw.mkdir()
    (raw / "00.hea").write_text("")
    result = run_prepare(raw, out)                           # output folder in use
    assert result.returncode != 0 and "not empty" in result.stderr
    assert [p.name for p in out.iterdir()] == ["keep.txt"]


def test_merge():
    calm = [False, True, True, True, False, False, True]
    assert merge_test.merge(calm, 60).tolist() == [0, 1, 1, 1, 2, 3, 4]
    assert merge_test.merge(calm, 2).tolist() == [0, 1, 1, 2, 3, 4, 5]


def test_lost_episode():
    is_af = np.array([False, False, False, True, False, True])
    token = np.array([0, 0, 0, 0, 1, 2])                     # the first AF beat is hidden in a normal token
    assert merge_test.count_lost_episodes(is_af, token, np.ones(6)) == (2, 1)


@pytest.mark.parametrize("path", sorted((ROOT / "cluster").glob("*.pbs")), ids=lambda p: p.name)
def test_cluster_scripts_have_linux_line_endings(path):
    assert b"\r" not in path.read_bytes()
