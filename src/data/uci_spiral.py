"""Loader for the UCI 'Parkinson Disease Spiral Drawings Using Digitized Graphics Tablet' dataset (Isenkul et al.).

Each file is one subject: ``X;Y;Z;Pressure;GripAngle;Timestamp;TestID`` (Timestamp in ms; TestID 0 = static spiral,
1 = dynamic spiral, 2 = circular motion). Folders: hw_dataset/control (15), hw_dataset/parkinson (25),
new_dataset/parkinson (37 files). Coordinates are tablet units (physical scale not documented).

The three groups were evidently acquired in different batches (sampling interval, speed and duplicate-sample rates differ),
so we expose batch-level metadata and resample every recording to a common rate.
"""
from pathlib import Path
from typing import Dict, Iterator, List, Sequence
import numpy as np

GROUP_DIRS = {"control": "hw_dataset/control", "pd_hw": "hw_dataset/parkinson", "pd_new": "new_dataset/parkinson"}


def read_subject_file(path: Path) -> np.ndarray:
    raw = Path(path).read_bytes().decode("latin-1").replace("\r", "")
    rows = [[float(v) for v in l.split(";")] for l in raw.split("\n") if l.strip()]
    return np.array(rows, dtype=float)


def make_recording(arr: np.ndarray, subject: str, group: str, test: int, fs_out: float = 100.0,
                   gap_ms: float = 100.0, min_seg_s: float = 0.5, require_pressure: bool = True) -> Dict:
    """Clean one (subject, test) recording and resample its contiguous segments to ``fs_out``.

    Steps: keep rows of this test (and pressure > 0 if requested); drop non-increasing timestamps; split at time gaps
    longer than ``gap_ms`` (pen lifts / dropouts); linearly resample each segment of at least ``min_seg_s`` seconds.
    Also records native-acquisition descriptors (median sampling interval, share of repeated positions, gap count).
    """
    a = arr[arr[:, 6] == test]
    if require_pressure:
        a = a[a[:, 3] > 0]
    if len(a) < 3:
        return dict(subject=subject, group=group, label=int(group != "control"), test=test, segments=[], fs=fs_out,
                    pressure=np.array([]), grip=np.array([]), dt_native_ms=np.nan, dup_frac=np.nan, n_gaps=0, n_native=len(a), duration_s=0.0)
    keep = np.r_[True, np.diff(a[:, 5]) > 0]
    a = a[keep]
    t = a[:, 5]
    dt = np.diff(t)
    dup = float(((np.diff(a[:, 0]) == 0) & (np.diff(a[:, 1]) == 0)).mean()) if len(a) > 1 else np.nan
    cuts = np.where(dt > gap_ms)[0] + 1
    segs, press, grip = [], [], []
    for s in np.split(np.arange(len(a)), cuts):
        if len(s) < 3 or (t[s[-1]] - t[s[0]]) / 1000.0 < min_seg_s:
            continue
        tt = (t[s] - t[s[0]]) / 1000.0
        grid = np.arange(0.0, tt[-1], 1.0 / fs_out)
        segs.append(np.stack([np.interp(grid, tt, a[s, 0]), np.interp(grid, tt, a[s, 1]), np.zeros_like(grid)], axis=1))
        press.append(a[s, 3]); grip.append(a[s, 4])
    return dict(subject=subject, group=group, label=int(group != "control"), test=test, segments=segs, fs=fs_out,
                pressure=np.concatenate(press) if press else np.array([]), grip=np.concatenate(grip) if grip else np.array([]),
                dt_native_ms=float(np.median(dt)) if len(dt) else np.nan, dup_frac=dup, n_gaps=int(len(cuts)),
                n_native=int(len(a)), duration_s=float(sum(len(s) for s in segs) / fs_out))


def iter_recordings(root: str, tests: Sequence[int] = (0, 1), **kw) -> Iterator[Dict]:
    root = Path(root)
    for group, rel in GROUP_DIRS.items():
        for p in sorted((root / rel).glob("*.txt")):
            arr = read_subject_file(p)
            for test in tests:
                rec = make_recording(arr, p.stem, group, test, **kw)
                if rec["segments"]:
                    yield rec
