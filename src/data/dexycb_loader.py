"""DexYCB loader: extracts a hand-joint trajectory per sequence from the label files.

DexYCB (Chao et al., CVPR 2021) contains 10 healthy subjects, 8 camera views and 100 sequences
per subject. Each ``labels_XXXXXX.npz`` stores ``joint_3d`` (1, 21, 3) in camera coordinates
(metres), or all -1 when no hand annotation exists. No MANO files are needed here.

Directory layout expected under ``$DEX_YCB_DIR``::

    20200709-subject-01/<sequence>/meta.yml
    20200709-subject-01/<sequence>/<camera-serial>/labels_000000.npz
"""
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence
import numpy as np
import yaml

SUBJECTS = ["20200709-subject-01", "20200813-subject-02", "20200820-subject-03",
            "20200903-subject-04", "20200908-subject-05", "20200918-subject-06",
            "20200928-subject-07", "20201002-subject-08", "20201015-subject-09",
            "20201022-subject-10"]
SERIALS = ["836212060125", "839512060362", "840412060917", "841412060263",
           "932122060857", "932122060861", "932122061900", "932122062010"]
JOINTS = ["wrist", "thumb_mcp", "thumb_pip", "thumb_dip", "thumb_tip", "index_mcp", "index_pip",
          "index_dip", "index_tip", "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
          "ring_mcp", "ring_pip", "ring_dip", "ring_tip", "little_mcp", "little_pip",
          "little_dip", "little_tip"]


def available_serials(root: str) -> List[int]:
    """Indices into SERIALS of the camera folders present in the first sequence found under root."""
    for sdir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        for seq in sorted(p for p in sdir.iterdir() if p.is_dir()):
            ids = [i for i, s in enumerate(SERIALS) if (seq / s).is_dir()]
            if ids:
                return ids
    return []


def _fill_gaps(x: np.ndarray, valid: np.ndarray, max_gap: int) -> Optional[np.ndarray]:
    """Trim invalid ends, linearly interpolate internal gaps <= max_gap; None if impossible."""
    idx = np.where(valid)[0]
    if len(idx) < 2:
        return None
    x, valid = x[idx[0]:idx[-1] + 1], valid[idx[0]:idx[-1] + 1]
    gap = 0
    for ok in valid:
        gap = 0 if ok else gap + 1
        if gap > max_gap:
            return None
    t = np.arange(len(x))
    return np.stack([np.interp(t, t[valid], x[valid, k]) for k in range(3)], axis=1)


class DexYCBTrajectories:
    """Iterate over (subject, sequence, camera) hand-joint trajectories in millimetres.

    Args:
        root: DexYCB root directory (``$DEX_YCB_DIR``).
        serial_ids: indices into ``SERIALS`` of the camera views to read.
        joint: name from ``JOINTS`` (default ``wrist``, the transport component of a reach).
        fs: sampling rate. DexYCB was recorded at 30 fps -- verify against your copy.
        max_gap: longest run of missing frames that is interpolated.
        subjects: optional subset of subject indices.
        max_sequences: optional cap per subject (for quick runs).
    """

    def __init__(self, root: str, serial_ids: Sequence[int] = (0,), joint: str = "wrist",
                 fs: float = 30.0, max_gap: int = 3, subjects: Optional[Sequence[int]] = None,
                 max_sequences: Optional[int] = None, min_frames: int = 15) -> None:
        self.root = Path(root)
        self.serial_ids = list(serial_ids)
        self.joint = JOINTS.index(joint)
        self.fs, self.max_gap, self.min_frames = fs, max_gap, min_frames
        self.subject_ids = list(subjects) if subjects is not None else range(len(SUBJECTS))
        self.max_sequences = max_sequences
        self.skipped: Dict[str, int] = {"no_labels": 0, "gaps": 0, "too_short": 0, "no_meta": 0}

    def __iter__(self) -> Iterator[Dict]:
        for si in self.subject_ids:
            sdir = self.root / SUBJECTS[si]
            if not sdir.is_dir():
                continue
            seqs = sorted(p for p in sdir.iterdir() if p.is_dir())
            for seq in seqs[: self.max_sequences]:
                meta_path = seq / "meta.yml"
                meta = yaml.safe_load(open(meta_path)) if meta_path.exists() else None
                if meta is None:
                    self.skipped["no_meta"] += 1
                for ci in self.serial_ids:
                    cam_dir = seq / SERIALS[ci]
                    if not cam_dir.is_dir():
                        continue
                    n_frames = int(meta["num_frames"]) if meta else len(list(cam_dir.glob("labels_*.npz")))
                    traj = self._load(cam_dir, n_frames)
                    if traj is None:
                        continue
                    yield {"trajectory": traj, "fs": self.fs, "subject": si, "sequence": seq.name,
                           "camera": ci, "mano_side": meta["mano_sides"][0] if meta else "unknown",
                           "ycb_id": meta["ycb_ids"][meta["ycb_grasp_ind"]] if meta else -1}

    def _load(self, cam_dir: Path, n_frames: int) -> Optional[np.ndarray]:
        x = np.full((n_frames, 3), np.nan)
        valid = np.zeros(n_frames, dtype=bool)
        for f in range(n_frames):
            p = cam_dir / f"labels_{f:06d}.npz"
            if not p.exists():
                continue
            j = np.load(p)["joint_3d"][0, self.joint]
            if not np.all(j == -1):
                x[f], valid[f] = j * 1000.0, True        # m -> mm
        if not valid.any():
            self.skipped["no_labels"] += 1
            return None
        filled = _fill_gaps(x, valid, self.max_gap)
        if filled is None:
            self.skipped["gaps"] += 1
            return None
        if len(filled) < self.min_frames:
            self.skipped["too_short"] += 1
            return None
        return filled
