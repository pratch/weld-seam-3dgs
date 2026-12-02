"""Import this BEFORE any module that does `from analyze_failures import ConfigurableSeamDetector`.
Wraps the detector so every call's full result (incl. p1/p2 line endpoints) is kept; the old exports kept only err_mm/w_mm/n."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/20261127_cir1_seam_failure_taxonomy"))
import analyze_failures as AF  # noqa: E402

REG = []
_Orig = AF.ConfigurableSeamDetector


class RecDet(_Orig):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.records = []
        self.is_v4 = abs(self.z_min - 0.60) < 1e-9
        REG.append(self)

    def detect_with_diag(self, z):
        r, d = super().detect_with_diag(z)
        self.records.append(r)
        return r, d


AF.ConfigurableSeamDetector = RecDet


def reset():
    REG.clear()


def v4_records():
    return [d for d in REG if d.is_v4][-1].records


def gate(outs, timestamps):
    """Same temporal gate as the original evaluation, but on the full records (keeps p1/p2)."""
    import numpy as np
    filtered = []
    for i, item in enumerate(outs):
        if item is None:
            filtered.append(None)
            continue
        nbrs = [outs[j]["err_mm"] for j in range(max(0, i - 3), min(len(outs), i + 4))
                if j != i and outs[j] is not None and abs(timestamps[j] - timestamps[i]) < 0.65]
        if len(nbrs) >= 2 and abs(item["err_mm"] - float(np.median(nbrs))) > 12.0 and item["n"] < 65:
            filtered.append(None)
        else:
            filtered.append(item)
    return filtered


def slim(r):
    return None if r is None else {k: r[k] for k in ("err_mm", "w_mm", "n", "p1", "p2")}
