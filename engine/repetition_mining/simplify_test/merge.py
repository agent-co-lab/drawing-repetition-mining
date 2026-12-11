#!/usr/bin/env python3
"""Bidirectional segment-coverage verification for clustering stage B."""
import math
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "stage2", "clustering"))
from cluster import orient_points

COV_TOL_PT = 0.2
COV_MIN = 0.9
SAMPLE_STEP_PT = 0.05
MAX_SAMPLES = 20000


def normalize_segs(segs, k=0):
    """Translate bbox min to origin, scale long side to 1, apply
    orientation k (cluster.orient_points convention). Returns
    (normalized segs as (N,4) float array, long_side)."""
    xs = [s[0] for s in segs] + [s[2] for s in segs]
    ys = [s[1] for s in segs] + [s[3] for s in segs]
    x0, y0 = min(xs), min(ys)
    long_side = max(max(xs) - x0, max(ys) - y0)
    if long_side <= 0:
        return np.zeros((0, 4)), 0.0
    pts = []
    for s in segs:
        pts.append(((s[0] - x0) / long_side, (s[1] - y0) / long_side))
        pts.append(((s[2] - x0) / long_side, (s[3] - y0) / long_side))
    op = orient_points(pts, k)
    mx = min(p[0] for p in op)
    my = min(p[1] for p in op)
    arr = np.array([(op[i][0] - mx, op[i][1] - my,
                     op[i + 1][0] - mx, op[i + 1][1] - my)
                    for i in range(0, len(op), 2)], dtype=float)
    return arr, long_side


def _sample_points(segs_norm, long_side):
    """Sample points along normalized segments; step ~SAMPLE_STEP_PT in
    original pt (converted). Returns (points (N,2), weights (N,))."""
    lens = np.hypot(segs_norm[:, 2] - segs_norm[:, 0],
                    segs_norm[:, 3] - segs_norm[:, 1])
    total_pt = float(lens.sum()) * long_side
    step_pt = max(SAMPLE_STEP_PT, total_pt / MAX_SAMPLES)
    step = step_pt / long_side
    pts, wts = [], []
    for (x1, y1, x2, y2), ln in zip(segs_norm, lens):
        if ln <= 0:
            continue
        n = max(2, int(math.ceil(ln / step)) + 1)
        t = np.linspace(0.0, 1.0, n)
        seg_pts = np.stack([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t], axis=1)
        # trapezoid-ish weights: interior points weigh step, ends half
        w = np.full(n, ln / (n - 1))
        w[0] *= 0.5
        w[-1] *= 0.5
        pts.append(seg_pts)
        wts.append(w)
    if not pts:
        return np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(pts), np.concatenate(wts)


def _seg_arrays(segs_norm):
    ax, ay = segs_norm[:, 0], segs_norm[:, 1]
    bx, by = segs_norm[:, 2], segs_norm[:, 3]
    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy
    seg_len2[seg_len2 == 0] = 1e-18
    return ax, ay, dx, dy, seg_len2


def _covered_fraction(pts, wts, segs_norm, tol_norm, seg_arrays=None):
    """Length-weighted fraction of sample points within tol of any
    segment in segs_norm."""
    if len(pts) == 0 or len(segs_norm) == 0:
        return 0.0
    if seg_arrays is None:
        seg_arrays = _seg_arrays(segs_norm)
    ax, ay, dx, dy, seg_len2 = seg_arrays
    covered = np.zeros(len(pts), dtype=bool)
    CH = 4000
    for i0 in range(0, len(pts), CH):
        P = pts[i0:i0 + CH]
        # (n, m) projection parameters
        t = ((P[:, 0:1] - ax) * dx + (P[:, 1:2] - ay) * dy) / seg_len2
        t = np.clip(t, 0.0, 1.0)
        cx = ax + t * dx
        cy = ay + t * dy
        d2 = (P[:, 0:1] - cx) ** 2 + (P[:, 1:2] - cy) ** 2
        covered[i0:i0 + CH] = (d2.min(axis=1) <= tol_norm * tol_norm)
    w = wts.sum()
    return float(wts[covered].sum() / w) if w > 0 else 0.0




def bidirectional_coverage(segs_a, segs_b):
    """Best-over-8-orientations bidirectional coverage of two raw
    segment sets. Returns (cov_ab, cov_ba, k) at the orientation
    maximizing min(cov_ab, cov_ba). Tolerance COV_TOL_PT pt."""
    a_norm, ls_a = normalize_segs(segs_a, 0)
    if ls_a <= 0:
        return 0.0, 0.0, 0
    pts_a, w_a = _sample_points(a_norm, ls_a)
    tol_a = COV_TOL_PT / ls_a
    best = (-1.0, 0.0, 0.0, 0)
    for k in range(8):
        b_norm, ls_b = normalize_segs(segs_b, k)
        if ls_b <= 0:
            continue
        cov_ab = _covered_fraction(pts_a, w_a, b_norm, tol_a)
        pts_b, w_b = _sample_points(b_norm, ls_b)
        tol_b = COV_TOL_PT / ls_b
        cov_ba = _covered_fraction(pts_b, w_b, a_norm, tol_b)
        score = min(cov_ab, cov_ba)
        if score > best[0]:
            best = (score, cov_ab, cov_ba, k)
    return best[1], best[2], best[3]


def total_len(segs):
    return sum(math.hypot(s[2] - s[0], s[3] - s[1]) for s in segs)


class Rep:
    """Cached normalized forms of one representative segment set:
    orientation-0 normalized segments + sample points, and all 8
    oriented forms with their sample points. Numerically identical to
    calling normalize_segs/_sample_points per pair; only faster."""

    def __init__(self, segs):
        self.a_norm, self.ls = normalize_segs(segs, 0)
        self.a_arrays = _seg_arrays(self.a_norm) if len(self.a_norm) else None
        self.pts, self.w = _sample_points(self.a_norm, self.ls)
        self.oriented = {}
        for k in range(8):
            nrm, ls = normalize_segs(segs, k)
            p, w = _sample_points(nrm, ls)
            self.oriented[k] = (nrm, ls, p, w,
                                _seg_arrays(nrm) if len(nrm) else None)


def bidirectional_coverage_cached(ra, rb):
    """Same math as bidirectional_coverage, using Rep caches."""
    if ra.ls <= 0 or rb.ls <= 0:
        return 0.0, 0.0, 0
    tol_a = COV_TOL_PT / ra.ls
    best = (-1.0, 0.0, 0.0, 0)
    for k in range(8):
        b_norm, ls_b, pts_b, w_b, b_arrays = rb.oriented[k]
        cov_ab = _covered_fraction(ra.pts, ra.w, b_norm, tol_a,
                                   seg_arrays=b_arrays)
        if cov_ab <= best[0]:
            continue  # min(cov_ab, cov_ba) cannot beat the best score
        tol_b = COV_TOL_PT / ls_b
        cov_ba = _covered_fraction(pts_b, w_b, ra.a_norm, tol_b,
                                   seg_arrays=ra.a_arrays)
        score = min(cov_ab, cov_ba)
        if score > best[0]:
            best = (score, cov_ab, cov_ba, k)
    return best[1], best[2], best[3]
