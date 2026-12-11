#!/usr/bin/env python3
"""Canonical shape representation helpers (orientation-invariant normalization)."""
import pymupdf, json, math, os, sys, time, collections, hashlib, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_ROOT = os.path.dirname(os.path.dirname(HERE))
V2_DIR = os.path.join(ENGINE_ROOT, "ground_truth_v2")
STAGE2_DIR = os.path.join(ENGINE_ROOT, "stage2")
WORK = os.path.join(HERE, "work")
sys.path.insert(0, V2_DIR)
import build_v2 as B

# ---------------- parameters (adopted values; trials recorded in summary)
ROUND_Q = 0.01          # rounding grid in normalized units (long side = 1)
ROUND_Q_TRIALS = [0.002, 0.005, 0.01, 0.02, 0.05]
SMALL_MAX = 2           # exact clusters of size <= this are "small" units
ANCHOR_MIN = 3          # exact clusters of size >= this are anchors
NEAR_T = 0.05           # adopted after inspecting the NN distance distribution:
                        # percentiles 10%=0.026 / 25%=0.067 / 50%=0.261 — no sharp
                        # gap, so we take the near-identical band (<0.05 z-units
                        # over 14 dims) only. Conservative by design.


# ------------------------------------------------------------ re-extraction


# ------------------------------------------------------------ normalization
def orient_points(pts, k):
    """k=0..7: rotations 0/90/180/270, k>=4 applies mirror first."""
    out = []
    for (x, y) in pts:
        if k >= 4:
            x = -x
        r = k % 4
        if r == 1:
            x, y = y, -x
        elif r == 2:
            x, y = -x, -y
        elif r == 3:
            x, y = -y, x
        out.append((x, y))
    return out

def canonical_repr(segs, q):
    """Lexicographically smallest rounded segment-set over 8 orientations."""
    xs = [s[0] for s in segs] + [s[2] for s in segs]
    ys = [s[1] for s in segs] + [s[3] for s in segs]
    x0, y0 = min(xs), min(ys)
    long_side = max(max(xs) - x0, max(ys) - y0)
    if long_side <= 0:
        return None
    pts = []
    for s in segs:
        pts.append(((s[0] - x0) / long_side, (s[1] - y0) / long_side))
        pts.append(((s[2] - x0) / long_side, (s[3] - y0) / long_side))
    best = None
    for k in range(8):
        op = orient_points(pts, k)
        mx = min(p[0] for p in op); my = min(p[1] for p in op)
        rp = [(round((p[0] - mx) / q), round((p[1] - my) / q)) for p in op]
        segset = set()
        for i in range(0, len(rp), 2):
            a, b = rp[i], rp[i + 1]
            if a == b:
                continue
            segset.add((a, b) if a <= b else (b, a))
        rep = tuple(sorted(segset))
        if best is None or rep < best:
            best = rep
    return best

def exact_clusters(cands, q):
    groups = collections.defaultdict(list)
    for i, c in enumerate(cands):
        rep = canonical_repr(c["segs"], q)
        h = hashlib.sha1(repr(rep).encode()).hexdigest() if rep else f"none-{i}"
        groups[h].append(i)
    return list(groups.values())

# ------------------------------------------------------------ features
def feature_matrix(cands):
    X = B.feat_matrix([c["feat"] for c in cands])
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0
    return (X - mu) / sd

# NOTE on rotation: orientation is canonicalized in the exact-hash stage
# (8 orientations). The near stage's feature distance is NOT rotation-
# adjusted (aspect_log / sym_v / sym_h are orientation-sensitive), which
# makes near-attachment conservative: rotated near-variants are missed
# rather than wrongly merged. Recorded as a limitation in summary.md.

# ------------------------------------------------------------ main

