#!/usr/bin/env python3
"""Pipe-chain finding and connected-component grouping of unit segments."""
import pymupdf, json, math, os, sys, time, collections, hashlib, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_ROOT = os.path.dirname(HERE)
LAB = os.path.dirname(ENGINE_ROOT)
V2_DIR = os.path.join(ENGINE_ROOT, "ground_truth_v2")
CLUST_DIR = os.path.join(ENGINE_ROOT, "stage2", "clustering")
WORK = os.path.join(HERE, "work")
sys.path.insert(0, V2_DIR)
sys.path.insert(0, CLUST_DIR)
import build_v2 as B
from cluster import canonical_repr

PIPE_MIN_LEN = 150.0
ANGLE_STEP_DEG = 0.5
OFFSET_TOL = 1.0
GAP_TOL = 2.0
ROUND_Q = 0.01
COVER_OVL = 0.6          # overlap coefficient threshold for coverage

# ------------------------------------------------------------ step 1

# ------------------------------------------------------------ step 2 (案4)
def find_pipe_chains(unit):
    """Maximal collinear chains. Returns list of chains, each a dict with
    member segment indices and covered length (union of projections)."""
    buckets = collections.defaultdict(list)
    for i, s in enumerate(unit):
        dx, dy = s[2] - s[0], s[3] - s[1]
        if math.hypot(dx, dy) < 1e-9:
            continue
        theta = math.atan2(dy, dx) % math.pi
        b = int(round(theta / math.radians(ANGLE_STEP_DEG)))
        buckets[b].append(i)
    chains = []
    for b, idxs in buckets.items():
        theta = b * math.radians(ANGLE_STEP_DEG)
        ux, uy = math.cos(theta), math.sin(theta)
        nx, ny = -uy, ux
        items = []
        for i in idxs:
            s = unit[i]
            off = nx * s[0] + ny * s[1]
            t1 = ux * s[0] + uy * s[1]
            t2 = ux * s[2] + uy * s[3]
            items.append((off, min(t1, t2), max(t1, t2), i))
        items.sort(key=lambda it: it[0])
        # seed-based offset clustering: a new group starts when the offset
        # leaves OFFSET_TOL of the group's FIRST offset (no transitive
        # chaining — dense parallel lines must not merge into one band)
        line_groups, cur = [], [items[0]]
        for it in items[1:]:
            if it[0] - cur[0][0] <= OFFSET_TOL:
                cur.append(it)
            else:
                line_groups.append(cur); cur = [it]
        line_groups.append(cur)
        for g in line_groups:
            g.sort(key=lambda it: it[1])
            run = [g[0]]
            def flush(run):
                covered, lo, hi = 0.0, run[0][1], run[0][2]
                for it in run[1:]:
                    if it[1] <= hi:
                        hi = max(hi, it[2])
                    else:
                        covered += hi - lo; lo, hi = it[1], it[2]
                covered += hi - lo
                chains.append({"members": [it[3] for it in run],
                               "length": covered})
            for it in g[1:]:
                if it[1] - max(x[2] for x in run) <= GAP_TOL:
                    run.append(it)
                else:
                    flush(run); run = [it]
            flush(run)
    return chains

# ------------------------------------------------------------ step 3
def group_components(unit, path_meta, excluded):
    """Stage-2 grouping rules (build_v2.group_candidates equivalent)."""
    keep = []
    for s in unit:
        if B.seg_len(s) > 60.0:
            continue
        mx, my = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
        bad = False
        for kind, val in excluded:
            if kind == "below_y" and my > val:
                bad = True; break
            if kind == "rect" and val[0] <= mx <= val[2] and val[1] <= my <= val[3]:
                bad = True; break
        if not bad:
            keep.append(s)
    parent = list(range(len(keep)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    key2idx = {}
    for i, s in enumerate(keep):
        for k in ((round(s[0] * 2) / 2, round(s[1] * 2) / 2),
                  (round(s[2] * 2) / 2, round(s[3] * 2) / 2)):
            if k in key2idx:
                union(i, key2idx[k])
            else:
                key2idx[k] = i
    groups = collections.defaultdict(list)
    for i, s in enumerate(keep):
        groups[find(i)].append(s)
    comps = []
    for segs in groups.values():
        xs = [s[0] for s in segs] + [s[2] for s in segs]
        ys = [s[1] for s in segs] + [s[3] for s in segs]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        paths = {s[4] for s in segs}
        n_prim = sum(path_meta[p]["n_prim"] for p in paths)
        if not (3 <= w <= 170 and 3 <= h <= 170 and n_prim >= 3):
            continue
        comps.append({"segs": [(s[0], s[1], s[2], s[3]) for s in segs],
                      "bbox": bbox, "n_prim": int(n_prim)})
    comps.sort(key=lambda c: (c["bbox"][1], c["bbox"][0]))
    return comps

# ------------------------------------------------------------ main

