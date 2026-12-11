#!/usr/bin/env python3
"""Annotation geometry helpers: label bands, closed-loop zones."""
import pymupdf, json, math, os, sys, collections, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ENGINE_ROOT, "ground_truth_v2"))
sys.path.insert(0, os.path.join(ENGINE_ROOT, "repetition_mining"))
sys.path.insert(0, HERE)
import build_v2 as B
import mine as M

CHAIN_GAP_TOL = 9.0
CHAIN_MIN_LEN = 40.0
BAND_VTOL = 2.2
FLANK_TOL = 4.5
BESIDE_DIST = 7.0
STRING_GAP = 2.0
SIZE_DIST = 17.0

STANDARD_CODES = {"S", "SR", "C", "CR", "CH", "CHR", "CD", "CDR", "H", "HR",
                  "B", "BR", "O", "OR", "D", "E", "OV", "RD", "KD", "KV", "R"}


def mask_key(doc, xref, cache={}):
    if xref in cache:
        return cache[xref]
    info = doc.extract_image(xref)
    key = None
    if info.get("smask"):
        mpix = pymupdf.Pixmap(doc, info["smask"])
        key = hashlib.sha1(mpix.samples).hexdigest()[:12]
    cache[xref] = key
    return key


def build_bands(unit):
    M.GAP_TOL = CHAIN_GAP_TOL
    chains = M.find_pipe_chains(unit)
    bands = []
    for ch in chains:
        if ch["length"] < CHAIN_MIN_LEN:
            continue
        segs = [unit[i] for i in ch["members"]]
        s0 = max(segs, key=lambda s: B.seg_len(s))
        th = math.atan2(s0[3] - s0[1], s0[2] - s0[0]) % math.pi
        ux, uy = math.cos(th), math.sin(th)
        nx, ny = -uy, ux
        off = sum(nx * s[0] + ny * s[1] for s in segs) / len(segs)
        ivs = []
        for s in segs:
            t1 = ux * s[0] + uy * s[1]; t2 = ux * s[2] + uy * s[3]
            ivs.append((min(t1, t2), max(t1, t2)))
        bands.append({"ux": ux, "uy": uy, "nx": nx, "ny": ny, "off": off,
                      "ivs": ivs, "segs": segs})
    return bands


def glyph_band_relation(g, bands):
    """Returns ('A', band) if in a band gap flanked both sides,
    ('B', dist) if merely near band segments, else (None, dist)."""
    x0, y0, x1, y1 = g["bbox"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    best = 1e9
    for b in bands:
        v = b["nx"] * cx + b["ny"] * cy
        if abs(v - b["off"]) <= BAND_VTOL:
            us = [b["ux"] * x + b["uy"] * y for x in (x0, x1) for y in (y0, y1)]
            u0, u1 = min(us), max(us)
            left = any(iv[1] >= u0 - FLANK_TOL - 0.6 and iv[1] <= u0 + 0.6 or
                       iv[0] <= u0 <= iv[1] for iv in b["ivs"])
            right = any(iv[0] <= u1 + FLANK_TOL + 0.6 and iv[0] >= u1 - 0.6 or
                        iv[0] <= u1 <= iv[1] for iv in b["ivs"])
            if left and right:
                return "A", 0.0
    return None, best


def seg_dist(px, py, s):
    ax, ay, bx, by = s[0], s[1], s[2], s[3]
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def path_zones(doc, pno):
    """Tag circles from individual drawing paths (a circle path keeps its
    own rect even when pipes pass through the tag)."""
    zones = []
    for dr in doc[pno - 1].get_drawings():
        r = dr["rect"]
        w, h = r.width, r.height
        if abs(w - h) > 6:
            continue
        kinds = [it[0] for it in dr["items"]]
        if 20 <= w <= 64 and "c" in kinds:
            zones.append((r.x0 + 2.5, r.y0 + 2.5, r.x1 - 2.5, r.y1 - 2.5))
    return zones


def closed_loop_zones(unit):
    """Closed vector loops (tag circles, diamond markers, small equipment
    outlines) from segments <=45pt, endpoint-grouped."""
    segs = [s for s in unit if B.seg_len(s) <= 65.0]
    parent = list(range(len(segs)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb
    key2idx = {}
    for i, s in enumerate(segs):
        for k in ((round(s[0] * 2) / 2, round(s[1] * 2) / 2),
                  (round(s[2] * 2) / 2, round(s[3] * 2) / 2)):
            if k in key2idx: union(i, key2idx[k])
            else: key2idx[k] = i
    groups = collections.defaultdict(list)
    for i, s in enumerate(segs):
        groups[find(i)].append(s)
    zones = []
    for ss in groups.values():
        if len(ss) < 4:
            continue
        xs = [s[0] for s in ss] + [s[2] for s in ss]
        ys = [s[1] for s in ss] + [s[3] for s in ss]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if 9 <= w <= 64 and 9 <= h <= 64 and abs(w - h) <= 8:
            zones.append((min(xs) + 1.5, min(ys) + 1.5, max(xs) - 1.5, max(ys) - 1.5))
    return zones


def in_zones(cx, cy, zones):
    return any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in zones)








