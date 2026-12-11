#!/usr/bin/env python3
"""Glyph classification helpers, band finding, stroke maps for R/D pipe tracing."""
import collections, json, math, os, pickle, sys
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(BASE)
sys.path.insert(0, os.path.join(LAB, "ground_truth_v2"))
sys.path.insert(0, os.path.join(LAB, "repetition_mining"))
sys.path.insert(0, os.path.join(LAB, "annotation_reading"))
import mine as M
import mine12
import mine19 as M19
import build_v2 as B
import read_annotations as RA
import glyph_classify as G

ZOOM = 4.0
ACC_S, ACC_M = 0.90, 0.05
MIN_LEN = 40.0
CLUSTER_R = 4.0
T_TOL = 2.5
BR_MAX = 14.0
CHAIN_GAP = 10.0


def seg_dist(px, py, s):
    ax, ay, bx, by = s[0], s[1], s[2], s[3]
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return math.hypot(px - ax, py - ay), 0.0
    t = ((px - ax) * dx + (py - ay) * dy) / L2
    tc = max(0.0, min(1.0, t))
    return math.hypot(px - (ax + tc * dx), py - (ay + tc * dy)), t


def seg_key(s):
    a = (round(s[0] * 2), round(s[1] * 2))
    b = (round(s[2] * 2), round(s[3] * 2))
    return (a, b) if a <= b else (b, a)


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


# ---------------- glyph classification ----------------

def classify_page_glyphs(doc, pno, exset):
    """Classify every small stamp placement from its rendered crop,
    using the template set passed in (glyph_classify bitmaps)."""
    page = doc[pno - 1]
    out = []
    seen = set()
    for d in page.get_image_info(xrefs=True):
        bb = d["bbox"]
        x0, y0, x1, y1 = bb
        w, h = x1 - x0, y1 - y0
        if not (3.0 <= w <= 9.0 and 3.0 <= h <= 9.0):
            continue
        key = tuple(round(v, 1) for v in bb)
        if key in seen:
            continue
        seen.add(key)
        bmp = G.crop_bitmap(doc, pno, bb)
        if bmp is None:
            continue
        char, score, margin = exset.classify(bmp)
        out.append({"bbox": [round(v, 2) for v in bb],
                    "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2,
                    "char": char, "score": score, "margin": margin,
                    "accepted": bool(score >= ACC_S and margin >= ACC_M)})
    return out


def find_band(g, bands):
    x0, y0, x1, y1 = g["bbox"]
    cx, cy = g["cx"], g["cy"]
    for b in bands:
        v = b["nx"] * cx + b["ny"] * cy
        if abs(v - b["off"]) <= RA.BAND_VTOL:
            us = [b["ux"] * x + b["uy"] * y
                  for x in (x0, x1) for y in (y0, y1)]
            u0, u1 = min(us), max(us)
            left = any(iv[1] >= u0 - RA.FLANK_TOL - 0.6 and
                       iv[1] <= u0 + 0.6 or iv[0] <= u0 <= iv[1]
                       for iv in b["ivs"])
            right = any(iv[0] <= u1 + RA.FLANK_TOL + 0.6 and
                        iv[0] >= u1 - 0.6 or iv[0] <= u1 <= iv[1]
                        for iv in b["ivs"])
            if left and right:
                return b
    return None


def stroke_maps(doc, pno):
    """Per-segment-key stroke info from the page's drawings:
    (grey_keys, width_by_key). Only straight items and rect edges."""
    grey = set()
    wmap = {}
    for dr in doc[pno - 1].get_drawings():
        c = dr.get("color")
        is_grey = c is not None and min(c) >= 0.3
        w = dr.get("width")
        for it in dr["items"]:
            if it[0] == "l":
                k = seg_key((it[1].x, it[1].y, it[2].x, it[2].y))
                if is_grey:
                    grey.add(k)
                if w is not None:
                    wmap[k] = w
            elif it[0] == "re":
                r = it[1]
                for s in ((r.x0, r.y0, r.x1, r.y0), (r.x1, r.y0, r.x1, r.y1),
                          (r.x1, r.y1, r.x0, r.y1), (r.x0, r.y1, r.x0, r.y0)):
                    k = seg_key(s)
                    if is_grey:
                        grey.add(k)
                    if w is not None:
                        wmap[k] = w
    return grey, wmap


# ---------------- chain graph + tracing ----------------





# ---------------- main ----------------



def build_chain_graph(unit):
    M.GAP_TOL = CHAIN_GAP
    all_chains = M.find_pipe_chains(unit)
    chains = [c for c in all_chains if c["length"] >= MIN_LEN]
    seg2chain = {}
    for ci, ch in enumerate(chains):
        for i in ch["members"]:
            seg2chain[i] = ci
    geo = []
    for ch in chains:
        segs = [unit[i] for i in ch["members"]]
        s0 = max(segs, key=lambda s: B.seg_len(s))
        th = math.atan2(s0[3] - s0[1], s0[2] - s0[0]) % math.pi
        ux, uy = math.cos(th), math.sin(th)
        pts = []
        for s in segs:
            for (x, y) in ((s[0], s[1]), (s[2], s[3])):
                pts.append((ux * x + uy * y, x, y))
        pts.sort()
        geo.append({"ux": ux, "uy": uy,
                    "lo": (pts[0][1], pts[0][2]), "hi": (pts[-1][1], pts[-1][2]),
                    "tlo": pts[0][0], "thi": pts[-1][0]})
    ends = []
    for ci, g in enumerate(geo):
        ends.append((g["lo"][0], g["lo"][1], ci, 0))
        ends.append((g["hi"][0], g["hi"][1], ci, 1))
    d = DSU(len(ends))
    grid = collections.defaultdict(list)
    for ei, (x, y, ci, w) in enumerate(ends):
        cx, cy = int(x // CLUSTER_R), int(y // CLUSTER_R)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ej in grid.get((cx + dx, cy + dy), ()):
                    if math.hypot(x - ends[ej][0], y - ends[ej][1]) <= CLUSTER_R:
                        d.union(ei, ej)
        grid[(cx, cy)].append(ei)
    adj = collections.defaultdict(set)

    def connect(a, b):
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    cl2 = collections.defaultdict(set)
    for ei, (x, y, ci, w) in enumerate(ends):
        cl2[d.find(ei)].add(ci)
    for cs in cl2.values():
        cs = sorted(cs)
        for a in range(len(cs)):
            for b in range(a + 1, len(cs)):
                connect(cs[a], cs[b])
    SC = 16.0
    sgrid = collections.defaultdict(list)
    for i, ci in seg2chain.items():
        s = unit[i]
        for gx in range(int(min(s[0], s[2]) // SC), int(max(s[0], s[2]) // SC) + 1):
            for gy in range(int(min(s[1], s[3]) // SC), int(max(s[1], s[3]) // SC) + 1):
                sgrid[(gx, gy)].append(i)
    for (x, y, ci, w) in ends:
        for j in sgrid.get((int(x // SC), int(y // SC)), ()):
            cj = seg2chain[j]
            if cj == ci:
                continue
            dist, t = seg_dist(x, y, unit[j])
            if dist <= T_TOL and 0.02 < t < 0.98:
                connect(ci, cj)
    for ei, (x, y, ci, w) in enumerate(ends):
        g = geo[ci]
        ox, oy = (-g["ux"], -g["uy"]) if w == 0 else (g["ux"], g["uy"])
        for ej, (x2, y2, cj, w2) in enumerate(ends):
            if cj == ci:
                continue
            vx, vy = x2 - x, y2 - y
            gap = math.hypot(vx, vy)
            if gap <= CLUSTER_R or gap > BR_MAX:
                continue
            g2 = geo[cj]
            o2x, o2y = (-g2["ux"], -g2["uy"]) if w2 == 0 else (g2["ux"], g2["uy"])
            if ox * o2x + oy * o2y < -0.998 and \
               abs(vx * oy - vy * ox) <= 1.2 and vx * ox + vy * oy > 0:
                connect(ci, cj)
    return chains, seg2chain, geo, adj


