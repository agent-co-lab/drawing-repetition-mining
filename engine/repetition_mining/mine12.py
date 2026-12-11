#!/usr/bin/env python3
"""Page extraction in the display frame (/Rotate 90 pages mapped into it)."""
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
_argv = sys.argv
sys.argv = [sys.argv[0]]           # keep mine.py's PIPE_MIN_LEN at its default
sys.path.insert(0, HERE)
import mine as M
sys.argv = _argv
canonical_repr = M.canonical_repr

PIPE_MIN_LEN = 150.0
ROUND_Q = 0.01
COVER_OVL = 0.6




# ------------------------------------------------- extraction (p31 rotation)
def extract_display(doc, pno):
    """B.extract_page, with /Rotate-90 pages mapped into the displayed frame."""
    pd = B.extract_page(doc, pno)
    page = doc[pno - 1]
    if page.rotation == 0:
        return pd
    assert page.rotation == 90, f"unexpected rotation {page.rotation} on p{pno}"
    H = page.mediabox.height
    def tf(x, y):
        return (H - y, x)
    pd["unit"] = [(*tf(s[0], s[1]), *tf(s[2], s[3]), s[4]) for s in pd["unit"]]
    new_drawings = []
    for dr in pd["drawings"]:
        ndr = dict(dr)
        items = []
        for it in dr["items"]:
            op = it[0]
            if op == "l":
                items.append(("l", pymupdf.Point(*tf(it[1].x, it[1].y)),
                              pymupdf.Point(*tf(it[2].x, it[2].y))) + tuple(it[3:]))
            elif op == "c":
                items.append(("c",) + tuple(
                    pymupdf.Point(*tf(p.x, p.y)) for p in it[1:5]) + tuple(it[5:]))
            elif op == "re":
                r = it[1]
                pts = [tf(r.x0, r.y0), tf(r.x1, r.y0), tf(r.x1, r.y1), tf(r.x0, r.y1)]
                xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                items.append(("re", pymupdf.Rect(min(xs), min(ys), max(xs), max(ys))) + tuple(it[2:]))
            elif op == "qu":
                q = it[1]
                ul = tf(q.ll.x, q.ll.y); ur = tf(q.ul.x, q.ul.y)
                lr = tf(q.ur.x, q.ur.y); ll = tf(q.lr.x, q.lr.y)
                items.append(("qu", pymupdf.Quad(pymupdf.Point(*ul), pymupdf.Point(*ur),
                                                 pymupdf.Point(*lr), pymupdf.Point(*ll))) + tuple(it[2:]))
            else:
                items.append(it)
        ndr["items"] = items
        pts = []
        for it in items:
            if it[0] == "l":
                pts += [(it[1].x, it[1].y), (it[2].x, it[2].y)]
            elif it[0] == "c":
                pts += [(p.x, p.y) for p in it[1:5]]
            elif it[0] == "re":
                pts += [(it[1].x0, it[1].y0), (it[1].x1, it[1].y1)]
            elif it[0] == "qu":
                pts += [(it[1].ul.x, it[1].ul.y), (it[1].lr.x, it[1].lr.y)]
        if pts:
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            ndr["rect"] = pymupdf.Rect(min(xs), min(ys), max(xs), max(ys))
        new_drawings.append(ndr)
    pd["drawings"] = new_drawings
    return pd



# ------------------------------------------------------------ main

