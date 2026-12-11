#!/usr/bin/env python3
"""Table-region detection on plan pages (used to exclude tables from duct detection)."""
import fitz, json, os, sys, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "table_survey"))
import detect_tables as DT          # survey detector (functions only)
import classify as CL               # survey region merge + guards

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_ROOT = os.path.dirname(HERE)
WORK = os.path.join(HERE, "work")

sys.path.insert(0, ENGINE_ROOT)
from rulebuild import Param, ParamSet, RuleSetBuilder

# Parameter + guard registry (builder form, docs/REFACTOR_PLAN.md).
# Candidate-generation gates are multiples of the page's median word
# height (threshold audit 2026-12-03); the guards A-G live in
# classify.py (GUARDS) and are registered here as named conditions;
# H_dashed is applied in detect_page below.
PARAMS = ParamSet([
    Param("long_run_min_frac", 4.10, "measured",
          "a horizontal run is a ruling candidate at >= this x "
          "the page median word height"),
    Param("region_min_w_frac", 4.7, "measured",
          "candidate region minimum width, x median word height"),
    Param("region_min_h_frac", 2.9, "measured",
          "candidate region minimum height, x median word height"),
    Param("dash_share_reject", 0.5, "measured",
          "H_dashed: reject when this share of the long horizontal "
          "ruling length is dashed (this set's table rulings are "
          "all solid)"),
])
_b = RuleSetBuilder()
for _gname, _gfn in CL.GUARDS:
    _b.add(_gname, what="table guard, implemented in "
                        "table_survey/classify.py GUARDS",
           basis="measured: survey on 7 plan pages -- real tables "
                 "33/33 passed, false positives 37/37 rejected; "
                 "all guards are relative conditions")
_b.add("H_dashed",
       what="post-guard in detect_page: reject a region whose "
            "long horizontal rulings are mostly dashed",
       basis="measured premise of this set (table rulings are "
             "solid); added after 2 false exclusions on p23/p31")
RULESET = _b.build()



def extract_display(doc, pno):
    """Survey extraction, in the display frame (rotation applied)."""
    pg = doc[pno - 1]
    rot = pg.rotation
    H = pg.mediabox.height

    def tf(x, y):
        return (x, y) if rot == 0 else (H - y, x)

    def tf_rect(r):
        pts = [tf(r.x0, r.y0), tf(r.x1, r.y0), tf(r.x1, r.y1), tf(r.x0, r.y1)]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))

    h, v, paths = [], [], []
    h_dashed = []
    for dr in pg.get_drawings():
        r = fitz.Rect(tf_rect(dr["rect"]))
        paths.append(((r.x0, r.y0, r.x1, r.y1), len(dr["items"]),
                      tuple(sorted(set(it[0] for it in dr["items"])))))
        dash_str = str(dr.get("dashes") or "")
        is_dashed = any(ch.isdigit() for ch in dash_str.split("]")[0])
        for it in dr["items"]:
            if it[0] == "l":
                (x0, y0), (x1, y1) = tf(it[1].x, it[1].y), tf(it[2].x, it[2].y)
                if abs(y0 - y1) <= DT.TOL and abs(x1 - x0) >= 1:
                    e = ((y0 + y1) / 2, min(x0, x1), max(x0, x1))
                    h.append(e)
                    if is_dashed:
                        h_dashed.append(e)
                elif abs(x0 - x1) <= DT.TOL and abs(y1 - y0) >= 1:
                    v.append(((x0 + x1) / 2, min(y0, y1), max(y0, y1)))
            elif it[0] == "re":
                rr = fitz.Rect(tf_rect(it[1]))
                for e in ((rr.y0, rr.x0, rr.x1), (rr.y1, rr.x0, rr.x1)):
                    h.append(e)
                    if is_dashed:
                        h_dashed.append(e)
                v.append((rr.x0, rr.y0, rr.y1)); v.append((rr.x1, rr.y0, rr.y1))
    words = []
    for w in pg.get_text("words"):
        bx = tf_rect(fitz.Rect(w[:4]))
        words.append(bx + (w[4],))
    spans = []
    for b in pg.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            for sp in ln["spans"]:
                spans.append((tf_rect(fitz.Rect(sp["bbox"])), sp["text"],
                              tuple(ln["dir"])))
    return {"h": h, "v": v, "paths": paths, "words": words, "spans": spans,
            "h_dashed": h_dashed, "page_rect": tuple(pg.rect)}


def dash_share(region, h_all, h_dashed):
    """Share of long horizontal ruling length inside the region that comes
    from dashed strokes.  Real table rulings in this set are solid; dashed
    rectangle groups (ceiling-opening marks) are the measured FP family."""
    rx0, ry0, rx1, ry1 = region["bbox"]
    w = rx1 - rx0
    if w <= 0:
        return 0.0

    def total(edges):
        s = 0.0
        for (y, x0, x1) in edges:
            if ry0 - 2 <= y <= ry1 + 2:
                clip = min(x1, rx1) - max(x0, rx0)
                if clip >= 0.4 * w:
                    s += clip
        return s

    tot = total(h_all)
    if tot <= 0:
        return 0.0
    return total(h_dashed) / tot


def detect_page(doc, pno):
    """Returns (regions, page_rect) with regions in classify.py form."""
    d = extract_display(doc, pno)
    # Median word height of the page, computed WITHOUT the old
    # absolute 2-30pt window (threshold audit, 2026-12-03): an
    # iterated median, re-restricted to [0.35x, 3.5x] of itself until
    # stable. On all 19 pages it reproduces the windowed median
    # exactly (8.52 / 7.08 / 6.36pt), so pitch_ratio and guard A are
    # unchanged. All candidate-generation gates below are multiples
    # of this page statistic instead of absolute pt.
    _hs = [w[3] - w[1] for w in d["words"] if w[3] - w[1] > 0]
    med_th = 0.0
    if _hs:
        med_th = statistics.median(_hs)
        for _ in range(5):
            _keep = [h for h in _hs if 0.35 * med_th <= h <= 3.5 * med_th]
            _m2 = statistics.median(_keep) if _keep else med_th
            if abs(_m2 - med_th) < 1e-9:
                med_th = _m2
                break
            med_th = _m2
    h_runs = DT.merge_runs(d["h"])
    v_runs = DT.merge_runs(d["v"])
    long_runs = [r for r in h_runs
                 if r[2] - r[1] >= PARAMS["long_run_min_frac"] * med_th]
    bands = []
    for b in DT.build_bands(long_runs):
        for s in DT.split_band(b):
            if len(s["levels"]) >= 4:
                bands.append(DT.clean_levels(s))
    idx = DT.PageIndex(d["words"], d["paths"])
    cands = []
    for b in bands:
        m = DT.measure(b, h_runs, v_runs, idx, d["spans"], d["page_rect"])
        if m["w"] >= PARAMS["region_min_w_frac"] * med_th \
                and m["h"] >= PARAMS["region_min_h_frac"] * med_th:
            if med_th and m["pitch"]["mode"]:
                m["pitch_ratio"] = round(m["pitch"]["mode"] / med_th, 2)
            m["med_th"] = med_th
            cands.append(m)
    # ---- region merge + guards (classify.py logic, verbatim)
    n = len(cands)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if CL.mergeable(cands[i], cands[j]):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(cands[i])
    regions = []
    for members in groups.values():
        rb = [min(m["bbox"][0] for m in members), min(m["bbox"][1] for m in members),
              max(m["bbox"][2] for m in members), max(m["bbox"][3] for m in members)]
        rep = max(members, key=lambda m: (m["n_rows"], m["content_cell_rate"]))
        ovh = CL.region_overhang(members, rb)
        reg = dict(rep)
        reg["bbox"] = [round(v, 1) for v in rb]
        reg["w"] = round(rb[2] - rb[0], 1); reg["h"] = round(rb[3] - rb[1], 1)
        reg["region_overhang"] = ovh
        reg["_ovh_ratio"] = ovh["ratio"]
        reg["n_members"] = len(members)
        reg["member_bboxes"] = [m["bbox"] for m in members]
        reg["max_cols"] = max(m["n_cols"] for m in members)
        fails = [name for name, fn_ in CL.GUARDS if not fn_(reg)]
        reg["dash_share"] = round(dash_share(reg, d["h"], d["h_dashed"]), 3)
        if not fails and reg["dash_share"] >= PARAMS["dash_share_reject"]:
            fails = fails + ["H_dashed"]
        reg["guard_fails"] = fails
        reg["verdict"] = "table" if not fails else "rejected"
        regions.append(reg)
    regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
    return regions, d["page_rect"]






