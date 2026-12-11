#!/usr/bin/env python3
"""Adapter: run the drawing-reading pipeline on arbitrary PDF sets.

The engine modules under this directory were developed against one
reference drawing set. This adapter absorbs the set-specific parts:

- page roles come from the caller (discipline / kind / floor per page),
  not from a hardcoded page table;
- overlay pairs are formed by rule: an HVAC piping or duct plan page
  pairs with the sanitary piping plan of the same floor;
- exclusions are generic (title strip = bottom 10% of the sheet)
  instead of measured rectangles;
- R/D and duct-code glyph seeds come from the text layer plus
  font-rendered template matching of stamp placements, instead of
  hand-verified exemplar crops from the reference set (measured on the
  reference set: template matching at score>=0.82 / margin>=0.03 has
  ~100% precision and ~65-75% recall on plan pages, so pipe/duct
  detection is weaker than with verified exemplars);
- the stage-2 safety-valve labels are unavailable, so that one merge
  condition never fires (see mine19_v4.cluster_page).

Coordinates everywhere are page points, origin top-left, y down
(PyMuPDF display frame; /Rotate 90 pages are mapped into it).
"""
import collections
import math
import os
import re
import sys
import time

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
for _d in ("", "ground_truth_v2", "repetition_mining",
           "repetition_mining/simplify_test", "stage2/clustering",
           "table_survey", "pipe_runs_rd", "annotation_reading",
           "duct_runs"):
    _p = os.path.join(ENGINE_DIR, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pymupdf
from PIL import Image

import build_v2 as B
import mine12
import mine19 as M19
import mine19_v4 as V4
import detect_tables19 as DT19
import extract_pipe_runs as E
import extract_pipe_runs_v6 as V6
import glyph_classify as G
import read_annotations as RA
import extract_duct_runs as DUCT

MAX_UNIT_SEGS = 600_000          # safety valve, reported when hit
TITLE_STRIP_FRAC = 0.90          # title block = bottom 10% of sheet
GLYPH_SCORE_MIN = 0.82
GLYPH_MARGIN_MIN = 0.03
DUCT_CODES = ("SOA", "EA", "OA", "RA", "SA")


# ---------------------------------------------------------------- glyphs
class FontTemplateSet:
    """Letter templates rendered with PyMuPDF's built-in Helvetica.

    Interface matches the old exemplar set: classify(bmp) ->
    (char, score, margin). Templates are stretched horizontally by
    several factors because drawing-sheet glyphs are condensed and
    crop_bitmap squashes every placement bbox to 32x32.
    """

    def __init__(self, chars="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-()"):
        self.chars = []
        items = []
        for c in chars:
            for stretch in (0.5, 0.6, 0.7, 0.85, 1.0):
                items.append(self._bmp(c, stretch))
                self.chars.append(c)
        self.mat = np.stack(items)

    @staticmethod
    def _bmp(ch, stretch):
        doc = pymupdf.open()
        page = doc.new_page(width=100, height=100)
        page.insert_text((20, 70), ch, fontsize=60, fontname="helv")
        pm = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        img = Image.frombytes("RGB", (pm.width, pm.height),
                              pm.samples).convert("L")
        ink = Image.fromarray(
            (255 - np.asarray(img, dtype=np.float32)).astype(np.uint8))
        crop = ink.crop(ink.getbbox())
        crop = crop.resize((max(2, int(crop.width * stretch)),
                            crop.height), Image.LANCZOS)
        a = np.asarray(crop.resize((32, 32), Image.LANCZOS),
                       dtype=np.float32).ravel()
        return a / np.linalg.norm(a)

    def classify(self, bmp, skip_idx=None):
        per_char = {}
        for r in G.rotations(bmp):
            scores = self.mat @ r
            for j, c in enumerate(self.chars):
                if scores[j] > per_char.get(c, -1.0):
                    per_char[c] = float(scores[j])
        pred = max(per_char, key=per_char.get)
        others = [v for k, v in per_char.items() if k != pred]
        margin = per_char[pred] - (max(others) if others else 0.0)
        return pred, per_char[pred], margin


_TEMPLATE_SET = None


def template_set():
    global _TEMPLATE_SET
    if _TEMPLATE_SET is None:
        _TEMPLATE_SET = FontTemplateSet()
    return _TEMPLATE_SET


def stamp_glyphs(doc, pno):
    """Small stamp placements classified by template matching."""
    glyphs = E.classify_page_glyphs(doc, pno, template_set())
    for g in glyphs:
        g["accepted"] = bool(g["score"] >= GLYPH_SCORE_MIN
                             and g["margin"] >= GLYPH_MARGIN_MIN)
    return glyphs


# ------------------------------------------------------------------ text
def page_spans(doc, pno):
    """Text spans in the display frame: [{text, bbox, size}]."""
    page = doc[pno - 1]
    rot = page.rotation
    H = page.mediabox.height

    def tf_rect(r):
        if rot == 0:
            return [r[0], r[1], r[2], r[3]]
        pts = [(H - r[1], r[0]), (H - r[3], r[0]),
               (H - r[3], r[2]), (H - r[1], r[2])]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return [min(xs), min(ys), max(xs), max(ys)]

    out = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                text = span["text"].strip()
                if text:
                    out.append({"text": text,
                                "bbox": [round(v, 1)
                                         for v in tf_rect(span["bbox"])],
                                "size": span["size"]})
    return out


def _title_spans(doc, pno):
    """Spans in the bottom title strip only (fast path for listing)."""
    page = doc[pno - 1]
    if page.rotation == 0:
        clip = pymupdf.Rect(0, TITLE_STRIP_FRAC * page.rect.height,
                            page.rect.width, page.rect.height)
        blocks = page.get_text("dict", clip=clip)["blocks"]
        return [{"text": span["text"].strip(),
                 "bbox": list(span["bbox"]), "size": span["size"]}
                for block in blocks if block["type"] == 0
                for line in block["lines"] for span in line["spans"]
                if span["text"].strip()]
    return page_spans(doc, pno)


def guess_title(doc, pno):
    """Drawing name from the title strip, best effort (may be '')."""
    page = doc[pno - 1]
    height = page.rect.height
    cands = []
    for span in _title_spans(doc, pno):
        if span["bbox"][1] < TITLE_STRIP_FRAC * height:
            continue
        text = span["text"]
        if len(text) < 3:
            continue
        if not re.search(r"[ぁ-んァ-ヶ一-龠]", text):
            continue
        keyword = 1 if re.search(
            r"平面図|系統図|機器表|詳細図|断面図|配置図|凡例|仕様書|"
            r"ダクト|配管|空調|衛生|給排水", text) else 0
        cands.append((keyword, span["size"], len(text), text))
    if not cands:
        return ""
    cands.sort(reverse=True)
    return cands[0][3]


# -------------------------------------------------------------- invisible
def _paints_nothing(color, opacity):
    if opacity is not None and opacity == 0:
        return True
    if color is None:
        return True
    return all(abs(c - 1.0) < 1e-6 for c in color)


def invisible_seg_keys(drawings):
    """Seg keys of paths that paint nothing (white-mask plates)."""
    keys = set()
    for dr in drawings:
        if not (_paints_nothing(dr.get("color"),
                                dr.get("stroke_opacity"))
                and _paints_nothing(dr.get("fill"),
                                    dr.get("fill_opacity"))):
            continue
        polylines, *_ = B.drawing_segments(dr)
        for pl in polylines:
            for a, b in zip(pl[:-1], pl[1:]):
                if a != b:
                    keys.add(_seg_key((a[0], a[1], b[0], b[1])))
    return keys


def _seg_key(s):
    a = (round(s[0], 1), round(s[1], 1))
    b = (round(s[2], 1), round(s[3], 1))
    return (a, b) if a <= b else (b, a)


def _round_segs(segs):
    return [[round(v, 1) for v in s[:4]] for s in segs]


# ------------------------------------------------------------------ pipe
def pipe_runs(doc, pno, surv_unit, excluded, spans):
    """R/D pipe runs for one HVAC piping page (v6 tracer)."""
    raw = mine12.extract_display(doc, pno)
    raw_unit = [tuple(s[:4]) for s in raw["unit"]]
    bands = RA.build_bands(raw_unit)
    surv = [tuple(s[:4]) for s in surv_unit]

    glyphs = [g for g in stamp_glyphs(doc, pno)
              if g["accepted"] and g["char"] in ("R", "D")]
    # text-layer R/D labels (single-letter spans)
    for span in spans:
        if span["text"] in ("R", "D"):
            x0, y0, x1, y1 = span["bbox"]
            glyphs.append({"char": span["text"], "bbox": span["bbox"],
                           "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2})

    seeds, candidates = [], []
    loops = RA.closed_loop_zones(raw_unit)
    loop_pts = RA.path_zones(doc, pno)
    for g in glyphs:
        band = E.find_band(g, bands)
        if band is not None:
            seeds.append({"char": g["char"], "cx": g["cx"], "cy": g["cy"],
                          "bbox": g["bbox"], "band": band})
            continue
        cx, cy = g["cx"], g["cy"]
        if any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in loops) \
                or any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3]
                       for z in loop_pts):
            continue
        if M19.in_excluded((cx, cy), excluded):
            continue
        candidates.append({"char": g["char"], "cx": cx, "cy": cy,
                           "bbox": g["bbox"]})

    grey, wmap = E.stroke_maps(doc, pno)
    universe = []
    for s in surv:
        k = V6.seg_key(s)
        if k in grey:
            continue
        w = wmap.get(k)
        if w is not None and w <= 0.13 and B.seg_len(s) > 120.0:
            continue
        universe.append(s)
    surv_counter = collections.Counter(V6.seg_key(s) for s in surv)
    chords = V6.reinstated_chords(doc, pno, surv_counter, excluded, surv)
    props = V6.SegmentProps(doc, pno)
    tr = V6.trace_v5(universe, seeds, chords, wmap=wmap, props=props,
                     candidates=candidates)
    space = tr["space"]
    runs = []
    for rn in tr["runs"]:
        segs = [universe[i] for i in sorted(rn["seg_ids"])]
        segs += [space.pool[i] for i in sorted(rn["link_seg_ids"])]
        if segs:
            runs.append({"system": rn["system"],
                         "segments": _round_segs(segs)})
    runs.sort(key=lambda r: -len(r["segments"]))
    return runs


# ------------------------------------------------------------------ duct
def duct_seeds(doc, pno, spans):
    """EA/OA/RA/SA/SOA label seeds from text layer + stamp glyphs."""
    seeds = []
    for span in spans:
        text = span["text"].replace(" ", "").upper()
        if text in DUCT_CODES:
            x0, y0, x1, y1 = span["bbox"]
            seeds.append({"code": text, "bbox": span["bbox"],
                          "center": [(x0 + x1) / 2, (y0 + y1) / 2]})
    # stamp glyphs grouped into codes by proximity (same row, small gap)
    glyphs = [g for g in stamp_glyphs(doc, pno)
              if g["accepted"] and g["char"] in "EAORS"]
    glyphs.sort(key=lambda g: (round(g["cy"] / 4), g["cx"]))
    used = [False] * len(glyphs)
    for i, g in enumerate(glyphs):
        if used[i]:
            continue
        # try to extend rightwards into a code
        chain = [i]
        for j in range(i + 1, len(glyphs)):
            if used[j]:
                continue
            prev = glyphs[chain[-1]]
            cur = glyphs[j]
            gap = cur["bbox"][0] - prev["bbox"][2]
            if abs(cur["cy"] - prev["cy"]) <= 3.0 and -1.0 <= gap <= 6.0:
                chain.append(j)
                if len(chain) >= 3:
                    break
        for take in (3, 2):
            if len(chain) >= take:
                code = "".join(glyphs[k]["char"] for k in chain[:take])
                if code in DUCT_CODES:
                    ks = chain[:take]
                    for k in ks:
                        used[k] = True
                    x0 = min(glyphs[k]["bbox"][0] for k in ks)
                    y0 = min(glyphs[k]["bbox"][1] for k in ks)
                    x1 = max(glyphs[k]["bbox"][2] for k in ks)
                    y1 = max(glyphs[k]["bbox"][3] for k in ks)
                    seeds.append({"code": code,
                                  "bbox": [x0, y0, x1, y1],
                                  "center": [(x0 + x1) / 2,
                                             (y0 + y1) / 2]})
                    break
    return seeds


def duct_runs(doc, pno, unit_after, path_meta, drawings, kind, spans):
    """Duct runs for one HVAC duct page (v1 detector)."""
    segs = []
    for s in unit_after:
        pid = s[4]
        if pid >= len(drawings):
            continue
        d = drawings[pid]
        m = path_meta[pid] if pid < len(path_meta) else {}
        segs.append({
            "x1": s[0], "y1": s[1], "x2": s[2], "y2": s[3], "pid": pid,
            "width": d.get("width"), "type": d.get("type"),
            "dashed": bool(d.get("dashes"))
            and d.get("dashes") not in ("[] 0", ""),
            "closed": bool(m.get("closed")),
            "filled": bool(m.get("filled")),
        })
    try:
        regions, _rect = DT19.detect_page(doc, pno)
        tables = [r["bbox"] for r in regions if r["verdict"] == "table"]
    except Exception:
        tables = []
    seeds = duct_seeds(doc, pno, spans)
    if kind == "系統図":
        res = DUCT.diagram_pipeline(pno, segs, tables, seeds)
    else:
        res = DUCT.plan_pipeline(pno, segs, tables, seeds)
    return [{"system": r["system"], "segments": r["segs"]}
            for r in res["runs"]]


# --------------------------------------------------------------- analyze
def form_pairs(pages):
    """page id -> partner page dict or None (overlay removal rule)."""
    sanitary = {}
    for p in pages:
        if p["discipline"] == "衛生配管" and p["kind"] == "平面図" \
                and p["floor"]:
            sanitary.setdefault(p["floor"], p)
    pairs = {}
    for p in pages:
        if p["discipline"] in ("空調配管", "空調ダクト") \
                and p["kind"] == "平面図" and p["floor"]:
            pairs[p["id"]] = sanitary.get(p["floor"])
    return pairs


def analyze(doc_bytes, pages, progress=None):
    """doc_bytes: {file name: PDF bytes}; pages: assignment dicts
    {id, file, page, discipline, kind, floor}. Returns
    (results, warnings). Pages are analysed in parallel worker
    processes (DRM_WORKERS=1 forces serial)."""
    pairs = form_pairs(pages)
    workers = int(os.environ.get("DRM_WORKERS", "0")) or \
        min(len(pages), os.cpu_count() or 1)
    if workers > 1 and len(pages) > 1:
        import multiprocessing as mp
        jobs = [(doc_bytes, p, pairs.get(p["id"])) for p in pages]
        ctx = mp.get_context("fork" if os.name == "posix" else "spawn")
        with ctx.Pool(workers) as pool:
            done = pool.map(_analyze_one, jobs)
        results = [r for r, _w in done]
        warnings = [w for _r, ws in done for w in ws]
        return results, warnings
    docs = {name: pymupdf.open(stream=data, filetype="pdf")
            for name, data in doc_bytes.items()}
    return _analyze_pages(docs, pages, pairs, progress)


def _analyze_one(job):
    doc_bytes, page, partner = job
    names = {page["file"]}
    if partner:
        names.add(partner["file"])
    docs = {name: pymupdf.open(stream=doc_bytes[name], filetype="pdf")
            for name in names}
    results, warnings = _analyze_pages(
        docs, [page], {page["id"]: partner})
    return results[0], warnings


def _analyze_pages(docs, pages, pairs, progress=None):
    warnings = []
    cache = {}

    def extract(file, pno):
        key = (file, pno)
        if key not in cache:
            cache[key] = mine12.extract_display(docs[file], pno)
        return cache[key]

    results = []
    for idx, p in enumerate(pages):
        _t0 = time.time()
        if progress:
            progress(idx, len(pages), p)
        doc = docs[p["file"]]
        pno = p["page"]
        page = doc[pno - 1]
        width, height = page.rect.width, page.rect.height
        excluded = [("below_y", TITLE_STRIP_FRAC * height)]
        partner = pairs.get(p["id"])
        cfg = {"file": p["file"], "page": pno,
               "plan": p["kind"] == "平面図",
               "overlay": [(partner["file"], partner["page"])]
               if partner else [],
               "duct_partner": None}
        extract(p["file"], pno)
        if partner:
            extract(partner["file"], partner["page"])
        result = {
            "id": p["id"], "file": p["file"], "page": pno,
            "title": p.get("title", ""),
            "width": round(width, 1), "height": round(height, 1),
            "discipline": p["discipline"], "kind": p["kind"],
            "floor": p["floor"],
            "units": [], "clusters": [], "pipe_runs": [],
            "duct_runs": [], "texts": [], "grid": {"v": [], "h": []},
            "overlay": None, "stats": {},
        }
        try:
            unit_after, stats, _duct_keys, axes = B.preprocess(
                cfg, docs, cache)
        except Exception as exc:  # keep going page by page
            warnings.append(
                f"{p['file']} p{pno}: 前処理に失敗しました ({exc})")
            results.append(result)
            continue
        result["grid"] = {"v": [round(a[0], 1) for a in axes[0]],
                          "h": [round(a[0], 1) for a in axes[1]]}
        result["stats"] = {
            "segments_before": stats.get("segments_before"),
            "segments_after": stats.get("segments_after"),
            "grid_removed": stats.get("grid_removed_segments"),
        }
        if partner:
            label = f"{partner['file']} p{partner['page']}"
            detail = stats.get("overlay_pair_detail", {}).get(label, {})
            result["overlay"] = {
                "partner": label,
                "removed": stats.get("overlay_removed_segments", {})
                .get(label, 0),
                "verdict": detail.get("verdict", ""),
            }
        if os.environ.get("DRM_TIMING"):
            print(f"[timing] {p['file']} p{pno} preprocess "
                  f"{time.time() - _t0:.1f}s", file=sys.stderr, flush=True)
        spans = page_spans(doc, pno)
        result["texts"] = [{"text": s["text"], "bbox": s["bbox"]}
                           for s in spans]

        if len(unit_after) > MAX_UNIT_SEGS:
            warnings.append(
                f"{p['file']} p{pno}: 線分数 {len(unit_after)} が上限 "
                f"{MAX_UNIT_SEGS} を超えるため、繰り返し発掘を"
                "スキップしました（黙って切り捨てはしていません）")
        else:
            try:
                _mine_page(result, p, unit_after, cache, excluded)
            except Exception as exc:
                warnings.append(
                    f"{p['file']} p{pno}: 繰り返し発掘に失敗しました"
                    f" ({exc})")
        if os.environ.get("DRM_TIMING"):
            print(f"[timing] {p['file']} p{pno} mining "
                  f"{time.time() - _t0:.1f}s", file=sys.stderr, flush=True)
        if p["discipline"] == "空調配管":
            try:
                result["pipe_runs"] = pipe_runs(
                    doc, pno, unit_after, excluded, spans)
            except Exception as exc:
                warnings.append(
                    f"{p['file']} p{pno}: 配管検出に失敗しました ({exc})")
        if p["discipline"] == "空調ダクト":
            try:
                pd = cache[(p["file"], pno)]
                result["duct_runs"] = duct_runs(
                    doc, pno, unit_after, pd["path_meta"],
                    pd["drawings"], p["kind"], spans)
            except Exception as exc:
                warnings.append(
                    f"{p['file']} p{pno}: ダクト検出に失敗しました"
                    f" ({exc})")
        if os.environ.get("DRM_TIMING"):
            print(f"[timing] {p['file']} p{pno} total "
                  f"{time.time() - _t0:.1f}s", file=sys.stderr, flush=True)
        results.append(result)
    return results, warnings


def _mine_page(result, p, unit_after, cache, excluded):
    pd = cache[(p["file"], p["page"])]
    pd_entry = {"unit": unit_after, "path_meta": pd["path_meta"],
                "excluded": excluded}
    res = M19.process_page({}, pd_entry)
    clustered = V4.cluster_page(pd_entry, res)
    inv_keys = invisible_seg_keys(pd["drawings"])

    units = []
    clusters = []
    for track, coll, pool_key, att_key in (
            ("a", clustered["comps"], "pool_a", "att_of_a"),
            ("b", clustered["cores"], "pool_b", "att_of_b")):
        assign = clustered["tracks"][track]["assign"]
        cluster_meta = clustered["tracks"][track]["clusters"]
        att_of = {int(k): v for k, v in res[att_key].items()}
        host_of = {}
        for host_idx, att_idxs in att_of.items():
            for ai in att_idxs:
                host_of[ai] = host_idx
        id_of = {}
        for ci, comp in enumerate(coll):
            uid = f"{track}{ci}"
            id_of[ci] = uid
            segs = comp["segs"]
            units.append({
                "id": uid, "track": track,
                "bbox": [round(v, 1) for v in comp["bbox"]],
                "segs": _round_segs(segs),
                "cluster": None,
                "invisible": bool(segs) and all(
                    _seg_key(s) in inv_keys for s in segs),
                "attachment": ci in host_of,
                "host": None,
            })
        by_id = {u["id"]: u for u in units}
        for ci, host_idx in host_of.items():
            by_id[id_of[ci]]["host"] = id_of[host_idx]
        for root, meta in cluster_meta.items():
            cid = f"{track}:{root.split(':')[-1][:10]}"
            member_idxs = [int(ci) for ci, r in assign.items()
                           if r == root]
            for ci in member_idxs:
                by_id[id_of[ci]]["cluster"] = cid
            clusters.append({
                "id": cid, "track": track,
                "kind": meta.get("kind") or "symbol",
                "count": len(member_idxs),
                "unit_ids": [id_of[ci] for ci in member_idxs],
            })
    result["units"] = units
    result["clusters"] = clusters
    result["stats"].update({
        "units": len(units),
        "clusters": len(clusters),
        "patterns_ge3": sum(1 for c in clusters if c["count"] >= 3),
    })
