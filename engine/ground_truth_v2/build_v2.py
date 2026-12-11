#!/usr/bin/env python3
"""Preprocessing: unit-segment extraction, grid-axis (通り芯) detection/removal, overlay removal between paired plan pages."""
import pymupdf, json, math, os, sys, time, collections, unicodedata
import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union, polygonize
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_ROOT = os.path.dirname(HERE)
LAB = os.path.dirname(ENGINE_ROOT)
sys.path.insert(0, ENGINE_ROOT)
from rulebuild import Param, ParamSet

# Parameter registry (builder form, docs/REFACTOR_PLAN.md): the
# named thresholds of this module in one place, with their basis.
# The constants at their definition sites below are derived from
# it; values are unchanged. Inline geometric literals with several
# distinct roles (e.g. the 0.6pt axis-parallel tolerance) are NOT
# registered here -- they are stage 3 of the refactor plan.
PARAMS = ParamSet([
    Param("glyph_min_score", 0.25, "provisional",
          "per-glyph IoU floor for grid-bubble label decoding"),
    Param("overlay_tol_pt", 1.0, "physical",
          "overlay removal endpoint distance; fitted transform "
          "residuals measured RMS 0.53-0.60pt on this set"),
    Param("gate_min_matched_axes", 3, "measured",
          "overlay pair gate: matched axes per direction"),
    Param("gate_intersection_rms_max", 1.0, "measured",
          "overlay pair gate: virtual-intersection residual RMS"),
    Param("gate_intersection_max_max", 2.0, "measured",
          "overlay pair gate: virtual-intersection residual max"),
    Param("conf_low_dist", 25.0, "provisional",
          "confidence: distance above this is low (v1 calibration)"),
    Param("conf_low_margin", 2.0, "provisional",
          "confidence: margin below this is low (v1 calibration)"),
    Param("conf_high_dist", 9.0, "provisional",
          "confidence: distance at most this (and margin) is high"),
    Param("conf_high_margin", 5.0, "provisional",
          "confidence: margin at least this (and distance) is high"),
    Param("priority_window", 2.0, "provisional",
          "drawing-set legend entry wins over a same-name standard "
          "entry when its distance is within this of the top-1"),
    Param("grid_system_offset_threshold_pt", 2.0, "measured",
          "grid fix (2026-12-04): a page direction whose drawn axis "
          "positions differ from the dimension-backed nominal "
          "positions by more than this is recorded as a system "
          "offset (kei no zure): normal pages measure <=1.63pt, "
          "the offset pages p19/p26 measure 8.6/3.3pt"),
    Param("grid_removal_band_pt", 1.2, "provisional",
          "grid fix (2026-12-04): band around the drawn axis "
          "position within which segments are tabulated by "
          "(width, dashes) class for grid-line removal; carried "
          "over from the pre-fix removal tolerance, now only the "
          "tabulation scope"),
    Param("grid_removal_pipe_width_min_pt", 0.6, "measured",
          "grid fix (2026-12-04): segments at or above this width "
          "are never grid-removed (audit: pipe widths are >=0.6pt; "
          "the drawn grid chain lines are 0.12/0.06pt)"),
    Param("grid_removal_min_coverage", 0.3, "measured",
          "grid fix (2026-12-04): minimum span coverage for the "
          "per-axis dominant chain-line class to be removed "
          "(study B: grid classes cover 1.0 typically, 0.317 min)"),
])
WORK = os.path.join(HERE, "work")

# ---------------------------------------------------------------- exp2 code
def bezier_points(p1, p2, p3, p4, n=16):
    pts = []
    for i in range(n + 1):
        t = i / n
        mt = 1 - t
        x = mt**3 * p1.x + 3 * mt**2 * t * p2.x + 3 * mt * t**2 * p3.x + t**3 * p4.x
        y = mt**3 * p1.y + 3 * mt**2 * t * p2.y + 3 * mt * t**2 * p3.y + t**3 * p4.y
        pts.append((x, y))
    return pts

def drawing_segments(dr):
    """Return (list of point-lists, n_prim, n_curves, closed, filled)."""
    polylines, n_prim, n_curves, closed = [], 0, 0, False
    for it in dr["items"]:
        kind = it[0]
        if kind == "l":
            polylines.append([(it[1].x, it[1].y), (it[2].x, it[2].y)]); n_prim += 1
        elif kind == "c":
            polylines.append(bezier_points(it[1], it[2], it[3], it[4])); n_prim += 1; n_curves += 1
        elif kind == "re":
            r = it[1]
            polylines.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)])
            n_prim += 4; closed = True
        elif kind == "qu":
            q = it[1]
            pts = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)]
            polylines.append(pts); n_prim += 4; closed = True
    if polylines:
        first, last = polylines[0][0], polylines[-1][-1]
        if abs(first[0] - last[0]) < 0.6 and abs(first[1] - last[1]) < 0.6 and len(polylines) >= 1:
            if len(dr["items"]) >= 2 or dr["items"][0][0] == "c":
                closed = True
    return polylines, n_prim, n_curves, closed, dr.get("fill") is not None

def rasterize_symmetry(lines_xy, size=96):
    xs = [p[0] for pl in lines_xy for p in pl]; ys = [p[1] for pl in lines_xy for p in pl]
    if not xs:
        return 0.0, 0.0, 0.0
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
    m = 4
    sc = min((size - 2 * m) / w, (size - 2 * m) / h)
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    for pl in lines_xy:
        pts = [(m + (x - x0) * sc, m + (y - y0) * sc) for x, y in pl]
        if len(pts) >= 2:
            d.line(pts, fill=255, width=2)
    a = np.array(img) > 0
    def iou(p, q):
        u = (p | q).sum()
        return float((p & q).sum() / u) if u else 0.0
    return iou(a, np.fliplr(a)), iou(a, np.flipud(a)), float(a.mean())

VEC_FEATURES = ["n_segments", "n_paths", "n_curves", "n_closed_paths", "n_filled",
                "n_endpoints", "n_junctions", "n_closed_regions", "len_norm",
                "aspect_log", "sym_v", "sym_h", "ink_ratio", "region_area_ratio"]
COUNT_FEATURES = {"n_segments", "n_paths", "n_curves", "n_closed_paths", "n_filled",
                  "n_endpoints", "n_junctions", "n_closed_regions"}

def features_from_linework(raw_polylines, counts):
    """14-dim features from polylines + primitive counts (exp2-compatible).

    raw_polylines: list of point-lists (kept linework pieces).
    counts: dict with n_prim, n_paths, n_curves, n_closed, n_filled.
    """
    feat = {k: 0.0 for k in VEC_FEATURES}
    feat.update({"n_segments": float(counts["n_prim"]), "n_paths": float(counts["n_paths"]),
                 "n_curves": float(counts["n_curves"]), "n_closed_paths": float(counts["n_closed"]),
                 "n_filled": float(counts["n_filled"])})
    lines = []
    for pl in raw_polylines:
        for a, b in zip(pl[:-1], pl[1:]):
            if a != b:
                lines.append(LineString([a, b]))
    if not lines:
        return feat
    union = unary_union(lines)
    segs = []
    if union.geom_type == "LineString":
        segs = [union]
    elif union.geom_type == "MultiLineString":
        segs = list(union.geoms)
    deg = {}
    total_len = 0.0
    for s in segs:
        cs = list(s.coords)
        total_len += s.length
        for c in (cs[0], cs[-1]):
            key = (round(c[0] * 2) / 2, round(c[1] * 2) / 2)
            deg[key] = deg.get(key, 0) + 1
    feat["n_endpoints"] = float(sum(1 for v in deg.values() if v == 1))
    feat["n_junctions"] = float(sum(1 for v in deg.values() if v >= 3))
    polys = list(polygonize(union))
    feat["n_closed_regions"] = float(len(polys))
    xs = [p[0] for pl in raw_polylines for p in pl]; ys = [p[1] for pl in raw_polylines for p in pl]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    diag = math.hypot(max(w, 1e-6), max(h, 1e-6))
    feat["len_norm"] = total_len / diag
    feat["aspect_log"] = math.log(max(w, 1e-6) / max(h, 1e-6))
    feat["region_area_ratio"] = float(sum(p.area for p in polys) / max(w * h, 1e-6)) if polys else 0.0
    sv, sh, ink = rasterize_symmetry(raw_polylines)
    feat["sym_v"], feat["sym_h"], feat["ink_ratio"] = sv, sh, ink
    return feat

def vector_features_db(doc, page_cache, rect):
    """exp2's DB-side extraction: linework of a PDF page clipped to rect."""
    from shapely.geometry import box as shapely_box
    page = doc[rect["page"] - 1]
    if rect["page"] not in page_cache:
        page_cache[rect["page"]] = page.get_drawings()
    clip = pymupdf.Rect(*rect["rect"])
    inset = pymupdf.Rect(clip.x0 + 1.2, clip.y0 + 1.2, clip.x1 - 1.2, clip.y1 - 1.2)
    clip_poly = shapely_box(inset.x0, inset.y0, inset.x1, inset.y1)
    raw_polylines = []
    counts = {"n_prim": 0, "n_paths": 0, "n_curves": 0, "n_closed": 0, "n_filled": 0}
    for dr in page_cache[rect["page"]]:
        if not pymupdf.Rect(dr["rect"]).intersects(clip):
            continue
        polylines, np_, nc, closed, filled = drawing_segments(dr)
        kept = []
        for pl in polylines:
            if len(pl) == 2:
                (ax, ay), (bx, by) = pl
                if abs(ay - by) < 0.6 and (abs(ay - clip.y0) < 1.5 or abs(ay - clip.y1) < 1.5) \
                        and abs(bx - ax) > 0.85 * clip.width:
                    continue
                if abs(ax - bx) < 0.6 and (abs(ax - clip.x0) < 1.5 or abs(ax - clip.x1) < 1.5) \
                        and abs(by - ay) > 0.85 * clip.height:
                    continue
            ls = LineString(pl)
            clipped = ls.intersection(clip_poly)
            if clipped.is_empty:
                continue
            geoms = [clipped] if clipped.geom_type == "LineString" else \
                    [g for g in clipped.geoms if g.geom_type == "LineString"]
            for g in geoms:
                if g.length > 0.3:
                    kept.append(list(g.coords))
        if kept:
            counts["n_paths"] += 1; counts["n_prim"] += np_; counts["n_curves"] += nc
            counts["n_closed"] += 1 if closed else 0
            counts["n_filled"] += 1 if filled else 0
            raw_polylines.extend(kept)
    return features_from_linework(raw_polylines, counts)

def feat_matrix(feat_dicts):
    X = []
    for fd in feat_dicts:
        X.append([math.log1p(fd[n]) if n in COUNT_FEATURES else fd[n] for n in VEC_FEATURES])
    return np.array(X, dtype=float)

def rot_variant(f):
    g = dict(f)
    g["aspect_log"] = -g["aspect_log"]
    g["sym_v"], g["sym_h"] = g["sym_h"], g["sym_v"]
    return g

# ---------------------------------------------------------------- page data
def extract_page(doc, pno):
    """Unit segments + per-path metadata + words for one page."""
    page = doc[pno - 1]
    drawings = page.get_drawings()
    unit = []        # (x1, y1, x2, y2, path_idx)
    path_meta = []   # dict per drawing: n_prim, n_curves, closed, filled
    for pi, dr in enumerate(drawings):
        polylines, n_prim, n_curves, closed, filled = drawing_segments(dr)
        path_meta.append({"n_prim": n_prim, "n_curves": n_curves,
                          "closed": closed, "filled": filled})
        for pl in polylines:
            for a, b in zip(pl[:-1], pl[1:]):
                if a != b:
                    unit.append((a[0], a[1], b[0], b[1], pi))
    words = page.get_text("words")
    return {"unit": unit, "path_meta": path_meta, "drawings": drawings,
            "words": words, "rect": (page.rect.width, page.rect.height)}

def seg_len(s):
    return math.hypot(s[2] - s[0], s[3] - s[1])

# ---------------------------------------------------------------- grid axes
# Grid-axis detection by the user's three premises ONLY (2026-12-03
# rewrite; the previous implementation -- margin strips + the
# 115-175pt equal-spacing family -- is archived in
# build_v2_prev_axes.py):
#   1. the grid numbers lie on one straight line (their bubble centers
#      form a row or a column),
#   2. each number is written inside a circle (the bubble),
#   3. the labels are consecutive: digits, letters, or letter+digits.
# No pitch / spacing condition is used anywhere: real grid pitches are
# irregular, and the pitch grows with the sheet's scale (the reference set p24
# has ~306pt pitch and was undetectable under the old premise).
#
# How a label is read depends on how the sheet stores its glyphs, and
# is decided per circle (see _BubbleLabelReader): text-layer words,
# else image-stamp placements (get_image_info) classified from a
# per-placement render against system-font templates, else the
# rendered interior's vector-stroke components. A circle whose label
# cannot be read takes no part in a labeled family. Page-to-page axis
# correspondence uses label identity when both pages carry labels
# (preprocess.pair_transform); there is no fallback matcher (the
# spacing-sequence matcher was removed 2026-12-03, threshold audit).
# Axis positions are
# the bubble centers, snapped to the collinear grid line by the
# measured modal strip-to-line offset (as before: the offset varies
# per sheet, 0 / +3.5 / +8.7pt on the checked sheets).
#
# Rendering is per strip cluster (one pixmap per cluster), not per
# circle: a clipped render replays the page's whole display list, so
# per-circle renders cost ~0.6s each on these dense sheets.

import re as _re
import string as _string

_GRID_LABEL_RE = _re.compile(r"[A-Z]{0,3}[0-9]{0,3}")
_GLYPH_FONTS = ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
_GLYPH_CANVAS = 48
_GLYPH_MIN_SCORE = PARAMS["glyph_min_score"]
_glyph_temps = None
_AXES_CACHE = {}

def _norm_glyph_bitmap(pil_img):
    """Ink-crop a glyph image and stretch it onto a square canvas.
    The sheets' glyph font is strongly condensed (aspect ~0.47), so
    aspect is normalized away on both the observed and template side;
    classification is by shape (IoU) inside position-restricted pools
    (letters before digits), which keeps the stretched shapes apart."""
    a = np.array(pil_img.convert("L")) < 160
    if not a.any():
        return None
    ys, xs = np.where(a)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    im = Image.fromarray((a * 255).astype(np.uint8)).resize(
        (_GLYPH_CANVAS - 4, _GLYPH_CANVAS - 4), Image.BILINEAR)
    out = np.zeros((_GLYPH_CANVAS, _GLYPH_CANVAS), dtype=bool)
    out[2:_GLYPH_CANVAS - 2, 2:_GLYPH_CANVAS - 2] = np.array(im) > 96
    return out

def _glyph_templates():
    """(chars, matrix, row_sums): one row per (char, font) template,
    flattened; IoU against an observed glyph is one matvec."""
    global _glyph_temps
    if _glyph_temps is not None:
        return _glyph_temps
    rows, chars = [], []
    for fp in _GLYPH_FONTS:
        try:
            font = ImageFont.truetype(fp, 100)
        except Exception:
            continue
        for ch in _string.ascii_uppercase + _string.digits:
            img = Image.new("L", (120, 140), 255)
            ImageDraw.Draw(img).text((10, 10), ch, font=font, fill=0)
            nb = _norm_glyph_bitmap(img)
            if nb is not None:
                rows.append(nb.flatten().astype(np.float32))
                chars.append(ch)
    mat = np.vstack(rows)
    _glyph_temps = (chars, mat, mat.sum(axis=1))
    return _glyph_temps

def _glyph_table(bmp):
    """{char: best IoU over fonts} for one observed glyph bitmap."""
    chars, mat, sums = _glyph_templates()
    b = bmp.flatten().astype(np.float32)
    inter = mat @ b
    union = sums + b.sum() - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
    table = {}
    for ch, s in zip(chars, iou):
        if s > table.get(ch, -1.0):
            table[ch] = float(s)
    return table

def _decode_glyphs(bitmaps):
    """Decode one label from per-glyph bitmaps (left to right). Every
    letter|digit split point is tried with position-restricted pools;
    the best total IoU wins, subject to the label pattern and a
    per-glyph score floor."""
    if not bitmaps or any(b is None for b in bitmaps):
        return None
    tables = [_glyph_table(b) for b in bitmaps]
    n = len(bitmaps)
    best = None
    for k in range(n + 1):
        total, chars, mn = 0.0, [], 1.0
        for i, tab in enumerate(tables):
            pool = _string.ascii_uppercase if i < k else _string.digits
            ch = max(pool, key=lambda c: tab.get(c, 0.0))
            s = tab.get(ch, 0.0)
            total += s; chars.append(ch); mn = min(mn, s)
        label = "".join(chars)
        if not label or not _GRID_LABEL_RE.fullmatch(label):
            continue
        if best is None or total > best[0]:
            best = (total, label, mn)
    if best is None or best[2] < _GLYPH_MIN_SCORE:
        return None
    return best[1]

def _parse_grid_label(s):
    if not s:
        return None
    m = _re.fullmatch(r"([A-Za-z]*)([0-9]*)", s)
    if not m or not (m.group(1) or m.group(2)):
        return None
    return (m.group(1).upper(), int(m.group(2)) if m.group(2) else None)

def _letters_value(letters):
    v = 0
    for ch in letters:
        v = v * 26 + (ord(ch) - 64)
    return v

def _step_compatible(pa, pb):
    """(vary, direction) if label b can follow label a in a consecutive
    run, else None. Exactly one component may change, by exactly one
    step; the other must stay equal."""
    (la, na), (lb, nb) = pa, pb
    if (la == "") != (lb == "") or (na is None) != (nb is None):
        return None
    if na is not None and nb is not None and la == lb and abs(nb - na) == 1:
        return ("num", 1 if nb > na else -1)
    if la and lb and na == nb:
        d = _letters_value(lb) - _letters_value(la)
        if abs(d) == 1:
            return ("let", 1 if d > 0 else -1)
    return None

def _family_runs(members):
    """Maximal consecutive runs inside one strip cluster. members are
    dicts {pos, d, pi, label} sorted by pos; only labeled members take
    part. A run needs a near-constant diameter (ratio <= 1.25 between
    neighbours) and one consistently stepping component."""
    lab = [m for m in members if _parse_grid_label(m["label"])]
    runs, cur, state = [], [], None
    for m in lab:
        if cur:
            prev = cur[-1]
            step = _step_compatible(_parse_grid_label(prev["label"]),
                                    _parse_grid_label(m["label"]))
            dok = max(prev["d"], m["d"]) / min(prev["d"], m["d"]) <= 1.25
            if step is None or not dok or \
                    (state is not None and step != state):
                runs.append(cur); cur, state = [], None
            else:
                state = step
        cur.append(m)
    if cur:
        runs.append(cur)
    return [r for r in runs if len(r) >= 3]

class _BubbleLabelReader:
    """Reads the label inside one bubble circle, in the frame of the
    page data (raw frame at rotation 0; the extract_display frame --
    raw rotated by (x, y) -> (H - y, x) -- at rotation 90; H is the
    mediabox height). Routes, in order: text-layer words; image-stamp
    placements; rendered-interior stroke components."""

    def __init__(self, page, words):
        self.page = page
        self.usable = page is not None and page.rotation in (0, 90)
        self.rot = page.rotation if page is not None else 0
        self.H = float(page.mediabox.height) if page is not None else 0.0
        self.words = []    # (cx, cy, text), display frame
        self.stamps = []   # pymupdf.Rect, display frame
        if not self.usable:
            return
        for w in words or ():
            r = self._to_disp(w[0], w[1], w[2], w[3])
            self.words.append(((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, w[4]))
        try:
            infos = page.get_image_info(xrefs=True)
        except Exception:
            infos = []
        for inf in infos:
            bb = inf["bbox"]
            r = self._to_disp(bb[0], bb[1], bb[2], bb[3])
            self.stamps.append(pymupdf.Rect(*r))
        self._w_index = self._index([(c[0], c[1], c) for c in self.words])
        self._s_index = self._index(
            [((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, r) for r in self.stamps])

    @staticmethod
    def _index(items, cell=60.0):
        idx = collections.defaultdict(list)
        for x, y, obj in items:
            idx[(int(x // cell), int(y // cell))].append(obj)
        return idx

    @staticmethod
    def _near(idx, rect, cell=60.0):
        out = []
        for gx in range(int(rect.x0 // cell) - 1, int(rect.x1 // cell) + 2):
            for gy in range(int(rect.y0 // cell) - 1, int(rect.y1 // cell) + 2):
                out.extend(idx.get((gx, gy), ()))
        return out

    def _to_disp(self, x0, y0, x1, y1):
        if self.rot == 90:
            return (self.H - y1, x0, self.H - y0, x1)
        return (x0, y0, x1, y1)

    def render(self, rect, dpi=400):
        # Reuse one DisplayList per page: page.get_pixmap replays the
        # whole display list per call (~0.7s on these sheets), a cached
        # DisplayList renders a clip in ~0.02s.
        if getattr(self, "_dl", None) is None:
            self._dl = self.page.get_displaylist()
        pix = self._dl.get_pixmap(matrix=pymupdf.Matrix(dpi / 72.0, dpi / 72.0),
                                  clip=rect, colorspace=pymupdf.csGRAY,
                                  alpha=False)
        return Image.frombytes("L", (pix.width, pix.height), pix.samples), dpi / 72.0

    @staticmethod
    def _crop(img, clip, zoom, rect, pad_px=0):
        x0 = int((rect.x0 - clip.x0) * zoom) - pad_px
        y0 = int((rect.y0 - clip.y0) * zoom) - pad_px
        x1 = int((rect.x1 - clip.x0) * zoom) + pad_px
        y1 = int((rect.y1 - clip.y0) * zoom) + pad_px
        return img.crop((max(x0, 0), max(y0, 0), x1, y1))

    def try_words(self, rect):
        """(label, decided): decided=True when the circle contains any
        text-layer word -- the word route then has the final say."""
        ws = [w for w in self._near(self._w_index, rect)
              if rect.x0 - 1 <= w[0] <= rect.x1 + 1
              and rect.y0 - 1 <= w[1] <= rect.y1 + 1]
        if not ws:
            return None, False
        if len(ws) <= 3 and max(w[1] for w in ws) - min(w[1] for w in ws) <= 3.0:
            tok = "".join(w[2] for w in sorted(ws, key=lambda w: w[0])).upper()
            if _re.fullmatch(r"[A-Z0-9]{1,5}", tok):
                return tok, True
        return None, True

    def stamps_in(self, rect):
        return [r for r in self._near(self._s_index, rect)
                if rect.x0 - 0.5 <= (r.x0 + r.x1) / 2 <= rect.x1 + 0.5
                and rect.y0 - 0.5 <= (r.y0 + r.y1) / 2 <= rect.y1 + 0.5]

    def label_from_render(self, rect, img, clip, zoom):
        """Routes 2 (stamps) and 3 (stroke components) from a rendered
        image of a region containing rect; clip is that region's rect
        in the display frame."""
        ss = self.stamps_in(rect)
        if ss:
            med_h = float(np.median([r.height for r in ss]))
            cys = [(r.y0 + r.y1) / 2 for r in ss]
            if max(cys) - min(cys) > 0.5 * max(med_h, 1.0):
                return None
            ss.sort(key=lambda r: (r.x0 + r.x1) / 2)
            bitmaps = [_norm_glyph_bitmap(self._crop(img, clip, zoom, r, pad_px=2))
                       for r in ss]
            return _decode_glyphs(bitmaps)
        # route 3: stroke components of the interior
        sub = self._crop(img, clip, zoom, rect)
        a = np.array(sub) < 160
        h, w = a.shape
        my, mx = int(h * 0.12), int(w * 0.12)
        a = a[my:h - my, mx:w - mx]
        # erase thin lines spanning the whole interior (the grid line
        # runs through column bubbles and would merge with the glyph)
        colfill = a.mean(axis=0)
        a[:, (colfill > 0.92) & (colfill < 1.0)] = False
        rowfill = a.mean(axis=1)
        a[(rowfill > 0.92) & (rowfill < 1.0), :] = False
        from scipy import ndimage
        lab_arr, n = ndimage.label(a, structure=np.ones((3, 3)))
        if n == 0:
            return None
        comps = []
        for i, sl in enumerate(ndimage.find_objects(lab_arr), start=1):
            comp = lab_arr[sl] == i
            area = int(comp.sum())
            if area < a.size * 0.004 or area > a.size * 0.6:
                continue
            comps.append((sl[1].start, (sl[0].start + sl[0].stop) / 2, comp))
        if not comps:
            return None
        cys = [c[1] for c in comps]
        if max(cys) - min(cys) > 0.45 * a.shape[0]:
            return None
        comps.sort(key=lambda c: c[0])
        bitmaps = [_norm_glyph_bitmap(
            Image.fromarray(((~c[2]) * 255).astype(np.uint8))) for c in comps]
        return _decode_glyphs(bitmaps)

def detect_axes(drawings, page=None, words=None):
    """Grid axes from the grid-number bubbles, by the user's three
    premises (see the block comment above). Returns
    (V, H, bubble_paths, labels_V, labels_H): V = [(x, y0, y1)] sorted
    by x, H = [(y, x0, x1)] sorted by y, labels_* parallel to V / H
    (the bubble label at that axis, or None when the axis comes from
    the unlabeled fallback family). Results are memoized per page
    within the process (preprocess re-detects partner pages often)."""
    key = None
    if page is not None:
        try:
            key = (id(page.parent), page.number)  # stream-opened docs have no name
        except Exception:
            key = None
    if key is not None and key in _AXES_CACHE:
        res = _AXES_CACHE[key]
        if words is not None and key not in _AXES_NOMINAL:
            try:
                _AXES_NOMINAL[key] = _grid_nominal(
                    drawings, page, words, res[0], res[1], res[2])
            except Exception:
                _AXES_NOMINAL[key] = None
        return res
    res = _detect_axes_impl(drawings, page, words)
    if key is not None:
        _AXES_CACHE[key] = res
        if words is not None and key not in _AXES_NOMINAL:
            try:
                _AXES_NOMINAL[key] = _grid_nominal(
                    drawings, page, words, res[0], res[1], res[2])
            except Exception:
                _AXES_NOMINAL[key] = None
    return res

_AXES_NOMINAL = {}

def axes_nominal_info(page):
    """Dimension-backed nominal grid record for a page (see
    _grid_nominal), or None when unavailable. Keyed like the
    detect_axes memo; filled by detect_axes when words are given."""
    if page is None:
        return None
    try:
        key = (id(page.parent), page.number)  # stream-opened docs have no name
    except Exception:
        return None
    return _AXES_NOMINAL.get(key)

def _disp_words(page, words):
    """Text words -> display frame (same rule as the label reader;
    only p31-class sheets are rotated)."""
    if page is not None and page.rotation == 90:
        H = float(page.mediabox.height)
        return [(H - w[3], w[0], H - w[1], w[2], w[4]) for w in words]
    return [(w[0], w[1], w[2], w[3], w[4]) for w in words]

def _num_value(text):
    t = text.replace(",", "").replace("，", "")
    if t.isdigit():
        v = int(t)
        return v if v >= 100 else None
    return None

def _fit_axis_positions(bubs, snap, strings):
    """Least-squares axis positions from bubble centres + the
    dimension strings between adjacent axes (grid fix study A,
    2026-12-04). bubs: bubble centres along the axis; snap: the
    drawn (snap) positions; strings: [(centre_along, value)] of
    numeric text-layer strings. The dimension chain backs the
    family when (nearly) every gap carries a string whose value
    fits one common scale."""
    n = len(bubs)
    gaps = []
    for j in range(n - 1):
        mid = (bubs[j] + bubs[j + 1]) / 2
        gaps.append([(c, v) for (c, v) in strings
                     if abs(c - mid) <= 4.0])
    res = {"gaps_total": n - 1,
           "gap_candidates": [len(g) for g in gaps]}
    scales = []
    for j, cands in enumerate(gaps):
        for c, v in cands:
            scales.append(v / (bubs[j + 1] - bubs[j]))
    if not scales:
        res["scale_med"] = None
        return res
    med = float(np.median(scales))
    res["scale_med"] = med
    chosen = []
    for j, cands in enumerate(gaps):
        best = None
        for c, v in cands:
            s = v / (bubs[j + 1] - bubs[j])
            if med and abs(s - med) / med <= 0.02:
                if best is None or abs(s - med) < abs(
                        best[1] / (bubs[j + 1] - bubs[j]) - med):
                    best = (c, v)
        chosen.append(best)
    res["gaps_matched"] = sum(1 for c in chosen if c)
    if res["gaps_matched"] < max(2, n - 2):
        return res
    rows, rhs = [], []
    for i, b in enumerate(bubs):
        r = np.zeros(n); r[i] = 1.0
        rows.append(r); rhs.append(b)
    for j, ch in enumerate(chosen):
        if not ch:
            continue
        c, v = ch
        r = np.zeros(n); r[j] = 0.5; r[j + 1] = 0.5
        rows.append(r); rhs.append(c)
        r = np.zeros(n); r[j] = -1.0; r[j + 1] = 1.0
        rows.append(r); rhs.append(v / med)
    A = np.array(rows); y = np.array(rhs)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    res["solved"] = [round(float(x), 2) for x in sol]
    res["max_diff_bubble"] = round(
        float(max(abs(sol[i] - bubs[i]) for i in range(n))), 2)
    return res

def _grid_nominal(drawings, page, words, V, H, bubble_paths):
    """Nominal (dimension-backed) axis positions for one page --
    the recognition half of the grid fix (user criteria, 2026-12-04:
    recognition is grounded on the dimensions written between
    adjacent grid lines). The DRAWN positions returned by
    detect_axes are NOT changed: on sheets whose plan is drawn
    shifted against its own annotation system (p19: +8.5,-8.5;
    p26 V: +3.3) the drawn positions are the ones the plan itself
    uses, and replacing them with nominal values would break the
    overlay transform. Instead both are recorded, and a direction
    whose drawn positions sit far from the nominal ones is flagged
    as a system offset. Returns {"V": rec|None, "H": rec|None}."""
    thr = PARAMS["grid_system_offset_threshold_pt"]
    centers = []
    for pi in bubble_paths:
        r = drawings[pi]["rect"]
        centers.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))

    def chain(vals, tol=3.0):
        groups, cur = [], []
        for v in sorted(vals):
            if cur and abs(v - cur[-1]) > tol:
                groups.append(cur); cur = []
            cur.append(v)
        if cur:
            groups.append(cur)
        return groups

    rows = chain([c[1] for c in centers])
    cols = chain([c[0] for c in centers])
    vrow = [g for g in rows if len(g) == len(V)]
    hcol = [g for g in cols if len(g) == len(H)]
    vb, hb = [], []
    if vrow:
        ys = set()
        for g in vrow:
            ys.update(round(y, 1) for y in g)
        vb = sorted([c for c in centers if round(c[1], 1) in ys],
                    key=lambda c: c[0])
    if hcol:
        xs = set()
        for g in hcol:
            xs.update(round(x, 1) for x in g)
        hb = sorted([c for c in centers if round(c[0], 1) in xs],
                    key=lambda c: c[1])
    nums = []
    for (x0, y0, x1, y1, t) in _disp_words(page, words or []):
        v = _num_value(t)
        if v is not None:
            nums.append(((x0 + x1) / 2, (y0 + y1) / 2, v))

    def record(bubs, axes, strings):
        if len(bubs) != len(axes) or len(axes) < 3:
            return None
        r = _fit_axis_positions(bubs, [a[0] for a in axes], strings)
        rec = {"gaps_matched": r.get("gaps_matched", 0),
               "gaps_total": r["gaps_total"],
               "scale_med": r.get("scale_med"),
               "nominal": r.get("solved"),
               "max_diff_bubble": r.get("max_diff_bubble")}
        if r.get("solved"):
            offs = [round(a[0] - s, 2)
                    for a, s in zip(axes, r["solved"])]
            rec["drawn_minus_nominal"] = offs
            rec["max_abs_offset"] = round(
                max(abs(o) for o in offs), 2)
            rec["system_offset"] = rec["max_abs_offset"] > thr
        else:
            rec["drawn_minus_nominal"] = None
            rec["max_abs_offset"] = None
            rec["system_offset"] = False
        return rec

    return {
        "V": record([c[0] for c in vb], V,
                    [(cx, v) for (cx, cy, v) in nums]),
        "H": record([c[1] for c in hb], H,
                    [(cy, v) for (cx, cy, v) in nums]),
    }

def _sheet_short_side(drawings, page):
    """The sheet's short side (pt): the scale anchor for the relative
    thresholds in _detect_axes_impl (threshold audit, 2026-12-03)."""
    if page is not None:
        return min(page.rect.width, page.rect.height)
    xs = [dr["rect"].x0 for dr in drawings] + [dr["rect"].x1 for dr in drawings]
    ys = [dr["rect"].y0 for dr in drawings] + [dr["rect"].y1 for dr in drawings]
    return min(max(xs) - min(xs), max(ys) - min(ys)) if xs else 1.0


def _detect_axes_impl(drawings, page=None, words=None):
    _ss = _sheet_short_side(drawings, page)
    # Bubble candidates (threshold audit, 2026-12-03: the absolute
    # diameter window 4.0-80.0pt / |w-h| <= 2.5pt is gone). A candidate
    # is a closed-curve path whose bbox is near-square RELATIVE to its
    # own diameter, and whose diameter belongs to a repeated drawn
    # size class of this page: CAD draws every instance of a symbol at
    # one exact size, so the diameters of shape-valid closed curves
    # form tight classes (chained at ratio 1.03). Classes with fewer
    # than 5 members are stray one-off outlines; classes whose median
    # diameter is far below the page's largest repeated class are
    # debris (junction dots and the like), not drawn symbols.
    def _median(vals):
        s = sorted(vals)
        return s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2])

    raw = []
    for pi, dr in enumerate(drawings):
        r = dr["rect"]; w, h = r.width, r.height
        d = (w + h) / 2
        if d <= 0 or abs(w - h) > 0.11 * d:
            continue
        kinds = collections.Counter(it[0] for it in dr["items"])
        if not (set(kinds) <= {"c"} or (set(kinds) <= {"c", "l"} and kinds["c"] >= 2)):
            continue
        raw.append({"cx": (r.x0 + r.x1) / 2, "cy": (r.y0 + r.y1) / 2,
                    "d": d, "pi": pi, "rect": r, "label": None})
    raw.sort(key=lambda c: c["d"])
    _classes = []
    for c in raw:
        if _classes and c["d"] <= _classes[-1][-1]["d"] * 1.03:
            _classes[-1].append(c)
        else:
            _classes.append([c])
    _big = [cl for cl in _classes if len(cl) >= 5]
    circles = []
    if _big:
        _dmax = max(_median([c["d"] for c in cl]) for cl in _big)
        circles = [c for cl in _big
                   if _median([c["d"] for c in cl]) >= 0.12 * _dmax
                   for c in cl]

    def clusters(idx):
        pts = sorted(circles, key=lambda c: c[idx])
        out, cur = [], []
        for c in pts:
            if cur and abs(c[idx] - cur[-1][idx]) > 3.0:
                out.append(cur); cur = []
            cur.append(c)
        if cur:
            out.append(cur)
        return [g for g in out if len(g) >= 3]

    row_clusters = clusters("cy")
    col_clusters = clusters("cx")

    # read labels cluster by cluster (one render per cluster chunk)
    reader = _BubbleLabelReader(page, words) if page is not None else None
    if reader is not None and reader.usable:
        done = set()
        for g in row_clusters + col_clusters:
            todo = []
            for c in g:
                if c["pi"] in done:
                    continue
                lab, decided = reader.try_words(c["rect"])
                if decided:
                    c["label"] = lab
                    done.add(c["pi"])
                else:
                    todo.append(c)
            if not todo:
                continue
            # chunk the cluster so one render stays <= ~120k pt^2
            chunks, cur, box = [], [], None
            for c in sorted(todo, key=lambda c: (c["cx"], c["cy"])):
                r = c["rect"]
                nb = r if box is None else box | r
                if box is not None and nb.width * nb.height > 120000:
                    chunks.append((cur, box)); cur, box = [], None
                    nb = r
                cur.append(c); box = nb
            if cur:
                chunks.append((cur, box))
            for chunk, box in chunks:
                clip = pymupdf.Rect(box.x0 - 2, box.y0 - 2,
                                    box.x1 + 2, box.y1 + 2)
                try:
                    img, zoom = reader.render(clip)
                except Exception:
                    continue
                for c in chunk:
                    try:
                        c["label"] = reader.label_from_render(
                            c["rect"], img, clip, zoom)
                    except Exception:
                        c["label"] = None
                    done.add(c["pi"])

    # collinear line coverage (segments >= 30pt): used for the snap,
    # and to tell a grid strip from other numbered circle lists (a
    # legend column, a detail index): a grid axis is a line drawn
    # across the whole plan, so the true family's WEAKEST axis line
    # still spans far -- maximin span is the discriminator. This is a
    # property of the axis lines themselves, not a pitch premise.
    vcov = collections.defaultdict(float); vspan = collections.defaultdict(lambda: [1e9, -1e9])
    hcov = collections.defaultdict(float); hspan = collections.defaultdict(lambda: [1e9, -1e9])
    for dr in drawings:
        for it in dr["items"]:
            if it[0] != "l":
                continue
            (x1, y1), (x2, y2) = (it[1].x, it[1].y), (it[2].x, it[2].y)
            L = math.hypot(x2 - x1, y2 - y1)
            if L < 0.01782 * _ss:
                continue
            if abs(x1 - x2) < 0.6:
                k = round(x1)
                vcov[k] += L
                vspan[k][0] = min(vspan[k][0], min(y1, y2)); vspan[k][1] = max(vspan[k][1], max(y1, y2))
            if abs(y1 - y2) < 0.6:
                k = round(y1)
                hcov[k] += L
                hspan[k][0] = min(hspan[k][0], min(x1, x2)); hspan[k][1] = max(hspan[k][1], max(x1, x2))

    def span_at(pos, cov, span):
        cand = [(cov[k], span[k][1] - span[k][0]) for k in cov if abs(k - pos) <= 10]
        return max(cand)[1] if cand else 0.0

    def members(g, pos_idx):
        return sorted(({"pos": c[pos_idx], "d": c["d"], "pi": c["pi"],
                        "label": c["label"]} for c in g),
                      key=lambda m: m["pos"])

    # an axis line must actually cross the plan; below this span the
    # "family" is a local list of markers, not a grid strip. The bound
    # is relative to the sheet (threshold audit, 2026-12-03): a grid
    # axis spans at least 15% of the sheet's short side.
    MIN_AXIS_SPAN_PT = 0.15 * _ss

    def pick_family(gs, pos_idx, cov, span):
        """Choose the strip family for one direction by (min span,
        total span, length) over candidate runs. Labeled runs are the
        candidates when any exist; the unlabeled (diameter-uniform)
        runs are the fallback for sheets whose labels cannot be read
        at all. A winner whose weakest axis line does not cross the
        plan is rejected outright (no axes in that direction)."""
        labeled_runs = []
        for g in gs:
            labeled_runs.extend(_family_runs(members(g, pos_idx)))
        cands = labeled_runs
        if not cands:
            for g in gs:
                ms = members(g, pos_idx)
                if len(ms) < 4:
                    continue
                ds = sorted(m["d"] for m in ms)
                med = ds[len(ds) // 2]
                run = [m for m in ms if med * 0.85 <= m["d"] <= med * 1.18]
                if len(run) >= 4:
                    cands.append(run)
        best, best_key = [], None
        for run in cands:
            spans = [span_at(m["pos"], cov, span) for m in run]
            key = (min(spans), sum(spans), len(run))
            if best_key is None or key > best_key:
                best, best_key = run, key
        if best and best_key[0] < MIN_AXIS_SPAN_PT:
            return []
        return best

    fam_v = pick_family(row_clusters, "cx", vcov, vspan)
    fam_h = pick_family(col_clusters, "cy", hcov, hspan)
    # a bubble belongs to one strip only: drop shared members from the
    # smaller family (does not occur on the checked sheets; a family
    # thinned below 3 by this is dropped rather than re-invented)
    shared = {m["pi"] for m in fam_v} & {m["pi"] for m in fam_h}
    if shared:
        if len(fam_v) >= len(fam_h):
            fam_h = [m for m in fam_h if m["pi"] not in shared]
            if len(fam_h) < 3:
                fam_h = []
        else:
            fam_v = [m for m in fam_v if m["pi"] not in shared]
            if len(fam_v) < 3:
                fam_v = []

    def centroid(cov, k):
        num = sum(kk * cov[kk] for kk in (k - 1, k, k + 1) if kk in cov)
        den = sum(cov[kk] for kk in (k - 1, k, k + 1) if kk in cov)
        return num / den if den else float(k)

    def snap(bub_vals, cov):
        """Axis line coords for the given bubble coords via modal
        strip-to-line offset (coverage-weighted centroids, sub-pt)."""
        if not bub_vals:
            return []
        offs = []
        for b in bub_vals:
            peaks = [(cov[k], k) for k in cov if abs(k - b) <= 15 and cov[k] >= 0.2376 * _ss]
            if peaks:
                offs.append(centroid(cov, max(peaks)[1]) - b)
        if not offs:
            return list(bub_vals)
        med = float(np.median(offs))
        out = []
        for b in bub_vals:
            pred = b + med
            peaks = [k for k in cov if abs(k - pred) <= 4 and cov[k] >= 0.2376 * _ss]
            out.append(centroid(cov, min(peaks, key=lambda k: abs(k - pred))) if peaks else round(pred, 2))
        return out

    def build(fam, cov, span):
        vals = [m["pos"] for m in fam]
        snapped = snap(vals, cov)
        axes, labs = [], []
        for m, x in zip(fam, snapped):
            sp = span[round(x)] if round(x) in span else (0.0, 0.0)
            axes.append((x, sp[0], sp[1]))
            labs.append(m["label"])
        return axes, labs

    V, lab_v = build(fam_v, vcov, vspan)
    H, lab_h = build(fam_h, hcov, hspan)
    bubble_paths = {m["pi"] for m in fam_v} | {m["pi"] for m in fam_h}
    return V, H, bubble_paths, lab_v, lab_h


def similarity_from_axes(base_axes, partner_axes):
    """User's method: two grid intersections -> uniform scale + translation.

    Intersections used: (first V, first H) and (last V, last H).
    Returns (scale, tx, ty) mapping partner coords -> base coords, or None.
    """
    (bV, bH), (pV, pH) = base_axes, partner_axes
    if len(bV) < 2 or len(bH) < 2 or len(pV) < 2 or len(pH) < 2:
        return None
    b1 = np.array([bV[0][0], bH[0][0]]); b2 = np.array([bV[-1][0], bH[-1][0]])
    p1 = np.array([pV[0][0], pH[0][0]]); p2 = np.array([pV[-1][0], pH[-1][0]])
    db = np.linalg.norm(b2 - b1); dp = np.linalg.norm(p2 - p1)
    if dp == 0:
        return None
    s = db / dp
    t = b1 - s * p1
    return (float(s), float(t[0]), float(t[1]))

def apply_tf(s, x, y):
    sc, tx, ty = s
    return (sc * x + tx, sc * y + ty)

def seg_key(x1, y1, x2, y2, q=1.0):
    a = (round(x1 / q), round(y1 / q)); b = (round(x2 / q), round(y2 / q))
    return (a, b) if a <= b else (b, a)

# ---------------------------------------------------------------- grouping
def group_candidates(unit, path_meta, excluded):
    """v1 replication: drop segments >60pt and segments in excluded regions,
    group by endpoint contact (0.5pt grid), filter bbox 3..170 / prims>=3."""
    keep = []
    for s in unit:
        if seg_len(s) > 60.0:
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
    cands = []
    for segs in groups.values():
        xs = [s[0] for s in segs] + [s[2] for s in segs]
        ys = [s[1] for s in segs] + [s[3] for s in segs]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        paths = {s[4] for s in segs}
        n_prim = sum(path_meta[p]["n_prim"] for p in paths)
        if not (3 <= w <= 170 and 3 <= h <= 170 and n_prim >= 3):
            continue
        cands.append({"segs": segs, "bbox": bbox, "paths": paths, "n_prim": n_prim})
    cands.sort(key=lambda c: (c["bbox"][1], c["bbox"][0]))
    return cands

def candidate_features(cand, path_meta):
    polylines = [[(s[0], s[1]), (s[2], s[3])] for s in cand["segs"]]
    counts = {"n_prim": cand["n_prim"], "n_paths": len(cand["paths"]),
              "n_curves": sum(path_meta[p]["n_curves"] for p in cand["paths"]),
              "n_closed": sum(1 for p in cand["paths"] if path_meta[p]["closed"]),
              "n_filled": sum(1 for p in cand["paths"] if path_meta[p]["filled"])}
    return features_from_linework(polylines, counts)

# ---------------------------------------------------------------- matching
def confidence_of(dist, margin):
    if dist > PARAMS["conf_low_dist"] or margin < PARAMS["conf_low_margin"]:
        return "低"
    if dist <= PARAMS["conf_high_dist"] and margin >= PARAMS["conf_high_margin"]:
        return "高"
    return "中"

def page_d2e(cand_feats, db_feats):
    """A2 matching core: squared distances (candidates x entries), with each
    DB entry registered in two orientations (nearer registration counts).
    Z-score statistics come from the doubled DB matrix (exp2 convention)."""
    N = len(db_feats)
    db_all = db_feats + [rot_variant(f) for f in db_feats]
    X = feat_matrix(db_all)
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0
    dbz = (X - mu) / sd
    if not cand_feats:
        return np.zeros((0, N))
    Q = (feat_matrix(cand_feats) - mu) / sd
    d2 = ((Q[:, None, :] - dbz[None, :, :]) ** 2).sum(-1)
    return np.minimum(d2[:, :N], d2[:, N:])

def rank_from_d2e(row, entries, group_keys):
    """Top-3 raw entries + distance + margin. Margin is measured against the
    nearest entry with a DIFFERENT symbol shape (group key): entries sharing
    one legend cell (系統図用 groups) have identical linework, and v1's
    recorded margins follow this distinct-shape rule (recovered from v1
    data during calibration)."""
    order = np.argsort(row)
    top = [{"entry_id": entries[j]["id"], "name": entries[j]["name"],
            "distance": float(row[j])} for j in order[:3]]
    t1 = int(order[0]); dist = float(row[t1])
    margin = 0.0
    for j in order[1:]:
        if group_keys[int(j)] != group_keys[t1]:
            margin = float(row[j] - dist)
            break
    return {"top3": top, "distance": dist, "margin": margin, "entry_index": t1}

def match_candidates(cand_feats, entries, db_feats, group_keys):
    d2e = page_d2e(cand_feats, db_feats)
    return [rank_from_d2e(d2e[i], entries, group_keys) for i in range(len(cand_feats))]

def norm_name(name):
    n = unicodedata.normalize("NFKC", name or "")
    return n.replace("ー", "").replace("・", "").replace(" ", "").replace("　", "")

# ---------------------------------------------------------------- legend (the reference building)
def table_cells(doc, pno, region, min_hline=150):
    """Detect a ruled table inside region; return (col_bounds, row_bounds)."""
    page = doc[pno - 1]
    reg = pymupdf.Rect(*region)
    hlines = collections.defaultdict(list)
    vlines = collections.defaultdict(list)
    for dr in page.get_drawings():
        # NOTE: do not filter by dr["rect"] — on these sheets some paths carry
        # a rect that does not match their (transformed) item coordinates.
        for it in dr["items"]:
            if it[0] != "l":
                continue
            (x1, y1), (x2, y2) = (it[1].x, it[1].y), (it[2].x, it[2].y)
            if abs(y1 - y2) < 0.6 and abs(x2 - x1) >= min_hline and reg.x0 - 2 <= min(x1, x2) and max(x1, x2) <= reg.x1 + 2 and reg.y0 - 2 <= y1 <= reg.y1 + 2:
                hlines[round(y1)].append((min(x1, x2), max(x1, x2)))
            if abs(x1 - x2) < 0.6 and abs(y2 - y1) >= 18 and reg.y0 - 2 <= min(y1, y2) and max(y1, y2) <= reg.y1 + 2 and reg.x0 - 2 <= x1 <= reg.x1 + 2:
                vlines[round(x1)].append((min(y1, y2), max(y1, y2)))
    def cluster(d, tol=4.0):
        keys = sorted(d)
        out = []
        for k in keys:
            if out and k - out[-1][0] <= tol:
                out[-1][1].extend(d[k]); out[-1][0] = k
            else:
                out.append([k, list(d[k])])
        return [(float(np.mean([s for s in v])) if False else k, v) for k, v in out]
    rows = sorted(k for k, v in cluster(hlines) if len(v) >= 1)
    cols = sorted(k for k, v in cluster(vlines) if len(v) >= 1)
    return cols, rows

def _cell_midpoints(doc, pno, rect):
    """Count unit-segment midpoints inside a cell (item coordinates only;
    drawing rects are unreliable on these sheets)."""
    page = doc[pno - 1]
    r = pymupdf.Rect(*rect)
    n = 0
    for dr in page.get_drawings():
        pls, *_ = drawing_segments(dr)
        for pl in pls:
            for a, b in zip(pl[:-1], pl[1:]):
                mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                if r.x0 < mx < r.x1 and r.y0 < my < r.y1:
                    n += 1
    return n




GRID_REMOVAL_BAND_PT = PARAMS["grid_removal_band_pt"]
GRID_REMOVAL_PIPE_WIDTH_MIN_PT = PARAMS["grid_removal_pipe_width_min_pt"]
GRID_REMOVAL_MIN_COVERAGE = PARAMS["grid_removal_min_coverage"]

def _seg_class(pdata, pi):
    dr = pdata["drawings"][pi]
    w = dr.get("width")
    return (None if w is None else round(float(w), 3), dr.get("dashes"))

def _is_dashed_class(dashes):
    if not dashes or not isinstance(dashes, str):
        return False
    s = dashes.strip()
    if not s.startswith("[") or "]" not in s:
        return False
    return bool(s[1:s.find("]")].strip())

def _interval_coverage(intervals, lo, hi):
    if hi <= lo:
        return 0.0
    tot, cur = 0.0, None
    for a, b in sorted(intervals):
        a, b = max(a, lo), min(b, hi)
        if b <= a:
            continue
        if cur is None:
            cur = [a, b]
        elif a <= cur[1]:
            cur[1] = max(cur[1], b)
        else:
            tot += cur[1] - cur[0]; cur = [a, b]
    if cur:
        tot += cur[1] - cur[0]
    return tot / (hi - lo)

def grid_removal(pdata, axes, bubble_paths):
    """Remove the grid lines themselves + the grid-bubble drawings.

    Grid fix (2026-12-04, user criterion 2: removal takes the drawn
    grid line only, never every segment lying on the axis line).
    The pre-fix rule removed any segment within +-1.2pt of an axis
    position, which deleted 10,327 pipe-width segments over 16 plan
    pages (audit_grid_recognition.md). Now, per axis: segments
    parallel to the axis within the band are tabulated by
    (width, dashes) class; the eligible classes are the dashed,
    sub-pipe-width ones (the drawn grid line is a chain line --
    width 0.12/0.06, dash [49.56 2.16 2.88 2.16] on this set,
    study B); the class with the largest span coverage wins, and
    only its segments inside the axis span are removed. Coverage
    is evaluated over the family's median span, because a single
    axis's detected span can be inflated by an unrelated long
    line through the axis (p26 V3: a [7.2 7.2] dashed reference
    line stretches the span off-sheet and would otherwise beat
    the grid line itself). Returns (removed_idx_set, n_bubbles,
    detail) with one detail record per axis."""
    V, H = axes
    removed = set()
    for i, s in enumerate(pdata["unit"]):
        if s[4] in bubble_paths:
            removed.add(i)
    detail = []
    for name, family, vertical in (("V", V, True), ("H", H, False)):
        if not family:
            continue
        los = sorted(a[1] for a in family)
        his = sorted(a[2] for a in family)
        fam_lo = los[len(los) // 2] if len(los) % 2 else \
            0.5 * (los[len(los) // 2 - 1] + los[len(los) // 2])
        fam_hi = his[len(his) // 2] if len(his) % 2 else \
            0.5 * (his[len(his) // 2 - 1] + his[len(his) // 2])
        for idx, a in enumerate(family):
            pos, lo, hi = a
            elo, ehi = max(lo, fam_lo), min(hi, fam_hi)
            if ehi <= elo:
                elo, ehi = lo, hi
            classes = collections.defaultdict(list)
            cand = []
            for i, s in enumerate(pdata["unit"]):
                x1, y1, x2, y2, pi = s
                if vertical:
                    if abs(x1 - x2) >= 0.6 or abs(x1 - pos) > \
                            GRID_REMOVAL_BAND_PT:
                        continue
                    iv = (min(y1, y2), max(y1, y2))
                else:
                    if abs(y1 - y2) >= 0.6 or abs(y1 - pos) > \
                            GRID_REMOVAL_BAND_PT:
                        continue
                    iv = (min(x1, x2), max(x1, x2))
                cls = _seg_class(pdata, pi)
                classes[cls].append(iv)
                cand.append((i, cls, iv))
            best, best_cov = None, 0.0
            for cls, ivs in classes.items():
                w, dashes = cls
                if w is None or w >= GRID_REMOVAL_PIPE_WIDTH_MIN_PT:
                    continue
                if not _is_dashed_class(dashes):
                    continue
                cov = _interval_coverage(ivs, elo, ehi)
                if cov > best_cov:
                    best, best_cov = cls, cov
            n_rem = 0
            if best is not None and best_cov >= GRID_REMOVAL_MIN_COVERAGE:
                for i, cls, iv in cand:
                    if cls == best and iv[1] > lo and iv[0] < hi:
                        removed.add(i)
                        n_rem += 1
            detail.append({
                "dir": name, "idx": idx, "pos": round(pos, 2),
                "class": [best[0], best[1]] if best else None,
                "coverage": round(best_cov, 3) if best else None,
                "removed": n_rem})
    return removed, len(bubble_paths), detail

def overlay_keys(partner_unit, tf):
    keys = set()
    for s in partner_unit:
        ax, ay = apply_tf(tf, s[0], s[1]); bx, by = apply_tf(tf, s[2], s[3])
        keys.add(seg_key(ax, ay, bx, by))
    return keys

def vote_translation(base_unit, partner_unit, region_b, region_p):
    """Fallback transform estimate (translation) by long-segment voting."""
    def longs(unit, region):
        out = []
        for s in unit:
            if seg_len(s) < 80:
                continue
            mx, my = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
            if not (region[0] <= mx <= region[2] and region[1] <= my <= region[3]):
                continue
            horiz = abs(s[1] - s[3]) < 0.6; vert = abs(s[0] - s[2]) < 0.6
            if not (horiz or vert):
                continue
            out.append((s, horiz))
        return out
    B = longs(base_unit, region_b); P = longs(partner_unit, region_p)
    buckets = collections.defaultdict(list)
    for s, horiz in P:
        buckets[(horiz, round(seg_len(s)))].append(s)
    votes = collections.Counter()
    for s, horiz in B:
        for ps in buckets.get((horiz, round(seg_len(s))), []):
            dx = round(min(s[0], s[2]) - min(ps[0], ps[2]))
            dy = round(min(s[1], s[3]) - min(ps[1], ps[3]))
            votes[(dx, dy)] += 1
    if not votes:
        return None
    (dx, dy), n = votes.most_common(1)[0]
    return (1.0, float(dx), float(dy)), n

# ---------------------------------------------------------------- overlay removal (method of 2026-12-03)
# preprocess() below was rewritten on 2026-12-03. The previous
# implementation (similarity_from_axes + coordinate-descent refinement of
# a rounded-key match count, gated by a match-count heuristic, with a
# vote_translation fallback for duct partners) is preserved verbatim in
# build_v2_old.py in this folder.
#
# New method (user design, verified in ../transform_fix_test/ on
# the reference set p18 x the reference set p6: overlay removal 143,551 -> 150,993 at
# tol 1.0, parking-row elements 560/864 -> 864/864 segments removed, no
# false removals in the checked sample):
#   1. Grid axes of base and partner are matched by bubble-label
#      identity (the spacing-sequence matcher was removed 2026-12-03,
#      threshold audit: it never fired in production).
#   2. The transform has the 2+2-intersection form (separate X/Y scale
#      + translation from two X axes and two Y axes); scale and
#      translation are stabilized by a least-squares fit over ALL
#      matched axes instead of the outermost pair alone, because the
#      axis positions themselves jitter by +-0.5-0.8pt between sheets
#      and the outermost pair would pour that jitter straight into the
#      scale -- fit_axis_transform().
#   3. Soundness gate: virtual-intersection residuals of the matched
#      axes under the fitted transform (RMS and max). Replaces the old
#      match-count gate; the refinement hill-climb is gone (at distance
#      matching, the removal count is insensitive to sub-pt transform
#      differences, so there is nothing left to climb).
#   4. Removal matching is by endpoint distance (tol OVERLAY_TOL_PT),
#      not rounded coordinate keys: with the same transform, key
#      matching removed 111,234 segments where distance matching at
#      tol 2.0 removed 155,057 -- rounding loses every segment whose
#      endpoints straddle a rounding boundary -- tol_match().
OVERLAY_TOL_PT = PARAMS["overlay_tol_pt"]
GATE_MIN_MATCHED_AXES = PARAMS["gate_min_matched_axes"]
GATE_INTERSECTION_RMS_MAX = PARAMS["gate_intersection_rms_max"]
GATE_INTERSECTION_MAX_MAX = PARAMS["gate_intersection_max_max"]

def fit_axis_transform(pairs, base_vals, part_vals):
    """Per-axis transform from matched axis pairs [(base_idx, partner_idx)].
    Production fit: least squares (scale + translation) over ALL matched
    pairs. Also reports the pure 2+2 outermost-pair fit and the
    production fit's residuals on the matched axes."""
    (i1, j1), (i2, j2) = pairs[0], pairs[-1]
    s22 = (base_vals[i2] - base_vals[i1]) / (part_vals[j2] - part_vals[j1])
    t22 = base_vals[i1] - s22 * part_vals[j1]
    P = np.array([part_vals[j] for _, j in pairs], dtype=float)
    Bv = np.array([base_vals[i] for i, _ in pairs], dtype=float)
    A = np.vstack([P, np.ones_like(P)]).T
    (s, t), *_ = np.linalg.lstsq(A, Bv, rcond=None)
    resid = Bv - (s * P + t)
    return {"s": float(s), "t": float(t),
            "s_2plus2": float(s22), "t_2plus2": float(t22),
            "resid": [float(r) for r in resid]}

def tol_match(base_unit, part_unit, sx, tx, sy, ty, tol=OVERLAY_TOL_PT):
    """Endpoint-distance matching: a base segment is hit when some
    transformed partner segment has both endpoints within tol of the
    base segment's endpoints (either orientation). Returns the set of
    hit base-segment indices. Partner endpoints are indexed on a
    tol-sized grid; candidate generation from the base segment's first
    endpoint is complete because any matching partner segment has an
    endpoint within tol of it."""
    cell = tol
    index = collections.defaultdict(list)
    tp = []
    for j, s in enumerate(part_unit):
        ax, ay = sx * s[0] + tx, sy * s[1] + ty
        bx, by = sx * s[2] + tx, sy * s[3] + ty
        tp.append((ax, ay, bx, by))
        index[(math.floor(ax / cell), math.floor(ay / cell))].append(j)
        index[(math.floor(bx / cell), math.floor(by / cell))].append(j)

    def near(x, y):
        cx, cy = math.floor(x / cell), math.floor(y / cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                yield from index.get((cx + dx, cy + dy), ())

    hit = set()
    for i, s in enumerate(base_unit):
        x1, y1, x2, y2 = s[0], s[1], s[2], s[3]
        for j in set(near(x1, y1)):
            ax, ay, bx, by = tp[j]
            if (math.hypot(ax - x1, ay - y1) <= tol and math.hypot(bx - x2, by - y2) <= tol) or \
               (math.hypot(bx - x1, by - y1) <= tol and math.hypot(ax - x2, ay - y2) <= tol):
                hit.add(i)
                break
    return hit

def _match_direction(base_vals, base_labs, part_vals, part_labs):
    """Axis correspondence for one direction. Label identity first
    (the user's rule): when both pages carry bubble labels and at
    least two labels are shared, correspondence is by label. There is
    no spacing-sequence fallback (removed 2026-12-03, threshold audit:
    it never fired in production -- all pairs matched by label -- and
    its 2.0pt tolerance was an ungrounded absolute); a direction whose
    labels do not correspond yields no pairs and the pair is rejected
    downstream. Returns (pairs, mode), pairs = [(base_idx, partner_idx)]."""
    if any(base_labs) and any(part_labs):
        bmap = {l: i for i, l in enumerate(base_labs) if l}
        pairs = sorted((bmap[l], j) for j, l in enumerate(part_labs)
                       if l and l in bmap)
        if len(pairs) >= 2:
            return pairs, "labels"
    return [], "labels"

def preprocess(cfg, docs, cache):
    """Returns (unit_after, stats, duct_keys or None, axes) for a base page.

    Grid removal as before; overlay removal by the 2026-12-03 method
    (see the block comment above fit_axis_transform): 2+2 grid-axis transform
    stabilized by least squares over all matched axes, gated by
    virtual-intersection residuals, removal by endpoint-distance
    matching at tol OVERLAY_TOL_PT. duct_keys keeps the old interface:
    the set of seg_keys of base segments matched by the duct partner
    (feeds the shared_with_duct flag), or None."""
    key = (cfg["file"], cfg["page"])
    pdata = cache[key]
    stats = {"grid_removed_segments": 0, "grid_bubbles": 0,
             "overlay_removed_segments": {}, "overlay_transforms": {},
             "overlay_pair_detail": {}}
    removed = set()
    if cfg["plan"]:
        axV, axH, bub, base_lab_v, base_lab_h = detect_axes(
            pdata["drawings"], page=docs[key[0]][key[1] - 1],
            words=pdata.get("words"))
        axes = (axV, axH)
        stats["axes_labels_V"] = base_lab_v
        stats["axes_labels_H"] = base_lab_h
        grem, nbub, grem_detail = grid_removal(pdata, axes, bub)
        removed |= grem
        stats["grid_removed_segments"] = len(grem)
        stats["grid_bubbles"] = nbub
        stats["grid_removal_detail"] = grem_detail
        stats["axes_V"] = [round(a[0], 1) for a in axes[0]]
        stats["axes_H"] = [round(a[0], 1) for a in axes[1]]
        # grid fix (2026-12-04): dimension-backed nominal positions
        # recorded alongside the drawn ones; a large drawn-vs-
        # nominal offset is a system offset of the sheet itself
        # (p19/p26), recorded, not corrected away.
        nom = axes_nominal_info(docs[key[0]][key[1] - 1])
        if nom:
            stats["axes_nominal_V"] = nom["V"]["nominal"] if nom["V"] else None
            stats["axes_nominal_H"] = nom["H"]["nominal"] if nom["H"] else None
            stats["axes_offset_V"] = nom["V"]["drawn_minus_nominal"] if nom["V"] else None
            stats["axes_offset_H"] = nom["H"]["drawn_minus_nominal"] if nom["H"] else None
            stats["grid_dimension_backing"] = {
                d: ({"gaps_matched": nom[d]["gaps_matched"],
                     "gaps_total": nom[d]["gaps_total"],
                     "scale_med": nom[d]["scale_med"],
                     "max_diff_bubble": nom[d]["max_diff_bubble"]}
                    if nom[d] else None)
                for d in ("V", "H")}
            stats["grid_system_offset"] = {
                d: ({"flagged": nom[d]["system_offset"],
                     "max_abs_offset": nom[d]["max_abs_offset"]}
                    if nom[d] else None)
                for d in ("V", "H")}
    else:
        axes = ([], [])
        base_lab_v, base_lab_h = [], []

    def pair_transform(partner_key):
        """(tf4, detail) for one partner page; tf4 = (sx, tx, sy, ty)
        mapping partner coords -> base coords, or None when the pair
        fails axis detection / matching / the residual gate."""
        pdat = cache[partner_key]
        pV, pH, _, plab_v, plab_h = detect_axes(
            pdat["drawings"], page=docs[partner_key[0]][partner_key[1] - 1],
            words=pdat.get("words"))
        bV = [a[0] for a in axes[0]]; bH = [a[0] for a in axes[1]]
        pVx = [a[0] for a in pV]; pHy = [a[0] for a in pH]
        detail = {"base_axes_VH": [len(bV), len(bH)],
                  "partner_axes_VH": [len(pVx), len(pHy)]}
        if min(len(bV), len(bH), len(pVx), len(pHy)) < 2:
            detail["verdict"] = "FAILED: axes"
            return None, detail
        pairs_v, mode_v = _match_direction(bV, base_lab_v, pVx, plab_v)
        pairs_h, mode_h = _match_direction(bH, base_lab_h, pHy, plab_h)
        detail["match_mode_VH"] = [mode_v, mode_h]
        detail["matched_axes_VH"] = [len(pairs_v), len(pairs_h)]
        if len(pairs_v) < GATE_MIN_MATCHED_AXES or len(pairs_h) < GATE_MIN_MATCHED_AXES:
            detail["verdict"] = "REJECTED: too few matched axes"
            return None, detail
        fv = fit_axis_transform(pairs_v, bV, pVx)
        fh = fit_axis_transform(pairs_h, bH, pHy)
        ints = [math.hypot(a, b) for a in fv["resid"] for b in fh["resid"]]
        rms = float(np.sqrt(np.mean(np.square(ints))))
        detail.update({
            "transform": [round(fv["s"], 6), round(fv["t"], 3),
                          round(fh["s"], 6), round(fh["t"], 3)],
            "transform_2plus2": [round(fv["s_2plus2"], 6), round(fv["t_2plus2"], 3),
                                 round(fh["s_2plus2"], 6), round(fh["t_2plus2"], 3)],
            "resid_x": [round(r, 3) for r in fv["resid"]],
            "resid_y": [round(r, 3) for r in fh["resid"]],
            "intersection_rms": round(rms, 3),
            "intersection_max": round(max(ints), 3)})
        if rms > GATE_INTERSECTION_RMS_MAX or max(ints) > GATE_INTERSECTION_MAX_MAX:
            detail["verdict"] = "REJECTED: intersection residuals"
            return None, detail
        detail["verdict"] = "OK"
        return (fv["s"], fv["t"], fh["s"], fh["t"]), detail

    for (pf, pp) in cfg["overlay"]:
        label = f"{pf} p{pp}"
        tf4, detail = pair_transform((pf, pp))
        stats["overlay_pair_detail"][label] = detail
        if tf4 is None:
            stats["overlay_transforms"][label] = detail["verdict"]
            continue
        stats["overlay_transforms"][label] = [round(v, 4) for v in tf4]
        hit = tol_match(pdata["unit"], cache[(pf, pp)]["unit"], *tf4)
        stats["overlay_removed_segments"][label] = len(hit - removed)
        removed |= hit
    duct_keys = None
    if cfg.get("duct_partner"):
        pf, pp = cfg["duct_partner"]
        tf4, detail = pair_transform((pf, pp))
        stats["duct_pair_detail"] = detail
        if tf4 is None:
            stats["duct_transform"] = detail["verdict"]
        else:
            stats["duct_transform"] = [round(v, 4) for v in tf4]
            hit = tol_match(pdata["unit"], cache[(pf, pp)]["unit"], *tf4)
            duct_keys = {seg_key(pdata["unit"][i][0], pdata["unit"][i][1],
                                 pdata["unit"][i][2], pdata["unit"][i][3]) for i in hit}
            stats["duct_matched_segments_in_base"] = len(hit)
    unit_after = [s for i, s in enumerate(pdata["unit"]) if i not in removed]
    stats["segments_before"] = len(pdata["unit"])
    stats["segments_after"] = len(unit_after)
    return unit_after, stats, duct_keys, axes

def nearby_text(words, bbox, pad=30.0):
    x0, y0, x1, y1 = bbox
    ts = [w[4] for w in words
          if x0 - pad <= (w[0] + w[2]) / 2 <= x1 + pad and y0 - pad <= (w[1] + w[3]) / 2 <= y1 + pad]
    return " ".join(ts)

def run_matching(cands, path_meta, entries, db_feats, group_keys):
    feats = [candidate_features(c, path_meta) for c in cands]
    return match_candidates(feats, entries, db_feats, group_keys)

def summarize(tag, pages_res):
    tot = collections.Counter()
    for pr in pages_res:
        tot["candidates"] += len(pr)
        for r in pr:
            tot[r["confidence"]] += 1
            tot["needs_check"] += 1 if r["confidence"] == "低" else 0
    return {"config": tag, "candidates": tot["candidates"],
            "high": tot["高"], "mid": tot["中"], "low": tot["低"],
            "needs_check": tot["needs_check"],
            "needs_check_pct": round(100.0 * tot["needs_check"] / max(tot["candidates"], 1), 1)}


