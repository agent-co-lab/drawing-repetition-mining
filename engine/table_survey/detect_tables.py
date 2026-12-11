# 平面図ページ内の小表の実測：ベクタLattice候補検出＋成立条件の測定
# 使い方: python detect_tables.py [--pages 26,18] [--no-cache]
# 出力: candidates.json / overlay_*.png / stats printed
import fitz, json, os, sys, pickle, math, statistics
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


TOL = 0.6          # 軸平行とみなすずれ
Y_CLUSTER = 1.0    # 同一yへの丸め
MERGE_GAP = 2.5    # 同一直線上の区間結合ギャップ
MIN_RUN = 12.0     # 罫線候補とする最小の長さ

# ---------------------------------------------------------------- extraction

# ---------------------------------------------------------------- run merge
def merge_runs(lines, min_len=MIN_RUN):
    """lines: (pos, a0, a1) -> runs clustered by pos, intervals merged."""
    by = defaultdict(list)
    for pos, a0, a1 in lines:
        if a1 - a0 >= 1:
            by[round(pos / Y_CLUSTER)].append((a0, a1))
    runs = []
    for k, ivs in by.items():
        ivs.sort()
        cur0, cur1 = ivs[0]
        for a0, a1 in ivs[1:]:
            if a0 <= cur1 + MERGE_GAP:
                cur1 = max(cur1, a1)
            else:
                if cur1 - cur0 >= min_len:
                    runs.append((k * Y_CLUSTER, cur0, cur1))
                cur0, cur1 = a0, a1
        if cur1 - cur0 >= min_len:
            runs.append((k * Y_CLUSTER, cur0, cur1))
    return sorted(runs)

def overlap_frac(a0, a1, b0, b1):
    ov = max(0.0, min(a1, b1) - max(a0, b0))
    return ov / max(min(a1 - a0, b1 - b0), 1e-9)

# ---------------------------------------------------------------- band build
def build_bands(h_runs):
    """Group horizontal runs by x-interval signature: a table's row borders
    all span the same left/right edges, so runs whose (x0, x1) agree within
    a few pt form one band. Levels closer than 3pt are merged (keep longer)."""
    groups = []
    for run in sorted(h_runs, key=lambda r: r[0]):
        y, x0, x1 = run
        hit = None
        for g in groups:
            if abs(x0 - g["x0"]) <= 4 and abs(x1 - g["x1"]) <= 4:
                hit = g
                break
        if hit is None:
            groups.append({"x0": x0, "x1": x1, "levels": [run]})
        else:
            hit["levels"].append(run)
    bands = []
    for g in groups:
        lv = sorted(g["levels"])
        merged = [lv[0]]
        for r in lv[1:]:
            if r[0] - merged[-1][0] < 3.0:
                if (r[2] - r[1]) > (merged[-1][2] - merged[-1][1]):
                    merged[-1] = r
            else:
                merged.append(r)
        bands.append({"x0": min(l[1] for l in merged),
                      "x1": max(l[2] for l in merged), "levels": merged})
    return bands

def pitch_stats(ys):
    gaps = [round(ys[i + 1] - ys[i], 2) for i in range(len(ys) - 1)]
    if not gaps:
        return {}
    cnt = Counter(round(g, 1) for g in gaps)
    mode, mode_n = cnt.most_common(1)[0]
    med = statistics.median(gaps)
    cv = (statistics.pstdev(gaps) / statistics.mean(gaps)) if len(gaps) > 1 and statistics.mean(gaps) else 0.0
    near_mode = sum(1 for g in gaps if abs(g - mode) <= max(0.15 * mode, 0.8)) / len(gaps)
    return {"gaps": gaps, "mode": mode, "mode_share": mode_n / len(gaps),
            "near_mode_share": near_mode, "median": med, "cv": round(cv, 3),
            "min": min(gaps), "max": max(gaps)}

def split_band(b):
    """Split a band into sub-tables at gaps much larger than the modal pitch."""
    ys = [lv[0] for lv in b["levels"]]
    if len(ys) < 4:
        return [b]
    gaps = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
    small = [g for g in gaps if g <= 30]
    if not small:
        return [b]
    mode = Counter(round(g, 1) for g in small).most_common(1)[0][0]
    subs, cur = [], [b["levels"][0]]
    for i, g in enumerate(gaps):
        if g > max(2.0 * mode, mode + 10):
            subs.append(cur); cur = []
        cur.append(b["levels"][i + 1])
    subs.append(cur)
    out = []
    for s in subs:
        if len(s) >= 3:
            out.append({"x0": min(l[1] for l in s), "x1": max(l[2] for l in s),
                        "levels": s})
    return out

def clean_levels(b):
    """Drop interior levels whose run is much shorter than the band width and
    sits closer than half the modal pitch to a neighbour (cell-internal lines
    such as legend line-samples and text underlines)."""
    lv = b["levels"]
    if len(lv) < 5:
        return b
    ys = [l[0] for l in lv]
    st = pitch_stats(ys)
    mode = st.get("mode", 0)
    if not mode:
        return b
    width = b["x1"] - b["x0"]
    keep = [lv[0]]
    for i in range(1, len(lv) - 1):
        y, x0, x1 = lv[i]
        gap_prev = y - keep[-1][0]
        gap_next = lv[i + 1][0] - y
        if min(gap_prev, gap_next) < 0.5 * mode and (x1 - x0) < 0.7 * width:
            continue  # cell-internal line
        keep.append(lv[i])
    keep.append(lv[-1])
    b = dict(b); b["levels"] = keep
    return b

# ---------------------------------------------------------------- measure
class PageIndex:
    """Spatial index over words and drawing paths for fast cell queries."""
    def __init__(self, words, paths):
        self.wc = [((w[0] + w[2]) / 2, (w[1] + w[3]) / 2) for w in words]
        self.paths = paths
        self.pgrid = defaultdict(list)
        for i, (bb, nprim, kinds) in enumerate(paths):
            pcx, pcy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
            self.pgrid[(int(pcx // 120), int(pcy // 120))].append(i)

    def paths_in(self, x0, y0, x1, y1):
        out = []
        for gx in range(int(x0 // 120), int(x1 // 120) + 1):
            for gy in range(int(y0 // 120), int(y1 // 120) + 1):
                for i in self.pgrid.get((gx, gy), ()):
                    bb = self.paths[i][0]
                    pcx, pcy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
                    if x0 <= pcx <= x1 and y0 <= pcy <= y1:
                        out.append(self.paths[i])
        return out

def frame_overhang(b, h_runs, v_runs):
    """How far the outer frame lines extend beyond the band's bbox.
    Table frames terminate at the corners (~0); duct risers, axis lines and
    dimension lines run through, so their 'frame' lines extend far beyond."""
    ys = [l[0] for l in b["levels"]]
    x0, x1, y0, y1 = b["x0"], b["x1"], ys[0], ys[-1]
    def ext(runs, edge, lo, hi):
        # only runs that CROSS the edge count (a run merely touching the edge
        # from outside belongs to a neighbouring structure, not a run-through)
        up = down = 0.0
        for r in runs:
            if abs(r[0] - edge) <= 1.5:
                if r[1] < lo - 1 and r[2] > lo + 1:
                    up = max(up, lo - r[1])
                if r[2] > hi + 1 and r[1] < hi - 1:
                    down = max(down, r[2] - hi)
        return up, down
    up = max(ext(v_runs, x0, y0, y1)[0], ext(v_runs, x1, y0, y1)[0])
    down = max(ext(v_runs, x0, y0, y1)[1], ext(v_runs, x1, y0, y1)[1])
    left = max(ext(h_runs, y0, x0, x1)[0], ext(h_runs, y1, x0, x1)[0])
    right = max(ext(h_runs, y0, x0, x1)[1], ext(h_runs, y1, x0, x1)[1])
    return [round(up, 1), round(down, 1), round(left, 1), round(right, 1)]

def measure(b, h_runs, v_runs, idx, spans, page_rect):
    ys = [l[0] for l in b["levels"]]
    x0, x1, y0, y1 = b["x0"], b["x1"], ys[0], ys[-1]
    W, H = x1 - x0, y1 - y0
    st = pitch_stats(ys)
    # vertical borders: v_runs inside x-range; coverage = union of intervals
    border_ivs = defaultdict(list)
    for (x, vy0, vy1) in v_runs:
        if x0 - 1.5 <= x <= x1 + 1.5:
            ia, ib = max(vy0, y0), min(vy1, y1)
            if ib - ia >= 3:
                border_ivs[round(x, 1)].append((ia, ib))
    borders = {}
    for x, ivs in border_ivs.items():
        ivs.sort()
        tot, ca, cb = 0.0, ivs[0][0], ivs[0][1]
        for ia, ib in ivs[1:]:
            if ia <= cb + 1.0:
                cb = max(cb, ib)
            else:
                tot += cb - ca; ca, cb = ia, ib
        tot += cb - ca
        if tot >= 0.35 * H:
            borders[x] = tot / H
    col_xs = sorted(borders)
    # merge near-duplicate border x's
    merged = []
    for x in col_xs:
        if merged and x - merged[-1][0] <= 1.5:
            if borders[x] > merged[-1][1]:
                merged[-1] = (x, borders[x])
        else:
            merged.append((x, borders[x]))
    col_xs = [m[0] for m in merged]
    col_cov = [round(m[1], 2) for m in merged]
    n_rows = len(ys) - 1
    n_cols = max(len(col_xs) - 1, 0)
    # horizontal coverage: each level's run vs band width
    h_cov = [round((l[2] - l[1]) / W, 2) for l in b["levels"]]
    # ruling exclusion set for content test: segments lying on band borders
    # cells
    xs = col_xs if n_cols >= 1 else [x0, x1]
    cells = []
    wc = idx.wc
    for ri in range(n_rows):
        for ci in range(len(xs) - 1):
            cx0, cx1, cy0, cy1 = xs[ci], xs[ci + 1], ys[ri], ys[ri + 1]
            has_text = any(cx0 - 0.5 <= px <= cx1 + 0.5 and cy0 - 0.5 <= py <= cy1 + 0.5
                           for px, py in wc if cx0 - 30 <= px <= cx1 + 30 and cy0 - 30 <= py <= cy1 + 30)
            cells.append({"r": ri, "c": ci, "bbox": [cx0, cy0, cx1, cy1],
                          "text": bool(has_text), "symbol_paths": 0})
    # symbol content: drawing paths whose centre is inside a cell and which are
    # not themselves long ruling lines spanning the cell
    for (bb, nprim, kinds) in idx.paths_in(x0, y0, x1, y1):
        pcx, pcy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        pw, ph = bb[2] - bb[0], bb[3] - bb[1]
        # skip the band's own rulings: single line spanning >=80% of band width/height
        if nprim == 1 and kinds == ("l",) and (pw >= 0.8 * W or ph >= 0.8 * H):
            continue
        for cell in cells:
            cb = cell["bbox"]
            if cb[0] - 1 <= pcx <= cb[2] + 1 and cb[1] - 1 <= pcy <= cb[3] + 1:
                # path must be mostly inside the cell (legend samples qualify)
                if bb[0] >= cb[0] - 2 and bb[2] <= cb[2] + 2 and bb[1] >= cb[1] - 2 and bb[3] <= cb[3] + 2:
                    cell["symbol_paths"] += 1
                break
    n_cells = len(cells)
    n_text = sum(1 for c in cells if c["text"])
    n_sym = sum(1 for c in cells if c["symbol_paths"] > 0 and not c["text"])
    n_sym_any = sum(1 for c in cells if c["symbol_paths"] > 0)
    n_content = sum(1 for c in cells if c["text"] or c["symbol_paths"] > 0)
    # title: the text row nearest above the band's top border
    title = ""
    above = [s for s in spans if s[0][3] <= y0 - 0.5 and s[0][1] >= y0 - 48
             and s[0][2] >= x0 - 8 and s[0][0] <= x1 + 40]
    if above:
        rows = []
        for s in sorted(above, key=lambda s: -(s[0][3])):
            cy = (s[0][1] + s[0][3]) / 2
            if rows and abs(cy - rows[-1][0]) <= 4:
                rows[-1][1].append(s)
            else:
                rows.append((cy, [s]))
        nearest = rows[0][1]
        nearest.sort(key=lambda s: s[0][0])
        title = " ".join(s[1] for s in nearest)
    # level continuation: at how many row levels does linework continue
    # horizontally beyond the band's left/right edge? (table borders stop at
    # the frame; duct branches / riser takeoffs run on)
    n_cont = 0
    for (ly, lx0, lx1) in b["levels"]:
        cont = False
        for (ry, rx0, rx1) in h_runs:
            if abs(ry - ly) <= 1.5:
                if rx0 < x0 - 12 and rx1 >= x0 - 2:
                    cont = True; break
                if rx1 > x1 + 12 and rx0 <= x1 + 2:
                    cont = True; break
        n_cont += cont
    level_continuation = round(n_cont / len(b["levels"]), 3) if b["levels"] else 0.0
    pw_, ph_ = page_rect[2], page_rect[3]
    zone_x = "左" if (x0 + x1) / 2 < pw_ / 3 else ("右" if (x0 + x1) / 2 > 2 * pw_ / 3 else "中央")
    zone_y = "上" if (y0 + y1) / 2 < ph_ / 3 else ("下" if (y0 + y1) / 2 > 2 * ph_ / 3 else "中")
    return {
        "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
        "w": round(W, 1), "h": round(H, 1),
        "n_rows": n_rows, "n_cols": n_cols,
        "col_border_coverage": col_cov,
        "h_level_coverage": h_cov,
        "pitch": {k: st.get(k) for k in ("mode", "mode_share", "near_mode_share", "median", "cv", "min", "max")},
        "pitch_gaps": st.get("gaps"),
        "n_cells": n_cells,
        "text_cell_rate": round(n_text / n_cells, 3) if n_cells else 0,
        "symbol_only_cell_rate": round(n_sym / n_cells, 3) if n_cells else 0,
        "symbol_any_cell_rate": round(n_sym_any / n_cells, 3) if n_cells else 0,
        "content_cell_rate": round(n_content / n_cells, 3) if n_cells else 0,
        "title_above": title,
        "level_continuation": level_continuation,
        "frame_overhang": frame_overhang(b, h_runs, v_runs),
        "pitch_ratio": None,   # filled by caller (needs page text height)
        "zone": zone_y + zone_x,
        "norm_center": [round((x0 + x1) / 2 / pw_, 3), round((y0 + y1) / 2 / ph_, 3)],
    }


