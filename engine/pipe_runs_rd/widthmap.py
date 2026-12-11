#!/usr/bin/env python3
"""Per-segment stroke width/colour/dash map including curve chords."""
import collections, os, sys

BASE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(BASE)
sys.path.insert(0, os.path.join(LAB, "ground_truth_v2"))
sys.path.insert(0, BASE)
import build_v2 as B
from extract_pipe_runs import seg_key


def path_segments(dr):
    """Yield (seg4, kind) for one drawing path, flattening like
    build_v2.drawing_segments (bezier -> 16 chords)."""
    polylines = []
    for it in dr["items"]:
        kind = it[0]
        if kind == "l":
            polylines.append(([(it[1].x, it[1].y), (it[2].x, it[2].y)], "l"))
        elif kind == "c":
            polylines.append((B.bezier_points(it[1], it[2], it[3], it[4]), "c"))
        elif kind == "re":
            r = it[1]
            polylines.append(([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1),
                               (r.x0, r.y1), (r.x0, r.y0)], "re"))
        elif kind == "qu":
            q = it[1]
            polylines.append(([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y),
                               (q.lr.x, q.lr.y), (q.ll.x, q.ll.y),
                               (q.ul.x, q.ul.y)], "qu"))
    for pts, kind in polylines:
        for a, b in zip(pts[:-1], pts[1:]):
            if a != b:
                yield (a[0], a[1], b[0], b[1]), kind


def full_stroke_map(doc, pno):
    """seg_key -> list of {width, grey, dashes, path, kind}.
    Also returns the per-path table: path index -> {width, grey,
    dashes, kinds (Counter), n_curves, closed, length}."""
    smap = collections.defaultdict(list)
    paths = []
    for pi, dr in enumerate(doc[pno - 1].get_drawings()):
        c = dr.get("color")
        grey = c is not None and min(c) >= 0.3
        kinds = collections.Counter(it[0] for it in dr["items"])
        pls, n_prim, n_curves, closed, filled = B.drawing_segments(dr)
        length = sum(B.seg_len(s) for pl in pls
                     for s in zip(pl[:-1], pl[1:])
                     for s in [(s[0][0], s[0][1], s[1][0], s[1][1])])
        paths.append({"width": dr.get("width"), "grey": grey,
                      "dashes": dr.get("dashes"), "kinds": dict(kinds),
                      "n_curves": n_curves, "closed": closed,
                      "filled": filled, "length": length})
        for seg, kind in path_segments(dr):
            smap[seg_key(seg)].append(
                {"width": dr.get("width"), "grey": grey,
                 "dashes": dr.get("dashes"), "path": pi, "kind": kind})
    return smap, paths


def widths_of(entries):
    """Distinct declared widths among stroke-map entries (None =
    path had no stroke width recorded)."""
    return {e["width"] for e in entries}


def dominant_width(entries):
    """Most common non-None width among entries, else None."""
    cnt = collections.Counter(e["width"] for e in entries
                              if e["width"] is not None)
    return cnt.most_common(1)[0][0] if cnt else None
