#!/usr/bin/env python3
"""Duct-run detection: seeded double-line tracing on plans, single-line network tracing on system diagrams."""
import fitz, json, math, os, pickle, collections, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_ROOT = os.path.dirname(HERE)
WORK = os.path.join(HERE, "work")
sys.path.insert(0, ENGINE_ROOT)
from rulebuild import Param, ParamSet, RuleSetBuilder
SYSTEMS = ["EA", "OA", "RA", "SA", "SOA"]

# ---------------------------------------------------------------------
# Parameters (all numeric thresholds, grouped by rule; measured basis
# in RULES below and in work/premises / measure_*.py outputs).
# ---------------------------------------------------------------------
PARAMS = ParamSet([
    # exclude_table_segments: segments whose midpoint lies inside a
    # detected table region are not duct material.
    Param("table_pad_pt", 0.0, "provisional"),
    # piece_candidates_plan: stroke widths (pt) a plan duct piece may
    # have; dashed paths are never duct material.
    Param("plan_widths", [0.6, 1.08, 1.44], "measured",
          "reference classes; per-page classes come from the page "
          "histogram (page_width_min_share)"),
    Param("plan_min_piece_len_pt", 4.0, "provisional"),
    Param("filled_min_span_pt", 8.0, "measured"),
    # parallel_pair: two straight segments pair when parallel within
    # this angle, offset in this range, overlap >= this fraction of
    # the shorter segment. Piece pair needs votes >= pair_vote_frac
    # of the shorter piece's straight length, mutual best.
    Param("pair_angle_deg", 3.0, "measured"),
    Param("pair_offset_min_pt", 5.0, "measured",
          "pair spacings measured on p30: 8, 9, 16pt"),
    Param("pair_offset_max_pt", 45.0, "measured"),
    Param("pair_overlap_frac", 0.5, "provisional"),
    Param("pair_min_seg_pt", 6.0, "provisional"),
    Param("pair_vote_frac", 0.4, "provisional"),
    # connector_piece: an unpaired candidate piece becomes material
    # when it touches >= connector_min_touches material pieces and is
    # no larger than connector_max_diag_pt.
    Param("connector_max_diag_pt", 70.0, "provisional"),
    Param("connector_min_touches", 2, "provisional"),
    Param("touch_tol_pt", 2.0, "provisional"),
    # damper_passthrough: damper symbol pieces (small, many chords)
    # bridge the two material pieces they sit between.
    Param("damper_max_bbox_pt", 13.0, "measured",
          "damper bbox ~9pt measured on p30"),
    Param("damper_min_segs", 16, "measured",
          "damper ~64 chords measured on p30"),
    Param("damper_bridge_gap_pt", 14.0, "provisional"),
    # seed_in_band / seed_nearest_edge (plans)
    Param("seed_band_slack_pt", 2.0, "provisional"),
    Param("seed_span_slack_pt", 4.0, "provisional"),
    Param("seed_nearest_max_pt", 10.0, "provisional"),
    # diagram rules (p25)
    Param("diagram_widths", [1.08, 1.44], "measured"),
    Param("barrier_max_bbox_pt", 130.0, "provisional"),
    Param("barrier_max_aspect", 3.0, "provisional"),
    Param("graph_snap_pt", 1.5, "provisional"),
    Param("seed_on_line_max_pt", 6.0, "measured"),
    # seed_on_line, gap route: a label sitting in a break of the line
    # is up to ~13pt from the flanking segments' endpoints (measured
    # p25); it is identified by its perpendicular distance to the
    # line (<= perp) with the projection allowed to overshoot the
    # segment ends by <= gap.
    Param("seed_on_line_perp_pt", 3.5, "measured"),
    Param("seed_on_line_gap_pt", 20.0, "measured"),
    Param("label_gap_max_pt", 34.0, "measured",
          "label gap 20-30pt measured at p25 seeds"),
    Param("label_gap_offset_pt", 1.5, "provisional"),
    Param("inline_gap_max_pt", 14.0, "provisional"),
    Param("inline_gap_offset_pt", 1.5, "provisional"),
    # piece_candidates_plan, per-page width classes: a stroke width
    # class is a duct candidate on a plan page when it carries at
    # least this share of the page's stroke length (the page's
    # hairline class <= 0.15pt is always excluded). Basis: width
    # scales drift per page (p31: 1.14/0.54 instead of 1.08/0.6).
    Param("page_width_min_share", 0.015, "provisional"),
    # collinear_gap_bridge (plans): two material pieces whose end
    # segments are collinear and face each other across a gap of at
    # most this length are connected (crossing bands and dampers
    # interrupt the drawn edges, not the duct).
    Param("plan_gap_bridge_max_pt", 16.0, "measured",
          "crossing band interrupts both edges for ~12pt (p30)"),
    Param("plan_gap_bridge_offset_pt", 1.5, "provisional"),
    Param("plan_gap_bridge_angle_deg", 3.0, "provisional"),
    # slash groups (census only): '///' terminal marks. Parameters
    # live in measure_slashes.py; the run-end match radius is here.
    Param("slash_run_end_radius_pt", 15.0, "provisional"),
])

def _build_rules():
    b = RuleSetBuilder()
    b.add('exclude_table_segments', applies_to='all',
          what='Segments inside detected table regions are excluded (grille lists / equipment tables are not ducts).',
          basis='Table regions from the production table detection (86 regions over 19 pages, guard-verified).')
    b.add('piece_candidates_plan', applies_to='plan',
          what="A path (pid) is a duct-piece candidate if stroked, not dashed, with a width class that carries >= page_width_min_share of the page's stroke length (the page hairline class <=0.15pt excluded), or filled with span >= filled_min_span_pt.",
          basis="Measured on p30: duct pieces are 1.08 (main), 1.44, 0.6 (closed rect pieces) stroked paths and filled rect pieces; 0.12 architecture and dashed 1.44 equipment outlines are the confusers. Width scales drift per page (p31 measures 1.14/0.54 for the same classes), so classes are taken from each page's own histogram.")
    b.add('parallel_pair', applies_to='plan',
          what='Duct edges come in parallel pairs: two candidate pieces whose straight segments are parallel, offset 5-45pt, overlapping. Pairing is a greedy matching by vote (overlap length) descending, one partner each.',
          basis='Measured pair spacings on p30: 8, 9, 16pt for branch and main ducts; architecture bands sit at 2pt spacing (below the range) and width 0.12 (excluded earlier). Mutual-best pairing was measured to fail in banks of parallel ducts (a long edge steals the partner of its neighbour, leaving real edges unpaired); greedy matching by vote fixes the observed cases.')
    b.add('collinear_gap_bridge', applies_to='plan',
          what='Two material pieces whose end segments are collinear (angle <= plan_gap_bridge_angle_deg, offset <= plan_gap_bridge_offset_pt) and face each other across a gap <= plan_gap_bridge_max_pt are connected.',
          basis="Measured on p30 (LLL vertical duct): a crossing duct's band interrupts both edges for ~12pt; the continuation is the same duct (a crossing does not change the crossed duct's system), so the collinear continuation is bridged, never the sideways pieces.")
    b.add('slash_group_detection', applies_to='census',
          what='Groups of >=3 parallel diagonal strokes (length 5.5-11pt, angle 38-52 or 128-142 deg, width 0.5-0.7pt, chained at 2.0-6.5pt line offset) are recorded as terminal-mark candidates and cross-referenced with run open ends. They are NOT used to extend runs in v1.',
          basis="Measured (parent handoff + this run): '///' groups at duct ends by PA connections, ~8.1pt, ~45.6deg, width 0.6, spacing ~5.6pt; found on p25-28 (52 groups). Essentially absent as straight strokes on p29-32 (raw PDF check, p30: 7 strokes) - those pages' PA-end notation is unconfirmed. Meaning is not asserted from geometry alone.")
    b.add('material_by_pair', applies_to='plan',
          what='A candidate piece is duct material iff it has a parallel pair partner.',
          basis="Single unpaired lines on plans are leaders, architecture or symbols; duct runs are drawn as double-line outlines (user's premise, verified p30).")
    b.add('connector_piece', applies_to='plan',
          what='A small unpaired candidate piece touching >=2 material pieces is material (end caps, elbow bands).',
          basis='Caps and elbow pieces are perpendicular/curved, so they cannot pair; they connect paired edges.')
    b.add('damper_passthrough', applies_to='plan',
          what='A damper symbol (small many-chord piece) sitting between two material pieces bridges them: the duct continues through the damper.',
          basis='Dampers (⊘, ~64-chord circles, bbox ~9pt) sit ON ducts and interrupt both edges (measured p30).')
    b.add('seed_in_band', applies_to='plan',
          what="A code label whose centre lies between a paired piece's two edge lines, within the pair's span, assigns its system to that duct.",
          basis='Labels are drawn inside the duct band, breaking the edges (verified in seed spot-checks, 12/12 on p30).')
    b.add('seed_nearest_edge', applies_to='plan',
          what='Fallback: a label within seed_nearest_max_pt of a material piece assigns to it (flagged low-confidence).',
          basis='Labels beside narrow ducts can sit just outside the band; distance cap keeps table/list labels out.')
    b.add('propagate_with_conflict_freeze', applies_to='all',
          what='Systems propagate across connected material; a piece reached by two systems becomes contested (no system, blocks both) and is recorded, never silently merged.',
          basis='Same principle as the piping tracer (user rule).')
    b.add('diagram_material', applies_to='diagram',
          what='On the system diagram, duct lines are single strokes of width in diagram_widths, not dashed.',
          basis='Measured at p25 seeds: the labelled lines are 1.08 single-item strokes, split at label gaps.')
    b.add('equipment_barrier', applies_to='diagram',
          what='Closed, compact pieces (equipment boxes) are not duct material; diagram lines end at them.',
          basis='On p25 all systems meet at the AHU box; treating the box as material would merge every system.')
    b.add('seed_on_line', applies_to='diagram',
          what='A label seeds the network of the material segment it lies on: either within seed_on_line_max_pt of a segment, or in a break of the line - perpendicular distance to the line <= seed_on_line_perp_pt with the projection overshooting the segment ends by at most seed_on_line_gap_pt.',
          basis="Diagram labels sit in a gap of the line (—EA— form, verified in seed spot-checks, 9/9 on p25). Measured: the flanking segments' endpoints are ~7-13pt from the label centre, so a plain distance threshold missed 253/260 seeds on p25 in the first run; the perpendicular test keys on the label being ON the line, which parallel riser lines ~14pt apart cannot fake.")
    b.add('label_gap_bridge', applies_to='diagram',
          what='Two collinear facing material segments with a gap that contains a seed label are connected across the label.',
          basis='The label gap is 20-30pt (measured at p25 seeds: segments end/start around the label bbox).')
    b.add('inline_gap_bridge', applies_to='diagram',
          what='Two collinear facing material segments with a small gap (<= inline_gap_max_pt) and nothing between are connected (fittings/valves break the drawn line, not the duct).',
          basis="User's attachment principle (2026-12-03).")
    rs = b.build()
    return rs, [{'name': c.name, 'applies_to': c.applies_to,
                 'what': c.what, 'basis': c.basis}
                for c in rs.conditions()]


RULESET, RULES = _build_rules()


# ---------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------


def seg_len(s):
    return math.hypot(s["x2"] - s["x1"], s["y2"] - s["y1"])


def seg_ang(s):
    return math.degrees(math.atan2(s["y2"] - s["y1"], s["x2"] - s["x1"])) % 180


def in_table(s, tables, pad=0.0):
    mx, my = (s["x1"] + s["x2"]) / 2, (s["y1"] + s["y2"]) / 2
    return any(r[0] - pad <= mx <= r[2] + pad and
               r[1] - pad <= my <= r[3] + pad for r in tables)


def pt_seg_dist(px, py, s):
    vx, vy = s["x2"] - s["x1"], s["y2"] - s["y1"]
    L2 = vx * vx + vy * vy
    if L2 == 0:
        return math.hypot(px - s["x1"], py - s["y1"]), 0.0
    t = max(0.0, min(1.0, ((px - s["x1"]) * vx + (py - s["y1"]) * vy) / L2))
    return math.hypot(px - (s["x1"] + t * vx), py - (s["y1"] + t * vy)), t


class Grid:
    """Spatial hash of segments by midpoint cell."""
    def __init__(self, segs, cell=50.0):
        self.cell = cell
        self.map = collections.defaultdict(list)
        for i, s in enumerate(segs):
            mx, my = (s["x1"] + s["x2"]) / 2, (s["y1"] + s["y2"]) / 2
            self.map[(int(mx // cell), int(my // cell))].append(i)

    def near(self, x, y, r):
        c = self.cell
        out = []
        for gx in range(int((x - r) // c), int((x + r) // c) + 1):
            for gy in range(int((y - r) // c), int((y + r) // c) + 1):
                out.extend(self.map.get((gx, gy), []))
        return out


# ---------------------------------------------------------------------
# Plan pages: pieces, pairing, graph, seeds, propagation
# ---------------------------------------------------------------------
class Piece:
    __slots__ = ("pid", "segs", "length", "bbox", "width", "type",
                 "dashed", "closed", "span", "diag")

    def __init__(self, pid, segs):
        self.pid = pid
        self.segs = segs
        self.length = sum(seg_len(s) for s in segs)
        xs = [v for s in segs for v in (s["x1"], s["x2"])]
        ys = [v for s in segs for v in (s["y1"], s["y2"])]
        self.bbox = (min(xs), min(ys), max(xs), max(ys))
        s0 = segs[0]
        self.width, self.type = s0["width"], s0["type"]
        self.dashed, self.closed = s0["dashed"], s0["closed"]
        self.span = max(self.bbox[2] - self.bbox[0],
                        self.bbox[3] - self.bbox[1])
        self.diag = math.hypot(self.bbox[2] - self.bbox[0],
                               self.bbox[3] - self.bbox[1])


def build_pieces(segs):
    by_pid = collections.defaultdict(list)
    for s in segs:
        by_pid[s["pid"]].append(s)
    return {pid: Piece(pid, ss) for pid, ss in by_pid.items()}


def page_width_classes(segs):
    """Stroke-width classes carrying >= page_width_min_share of the
    page's stroke length, hairline class (<=0.15pt) excluded."""
    P = PARAMS
    by_w = collections.Counter()
    total = 0.0
    for s in segs:
        if s["width"] is None:
            continue
        L = seg_len(s)
        by_w[round(s["width"], 2)] += L
        total += L
    if total == 0:
        return set()
    return {w for w, L in by_w.items()
            if L / total >= P["page_width_min_share"] and w > 0.15}


def is_candidate_plan(p, width_classes=None):
    P = PARAMS
    if p.length < P["plan_min_piece_len_pt"]:
        return False
    if p.type in ("f", "fs") or p.width is None:
        return p.span >= P["filled_min_span_pt"] and not p.dashed
    if p.dashed:
        return False
    if width_classes is not None:
        return round(p.width, 2) in width_classes
    return any(abs(p.width - w) < 0.01 for w in P["plan_widths"])


def straight_segs(p, min_len):
    return [s for s in p.segs if seg_len(s) >= min_len]


def pair_pieces(pieces, cand):
    """parallel_pair: returns {pid: partner_pid} (mutual best votes)."""
    P = PARAMS
    # bucket straight segments by orientation family
    entries = []  # (pid, seg, ang)
    for pid in cand:
        for s in straight_segs(pieces[pid], P["pair_min_seg_pt"]):
            entries.append((pid, s, seg_ang(s)))
    grid = Grid([e[1] for e in entries], cell=60.0)
    votes = collections.defaultdict(float)  # (pidA, pidB) -> overlap
    for i, (pid, s, ang) in enumerate(entries):
        mx, my = (s["x1"] + s["x2"]) / 2, (s["y1"] + s["y2"]) / 2
        for j in grid.near(mx, my, P["pair_offset_max_pt"] + 30):
            if j == i:
                continue
            pid2, t, ang2 = entries[j]
            if pid2 == pid:
                continue
            da = abs(ang - ang2)
            da = min(da, 180 - da)
            if da > P["pair_angle_deg"]:
                continue
            # offset: perpendicular distance between the two lines
            d, _ = pt_seg_dist(t["x1"], t["y1"], s)
            d2, _ = pt_seg_dist(t["x2"], t["y2"], s)
            off = (d + d2) / 2
            if not (P["pair_offset_min_pt"] <= off <=
                    P["pair_offset_max_pt"]):
                continue
            # projected overlap along s
            vx, vy = s["x2"] - s["x1"], s["y2"] - s["y1"]
            L = math.hypot(vx, vy)
            ux, uy = vx / L, vy / L
            a1 = (t["x1"] - s["x1"]) * ux + (t["y1"] - s["y1"]) * uy
            a2 = (t["x2"] - s["x1"]) * ux + (t["y2"] - s["y1"]) * uy
            ov = min(L, max(a1, a2)) - max(0.0, min(a1, a2))
            if ov >= P["pair_overlap_frac"] * min(L, seg_len(t)):
                votes[(pid, pid2)] += ov
    # greedy matching by vote descending (one partner per piece);
    # votes were accumulated per direction, so combine directions
    unordered = collections.defaultdict(float)
    for (a, b), v in votes.items():
        unordered[(min(a, b), max(a, b))] += v
    straight_len = {}
    for pid in cand:
        straight_len[pid] = sum(
            seg_len(s) for s in
            straight_segs(pieces[pid], P["pair_min_seg_pt"]))
    ranked = []
    for (a, b), v in unordered.items():
        if v >= P["pair_vote_frac"] * min(straight_len[a],
                                          straight_len[b]):
            ranked.append((v, a, b))
    ranked.sort(reverse=True)
    pair = {}
    for v, a, b in ranked:
        if a in pair or b in pair:
            continue
        pair[a] = b
        pair[b] = a
    return pair


def piece_touches(pieces, target_pids, cand_pids, tol):
    """For each candidate piece, the set of target pieces it touches
    (endpoint-to-endpoint or endpoint-to-segment within tol)."""
    P = PARAMS
    seg_owner = {}
    all_segs = []
    for pid in target_pids:
        for s in pieces[pid].segs:
            seg_owner[len(all_segs)] = pid
            all_segs.append(s)
    grid = Grid(all_segs, cell=50.0)
    touches = {}
    for pid in cand_pids:
        hit = set()
        for s in pieces[pid].segs:
            for (px, py) in ((s["x1"], s["y1"]), (s["x2"], s["y2"])):
                for j in grid.near(px, py, tol + 25):
                    q = seg_owner[j]
                    if q == pid:
                        continue
                    d, _ = pt_seg_dist(px, py, all_segs[j])
                    if d <= tol:
                        hit.add(q)
        touches[pid] = hit
    return touches


def plan_pipeline(pno, segs, tables, seeds):
    P = PARAMS
    segs = [s for s in segs if not in_table(s, tables,
                                            P["table_pad_pt"])]
    pieces = build_pieces(segs)
    wclasses = page_width_classes(segs)
    cand = {pid for pid, p in pieces.items()
            if is_candidate_plan(p, wclasses)}
    pair = pair_pieces(pieces, cand)
    material = set(pair.keys())
    # connector_piece (two passes)
    for _ in range(2):
        rest = cand - material
        touches = piece_touches(pieces, material, rest,
                                P["touch_tol_pt"])
        added = {pid for pid, hit in touches.items()
                 if len(hit) >= P["connector_min_touches"] and
                 pieces[pid].diag <= P["connector_max_diag_pt"]}
        if not added:
            break
        material |= added
    # dampers: small many-segment pieces bridging material
    dampers = {pid for pid, p in pieces.items()
               if pid not in material and
               max(p.bbox[2] - p.bbox[0], p.bbox[3] - p.bbox[1]) <=
               P["damper_max_bbox_pt"] and len(p.segs) >=
               P["damper_min_segs"]}
    # graph over material pieces
    graph = collections.defaultdict(set)
    touches = piece_touches(pieces, material, material,
                            P["touch_tol_pt"])
    for pid, hit in touches.items():
        for q in hit:
            graph[pid].add(q)
            graph[q].add(pid)
    # collinear_gap_bridge: facing collinear endpoints across a gap
    gap_links = []
    ends = []  # (x, y, ux, uy, pid) outward unit vector at endpoint
    for pid in material:
        for s in pieces[pid].segs:
            L = seg_len(s)
            if L < 1e-6:
                continue
            ux, uy = (s["x2"] - s["x1"]) / L, (s["y2"] - s["y1"]) / L
            ends.append((s["x2"], s["y2"], ux, uy, pid))
            ends.append((s["x1"], s["y1"], -ux, -uy, pid))
    egrid = Grid([{"x1": e[0], "y1": e[1], "x2": e[0], "y2": e[1]}
                  for e in ends], cell=40.0)
    maxg = P["plan_gap_bridge_max_pt"]
    cos_lim = math.cos(math.radians(P["plan_gap_bridge_angle_deg"]))
    for i, (x, y, ux, uy, pid) in enumerate(ends):
        for j in egrid.near(x + ux * maxg / 2, y + uy * maxg / 2,
                            maxg):
            if j == i:
                continue
            x2, y2, ux2, uy2, pid2 = ends[j]
            if pid2 == pid:
                continue
            gx, gy = x2 - x, y2 - y
            g = math.hypot(gx, gy)
            if not (P["touch_tol_pt"] < g <= maxg):
                continue
            # the gap direction must match both outward rays
            if (gx * ux + gy * uy) / g < cos_lim:
                continue
            if (-gx * ux2 - gy * uy2) / g < cos_lim:
                continue
            # segments themselves collinear: outward rays parallel
            if abs(ux * ux2 + uy * uy2) < cos_lim:
                continue
            graph[pid].add(pid2)
            graph[pid2].add(pid)
            gap_links.append((pid, pid2))
    # damper bridges (opposite sides of the damper centre only)
    damper_links = []
    if dampers:
        dt = piece_touches(pieces, material, dampers,
                           P["touch_tol_pt"])
        for pid, hit in dt.items():
            if len(hit) < 2:
                continue
            dp = pieces[pid]
            cx = (dp.bbox[0] + dp.bbox[2]) / 2
            cy = (dp.bbox[1] + dp.bbox[3]) / 2

            def nearest_end(q):
                best = None
                for s in pieces[q].segs:
                    for (px, py) in ((s["x1"], s["y1"]),
                                     (s["x2"], s["y2"])):
                        d = math.hypot(px - cx, py - cy)
                        if best is None or d < best[0]:
                            best = (d, px - cx, py - cy)
                return best

            hit = list(hit)
            for a in hit:
                for b in hit:
                    if a >= b:
                        continue
                    _, ax, ay = nearest_end(a)
                    _, bx, by = nearest_end(b)
                    if ax * bx + ay * by < 0:  # opposite sides
                        graph[a].add(b)
                        graph[b].add(a)
                        damper_links.append((a, b, pid))
    # seed assignment
    assign = {}       # pid -> (system, how)
    seed_status = []
    mat_segs = []
    seg_owner = {}
    for pid in material:
        for s in pieces[pid].segs:
            seg_owner[len(mat_segs)] = pid
            mat_segs.append(s)
    grid = Grid(mat_segs, cell=60.0)
    pair_of = pair
    for sd in seeds:
        cx, cy = sd["center"]
        placed = None
        # seed_in_band: between the two edges of a paired piece
        for j in grid.near(cx, cy, P["pair_offset_max_pt"] + 10):
            pid = seg_owner[j]
            q = pair_of.get(pid)
            if q is None:
                continue
            s = mat_segs[j]
            d, t = pt_seg_dist(cx, cy, s)
            L = seg_len(s)
            if d <= P["pair_offset_max_pt"] and -P["seed_span_slack_pt"] \
                    <= t * L <= L + P["seed_span_slack_pt"]:
                # distance to partner's line
                qs = pieces[q].segs
                dq = min(pt_seg_dist(cx, cy, u)[0] for u in qs)
                if d + dq <= P["pair_offset_max_pt"] + \
                        P["seed_band_slack_pt"]:
                    placed = (pid, "band")
                    break
        if placed is None:
            # seed_nearest_edge fallback
            bestd, bestpid = 1e9, None
            for j in grid.near(cx, cy, P["seed_nearest_max_pt"] + 25):
                d, _ = pt_seg_dist(cx, cy, mat_segs[j])
                if d < bestd:
                    bestd, bestpid = d, seg_owner[j]
            if bestpid is not None and bestd <= P["seed_nearest_max_pt"]:
                placed = (bestpid, "nearest")
        if placed is None:
            # nearest material distance for the census
            bestd = 1e9
            for j in grid.near(cx, cy, 80):
                d, _ = pt_seg_dist(cx, cy, mat_segs[j])
                bestd = min(bestd, d)
            seed_status.append({**sd, "status": "unassigned",
                                "nearest_material_pt":
                                None if bestd == 1e9 else round(bestd, 1)})
        else:
            pid, how = placed
            targets = {pid} | ({pair_of[pid]} if pid in pair_of else set())
            for tp in targets:
                assign.setdefault(tp, set()).add(sd["code"])
            seed_status.append({**sd, "status": "assigned",
                                "how": how, "piece": pid})
    # propagation with conflict freeze
    label = {}
    contested = {}
    frontier = collections.defaultdict(set)
    for pid, systems in assign.items():
        frontier[pid] |= systems
    changed = True
    while changed:
        changed = False
        for pid, systems in list(frontier.items()):
            if pid in contested:
                continue
            if len(systems) > 1:
                contested[pid] = sorted(systems)
                label.pop(pid, None)
                changed = True
                continue
            sysname = next(iter(systems))
            if label.get(pid) != sysname:
                label[pid] = sysname
                changed = True
                for q in graph.get(pid, ()):  # neighbours inherit
                    if q not in contested and \
                            sysname not in frontier[q]:
                        frontier[q].add(sysname)
                        changed = True
    # runs: connected components of labelled pieces per system
    runs = []
    seen = set()
    for pid, sysname in label.items():
        if pid in seen:
            continue
        comp, stack = [], [pid]
        seen.add(pid)
        while stack:
            u = stack.pop()
            comp.append(u)
            for q in graph.get(u, ()):
                if q not in seen and label.get(q) == sysname:
                    seen.add(q)
                    stack.append(q)
        runs.append(make_run(sysname, comp, pieces,
                             [s for s in seed_status
                              if s.get("piece") in comp]))
    unlabeled = material - set(label) - set(contested)
    return {
        "pieces": pieces, "material": material, "label": label,
        "contested": contested, "runs": runs,
        "seed_status": seed_status, "unlabeled": unlabeled,
        "pair": pair, "dampers_used": len(damper_links),
        "gap_bridges": len(gap_links),
    }


def make_run(sysname, comp, pieces, seeds_in):
    segs = []
    for pid in comp:
        for s in pieces[pid].segs:
            segs.append([round(s["x1"], 1), round(s["y1"], 1),
                         round(s["x2"], 1), round(s["y2"], 1)])
    xs = [v for sg in segs for v in (sg[0], sg[2])]
    ys = [v for sg in segs for v in (sg[1], sg[3])]
    total_len = sum(sum(seg_len(s) for s in pieces[pid].segs)
                    for pid in comp)
    return {"system": sysname, "pieces": sorted(comp),
            "segs": segs, "n_segs": len(segs),
            "length_pt": round(total_len, 1),
            "bbox": [round(min(xs), 1), round(min(ys), 1),
                     round(max(xs), 1), round(max(ys), 1)],
            "n_seeds": len(seeds_in),
            "seed_codes": sorted({s["code"] for s in seeds_in})}


# ---------------------------------------------------------------------
# Diagram page (p25): single-line network
# ---------------------------------------------------------------------
def diagram_pipeline(pno, segs, tables, seeds):
    P = PARAMS
    segs = [s for s in segs if not in_table(s, tables,
                                            P["table_pad_pt"])]
    pieces = build_pieces(segs)
    barriers = set()
    material_pids = set()
    for pid, p in pieces.items():
        if p.type in ("f", "fs") or p.width is None or p.dashed:
            continue
        if not any(abs(p.width - w) < 0.01 for w in P["diagram_widths"]):
            continue
        w = p.bbox[2] - p.bbox[0]
        h = p.bbox[3] - p.bbox[1]
        if p.closed and max(w, h) <= P["barrier_max_bbox_pt"] and \
                (max(w, h) / max(1.0, min(w, h))) <= \
                P["barrier_max_aspect"]:
            barriers.add(pid)
            continue
        material_pids.add(pid)
    mat = [s for s in segs if s["pid"] in material_pids]
    # union-find over segment endpoints (snap) + T-touches
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    snap = P["graph_snap_pt"]

    def node(x, y):
        return (round(x / snap), round(y / snap))

    seg_nodes = []
    pt_owner = collections.defaultdict(list)
    for i, s in enumerate(mat):
        a, b = node(s["x1"], s["y1"]), node(s["x2"], s["y2"])
        seg_nodes.append((a, b))
        union(a, b)
        pt_owner[a].append(i)
        pt_owner[b].append(i)
    grid = Grid(mat, cell=50.0)
    # T-touches: endpoint within snap of another segment
    for i, s in enumerate(mat):
        for (px, py, nd) in ((s["x1"], s["y1"], seg_nodes[i][0]),
                             (s["x2"], s["y2"], seg_nodes[i][1])):
            for j in grid.near(px, py, snap + 25):
                if j == i:
                    continue
                d, t = pt_seg_dist(px, py, mat[j])
                if d <= snap and 0.02 < t < 0.98:
                    union(nd, seg_nodes[j][0])
    # gap bridges (label gaps and inline gaps)
    def try_bridge(max_gap, need_seed):
        bridged = 0
        for i, s in enumerate(mat):
            for (ex, ey, other) in ((s["x2"], s["y2"], (s["x1"], s["y1"])),
                                    (s["x1"], s["y1"], (s["x2"], s["y2"]))):
                vx, vy = ex - other[0], ey - other[1]
                L = math.hypot(vx, vy)
                if L < 1e-6:
                    continue
                ux, uy = vx / L, vy / L
                for j in grid.near(ex + ux * max_gap / 2,
                                   ey + uy * max_gap / 2, max_gap):
                    if j == i:
                        continue
                    t = mat[j]
                    for (fx, fy, fother) in (
                            (t["x1"], t["y1"], (t["x2"], t["y2"])),
                            (t["x2"], t["y2"], (t["x1"], t["y1"]))):
                        gx, gy = fx - ex, fy - ey
                        along = gx * ux + gy * uy
                        perp = abs(gx * uy - gy * ux)
                        if not (snap < along <= max_gap) or \
                                perp > P["inline_gap_offset_pt"]:
                            continue
                        # t must extend away from the gap
                        ox, oy = fother[0] - fx, fother[1] - fy
                        if ox * ux + oy * uy <= 0:
                            continue
                        if need_seed:
                            mx, my = (ex + fx) / 2, (ey + fy) / 2
                            ok = any(abs(sd["center"][0] - mx) <=
                                     along / 2 + 6 and
                                     abs(sd["center"][1] - my) <=
                                     along / 2 + 6 and
                                     math.hypot(sd["center"][0] - mx,
                                                sd["center"][1] - my) <=
                                     along / 2 + 8
                                     for sd in seeds)
                            if not ok:
                                continue
                        a = seg_nodes[i][0] if (ex, ey) == \
                            (s["x1"], s["y1"]) else seg_nodes[i][1]
                        b = seg_nodes[j][0] if (fx, fy) == \
                            (t["x1"], t["y1"]) else seg_nodes[j][1]
                        if find(a) != find(b):
                            union(a, b)
                            bridged += 1
        return bridged

    n_label_bridges = try_bridge(P["label_gap_max_pt"], True)
    n_inline_bridges = try_bridge(P["inline_gap_max_pt"], False)
    # components
    comp_of_seg = [find(seg_nodes[i][0]) for i in range(len(mat))]
    comps = collections.defaultdict(list)
    for i, c in enumerate(comp_of_seg):
        comps[c].append(i)
    # seed assignment
    comp_systems = collections.defaultdict(set)
    seed_status = []
    for sd in seeds:
        cx, cy = sd["center"]
        bestd, besti = 1e9, None
        bestkey, bestj = None, None
        for j in grid.near(cx, cy, P["seed_on_line_gap_pt"] + 25):
            s = mat[j]
            d, t = pt_seg_dist(cx, cy, s)
            if d < bestd:
                bestd, besti = d, j
            # gap route: perpendicular distance to the segment's line
            L = seg_len(s)
            if L < 1e-6:
                continue
            ux, uy = (s["x2"] - s["x1"]) / L, (s["y2"] - s["y1"]) / L
            along = (cx - s["x1"]) * ux + (cy - s["y1"]) * uy
            perp = abs((cx - s["x1"]) * uy - (cy - s["y1"]) * ux)
            if perp <= P["seed_on_line_perp_pt"] and \
                    -P["seed_on_line_gap_pt"] <= along <= \
                    L + P["seed_on_line_gap_pt"]:
                key = (perp, d)
                if bestkey is None or key < bestkey:
                    bestkey, bestj = key, j
        if besti is not None and bestd <= P["seed_on_line_max_pt"]:
            comp_systems[comp_of_seg[besti]].add(sd["code"])
            seed_status.append({**sd, "status": "assigned",
                                "how": "on_line"})
        elif bestj is not None:
            comp_systems[comp_of_seg[bestj]].add(sd["code"])
            seed_status.append({**sd, "status": "assigned",
                                "how": "on_line_gap"})
        else:
            seed_status.append({**sd, "status": "unassigned",
                                "nearest_material_pt":
                                None if bestd == 1e9 else
                                round(bestd, 1)})
    runs, contested, unlabeled = [], [], []
    for c, idxs in comps.items():
        systems = comp_systems.get(c, set())
        csegs = [mat[i] for i in idxs]
        total = sum(seg_len(s) for s in csegs)
        xs = [v for s in csegs for v in (s["x1"], s["x2"])]
        ys = [v for s in csegs for v in (s["y1"], s["y2"])]
        bbox = [round(min(xs), 1), round(min(ys), 1),
                round(max(xs), 1), round(max(ys), 1)]
        if len(systems) > 1:
            contested.append({"systems": sorted(systems),
                              "n_segs": len(csegs),
                              "length_pt": round(total, 1), "bbox": bbox})
        elif len(systems) == 1:
            runs.append({
                "system": next(iter(systems)),
                "pieces": sorted({s["pid"] for s in csegs}),
                "segs": [[round(s["x1"], 1), round(s["y1"], 1),
                          round(s["x2"], 1), round(s["y2"], 1)]
                         for s in csegs],
                "n_segs": len(csegs), "length_pt": round(total, 1),
                "bbox": bbox,
                "n_seeds": sum(1 for sd in seed_status
                               if sd["status"] == "assigned" and
                               sd["code"] == next(iter(systems))),
                "seed_codes": sorted(systems)})
        else:
            unlabeled.append({"n_segs": len(csegs),
                              "length_pt": round(total, 1),
                              "bbox": bbox})
    return {"runs": runs, "contested": contested,
            "unlabeled": unlabeled, "seed_status": seed_status,
            "bridges": {"label": n_label_bridges,
                        "inline": n_inline_bridges},
            "barriers": len(barriers)}


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------


