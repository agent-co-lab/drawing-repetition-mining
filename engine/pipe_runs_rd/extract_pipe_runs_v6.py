#!/usr/bin/env python3
"""R/D pipe-run tracing: glyph-seeded chain tracing with link walks, connection dots, continuity search, structural seed assembly and context rescue."""
import collections, json, math, os, pickle, sys
import numpy as np

sys.argv = [sys.argv[0]]  # mine.py parses sys.argv[1] as a float

BASE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(BASE)
sys.path.insert(0, os.path.join(LAB, "ground_truth_v2"))
sys.path.insert(0, os.path.join(LAB, "repetition_mining"))
sys.path.insert(0, os.path.join(LAB, "annotation_reading"))
sys.path.insert(0, BASE)
sys.path.insert(0, LAB)
from rulebuild import Param, RuleSetBuilder
import mine as M
import mine12
import mine19 as M19
import build_v2 as B
import read_annotations as RA
import glyph_classify as G
import extract_pipe_runs as E
import widthmap as WM


# walk parameters
STEP_TOL = 1.5          # endpoint-to-endpoint step tolerance
GRAD_TOL = math.radians(35.0)
SHARP_TOL = math.radians(55.0)
MAX_SHARP = 2
WALK_MAX_LEN = 120.0
WALK_MAX_TURN = math.radians(210.0)
SPUR_MAX_LEN = 90.0
SPUR_MAX_TURN = math.radians(170.0)
SPUR_MIN_LEN = 4.0
ATTACH_END_TOL = 4.0    # walk end -> chain end
T_TOL = 2.5             # walk end / root -> chain interior (as v1)
CLOSE_TOL = 2.0         # loop-back rejection radius
PIPE_WIDTHS = (1.08, 1.44)

# v4: connection dots + continuity search
DOT_MAX_DIAM = 12.5     # dot outline diameter ceiling (pt)
DOT_MICRO_LEN = 6.0     # segments longer than this are not dot material
DOT_ATTACH_TOL = 1.5    # chain passes within radius + this -> attached
EXT_GAP_MAX = 14.0      # continuity search: max gap to a continuation
EXT_GAP_MIN = 1.5       # (below this the normal step rule applies)
EXT_CONE = math.radians(25.0)    # gap direction vs walk direction
EXT_DIR_TOL = math.radians(30.0)  # continuation direction vs walk dir
EXT_MAX_JUMPS = 2

# ================= v5 named conditions (rule-builder preparation) ==========
# Each new v5 rule lives here as a named condition with an enabled flag and
# its parameters in one place, so a future rule builder can attach/detach it
# per drawing set. Condition implementations: cond_seed_assembly (A) and
# cond_context_rescue (B) below. F has no parameters (pure observation).
def _build_conditions():
    b = RuleSetBuilder()
    b.add('seed_assembly', enabled=True,
          what="A: structural seed -- a glyph flanked by continuing "
               "line material on BOTH sides (curves and appurtenance "
               "breaks included) seeds the whole connected assembly; "
               "the 40pt straight-run length rule no longer applies "
               "to these glyphs.",
          basis="user decision 2026-12-03 (proposal A adopted after "
                "the undetected-line census); parameters are working "
                "values aligned with the walk discipline.",
          params=[
        Param('on_tol', 2.2),
        Param('start_tol', 7.0),
        Param('join_tol', 2.5),
        Param('shell_tol', 0.6),
        Param('gap_min', 2.5),
        Param('gap_max', 14.0),
        Param('gap_cone_deg', 25.0),
        Param('gap_dir_tol_deg', 30.0),
        Param('grad_deg', 35.0),
        Param('sharp_deg', 55.0),
        Param('max_sharp', 2),
        Param('compete_deg', 8.0),
        Param('arm_max_len', 150.0),
        Param('radius_max', 130.0),
        Param('max_total_len', 600.0),
        Param('max_segs', 400),
        Param('min_extent', 12.0),
        Param('side_margin', 1.0),
        Param('loop_tol', 2.0),
        Param('loop_min_len', 8.0),
    ])
    b.add('context_rescue', enabled=True,
          what="B: context rescue -- a short unclaimed component is "
               "taken in when its context (what it touches) names "
               "exactly one system; length alone never decides, but "
               "absurd sizes are still refused.",
          basis="user decision 2026-12-03 (proposal B adopted); "
                "closed-loop parts are excluded by a bridge-edge "
                "test inside the implementation.",
          params=[
        Param('join_tol', 2.5),
        Param('touch_end_tol', 4.0),
        Param('touch_interior_tol', 2.5),
        Param('min_len', 4.0),
        Param('max_len', 90.0),
    ])
    rs = b.build()
    return rs, {name: {'enabled': rs.enabled(name),
                       'params': dict(rs.params(name))}
                for name in rs.names()}


RULESET, CONDITIONS = _build_conditions()


def seg_key(s):
    return E.seg_key(s)


def pt_grid(segs, cell):
    g = collections.defaultdict(list)
    for i, s in enumerate(segs):
        for (x, y) in ((s[0], s[1]), (s[2], s[3])):
            g[(int(x // cell), int(y // cell))].append(i)
    return g


# ---------------- per-segment stroke width / dash resolution ----------------

class SegmentProps:
    """Resolve (stroke width, dashed) for any segment by exact
    endpoint matching (tol 0.3pt, either orientation) against the
    page's flattened drawing paths. Width is a property of the
    source PDF path object: every flattened segment of one path
    shares the path's declared width and dash pattern. Fill-only
    paths declare no width (resolve -> None); a segment with no
    matching path resolves to "?". Measured on run link segments:
    unique-width resolution ~100% (1 ambiguous case in 1164)."""

    def __init__(self, doc, pno):
        self.entries = []  # (seg, width, dashed, kind)
        grid = collections.defaultdict(list)
        for pi, dr in enumerate(doc[pno - 1].get_drawings()):
            dashed = dr.get("dashes") not in (None, "[] 0")
            for seg, kind in WM.path_segments(dr):
                ei = len(self.entries)
                self.entries.append((seg, dr.get("width"), dashed, kind))
                for (x, y) in ((seg[0], seg[1]), (seg[2], seg[3])):
                    grid[(round(x * 2), round(y * 2))].append(ei)
        self.grid = grid

    def resolve(self, s, prefer_curve=False):
        cand = {}
        for (x, y) in ((s[0], s[1]), (s[2], s[3])):
            for ei in self.grid.get((round(x * 2), round(y * 2)), ()):
                g = self.entries[ei][0]
                if (abs(g[0] - s[0]) < 0.3 and abs(g[1] - s[1]) < 0.3
                        and abs(g[2] - s[2]) < 0.3 and abs(g[3] - s[3]) < 0.3) or \
                   (abs(g[0] - s[2]) < 0.3 and abs(g[1] - s[3]) < 0.3
                        and abs(g[2] - s[0]) < 0.3 and abs(g[3] - s[1]) < 0.3):
                    cand[ei] = self.entries[ei]
        if not cand:
            return ("?", False)
        ents = list(cand.values())
        widths = {e[1] for e in ents}
        if len(widths) > 1:
            if prefer_curve:
                sub = [e for e in ents if e[3] == "c"]
            else:
                sub = [e for e in ents if e[3] in ("l", "re")]
            if sub:
                ents = sub
                widths = {e[1] for e in ents}
        if len(widths) > 1:
            w = collections.Counter(e[1] for e in ents).most_common(1)[0][0]
        else:
            w = widths.pop()
        if w is None:
            return (None, False)
        dashed = any(e[2] for e in ents if e[1] == w)
        return (round(w, 2), dashed)


# ---------------- reinstatement of removed elbow chords ----------------

def reinstated_chords(doc, pno, surv_keys_counter, excl, surv_segs):
    """Chords of removed elbow curves, reinstated as walk material.

    Measured on p20: the elbows are OPEN bezier paths drawn at
    hairline width 0.12pt in black (the straight pipes are
    1.08pt), total path length >= ~30pt, with an endpoint lying
    on the surviving pipe network. The thousands of other removed
    curve paths are closed micro-circles (dots, rivets) or grey
    architecture. Criteria: path contains a curve, is not closed,
    stroke colour is black (not grey), total length >= 12pt, and
    at least one path endpoint is within 2.5pt of a surviving
    segment. Only segments absent from the survivors are added.
    """
    raw = mine12.extract_display(doc, pno)
    unit, meta = raw["unit"], raw["path_meta"]
    draws = doc[pno - 1].get_drawings()
    have = collections.Counter(surv_keys_counter)
    # grid over survivor segments for the endpoint-touch test
    SC = 16.0
    sgrid = collections.defaultdict(list)
    for i, s in enumerate(surv_segs):
        for gx in range(int(min(s[0], s[2]) // SC), int(max(s[0], s[2]) // SC) + 1):
            for gy in range(int(min(s[1], s[3]) // SC), int(max(s[1], s[3]) // SC) + 1):
                sgrid[(gx, gy)].append(i)

    def touches(x, y):
        for i in sgrid.get((int(x // SC), int(y // SC)), ()):
            d, _ = E.seg_dist(x, y, surv_segs[i])
            if d <= 2.5:
                return True
        return False

    by_path = collections.defaultdict(list)
    for s in unit:
        by_path[s[4]].append(tuple(s[:4]))
    out = []
    for pi, segs in by_path.items():
        m = meta[pi]
        if m["n_curves"] == 0 or m["closed"]:
            continue
        if draws[pi].get("dashes") not in (None, "[] 0"):
            continue  # v3: dashed paths are never reinstated (EPS1
            # underlay arcs met every v2 criterion; solid elbows are
            # unaffected — measured: real elbows are solid 1.08pt)
        c = draws[pi].get("color")
        if c is not None and min(c) >= 0.3:
            continue
        if sum(B.seg_len(s) for s in segs) < 12.0:
            continue
        ends = ((segs[0][0], segs[0][1]), (segs[-1][2], segs[-1][3]))
        if not any(touches(x, y) for (x, y) in ends):
            continue
        for s4 in segs:
            k = seg_key(s4)
            if have.get(k, 0) > 0:
                have[k] -= 1
                continue
            mx, my = (s4[0] + s4[2]) / 2, (s4[1] + s4[3]) / 2
            bad = False
            for kind, val in excl:
                if kind == "below_y" and my > val:
                    bad = True
                    break
                if kind == "rect" and val[0] <= mx <= val[2] and val[1] <= my <= val[3]:
                    bad = True
                    break
            if not bad:
                out.append(s4)
    return out


# ---------------- pool, blobs, attachments ----------------

class LinkSpace:
    """Pool segments + chain attachment queries for one page."""

    def __init__(self, universe, chains, seg2chain, geo, chords,
                 wmap=None, props=None):
        self.unit = universe
        self.chains = chains
        self.geo = geo
        kept = set(seg2chain)
        # pool: survivor segments not in kept chains, then chords
        self.pool = [s for i, s in enumerate(universe) if i not in kept]
        self.pool_is_chord = [False] * len(self.pool)
        for s in chords:
            self.pool.append(s)
            self.pool_is_chord.append(True)
        self.n_surv_pool = len(self.pool) - len(chords)
        # v3: per-segment stroke width / dash resolution
        self.seg_width = [None] * len(self.pool)
        self.seg_dashed = [False] * len(self.pool)
        if props is not None:
            for i, s in enumerate(self.pool):
                pc = self.pool_is_chord[i] or (
                    i < self.n_surv_pool and wmap is not None
                    and wmap.get(seg_key(s)) is None)
                w, d = props.resolve(s, prefer_curve=pc)
                self.seg_width[i] = w
                self.seg_dashed[i] = d
        self.blocked = self._compute_blocked(wmap, props)
        self._build_endpoint_index()
        self._build_chain_index()
        self._detect_blobs()
        self._register_dots()

    def _compute_blocked(self, wmap, props=None):
        """Pool segments a walk may not traverse:
        - v3: segments whose source path is dashed (clearance
          arcs, underlay linework — pipes are solid), fill-only
          segments (no stroke width: symbol glyph / arrowhead
          outlines) and unresolvable segments;
        - curve-derived segments forming pure cycles (pump, fan,
          tag and damper circles: closed outlines a walk could
          orbit or cross through).
        Reinstated chords are walkable unless dashed (v3
        reinstatement never produces dashed chords)."""
        blocked = set()
        if props is not None:
            for i in range(len(self.pool)):
                if self.seg_dashed[i] or self.seg_width[i] is None \
                        or self.seg_width[i] == "?":
                    blocked.add(i)
        if wmap is None:
            return blocked
        curve_idx = []
        for i in range(self.n_surv_pool):
            w = wmap.get(seg_key(self.pool[i]))
            if w is None:
                curve_idx.append(i)
        # pure-cycle test over curve-derived segments (exact
        # endpoints): every vertex of the component has degree 2
        by_pt = collections.defaultdict(list)
        for i in curve_idx:
            s = self.pool[i]
            by_pt[(round(s[0], 2), round(s[1], 2))].append(i)
            by_pt[(round(s[2], 2), round(s[3], 2))].append(i)
        parent = {i: i for i in curve_idx}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for idxs in by_pt.values():
            for j in idxs[1:]:
                ra, rb = find(idxs[0]), find(j)
                if ra != rb:
                    parent[ra] = rb
        comps = collections.defaultdict(list)
        for i in curve_idx:
            comps[find(i)].append(i)
        self.cycle_bboxes = []
        for mem in comps.values():
            if len(mem) < 6:
                continue
            deg = collections.Counter()
            for i in mem:
                s = self.pool[i]
                deg[(round(s[0], 2), round(s[1], 2))] += 1
                deg[(round(s[2], 2), round(s[3], 2))] += 1
            if all(v == 2 for v in deg.values()):
                blocked.update(mem)
                # v4: remember the outlines of larger cycles
                # (equipment outlines) for run-termination
                # classification; dot-sized cycles are junctions,
                # not equipment
                xs = [v for i in mem for v in (self.pool[i][0],
                                               self.pool[i][2])]
                ys = [v for i in mem for v in (self.pool[i][1],
                                               self.pool[i][3])]
                if max(max(xs) - min(xs), max(ys) - min(ys)) > DOT_MAX_DIAM:
                    self.cycle_bboxes.append((min(xs), min(ys),
                                              max(xs), max(ys)))
        return blocked

    def _build_endpoint_index(self):
        self.ep_grid = pt_grid(self.pool, 2.0)

    def pool_at(self, x, y, tol=STEP_TOL):
        out = set()
        cell = 2.0
        cx, cy = int(x // cell), int(y // cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for i in self.ep_grid.get((cx + dx, cy + dy), ()):
                    s = self.pool[i]
                    if min(math.hypot(s[0] - x, s[1] - y),
                           math.hypot(s[2] - x, s[3] - y)) <= tol:
                        out.add(i)
        return out

    def _build_chain_index(self):
        # chain segment grid for interior (T) attachment queries
        self.cgrid = collections.defaultdict(list)
        SC = 16.0
        self.SC = SC
        for ci, ch in enumerate(self.chains):
            for i in ch["members"]:
                s = self.unit[i]
                for gx in range(int(min(s[0], s[2]) // SC), int(max(s[0], s[2]) // SC) + 1):
                    for gy in range(int(min(s[1], s[3]) // SC), int(max(s[1], s[3]) // SC) + 1):
                        self.cgrid[(gx, gy)].append((ci, i))
        self.ends = []  # (x, y, chain_id, which)
        for ci, g in enumerate(self.geo):
            self.ends.append((g["lo"][0], g["lo"][1], ci, 0))
            self.ends.append((g["hi"][0], g["hi"][1], ci, 1))
        self.end_grid = collections.defaultdict(list)
        for ei, (x, y, ci, w) in enumerate(self.ends):
            self.end_grid[(int(x // 4.0), int(y // 4.0))].append(ei)

    def attach_at(self, x, y, exclude_chain=None, interior_tol=T_TOL):
        """Best chain attachment for a point: returns (chain_id,
        dist, kind) with kind in {'end','interior'} or None.
        Endpoint hits (<=1.5) beat interior hits beat far ends."""
        best = None
        cell = 4.0
        cx, cy = int(x // cell), int(y // cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ei in self.end_grid.get((cx + dx, cy + dy), ()):
                    ex, ey, ci, w = self.ends[ei]
                    if ci == exclude_chain:
                        continue
                    d = math.hypot(ex - x, ey - y)
                    if d <= ATTACH_END_TOL and (best is None or d < best[1]):
                        best = (ci, d, "end")
        if best is not None and best[1] <= STEP_TOL:
            return best
        # interior (T) hits
        SC = self.SC
        for (ci, i) in self.cgrid.get((int(x // SC), int(y // SC)), ()):
            if ci == exclude_chain:
                continue
            d, t = E.seg_dist(x, y, self.unit[i])
            if d <= interior_tol and 0.02 < t < 0.98 and \
                    (best is None or d < best[1]):
                best = (ci, d, "interior")
        return best

    def chain_dir_at_end(self, ci, which):
        g = self.geo[ci]
        if which == 0:
            return (-g["ux"], -g["uy"])
        return (g["ux"], g["uy"])

    def _detect_blobs(self):
        """Node dots: pure-cycle micro components of pool segments.
        Their segments are blocked from walking; centres attached
        to a chain become walk start/end points."""
        n = len(self.pool)
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        # connectivity by EXACT shared endpoints (flattened circle
        # chords share exact float endpoints); a tolerance-based
        # union drowns the dot in neighbouring micro-segments
        by_pt = collections.defaultdict(list)
        for i in range(n):
            s = self.pool[i]
            by_pt[(round(s[0], 2), round(s[1], 2))].append(i)
            by_pt[(round(s[2], 2), round(s[3], 2))].append(i)
        for idxs in by_pt.values():
            for j in idxs[1:]:
                union(idxs[0], j)
        comps = collections.defaultdict(list)
        for i in range(n):
            comps[find(i)].append(i)
        self.blob_segs = set()
        self.blobs = []  # (cx, cy, chain_id or None)
        self.blob_members = []  # parallel to blobs: pool seg indices
        for root, mem in comps.items():
            if len(mem) < 6:
                continue
            xs = [v for i in mem for v in (self.pool[i][0], self.pool[i][2])]
            ys = [v for i in mem for v in (self.pool[i][1], self.pool[i][3])]
            if max(xs) - min(xs) > 7.5 or max(ys) - min(ys) > 7.5:
                continue
            # pure cycle: every exact endpoint has degree 2
            deg = collections.Counter()
            for i in mem:
                s = self.pool[i]
                deg[(round(s[0], 2), round(s[1], 2))] += 1
                deg[(round(s[2], 2), round(s[3], 2))] += 1
            if any(v != 2 for v in deg.values()):
                continue
            cx = (min(xs) + max(xs)) / 2
            cy = (min(ys) + max(ys)) / 2
            att = self.attach_at(cx, cy)
            self.blob_segs.update(mem)
            self.blobs.append((cx, cy, att[0] if att else None))
            self.blob_members.append(list(mem))
        self.blob_grid = collections.defaultdict(list)
        for bi, (cx, cy, ci) in enumerate(self.blobs):
            self.blob_grid[(int(cx // 8.0), int(cy // 8.0))].append(bi)

    def blob_near(self, x, y, tol=3.2):
        cell = 8.0
        cx, cy = int(x // cell), int(y // cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for bi in self.blob_grid.get((cx + dx, cy + dy), ()):
                    bx, by, ci = self.blobs[bi]
                    if math.hypot(bx - x, by - y) <= tol:
                        return bi
        return None

    # ---------------- v4: connection dots as junctions ----------------

    def chains_near(self, x, y, tol):
        """All chains with a segment within tol of (x, y):
        list of (chain_id, dist), nearest first."""
        SC = self.SC
        best = {}
        cx, cy = int(x // SC), int(y // SC)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (ci, i) in self.cgrid.get((cx + dx, cy + dy), ()):
                    d, _t = E.seg_dist(x, y, self.unit[i])
                    if d <= tol and (ci not in best or d < best[ci]):
                        best[ci] = d
        return sorted(best.items(), key=lambda kv: kv[1])

    def dot_at_point(self, x, y):
        """Nearest registered dot whose rim the point has
        reached (centre distance <= radius + 1.5), as
        (dot, dist), or None."""
        cell = 8.0
        cx, cy = int(x // cell), int(y // cell)
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for bi in self.blob_grid.get((cx + dx, cy + dy), ()):
                    d = self.dots[bi]
                    dist = math.hypot(d["cx"] - x, d["cy"] - y)
                    if dist <= d["r"] + 1.5 and \
                            (best is None or dist < best[1]):
                        best = (d, dist)
        return best

    def segments_near(self, x, y, radius):
        """Pool segment indices with an endpoint within radius
        of (x, y) (endpoint grid scan over the needed cells)."""
        out = set()
        cell = 2.0
        gx0, gx1 = int((x - radius) // cell), int((x + radius) // cell)
        gy0, gy1 = int((y - radius) // cell), int((y + radius) // cell)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for i in self.ep_grid.get((gx, gy), ()):
                    s = self.pool[i]
                    if min(math.hypot(s[0] - x, s[1] - y),
                           math.hypot(s[2] - x, s[3] - y)) <= radius:
                        out.add(i)
        return out

    def _register_dots(self):
        """Register connection dots (●) as junctions.

        Pure-cycle blobs (found by _detect_blobs) are dots whose
        outline survived intact. Dots at line crossings usually
        fail that test: the crossing lines split the outline and
        its vertices no longer all have degree 2, and the
        diameter can reach ~12pt. The relaxed test therefore
        looks at components of MICRO segments only (<= 6pt;
        longer segments — pipe stubs ending at the dot edge —
        stay out of the component, so the outline is not merged
        with them) and accepts a component whose vertices lie on
        a common circle: radii from the centroid within a tight
        band and angular coverage >= 270 degrees. A quarter arc
        of an elbow fails the coverage test; a square marker
        fails the vertex/radius tests.

        A dot's segments join blob_segs (never walk material,
        never counted as pipe). Chains passing within
        radius + DOT_ATTACH_TOL of the centre are attached to
        the dot; dots with >= 2 attached chains create chain
        graph adjacency (self.dot_adj)."""
        self.dots = []  # {cx, cy, r, chains, pure}
        # pure blobs first
        for bi, (cx, cy, _ci) in enumerate(self.blobs):
            mem = self.blob_members[bi]
            r = max((max(math.hypot(self.pool[i][0] - cx,
                                    self.pool[i][1] - cy),
                         math.hypot(self.pool[i][2] - cx,
                                    self.pool[i][3] - cy))
                     for i in mem), default=0.0)
            chains = [ci for ci, _d in
                      self.chains_near(cx, cy, r + DOT_ATTACH_TOL)]
            self.dots.append({"cx": cx, "cy": cy, "r": r,
                              "chains": chains, "pure": True})
        # relaxed clusters over micro segments not already blobs
        micro = [i for i in range(len(self.pool))
                 if i not in self.blob_segs
                 and B.seg_len(self.pool[i]) <= DOT_MICRO_LEN]
        parent = {i: i for i in micro}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        by_pt = collections.defaultdict(list)
        for i in micro:
            s = self.pool[i]
            by_pt[(round(s[0], 2), round(s[1], 2))].append(i)
            by_pt[(round(s[2], 2), round(s[3], 2))].append(i)
        for idxs in by_pt.values():
            for j in idxs[1:]:
                ra, rb = find(idxs[0]), find(j)
                if ra != rb:
                    parent[ra] = rb
        comps = collections.defaultdict(list)
        for i in micro:
            comps[find(i)].append(i)
        n_relaxed = 0
        for mem in comps.values():
            if len(mem) < 4:
                continue
            verts = set()
            tot_len = 0.0
            for i in mem:
                s = self.pool[i]
                verts.add((round(s[0], 2), round(s[1], 2)))
                verts.add((round(s[2], 2), round(s[3], 2)))
                tot_len += B.seg_len(s)
            if len(verts) < 5:
                continue
            xs = [v[0] for v in verts]
            ys = [v[1] for v in verts]
            if max(xs) - min(xs) > DOT_MAX_DIAM + 1.0 or \
                    max(ys) - min(ys) > DOT_MAX_DIAM + 1.0:
                continue
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)
            radii = [math.hypot(vx - cx, vy - cy) for (vx, vy) in verts]
            mr = sum(radii) / len(radii)
            if mr < 1.2 or mr > DOT_MAX_DIAM / 2.0:
                continue
            if max(radii) > 1.45 * mr or min(radii) < 0.5 * mr:
                continue
            if tot_len < 2.6 * mr:
                continue
            bins = set()
            for (vx, vy) in verts:
                bins.add(int(math.degrees(
                    math.atan2(vy - cy, vx - cx)) % 360 // 30))
            if len(bins) < 9:  # >= 270 degrees of angular coverage
                continue
            chains = [ci for ci, _d in
                      self.chains_near(cx, cy, mr + DOT_ATTACH_TOL)]
            self.dots.append({"cx": cx, "cy": cy, "r": mr,
                              "chains": chains, "pure": False})
            self.blob_segs.update(mem)
            primary = chains[0] if chains else None
            self.blobs.append((cx, cy, primary))
            self.blob_members.append(list(mem))
            n_relaxed += 1
        self.n_dots_relaxed = n_relaxed
        # rebuild the blob grid (relaxed dots were appended)
        self.blob_grid = collections.defaultdict(list)
        for bi, (cx, cy, ci) in enumerate(self.blobs):
            self.blob_grid[(int(cx // 8.0), int(cy // 8.0))].append(bi)
        # dot-mediated chain adjacency
        self.dot_adj = collections.defaultdict(set)
        self.dot_pairs = []  # (dot_index, chain_a, chain_b)
        for di, d in enumerate(self.dots):
            chs = d["chains"]
            for a in chs:
                for b in chs:
                    if a != b:
                        self.dot_adj[a].add(b)
                        if a < b:
                            self.dot_pairs.append((di, a, b))


# ---------------- walks ----------------

class Walker:
    def __init__(self, space, spines=None, page_spine_set=None):
        self.sp = space
        self.claimed = set()
        # v3 width constraint: chain spine widths + the page's set
        self.spines = spines if spines is not None else {}
        self.page_spine_set = page_spine_set if page_spine_set is not None \
            else set()
        self.counters = collections.Counter()

    def _candidates(self, x, y, used):
        out = []
        for i in self.sp.pool_at(x, y):
            if i in used or i in self.claimed or i in self.sp.blob_segs \
                    or i in self.sp.blocked:
                continue
            out.append(i)
        return out

    def _dot_exits(self, d, dx, dy, used, cur_w, origin_chain):
        """Exits from a connection dot the walk has reached.
        Returns ("chain", ci) when the route continues onto an
        attached chain, ("seg", ang, i, far, vx, vy, extra) when
        it continues on pool material across the dot (extra =
        distance from the dot centre to the segment's near
        endpoint), or None when no exit should be taken
        (ambiguous junction, or nothing aligned). The dot's own
        segments are never exits (they are not pipe)."""
        sp = self.sp
        cx, cy, r = d["cx"], d["cy"], d["r"]
        exits = []  # (ang, kind, payload)
        for i in sp.segments_near(cx, cy, r + 1.5):
            if i in used or i in self.claimed or i in sp.blob_segs \
                    or i in sp.blocked:
                continue
            if cur_w is not None and sp.seg_width[i] != cur_w:
                continue
            s = sp.pool[i]
            d1 = math.hypot(s[0] - cx, s[1] - cy)
            d2 = math.hypot(s[2] - cx, s[3] - cy)
            if d1 <= d2:
                far = (s[2], s[3])
                vx, vy = s[2] - s[0], s[3] - s[1]
                extra = d1
            else:
                far = (s[0], s[1])
                vx, vy = s[0] - s[2], s[1] - s[3]
                extra = d2
            L = math.hypot(vx, vy)
            if L < 1e-9:
                continue
            vx, vy = vx / L, vy / L
            cosang = max(-1.0, min(1.0, vx * dx + vy * dy))
            exits.append((math.acos(cosang), "seg",
                          (i, far, vx, vy, extra)))
        for ci in d["chains"]:
            if ci == origin_chain:
                continue
            g = sp.geo[ci]
            axis = abs(g["ux"] * dx + g["uy"] * dy)
            exits.append((math.acos(max(-1.0, min(1.0, axis))),
                          "chain", ci))
        if not exits:
            return None
        exits.sort(key=lambda e: e[0])
        ang0, kind0, pay0 = exits[0]
        if ang0 <= GRAD_TOL:
            if len(exits) > 1 and exits[1][0] <= GRAD_TOL and \
                    exits[1][0] - ang0 < math.radians(8.0):
                return None  # ambiguous junction: do not choose
            if kind0 == "chain":
                return ("chain", pay0)
            i, far, vx, vy, extra = pay0
            return ("seg", ang0, i, far, vx, vy, extra)
        # no straight exit: at a junction the route may turn.
        # Turning onto an attached chain is a legitimate bridge
        # (the label logic decides). A pool exit is taken only
        # when it is the ONLY exit — a lone continuation, the
        # same discipline as the walk's sharp-turn rule (measured
        # need on p16, where small circles on a route have a
        # single vertical takeoff each).
        for _ang, kind, pay in exits:
            if kind == "chain":
                return ("chain", pay)
        if len(exits) == 1:
            i, far, vx, vy, extra = pay0
            return ("seg", ang0, i, far, vx, vy, extra)
        return None

    def _extension_candidates(self, x, y, dx, dy, used, cur_w):
        """Continuity search (v4): pool segments whose near
        endpoint lies across a gap on the walk's forward line —
        the same straight line, or the tangent extension at a
        bend (the walk's current direction IS the tangent at the
        last point). Same width class only; dot material, blocked
        and used segments are not continuations."""
        sp = self.sp
        out = []
        for i in sp.segments_near(x, y, EXT_GAP_MAX):
            if i in used or i in self.claimed or i in sp.blob_segs \
                    or i in sp.blocked:
                continue
            if cur_w is not None and sp.seg_width[i] != cur_w:
                continue
            s = sp.pool[i]
            d1 = math.hypot(s[0] - x, s[1] - y)
            d2 = math.hypot(s[2] - x, s[3] - y)
            if d1 <= d2:
                px, py, far = s[0], s[1], (s[2], s[3])
                vx, vy = s[2] - s[0], s[3] - s[1]
                gap = d1
            else:
                px, py, far = s[2], s[3], (s[0], s[1])
                vx, vy = s[0] - s[2], s[1] - s[3]
                gap = d2
            if gap < EXT_GAP_MIN or gap > EXT_GAP_MAX:
                continue
            gx, gy = px - x, py - y
            gl = math.hypot(gx, gy)
            if gl < 1e-9:
                continue
            cosg = max(-1.0, min(1.0, (gx * dx + gy * dy) / gl))
            if math.acos(cosg) > EXT_CONE:
                continue
            L = math.hypot(vx, vy)
            if L < 1e-9:
                continue
            vx, vy = vx / L, vy / L
            cosang = max(-1.0, min(1.0, vx * dx + vy * dy))
            ang = math.acos(cosang)
            if ang > EXT_DIR_TOL:
                continue
            out.append((ang, i, far, vx, vy, gap))
        return out

    def walk(self, sx, sy, dirx, diry, origin_chain):
        """Walk from (sx, sy) heading (dirx, diry). Returns
        (seg_indices, end, width, end_kind, end_xy) where end is
        ('chain', ci) / ('dead', None), end_kind is 'chain' /
        'dot' / 'air' / 'ambiguous' / 'rule_stop', and width is
        the walk's single stroke-width class (v3: a walk never
        crosses a width boundary — the first segment fixes the
        class, later candidates of a different class are not
        candidates); or None if the walk is rejected.

        v4 continuity rule: when no continuation exists at the
        current point (no candidates at all, or none in the
        walk's width class), the walk searches across a gap of
        up to EXT_GAP_MAX on its forward line / tangent extension
        before accepting the dead end (see
        _extension_candidates). Ambiguity (two straight
        candidates, or two gap continuations) still stops the
        walk — the search never overrides a real junction."""
        sp = self.sp
        segs = []
        used = set()
        pts = [(sx, sy)]
        x, y = sx, sy
        dx, dy = dirx, diry
        total = 0.0
        turn = 0.0
        sharps = 0
        cur_w = None
        jumps = 0
        first = True
        used_dots = set()
        hit0 = sp.dot_at_point(sx, sy)
        if hit0 is not None and hit0[1] <= hit0[0]["r"]:
            used_dots.add(id(hit0[0]))  # the walk starts inside it
        while True:
            # reached a chain? (interior hits must be near-exact
            # mid-walk: a curve passing within 2.5pt of a parallel
            # chain is not a junction — measured on p20, where the
            # riser lens curves were chopped into 1-11 segment
            # fragments by premature T attachments)
            if not first:
                att = sp.attach_at(x, y, interior_tol=1.2)
                if att is not None:
                    return segs, ("chain", att[0]), cur_w, "chain", (x, y)
            first = False
            cand = self._candidates(x, y, used)
            opts = []
            for i in cand:
                s = sp.pool[i]
                d1 = math.hypot(s[0] - x, s[1] - y)
                if d1 <= STEP_TOL:
                    far = (s[2], s[3])
                    vx, vy = s[2] - s[0], s[3] - s[1]
                else:
                    far = (s[0], s[1])
                    vx, vy = s[0] - s[2], s[1] - s[3]
                L = math.hypot(vx, vy)
                if L < 1e-9:
                    continue
                vx, vy = vx / L, vy / L
                cosang = max(-1.0, min(1.0, vx * dx + vy * dy))
                ang = math.acos(cosang)
                opts.append((ang, i, far, vx, vy))
            opts.sort(key=lambda o: o[0])
            want_ext = False
            if cur_w is not None:
                # v3: candidates of a different width class are not
                # candidates at all (a route never changes width
                # mid-walk; elbows share the straights' width, so
                # straight<->curve steps within the class are free)
                wopts = [o for o in opts if sp.seg_width[o[1]] == cur_w]
                if not wopts and opts:
                    want_ext = True
                opts = wopts
            if not opts:
                want_ext = True
            pick = None
            gap = 0.0
            if opts:
                ang0 = opts[0][0]
                if ang0 <= GRAD_TOL:
                    # ambiguous if a second candidate is nearly as
                    # straight
                    if len(opts) > 1 and opts[1][0] <= GRAD_TOL and \
                            opts[1][0] - ang0 < math.radians(8.0):
                        return segs, ("dead", None), cur_w, \
                            "ambiguous", (x, y)
                    pick = opts[0]
                elif ang0 <= SHARP_TOL and sharps < MAX_SHARP \
                        and len(opts) == 1:
                    pick = opts[0]
                    sharps += 1
                else:
                    return segs, ("dead", None), cur_w, \
                        "rule_stop", (x, y)
            if pick is None:
                # v4: if the walk stopped at a connection dot, the
                # route continues THROUGH the junction — take the
                # exit that best continues the walk's direction
                # (pool material on the far rim, or an attached
                # chain). The dot's own segments are never used.
                hit = sp.dot_at_point(x, y)
                dead_kind = "air"
                if hit is not None:
                    dead_kind = "dot"
                    d, ddist = hit
                    if id(d) not in used_dots:
                        used_dots.add(id(d))
                        res = self._dot_exits(d, dx, dy, used,
                                              cur_w, origin_chain)
                        if res is not None and res[0] == "chain":
                            return segs, ("chain", res[1]), cur_w, \
                                "dot", (x, y)
                        if res is not None:
                            _tag, ang_d, i_d, far_d, vx_d, vy_d, \
                                extra = res
                            pick = (ang_d, i_d, far_d, vx_d, vy_d)
                            gap = ddist + extra
                            pts.append((d["cx"], d["cy"]))
                            self.counters["dot_pass"] += 1
                if pick is None:
                    # no continuation here: continuity search
                    # across the gap before accepting the dead end
                    if not want_ext or jumps >= EXT_MAX_JUMPS:
                        return segs, ("dead", None), cur_w, \
                            dead_kind, (x, y)
                    self.counters["ext_search"] += 1
                    ext = self._extension_candidates(x, y, dx, dy,
                                                     used, cur_w)
                    if len(ext) > 1:
                        return segs, ("dead", None), cur_w, \
                            "ambiguous", (x, y)
                    if not ext:
                        return segs, ("dead", None), cur_w, \
                            dead_kind, (x, y)
                    ang_e, i_e, far_e, vx_e, vy_e, gap = ext[0]
                    pick = (ang_e, i_e, far_e, vx_e, vy_e)
                    jumps += 1
                    if turn <= math.radians(15.0):
                        self.counters["ext_jump_straight"] += 1
                    else:
                        self.counters["ext_jump_tangent"] += 1
            ang, i, far, vx, vy = pick
            if cur_w is None:
                cur_w = sp.seg_width[i]
            s = sp.pool[i]
            total += gap + B.seg_len(s)
            turn += ang
            if total > WALK_MAX_LEN or turn > WALK_MAX_TURN:
                self.counters["walk_reject_cap"] += 1  # F: observation only
                return None
            segs.append(i)
            used.add(i)
            x, y = far
            dx, dy = vx, vy
            # loop-back rejection
            for (px, py) in pts[:-1]:
                if math.hypot(px - x, py - y) <= CLOSE_TOL:
                    self.counters["walk_reject_loopback"] += 1  # F: obs.
                    return None
            pts.append((x, y))

    def run_all(self):
        """Compute all links. Returns (bridges, spurs):
        bridges: list of {a, b, segs} (chain ids; a == b allowed)
        spurs:   list of {a, segs} attached to chain a."""
        sp = self.sp
        bridges, spurs = [], []
        seen_bridge_keys = set()

        def accept_spur(segs, origin, w, end_kind=None, end_xy=None):
            # v3 width rule for spurs: the spur is its own route, so
            # its width may differ from the origin chain's spine —
            # but it must be one of the page's pipe-width classes
            # (a width that occurs as some chain spine on the page)
            if w not in self.page_spine_set:
                self.counters["spur_width_reject"] += 1
                return
            L = sum(B.seg_len(sp.pool[i]) for i in segs)
            if L < SPUR_MIN_LEN or L > SPUR_MAX_LEN:
                self.counters["spur_len_reject"] += 1  # F: observation only
                return
            if len(segs) < 2 and L < 10.0 and end_kind != "dot":
                self.counters["spur_single_reject"] += 1  # F: obs. only
                # single short segments are dropped (valve
                # diagonals) — UNLESS the walk ended at a
                # registered dot: a stub that terminates at a
                # junction / terminal fitting is a real pipe end
                # (measured on p16: the 9.84pt riser stubs to the
                # OEHP units end at their cap dots)
                return
            for i in segs:
                self.claimed.add(i)
            spurs.append({"a": origin, "segs": list(segs),
                          "end_kind": end_kind, "end_xy": end_xy})

        def accept(segs, end, origin, w, end_kind=None, end_xy=None):
            if not segs:
                return
            if end[0] == "chain":
                sa = self.spines[origin] if origin is not None \
                    and origin < len(self.spines) else None
                sb = self.spines[end[1]] if end[1] is not None \
                    and end[1] < len(self.spines) else None
                if w is not None and w == sa and w == sb:
                    key = (min(origin, end[1]), max(origin, end[1]),
                           frozenset(segs))
                    if key in seen_bridge_keys:
                        self.counters["bridge_duplicate"] += 1  # F: obs.
                        return
                    seen_bridge_keys.add(key)
                    for i in segs:
                        self.claimed.add(i)
                    bridges.append({"a": origin, "b": end[1],
                                    "segs": list(segs)})
                elif w is not None and w == sa:
                    # v3: the walk matches its origin chain's width
                    # but reaches a chain of a different width — the
                    # material belongs to the origin's route, not to
                    # a continuation into the other route: demote to
                    # a spur of the origin
                    self.counters["bridge_demoted_spur"] += 1
                    accept_spur(segs, origin, w, end_kind, end_xy)
                else:
                    self.counters["bridge_width_reject"] += 1
            else:
                accept_spur(segs, origin, w, end_kind, end_xy)

        # phase 1: chain ends (ends list is flat [lo, hi] per chain)
        for ei, (ex, ey, ci, which) in enumerate(sp.ends):
            dx, dy = sp.chain_dir_at_end(ci, which)
            r = self.walk(ex, ey, dx, dy, ci)
            if r is not None:
                accept(r[0], r[1], ci, r[2], r[3], r[4])
        # phase 2: node dots attached to chains
        for (cx, cy, ci) in sp.blobs:
            if ci is None:
                continue
            for i in sp.pool_at(cx, cy, tol=3.2):
                if i in self.claimed or i in sp.blob_segs or i in sp.blocked:
                    continue
                s = sp.pool[i]
                d1 = math.hypot(s[0] - cx, s[1] - cy)
                if d1 <= 3.2:
                    vx, vy = s[2] - s[0], s[3] - s[1]
                    sx, sy = s[0], s[1]
                else:
                    vx, vy = s[0] - s[2], s[1] - s[3]
                    sx, sy = s[2], s[3]
                L = math.hypot(vx, vy)
                if L < 1e-9:
                    continue
                r = self.walk(sx, sy, vx / L, vy / L, ci)
                if r is not None:
                    # the first segment is part of the walk start;
                    # walk() begins by looking for candidates AT the
                    # start point, which includes segment i itself
                    accept(r[0], r[1], ci, r[2], r[3], r[4])
        # phase 3: T-roots (pool segment endpoint on a chain interior)
        roots = []
        for i, s in enumerate(sp.pool):
            if i in sp.blob_segs or i in sp.blocked:
                continue
            for (px, py) in ((s[0], s[1]), (s[2], s[3])):
                att = sp.attach_at(px, py)
                if att is not None and att[2] == "interior":
                    roots.append((att[0], px, py, i))
        roots.sort(key=lambda r: (r[0], r[1], r[2]))
        seen_root = set()
        for (ci, px, py, i) in roots:
            if i in self.claimed or (ci, i) in seen_root:
                continue
            seen_root.add((ci, i))
            s = sp.pool[i]
            if math.hypot(s[0] - px, s[1] - py) <= math.hypot(s[2] - px, s[3] - py):
                vx, vy = s[2] - s[0], s[3] - s[1]
            else:
                vx, vy = s[0] - s[2], s[1] - s[3]
            L = math.hypot(vx, vy)
            if L < 1e-9:
                continue
            r = self.walk(px, py, vx / L, vy / L, ci)
            if r is not None:
                accept(r[0], r[1], ci, r[2], r[3], r[4])
        return bridges, spurs


# ---------------- v5 named conditions ----------------

def chain_geo(unit, members):
    """Geometry record for one chain (same computation as
    E.build_chain_graph): axis from the longest member, extreme
    points along it."""
    segs = [unit[i] for i in members]
    s0 = max(segs, key=lambda s: B.seg_len(s))
    th = math.atan2(s0[3] - s0[1], s0[2] - s0[0]) % math.pi
    ux, uy = math.cos(th), math.sin(th)
    pts = []
    for s in segs:
        for (x, y) in ((s[0], s[1]), (s[2], s[3])):
            pts.append((ux * x + uy * y, x, y))
    pts.sort()
    return {"ux": ux, "uy": uy,
            "lo": (pts[0][1], pts[0][2]), "hi": (pts[-1][1], pts[-1][2]),
            "tlo": pts[0][0], "thi": pts[-1][0]}


def _adj_new_chain(nci, chains, seg2chain, geo, adj, unit,
                   ends_all, sgrid_all):
    """Chain-graph adjacency for a newly injected chain, computed
    with exactly the three tests E.build_chain_graph uses
    (endpoint clusters within CLUSTER_R, T-touch within T_TOL,
    facing inline gaps within BR_MAX), restricted to pairs that
    involve the new chain. ends_all / sgrid_all are the shared
    structures over all chains (originals + injected so far);
    this call extends them with the new chain."""
    def connect(a, b):
        if a != b:
            adj[a].add(b)
            adj[b].add(a)

    g = geo[nci]
    new_ends = [(g["lo"][0], g["lo"][1], nci, 0),
                (g["hi"][0], g["hi"][1], nci, 1)]
    ends_all.extend(new_ends)
    new_ei = (len(ends_all) - 2, len(ends_all) - 1)
    # endpoint clusters (transitive closure over ends within
    # CLUSTER_R of a new end — the DSU clusters of build_chain_graph
    # restricted to clusters containing a new end)
    egrid = collections.defaultdict(list)
    for ei, (x, y, ci, w) in enumerate(ends_all):
        egrid[(int(x // E.CLUSTER_R), int(y // E.CLUSTER_R))].append(ei)
    seen_e = set(new_ei)
    stack = list(new_ei)
    cluster_chains = set()
    while stack:
        ei = stack.pop()
        x, y, ci, w = ends_all[ei]
        cluster_chains.add(ci)
        cx, cy = int(x // E.CLUSTER_R), int(y // E.CLUSTER_R)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ej in egrid.get((cx + dx, cy + dy), ()):
                    if ej in seen_e:
                        continue
                    if math.hypot(x - ends_all[ej][0],
                                  y - ends_all[ej][1]) <= E.CLUSTER_R:
                        seen_e.add(ej)
                        stack.append(ej)
    for cj in cluster_chains:
        connect(nci, cj)
    SC = 16.0
    # T-touch: new ends against all chain segments
    for (x, y, ci, w) in new_ends:
        for j in sgrid_all.get((int(x // SC), int(y // SC)), ()):
            cj = seg2chain[j]
            if cj == nci:
                continue
            dist, t = E.seg_dist(x, y, unit[j])
            if dist <= E.T_TOL and 0.02 < t < 0.98:
                connect(nci, cj)
    # T-touch: all ends against the new chain's segments
    new_sgrid = collections.defaultdict(list)
    for i in chains[nci]["members"]:
        s = unit[i]
        for gx in range(int(min(s[0], s[2]) // SC),
                        int(max(s[0], s[2]) // SC) + 1):
            for gy in range(int(min(s[1], s[3]) // SC),
                            int(max(s[1], s[3]) // SC) + 1):
                new_sgrid[(gx, gy)].append(i)
    for (x, y, ci, w) in ends_all:
        if ci == nci:
            continue
        for j in new_sgrid.get((int(x // SC), int(y // SC)), ()):
            dist, t = E.seg_dist(x, y, unit[j])
            if dist <= E.T_TOL and 0.02 < t < 0.98:
                connect(ci, nci)
    # facing inline gaps: new ends against all ends
    for (x, y, ci, w) in new_ends:
        ox, oy = (-g["ux"], -g["uy"]) if w == 0 else (g["ux"], g["uy"])
        for (x2, y2, cj, w2) in ends_all:
            if cj == nci:
                continue
            vx, vy = x2 - x, y2 - y
            gap = math.hypot(vx, vy)
            if gap <= E.CLUSTER_R or gap > E.BR_MAX:
                continue
            g2 = geo[cj]
            o2x, o2y = (-g2["ux"], -g2["uy"]) if w2 == 0 \
                else (g2["ux"], g2["uy"])
            if ox * o2x + oy * o2y < -0.998 and \
                    abs(vx * oy - vy * ox) <= 1.2 and vx * ox + vy * oy > 0:
                connect(nci, cj)
    # extend the shared segment grid with the new chain
    for i in chains[nci]["members"]:
        s = unit[i]
        for gx in range(int(min(s[0], s[2]) // SC),
                        int(max(s[0], s[2]) // SC) + 1):
            for gy in range(int(min(s[1], s[3]) // SC),
                            int(max(s[1], s[3]) // SC) + 1):
                sgrid_all[(gx, gy)].append(i)


def cond_seed_assembly(space, cand, P, ctx):
    """CONDITION seed_assembly (A): grow the line assembly around a
    non-band R/D glyph over eligible pool material and test whether
    the glyph is flanked by continuing line on BOTH sides.

    Growth discipline mirrors the walks (straightest continuation
    first, near-equal straight competitors stop the arm, a lone
    sharp turn is allowed, loop-back stops the arm) plus the
    appurtenance rule: an inline gap of up to gap_max across a
    facing continuation is bridged (a valve or fitting interrupts
    the drawn line, not the pipe). Growth stops at kept chains
    (attach_at) — the chain graph adjacency computed afterwards
    links the assembly to whatever it reached.

    Returns {"ok", "reason", "segs", "extent", "axis"}; on failure
    "reason" is the F reason code."""
    pool = space.pool
    eligible = ctx["eligible"]
    cx, cy = cand["cx"], cand["cy"]
    bb = cand["bbox"]
    starts = set()
    gx, gy = int(cx // 16), int(cy // 16)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for j in ctx["bbox_grid"].get((gx + dx, gy + dy), ()):
                if E.seg_dist(cx, cy, pool[j])[0] <= P["on_tol"]:
                    starts.add(j)
    for j in space.segments_near(cx, cy, P["start_tol"]):
        if j in eligible:
            starts.add(j)
    starts &= eligible
    if not starts:
        return {"ok": False, "reason": "no_material_near",
                "segs": set(), "extent": 0.0, "axis": None}
    j0 = min(starts, key=lambda j: (E.seg_dist(cx, cy, pool[j])[0],
                                    -B.seg_len(pool[j])))
    s0 = pool[j0]
    L0 = B.seg_len(s0)
    ux, uy = (s0[2] - s0[0]) / L0, (s0[3] - s0[1]) / L0
    corners = [(bb[0], bb[1]), (bb[0], bb[3]), (bb[2], bb[1]),
               (bb[2], bb[3])]
    gts = [ux * x + uy * y for (x, y) in corners]
    gu0, gu1 = min(gts), max(gts)
    used = set()
    pts_all = [(cx, cy)]  # glyph centre + finished arms' points
    grad = math.radians(P["grad_deg"])
    sharp = math.radians(P["sharp_deg"])
    compete = math.radians(P["compete_deg"])
    gap_cone = math.radians(P["gap_cone_deg"])
    gap_dir = math.radians(P["gap_dir_tol_deg"])
    for side in (1, -1):
        dx, dy = ux * side, uy * side
        x, y = cx, cy
        sharps = 0
        arm_len = 0.0
        # first step: a start segment whose far end lies ahead of
        # the glyph centre along this arm, roughly on the axis
        firsts = []
        for j in starts:
            s = pool[j]
            dgj = E.seg_dist(cx, cy, s)[0]
            if j in used and dgj > P["on_tol"]:
                continue  # re-use only for the glyph's own segment
            for (ex, ey, ox, oy) in ((s[2], s[3], s[0], s[1]),
                                     (s[0], s[1], s[2], s[3])):
                if (ex - cx) * dx + (ey - cy) * dy <= 0.8:
                    continue
                vx, vy = ex - ox, ey - oy
                Lj = math.hypot(vx, vy)
                if Lj < 1e-9:
                    continue
                vx, vy = vx / Lj, vy / Lj
                ang = math.acos(max(-1.0, min(1.0, vx * dx + vy * dy)))
                if ang <= grad:
                    firsts.append((ang, j, (ex, ey), vx, vy))
        if not firsts:
            continue
        firsts.sort(key=lambda o: o[0])
        _ang, j, far, vx, vy = firsts[0]
        if j not in used:
            used.add(j)
            arm_len += B.seg_len(pool[j])
        x, y = far
        dx, dy = vx, vy
        arm_pts = [(x, y, arm_len)]  # this arm's points + cum. length
        # growth loop
        while len(used) < P["max_segs"] and arm_len <= P["arm_max_len"]:
            if math.hypot(x - cx, y - cy) > P["radius_max"]:
                break
            if space.attach_at(x, y, interior_tol=1.2) is not None:
                break  # reached a kept chain; adjacency links them
            opts = []
            near_of = {}
            for j in space.pool_at(x, y, tol=P["join_tol"]):
                if j in used or j not in eligible:
                    continue
                s = pool[j]
                d1 = math.hypot(s[0] - x, s[1] - y)
                d2 = math.hypot(s[2] - x, s[3] - y)
                if d1 <= P["join_tol"] and d1 <= d2:
                    far2 = (s[2], s[3])
                    vx2, vy2 = s[2] - s[0], s[3] - s[1]
                    ndist = d1
                    near_of[j] = (s[0], s[1])
                elif d2 <= P["join_tol"]:
                    far2 = (s[0], s[1])
                    vx2, vy2 = s[0] - s[2], s[1] - s[3]
                    ndist = d2
                    near_of[j] = (s[2], s[3])
                else:
                    continue
                Lj = math.hypot(vx2, vy2)
                if Lj < 1e-9:
                    continue
                vx2, vy2 = vx2 / Lj, vy2 / Lj
                ang2 = math.acos(max(-1.0, min(1.0,
                                               vx2 * dx + vy2 * dy)))
                opts.append((ang2, j, far2, vx2, vy2, ndist))
            if opts:
                # nearest shell only: on a micro-chord arc, every
                # chord endpoint lies within join_tol of the arm
                # point; without the shell they fake an ambiguous
                # junction and stop the arm
                dmin = min(o[5] for o in opts)
                opts = [o for o in opts if o[5] <= dmin + P["shell_tol"]]
            opts.sort(key=lambda o: o[0])
            pick = None
            if opts:
                a0 = opts[0][0]
                if a0 <= grad:
                    # competition: a runner-up is a genuine fork
                    # only if it starts HERE (nearer to the current
                    # point than to the best candidate's far end).
                    # A runner-up starting where the best candidate
                    # ends is the next chord of the same curve —
                    # on a micro-chord arc every chord lies within
                    # compete_deg of the previous one, and treating
                    # them as forks would stop every arm at every
                    # elbow.
                    fork = False
                    for o in opts[1:]:
                        if o[0] > grad or o[0] - a0 >= compete:
                            continue
                        rn = near_of[o[1]]
                        if math.hypot(rn[0] - x, rn[1] - y) < \
                                math.hypot(rn[0] - opts[0][2][0],
                                           rn[1] - opts[0][2][1]):
                            fork = True
                            break
                    if fork:
                        break  # ambiguous junction: do not choose
                    pick = opts[0]
                elif a0 <= sharp and sharps < P["max_sharp"] \
                        and len(opts) == 1:
                    pick = opts[0]
                    sharps += 1
                else:
                    break
            if pick is None:
                # appurtenance break: one facing continuation
                # across an inline gap
                gaps = []
                for j in space.segments_near(x, y, P["gap_max"]):
                    if j in used or j not in eligible:
                        continue
                    s = pool[j]
                    for (nx, ny, fx, fy) in ((s[0], s[1], s[2], s[3]),
                                             (s[2], s[3], s[0], s[1])):
                        gap = math.hypot(nx - x, ny - y)
                        if gap <= P["gap_min"] or gap > P["gap_max"]:
                            continue
                        if math.acos(max(-1.0, min(1.0,
                                ((nx - x) * dx + (ny - y) * dy) / gap))) \
                                > gap_cone:
                            continue
                        vx2, vy2 = fx - nx, fy - ny
                        Lj = math.hypot(vx2, vy2)
                        if Lj < 1e-9:
                            continue
                        vx2, vy2 = vx2 / Lj, vy2 / Lj
                        ang2 = math.acos(max(-1.0, min(1.0,
                                                       vx2 * dx + vy2 * dy)))
                        if ang2 > gap_dir:
                            continue
                        gaps.append((ang2, j, (fx, fy), vx2, vy2, gap))
                if len(gaps) != 1:
                    break
                pick = gaps[0]
            _ang, j, far, vx, vy, gap = pick
            new_cum = arm_len + gap + B.seg_len(pool[j])
            # loop rejection: returning to the glyph / the other
            # arm, or to a point of this arm that is well behind
            # along the path (micro-chord neighbours are exempt —
            # they sit within loop_tol for several steps)
            if any(math.hypot(far[0] - px, far[1] - py) <= P["loop_tol"]
                   for (px, py) in pts_all):
                break
            if any(c0 <= new_cum - P["loop_min_len"]
                   and math.hypot(far[0] - px, far[1] - py) <= P["loop_tol"]
                   for (px, py, c0) in arm_pts):
                break
            used.add(j)
            arm_len = new_cum
            x, y = far
            dx, dy = vx, vy
            arm_pts.append((x, y, arm_len))
        pts_all.extend((px, py) for (px, py, _c) in arm_pts)
    if not used:
        return {"ok": False, "reason": "no_material_near",
                "segs": set(), "extent": 0.0, "axis": (ux, uy)}
    ts = []
    for j in used:
        s = pool[j]
        ts.append(ux * s[0] + uy * s[1])
        ts.append(ux * s[2] + uy * s[3])
    tmin, tmax = min(ts), max(ts)
    if tmin > gu0 - P["side_margin"] or tmax < gu1 + P["side_margin"]:
        return {"ok": False, "reason": "onesided_material",
                "segs": used, "extent": tmax - tmin, "axis": (ux, uy)}
    if tmax - tmin < P["min_extent"]:
        return {"ok": False, "reason": "assembly_extent_too_small",
                "segs": used, "extent": tmax - tmin, "axis": (ux, uy)}
    return {"ok": True, "reason": None, "segs": used,
            "extent": tmax - tmin, "axis": (ux, uy)}


def _cycle_segments(seg_list, pool):
    """Subset of seg_list (pool indices) whose segments lie on a
    closed loop. Builds the endpoint graph with the pipeline's
    usual vertex identity (endpoints rounded to 0.01 — a looser
    clustering would merge the distinct vertices of micro-chord
    curves, whose endpoints sit ~0.2pt apart, and hallucinate
    loops), collapses parallel edges (duplicated strokes of one
    line are one edge), and finds bridges with an iterative
    Tarjan DFS: non-bridge edges are exactly the cycle edges.
    Self-loops count as cycle edges."""
    # simple graph over collapsed parallel edges
    pair2segs = collections.defaultdict(list)
    for ei, j in enumerate(seg_list):
        s = pool[j]
        u = (round(s[0], 2), round(s[1], 2))
        v = (round(s[2], 2), round(s[3], 2))
        if u > v:
            u, v = v, u
        pair2segs[(u, v)].append(j)
    adj = collections.defaultdict(list)
    pair_list = list(pair2segs)
    for gi, (u, v) in enumerate(pair_list):
        adj[u].append((v, gi))
        adj[v].append((u, gi))
    disc, low = {}, {}
    bridges = set()
    timer = 0
    for root in list(adj):
        if root in disc:
            continue
        disc[root] = low[root] = timer
        timer += 1
        stack = [(root, -1, iter(adj[root]))]
        while stack:
            node, par, it = stack[-1]
            descended = False
            for (nb, gi) in it:
                if gi == par:
                    continue
                if nb not in disc:
                    disc[nb] = low[nb] = timer
                    timer += 1
                    stack.append((nb, gi, iter(adj[nb])))
                    descended = True
                    break
                if disc[nb] < disc[node]:
                    low[node] = min(low[node], disc[nb])
            if not descended:
                stack.pop()
                if stack:
                    pnode = stack[-1][0]
                    low[pnode] = min(low[pnode], low[node])
                    if low[node] > disc[pnode]:
                        bridges.add(par)
    out = set()
    for gi, (u, v) in enumerate(pair_list):
        if u == v or gi not in bridges:
            out.update(pair2segs[(u, v)])
    return out


def cond_context_rescue(space, unit, chains, geo, seg2chain, label,
                        contested, blocked_chains, bridges, link_label,
                        contested_link_set, spurs, spur_label, claimed,
                        page_spine_set, P):
    """CONDITION context_rescue (B): after all labels settle, take
    in connected components of still-unclaimed eligible pool
    segments whose CONTEXT names exactly one system: the component
    touches at least one labelled chain / bridge / spur, touches
    no contested or blocked object and no object of the other
    system, and is made of pipe-width material. Rescued components
    are appended to `spurs` (as spurs of a touched labelled chain)
    and to `spur_label`. Returns a Counter of per-component
    outcomes (F reason codes).

    Refinement (same principle as every earlier version: closed
    outlines are not pipe): segments lying on a closed loop are
    never rescued (equipment boxes and tag diamonds live there).
    Loop membership is tested on the component PLUS the walk-
    claimed link segments touching it — an outline whose last
    edge a walk already claimed is still an outline. The context
    decision is taken on the remaining (bridge-edge) part."""
    counts = collections.Counter()
    pool = space.pool
    free = {j for j in range(len(pool))
            if j not in space.blob_segs and j not in space.blocked
            and j not in claimed}
    # chain touch index over the CURRENT seg2chain (assemblies in)
    SC = 16.0
    sgrid = collections.defaultdict(list)
    for i, ci in seg2chain.items():
        s = unit[i]
        for gx in range(int(min(s[0], s[2]) // SC),
                        int(max(s[0], s[2]) // SC) + 1):
            for gy in range(int(min(s[1], s[3]) // SC),
                            int(max(s[1], s[3]) // SC) + 1):
                sgrid[(gx, gy)].append(i)
    ends = []
    for ci, g in enumerate(geo):
        ends.append((g["lo"][0], g["lo"][1], ci))
        ends.append((g["hi"][0], g["hi"][1], ci))
    cell = P["touch_end_tol"]
    egrid = collections.defaultdict(list)
    for ei, (x, y, ci) in enumerate(ends):
        egrid[(int(x // cell), int(y // cell))].append(ei)

    def chains_touched(x, y):
        out = set()
        cx, cy = int(x // cell), int(y // cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ei in egrid.get((cx + dx, cy + dy), ()):
                    ex, ey, ci = ends[ei]
                    if math.hypot(ex - x, ey - y) <= cell:
                        out.add(ci)
        for i in sgrid.get((int(x // SC), int(y // SC)), ()):
            d, t = E.seg_dist(x, y, unit[i])
            if d <= P["touch_interior_tol"] and 0.02 < t < 0.98:
                out.add(seg2chain[i])
        return out

    link_at = {}
    for li, br in enumerate(bridges):
        for j in br["segs"]:
            link_at[j] = ("bridge", li)
    for si2, spr in enumerate(spurs):
        for j in spr["segs"]:
            link_at[j] = ("spur", si2)

    seen = set()
    for j0 in sorted(free):
        if j0 in seen:
            continue
        comp = []
        stack = [j0]
        seen.add(j0)
        while stack:
            j = stack.pop()
            comp.append(j)
            s = pool[j]
            for (px, py) in ((s[0], s[1]), (s[2], s[3])):
                for k in space.pool_at(px, py, tol=P["join_tol"]):
                    if k in free and k not in seen:
                        seen.add(k)
                        stack.append(k)
        # closed-loop material is outline, not pipe: find the
        # component's cycle segments on the graph formed with the
        # touching walk-claimed link segments, and exclude them
        extra = set()
        for j in comp:
            s = pool[j]
            for (px, py) in ((s[0], s[1]), (s[2], s[3])):
                for lj in space.pool_at(px, py, tol=P["join_tol"]):
                    if lj in link_at:
                        extra.add(lj)
        cyc = _cycle_segments(comp + sorted(extra - set(comp)), pool)
        core = [j for j in comp if j in cyc]
        if core:
            counts["contains_cycle_core"] += 1
            counts["cycle_core_segs"] += len(core)
            comp = [j for j in comp if j not in cyc]
            if not comp:
                counts["cycle_only"] += 1
                continue
        total_len = sum(B.seg_len(pool[j]) for j in comp)
        systems = set()
        anchors = set()
        any_touch = False
        bad_touch = False
        for j in comp:
            s = pool[j]
            for (px, py) in ((s[0], s[1]), (s[2], s[3])):
                for ci in chains_touched(px, py):
                    any_touch = True
                    lab = label.get(ci)
                    if lab in ("R", "D"):
                        systems.add(lab)
                        anchors.add(ci)
                    elif lab == "X" or ci in contested \
                            or ci in blocked_chains:
                        bad_touch = True
                for lj in space.pool_at(px, py, tol=P["join_tol"]):
                    ref = link_at.get(lj)
                    if ref is None:
                        continue
                    any_touch = True
                    kind, idx = ref
                    if kind == "bridge":
                        if idx in link_label:
                            systems.add(link_label[idx])
                            br = bridges[idx]
                            for cc in (br["a"], br["b"]):
                                if label.get(cc) == link_label[idx]:
                                    anchors.add(cc)
                        elif idx in contested_link_set:
                            bad_touch = True
                    else:
                        if idx in spur_label:
                            systems.add(spur_label[idx])
                            anchors.add(spurs[idx]["a"])
        if bad_touch:
            counts["touch_contested"] += 1
        elif len(systems) > 1:
            counts["touch_conflict"] += 1
        elif not systems:
            counts["touch_unlabeled_only" if any_touch
                   else "isolated"] += 1
        elif not all(space.seg_width[j] in page_spine_set
                     for j in comp):
            counts["width_not_pipe_class"] += 1
        elif total_len < P["min_len"]:
            counts["too_short"] += 1
        elif total_len > P["max_len"]:
            counts["too_long"] += 1
        elif not anchors:
            counts["touch_unlabeled_only"] += 1
        else:
            spurs.append({"a": min(anchors), "segs": sorted(comp),
                          "end_kind": "context", "end_xy": None,
                          "context": True})
            spur_label[len(spurs) - 1] = next(iter(systems))
            claimed.update(comp)
            counts["rescued"] += 1
            counts["rescued_segs"] += len(comp)
    return counts


# ---------------- tracing v5 ----------------

def trace_v5(unit, seeds, chords, wmap=None, props=None, candidates=()):
    chains, seg2chain, geo, adj = E.build_chain_graph(unit)
    # v3: chain spine widths (dominant declared stroke width among
    # chain members) + the page's empirical pipe-width classes
    spines = []
    for ch in chains:
        cnt = collections.Counter()
        if props is not None:
            for i in ch["members"]:
                w, _d = props.resolve(unit[i])
                if isinstance(w, float):
                    cnt[w] += 1
        spines.append(cnt.most_common(1)[0][0] if cnt else None)
    page_spine_set = {w for w in spines if w is not None}
    # seed attachment (same rules as v1)
    surv_idx = {seg_key(s): i for i, s in enumerate(unit)}
    label = {}
    seed_chain = {}
    attach = collections.Counter()
    for si, sd in enumerate(seeds):
        band = sd["band"]
        votes = collections.Counter()
        for s in band["segs"]:
            sj = surv_idx.get(seg_key(s))
            if sj is not None and sj in seg2chain:
                votes[seg2chain[sj]] += 1
        placed = None
        if votes:
            placed = votes.most_common(1)[0][0]
            attach["band_direct"] += 1
        else:
            ux, uy = band["ux"], band["uy"]
            nx, ny = band["nx"], band["ny"]
            t_g = ux * sd["cx"] + uy * sd["cy"]
            best, bd = None, 1e9
            for ci, gg in enumerate(geo):
                if abs(gg["ux"] * ux + gg["uy"] * uy) < 0.9998:
                    continue
                doff = abs(nx * gg["lo"][0] + ny * gg["lo"][1] - band["off"])
                if doff <= 1.5 and gg["tlo"] - 12 <= t_g <= gg["thi"] + 12 \
                        and doff < bd:
                    bd, best = doff, ci
            if best is not None:
                placed = best
                attach["line_fallback"] += 1
        if placed is None:
            attach["unplaced"] += 1
            continue
        seed_chain[si] = placed
        if placed in label and label[placed] != sd["char"]:
            label[placed] = "X"
            attach["chain_conflict"] += 1
        else:
            label.setdefault(placed, sd["char"])
    # v1 labelling on the chain graph alone; these labels are
    # PINNED for v2 (measured need: free waves over the denser
    # bridge graph let single wrong bridges contest whole mains —
    # e.g. a 724pt R main froze on p20). Bridges may only extend
    # labels into unlabelled chains, never change or contest a
    # pinned one; a chain that sees both labels stays unlabelled
    # ("blocked") and a bridge whose endpoints end up with
    # different labels is frozen as a contested_link.
    # v6b3: pipe widths for the wave veto — the module's
    # measured pipe-width classes. The labs collection stays
    # UNGATED (v5 race order preserved); the width check is an
    # eligibility veto at final adoption only: a race winner
    # that fails it is left unlabelled instead of handing the
    # win to the other system (a chain seeing both systems is
    # contested, as in v5).
    # v6b4: page-adaptive wave widths -- a chain's spine
    # width passes when it is attested as a chain spine
    # anywhere on the page (as in a3), not just PIPE_WIDTHS or
    # equal to the source's width. The veto stays a veto (labs
    # ungated, v5 race order); only the width set changes.
    wave_pipe_widths = set(PIPE_WIDTHS) | {
        spines[ci] for ci in range(len(chains))
        if ci < len(spines) and spines[ci] is not None}
    print(f"v6b4 wave widths: {sorted(wave_pipe_widths)}",
          flush=True)

    def _wave_ok(ci, j):
        # a chain may adopt a label only when its own width is a
        # pipe width or equals the source chain's width
        # (width None never adopts)
        if spines[ci] is None:
            return False
        return spines[ci] in wave_pipe_widths or \
            spines[ci] == spines[j]

    contested = set()
    changed = True
    while changed:
        changed = False
        for ci in range(len(chains)):
            if ci in label or ci in contested:
                continue
            _nbs = {}
            for j in adj[ci]:
                if label.get(j) in ("R", "D"):
                    _nbs.setdefault(label[j], []).append(j)
            if len(_nbs) == 1:
                _lab = next(iter(_nbs))
                if any(_wave_ok(ci, j) for j in _nbs[_lab]):
                    label[ci] = _lab
                    changed = True
                # else: vetoed — leave unlabelled this pass
            elif len(_nbs) == 2:
                contested.add(ci)
                changed = True
    # links
    space = LinkSpace(unit, chains, seg2chain, geo, chords,
                      wmap=wmap, props=props)
    # ---- v5 F: chain-stage fragments (observation only) -------
    rej = collections.defaultdict(collections.Counter)
    M.GAP_TOL = E.CHAIN_GAP
    frags = [c for c in M.find_pipe_chains(unit)
             if c["length"] < E.MIN_LEN]
    rej["chain"]["fragment_below_chain_min"] = len(frags)
    rej["chain"]["fragment_below_chain_min_segs"] = \
        sum(len(c["members"]) for c in frags)
    # ---- v5 A: structural seed assemblies ---------------------
    cand_outcomes = {}
    assembly_seeds = []
    assembly_pool_segs = set()
    asm_glyph_count = collections.Counter()
    n_assemblies = 0
    if CONDITIONS["seed_assembly"]["enabled"] and candidates:
        P = CONDITIONS["seed_assembly"]["params"]
        pool_univ = [i for i in range(len(unit)) if i not in seg2chain]
        eligible = {j for j in range(space.n_surv_pool)
                    if j not in space.blob_segs
                    and j not in space.blocked}
        bbox_grid = collections.defaultdict(list)
        for j in eligible:
            s = space.pool[j]
            for gx in range(int(min(s[0], s[2]) // 16),
                            int(max(s[0], s[2]) // 16) + 1):
                for gy in range(int(min(s[1], s[3]) // 16),
                                int(max(s[1], s[3]) // 16) + 1):
                    bbox_grid[(gx, gy)].append(j)
        ctx = {"eligible": eligible, "bbox_grid": bbox_grid}
        grown = []
        for cand in candidates:
            res = cond_seed_assembly(space, cand, P, ctx)
            grown.append(res)
            if not res["ok"]:
                rej["seed"][res["reason"]] += 1
                cand_outcomes[len(grown) - 1] = ("failed", res["reason"])
        # merge assemblies that share material (several glyphs on
        # one line): union-find over candidate indices
        gparent = list(range(len(candidates)))

        def gfind(a):
            while gparent[a] != a:
                gparent[a] = gparent[gparent[a]]
                a = gparent[a]
            return a

        owner = {}
        for gi, res in enumerate(grown):
            if not res["ok"]:
                continue
            for j in res["segs"]:
                if j in owner:
                    ra, rb = gfind(gi), gfind(owner[j])
                    if ra != rb:
                        gparent[ra] = rb
                else:
                    owner[j] = gi
        groups = collections.defaultdict(list)
        for gi, res in enumerate(grown):
            if res["ok"]:
                groups[gfind(gi)].append(gi)
        # shared chain-graph structures for adjacency computation
        ends_all = []
        for ci, g in enumerate(geo):
            ends_all.append((g["lo"][0], g["lo"][1], ci, 0))
            ends_all.append((g["hi"][0], g["hi"][1], ci, 1))
        sgrid_all = collections.defaultdict(list)
        for i, ci in seg2chain.items():
            s = unit[i]
            for gx in range(int(min(s[0], s[2]) // 16),
                            int(max(s[0], s[2]) // 16) + 1):
                for gy in range(int(min(s[1], s[3]) // 16),
                                int(max(s[1], s[3]) // 16) + 1):
                    sgrid_all[(gx, gy)].append(i)
        for root in sorted(groups):
            gis = groups[root]
            segset = set()
            for gi in gis:
                segset |= grown[gi]["segs"]
            members = sorted(pool_univ[j] for j in segset)
            tot_len = sum(B.seg_len(unit[i]) for i in members)
            if tot_len > P["max_total_len"]:
                for gi in gis:
                    cand_outcomes[gi] = ("failed", "assembly_too_large")
                    rej["seed"]["assembly_too_large"] += 1
                continue
            nci = len(chains)
            chains.append({"members": members, "length": tot_len})
            for i in members:
                seg2chain[i] = nci
            geo.append(chain_geo(unit, members))
            cnt = collections.Counter()
            if props is not None:
                for i in members:
                    w, _d = props.resolve(unit[i])
                    if isinstance(w, float):
                        cnt[w] += 1
            spines.append(cnt.most_common(1)[0][0] if cnt else None)
            _adj_new_chain(nci, chains, seg2chain, geo, adj, unit,
                           ends_all, sgrid_all)
            # dot junction patch: dots touching the assembly join
            # the dot adjacency like any chain
            for di, d in enumerate(space.dots):
                hit = False
                for j in segset:
                    if E.seg_dist(d["cx"], d["cy"], space.pool[j])[0] \
                            <= d["r"] + DOT_ATTACH_TOL:
                        hit = True
                        break
                if not hit:
                    continue
                for cj in list(d["chains"]):
                    space.dot_adj[nci].add(cj)
                    space.dot_adj[cj].add(nci)
                    space.dot_pairs.append(
                        (di, min(cj, nci), max(cj, nci)))
                d["chains"].append(nci)
            assembly_pool_segs |= segset
            n_assemblies += 1
            chars = {candidates[gi]["char"] for gi in gis}
            for gi in gis:
                cand_outcomes[gi] = ("seeded", nci)
                asm_glyph_count[nci] += 1
                assembly_seeds.append({
                    "system": candidates[gi]["char"],
                    "x": round(candidates[gi]["cx"], 1),
                    "y": round(candidates[gi]["cy"], 1),
                    "via": "assembly",
                    "n_segs": len(segset),
                    "extent": round(grown[gi]["extent"], 1)})
                rej["seed"]["seeded_assembly"] += 1
            # the assembly's seed label is applied now — AFTER the
            # pinned v1 wave above, in the same phase as the dot
            # wave that follows, so v1 labels cannot be disturbed
            if len(chars) == 1:
                label[nci] = chars.pop()
            else:
                label[nci] = "X"
    # v4: dot wave — labels propagate across connection dots.
    # The v1 wave above ran on the original chain graph alone and
    # its labels stay pinned; this phase only labels chains that
    # are still unlabelled, using dot-mediated adjacency. A chain
    # that sees both systems (through dots) is frozen as
    # contested, with the mediating dot locations recorded.
    contested_via = {}
    dot_labelled = 0
    changed = True
    while changed:
        changed = False
        for ci in range(len(chains)):
            if ci in label or ci in contested:
                continue
            _labs = {}
            for j in adj[ci]:
                if label.get(j) in ("R", "D"):
                    _labs.setdefault(label[j], []).append(j)
            _dnbs = {}
            for j in space.dot_adj.get(ci, ()):
                if label.get(j) in ("R", "D"):
                    _dnbs.setdefault(label[j], []).append(j)
                    _labs.setdefault(label[j], []).append(j)
            if len(_labs) == 1:
                _lab = next(iter(_labs))
                if any(_wave_ok(ci, j) for j in _labs[_lab]):
                    label[ci] = _lab
                    if _dnbs:
                        dot_labelled += 1
                    changed = True
                # else: vetoed — leave unlabelled this pass
            elif len(_labs) == 2:
                contested.add(ci)
                via = []
                for di, a, b in space.dot_pairs:
                    if ci in (a, b):
                        other = b if a == ci else a
                        if label.get(other) in ("R", "D"):
                            d = space.dots[di]
                            via.append((round(d["cx"], 1),
                                        round(d["cy"], 1)))
                contested_via[ci] = via
                changed = True
    walker = Walker(space, spines=spines, page_spine_set=page_spine_set)
    # v5 A: assembly material belongs to its seed chain; walks
    # must not consume it
    walker.claimed |= assembly_pool_segs
    bridges, spurs = walker.run_all()
    bridges_at = collections.defaultdict(list)
    for li, br in enumerate(bridges):
        bridges_at[br["a"]].append(li)
        if br["b"] != br["a"]:
            bridges_at[br["b"]].append(li)
    blocked = set()
    changed = True
    while changed:
        changed = False
        for ci in range(len(chains)):
            if ci in label or ci in contested or ci in blocked:
                continue
            _labs = {}
            for j in adj[ci]:
                if label.get(j) in ("R", "D"):
                    _labs.setdefault(label[j], []).append(j)
            for j in space.dot_adj.get(ci, ()):
                if label.get(j) in ("R", "D"):
                    _labs.setdefault(label[j], []).append(j)
            for li in bridges_at.get(ci, ()):
                br = bridges[li]
                other = br["b"] if br["a"] == ci else br["a"]
                if label.get(other) in ("R", "D"):
                    _labs.setdefault(label[other], []).append(other)
            if len(_labs) == 1:
                _lab = next(iter(_labs))
                if any(_wave_ok(ci, j) for j in _labs[_lab]):
                    label[ci] = _lab
                    changed = True
                # else: vetoed — leave unlabelled this pass
            elif len(_labs) == 2:
                blocked.add(ci)
    # link labels
    link_label = {}
    contested_links = []
    for li, br in enumerate(bridges):
        la, lb = label.get(br["a"]), label.get(br["b"])
        if la in ("R", "D") and la == lb:
            link_label[li] = la
        elif la in ("R", "D") and lb in ("R", "D"):
            contested_links.append(li)
    spur_label = {}
    for si2, spr in enumerate(spurs):
        la = label.get(spr["a"])
        if la in ("R", "D"):
            spur_label[si2] = la
    # ---- v5 B: context rescue of short unclaimed fragments ----
    if CONDITIONS["context_rescue"]["enabled"]:
        rej["context"].update(cond_context_rescue(
            space, unit, chains, geo, seg2chain, label, contested,
            blocked, bridges, link_label, set(contested_links),
            spurs, spur_label, walker.claimed, page_spine_set,
            CONDITIONS["context_rescue"]["params"]))
    # runs: components over labelled chains + labelled bridges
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

    for ci in range(len(chains)):
        if label.get(ci) in ("R", "D"):
            find(ci)
    for a, bs in adj.items():
        for b in bs:
            if label.get(a) in ("R", "D") and label.get(a) == label.get(b):
                union(a, b)
    for a, bs in space.dot_adj.items():
        for b in bs:
            if label.get(a) in ("R", "D") and label.get(a) == label.get(b):
                union(a, b)
    for li, br in enumerate(bridges):
        if li in link_label:
            union(br["a"], br["b"])
    comps = collections.defaultdict(list)
    for ci in range(len(chains)):
        if label.get(ci) in ("R", "D"):
            comps[find(ci)].append(ci)
    bridge_by_chain = collections.defaultdict(list)
    for li, br in enumerate(bridges):
        if li in link_label:
            bridge_by_chain[br["a"]].append(li)
            if br["b"] != br["a"]:
                bridge_by_chain[br["b"]].append(li)
    spur_by_chain = collections.defaultdict(list)
    for si2, spr in enumerate(spurs):
        if si2 in spur_label:
            spur_by_chain[spr["a"]].append(si2)
    runs = []
    for root, members in comps.items():
        sysname = label[members[0]]
        seg_ids = set()
        for ci in members:
            seg_ids.update(chains[ci]["members"])
        link_seg_ids = set()
        seen_links = set()
        for ci in members:
            for li in bridge_by_chain.get(ci, ()):
                if li not in seen_links:
                    seen_links.add(li)
                    link_seg_ids.update(bridges[li]["segs"])
            for si2 in spur_by_chain.get(ci, ()):
                link_seg_ids.update(spurs[si2]["segs"])
        runs.append({"system": sysname, "chains": members,
                     "seg_ids": seg_ids, "link_seg_ids": link_seg_ids,
                     "n_seeds": 0})
    seeds_per_chain = collections.Counter(seed_chain.values())
    seeds_per_chain.update(asm_glyph_count)
    for rn in runs:
        rn["n_seeds"] = sum(seeds_per_chain[ci] for ci in rn["chains"])
    # v4: run terminations — how each run's ends stopped.
    # Terminal points are (a) the far ends of the run's labelled
    # spurs (recorded by the walks) and (b) member-chain ends
    # that touch nothing (no other chain, no dot, and no labelled
    # spur rooted there). Each point is classified geometrically:
    # at a dot / touching another chain / inside an equipment
    # outline zone / mid-air; a spur that stopped on ambiguity
    # keeps that kind.
    run_of_chain = {}
    for ri, rn in enumerate(runs):
        for ci in rn["chains"]:
            run_of_chain[ci] = ri

    def dot_at(x, y):
        """Nearest registered dot whose rim is within 2pt of the
        point, or None. (Brute force: dots per page are few
        hundred, terminal points fewer.)"""
        best = None
        for d in space.dots:
            dist = math.hypot(d["cx"] - x, d["cy"] - y)
            if dist <= d["r"] + 2.0 and (best is None or dist < best[0]):
                best = (dist, d)
        return best[1] if best else None

    loop_zones = RA.closed_loop_zones(unit)

    def classify_terminal(x, y, exclude_chain=None):
        if dot_at(x, y) is not None:
            return "dot"
        att = space.attach_at(x, y, exclude_chain=exclude_chain)
        if att is not None:
            return "chain_touch"
        if any(ci != exclude_chain
               for ci, _d in space.chains_near(x, y, 6.0)):
            return "chain_touch"
        for (x0, y0, x1, y1) in space.cycle_bboxes:
            if x0 - 2.0 <= x <= x1 + 2.0 and y0 - 2.0 <= y <= y1 + 2.0:
                return "equipment_outline"
        for (x0, y0, x1, y1) in loop_zones:
            if x0 - 1.0 <= x <= x1 + 1.0 and y0 - 1.0 <= y <= y1 + 1.0:
                return "equipment_outline"
        return "mid_air"

    term_totals = collections.Counter()
    for ri, rn in enumerate(runs):
        points = []
        member = set(rn["chains"])
        spur_roots = []
        for ci in rn["chains"]:
            for si2 in spur_by_chain.get(ci, ()):
                spr = spurs[si2]
                if spr["segs"]:
                    s0 = space.pool[spr["segs"][0]]
                    spur_roots.append((s0[0], s0[1]))
                    spur_roots.append((s0[2], s0[3]))
                exy = spr.get("end_xy")
                if exy is None:
                    continue
                if spr.get("end_kind") == "ambiguous":
                    kind = "ambiguous_stop"
                else:
                    kind = classify_terminal(exy[0], exy[1],
                                             exclude_chain=ci)
                points.append([round(exy[0], 1), round(exy[1], 1), kind])
        for ci in rn["chains"]:
            for which in (0, 1):
                g = geo[ci]
                px, py = g["lo"] if which == 0 else g["hi"]
                # graph-level continuation (chain graph, dot
                # adjacency, bridges — including the 14pt inline
                # gap the chain graph allows): if a connected
                # chain is geometrically at this end, the line
                # continues there
                graph_nbs = set(adj[ci]) | space.dot_adj.get(ci, set())
                for li in bridges_at.get(ci, ()):
                    br = bridges[li]
                    graph_nbs.add(br["b"] if br["a"] == ci else br["a"])
                near = {cj for cj, _d in space.chains_near(px, py, 14.0)}
                conn = (near & graph_nbs) - {ci}
                if any(c in member for c in conn):
                    continue  # continues inside the run
                if conn:
                    points.append([round(px, 1), round(py, 1),
                                   "chain_touch"])
                    continue
                att = space.attach_at(px, py, exclude_chain=ci)
                if att is not None and att[0] in member:
                    continue  # continues inside the run
                d = dot_at(px, py)
                if d is not None and \
                        any(c in member for c in d["chains"] if c != ci):
                    continue  # continues through a dot in the run
                if any(math.hypot(rx - px, ry - py) <= STEP_TOL
                       for (rx, ry) in spur_roots):
                    continue  # a spur of this run starts here
                kind = classify_terminal(px, py, exclude_chain=ci)
                points.append([round(px, 1), round(py, 1), kind])
        counts = collections.Counter(p[2] for p in points)
        term_totals.update(counts)
        rn["terminations"] = {"counts": dict(counts),
                              "points": points[:60]}
    # ---- v5 F: end-state accounting (observation only) --------
    rej["walk"].update(walker.counters)
    for ci in range(len(chains)):
        lab = label.get(ci)
        if lab in ("R", "D"):
            continue
        if ci in contested:
            rej["final_chains"]["contested"] += 1
        elif lab == "X":
            rej["final_chains"]["seed_conflict"] += 1
        elif ci in blocked:
            rej["final_chains"]["blocked_both_systems"] += 1
        else:
            rej["final_chains"]["no_label_path"] += 1
    seg_label = {}
    for li, lab in link_label.items():
        for j in bridges[li]["segs"]:
            seg_label[j] = lab
    for si2, lab in spur_label.items():
        for j in spurs[si2]["segs"]:
            seg_label[j] = lab
    for j in range(len(space.pool)):
        if j in space.blob_segs:
            rej["final_pool"]["dot_material"] += 1
        elif j in space.blocked:
            if space.seg_dashed[j]:
                rej["final_pool"]["blocked_dashed"] += 1
            elif space.seg_width[j] is None or space.seg_width[j] == "?":
                rej["final_pool"]["blocked_fill_or_unknown"] += 1
            else:
                rej["final_pool"]["blocked_cycle"] += 1
        elif j in assembly_pool_segs:
            rej["final_pool"]["assembly_seed_material"] += 1
        elif j in seg_label:
            rej["final_pool"]["claimed_labeled"] += 1
        elif j in walker.claimed:
            rej["final_pool"]["claimed_unlabeled"] += 1
        else:
            rej["final_pool"]["untouched_eligible"] += 1
    rejections = {sec: dict(cnt) for sec, cnt in rej.items()}
    stats = {"n_bridges": len(bridges), "n_spurs": len(spurs),
             "n_bridge_labelled": len(link_label),
             "n_spur_labelled": len(spur_label),
             "n_contested_links": len(contested_links),
             "n_blobs": len(space.blobs),
             "n_pool": len(space.pool),
             "n_pool_width_blocked": sum(
                 1 for i in range(len(space.pool))
                 if i in space.blocked and props is not None
                 and (space.seg_dashed[i] or space.seg_width[i] is None
                      or space.seg_width[i] == "?")),
             "walker_counters": dict(walker.counters),
             "page_spine_widths": sorted(page_spine_set),
             "n_dots": len(space.dots),
             "n_dots_pure": sum(1 for d in space.dots if d["pure"]),
             "n_dots_relaxed": space.n_dots_relaxed,
             "n_dots_attached": sum(1 for d in space.dots if d["chains"]),
             "n_dot_pairs": len(space.dot_pairs),
             "n_chains_labelled_via_dot": dot_labelled,
             "n_contested_via_dot": len(contested_via),
             "termination_totals": dict(term_totals),
             "n_assemblies": n_assemblies,
             "n_assembly_seeds": len(assembly_seeds),
             "rejections": rejections}
    return {"chains": chains, "label": label, "contested": contested,
            "runs": runs, "attach": attach, "seed_chain": seed_chain,
            "bridges": bridges, "spurs": spurs, "space": space,
            "contested_links": contested_links, "stats": stats,
            "spines": spines, "contested_via": contested_via,
            "cand_outcomes": cand_outcomes,
            "assembly_seeds": assembly_seeds,
            "rejections": rejections}


# ---------------- main ----------------



