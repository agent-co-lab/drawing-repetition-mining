#!/usr/bin/env python3
"""Unitization: pipe-layer separation, component/core pools, attachment assignment, per-page occurrence extraction."""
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
sys.path.insert(0, HERE)
import build_v2 as B
_argv = sys.argv
sys.argv = [sys.argv[0]]           # keep mine.py's PIPE_MIN_LEN at default
import mine as M
import mine12 as M12
sys.argv = _argv
canonical_repr = M.canonical_repr

sys.path.insert(0, ENGINE_ROOT)
from rulebuild import Param, ParamSet, RuleSetBuilder

# Parameter registry (builder form, docs/REFACTOR_PLAN.md): the
# unitization / attachment / on-pipe thresholds of this module in
# one place, with their basis. The constants below (and ATT_* /
# TOUCH_TOL / GROUP_TOL further down) are derived from it; values
# are unchanged. (pipe_min_len is gone: the pipe layer is decided
# by the pipe_layer_membership condition in PIPE_RULESET below.)
PARAMS = ParamSet([
    Param("round_q", 0.01, "provisional",
          "canonical hash rounding grid"),
    Param("cover_ovl", 0.6, "provisional",
          "overlap coefficient for stage-2 candidate coverage"),
    Param("att_margin_frac", 0.01, "measured",
          "attachment containment margin, as a fraction of the "
          "host's long side (threshold audit 2026-12-03: was an "
          "absolute 0.5pt; at 1% the assignment changes in 19 of "
          "3,473 cases)"),
    Param("att_area_max", 0.5, "provisional",
          "inner bbox area <= this fraction of host bbox area"),
    Param("touch_tol", 2.0, "provisional",
          "on-pipe candidate must come this close to the pipe layer"),
    Param("group_tol", 3.0, "provisional",
          "on-pipe candidates this close belong to one core"),
])

ROUND_Q = PARAMS["round_q"]
COVER_OVL = PARAMS["cover_ovl"]

# Rule registry (builder form): the pipe-layer membership condition.
# Until 2026-12-04 the layer was gated on the chain's own covered
# length (PIPE_MIN_LEN = 150pt). The user decided that length is the
# wrong evidence -- it judges the piece in isolation -- and ordered
# the gate removed: membership is now judged by CONNECTION (is the
# chain part of a network?), the same replacement pattern as the
# pipe tracer's condition A (seed rule changed from a length floor
# to a both-sides structural test). See docs/SPEC.md section 4.1.
_b = RuleSetBuilder()
_b.add("pipe_layer_membership",
       what="pipe layer = member segments of chains that belong to "
            "a network: build the chain graph (two chains touch "
            "when an endpoint of one meets an endpoint of the other "
            "on the 0.5pt grid, or lies within contact_tol_pt of "
            "the other's segments -- endpoint and T contacts; plain "
            "crossings do not count). A connected component of "
            ">= 2 chains with at least one free chain end (an end "
            "touching nothing) is a network; its chains form the "
            "layer, EXCEPT chains lying on a compact closed "
            "contour: segments surviving leaf-trimming (the 2-core) "
            "that form a connected cycle component whose bbox fits "
            "cycle_bbox_max_pt are part outlines (equipment boxes, "
            "tag circles, valve triangles), not network, and chains "
            "whose members lie mostly in such a component stay out. "
            "Isolated chains (no contacts) and closed-only "
            "components (no free end -- box outlines, damper "
            "circles) never enter the layer. No chain-length "
            "threshold is used anywhere.",
       basis="user_rule (2026-12-04: judge by connection, not by "
             "the piece's own length) + measured checks: PAT-0747's "
             "51.24pt equipment stub enters the layer 3/3 segments; "
             "tag components and the p25 damper components keep "
             "0 segments in the layer",
       applies_to="all 19 pages (pipe/duct network separation, 案4)",
       params=[Param("contact_tol_pt", 1.0, "provisional",
                     "endpoint/T contact tolerance for the chain "
                     "graph. CAD endpoints that meet coincide within "
                     "the tessellation jitter (~0.12pt measured); "
                     "1.0pt is the endpoint distance also used by "
                     "the overlay removal in build_v2"),
               Param("cycle_bbox_max_pt", 170.0, "provisional",
                     "a closed contour larger than this cannot be a "
                     "single part; the bound is the unit filter's "
                     "own maximum bbox (3..170pt), so 'compact "
                     "contour' means exactly 'could be one unit'")])
PIPE_RULESET = _b.build()
CONTACT_TOL = PIPE_RULESET.params("pipe_layer_membership")["contact_tol_pt"]
CYCLE_BBOX_MAX = PIPE_RULESET.params(
    "pipe_layer_membership")["cycle_bbox_max_pt"]


def _chain_endpoints(unit, ch):
    """The two extreme endpoints of a (straight) chain."""
    pts = []
    for i in ch["members"]:
        s = unit[i]
        pts.append((s[0], s[1]))
        pts.append((s[2], s[3]))
    best, bd = None, -1.0
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            d = (pts[a][0] - pts[b][0]) ** 2 + (pts[a][1] - pts[b][1]) ** 2
            if d > bd:
                bd, best = d, (pts[a], pts[b])
    return best


def _pt_seg_dist(p, s):
    x1, y1, x2, y2 = s[0], s[1], s[2], s[3]
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return math.hypot(p[0] - x1, p[1] - y1)
    t = ((p[0] - x1) * dx + (p[1] - y1) * dy) / L2
    tc = max(0.0, min(1.0, t))
    return math.hypot(p[0] - (x1 + tc * dx), p[1] - (y1 + tc * dy))


def pipe_layer_indices(unit, chains=None):
    """Segment indices forming the pipe layer, under the
    pipe_layer_membership condition (PIPE_RULESET). Returns
    (index set, number of layer chains)."""
    if chains is None:
        chains = M.find_pipe_chains(unit)
    tol = CONTACT_TOL
    n = len(chains)
    ends = [_chain_endpoints(unit, ch) for ch in chains]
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

    free = [[True, True] for _ in range(n)]
    # endpoint-endpoint contacts on the 0.5pt grid (as group_components)
    key2ends = collections.defaultdict(list)
    for ci, (p, q) in enumerate(ends):
        for side, pt in enumerate((p, q)):
            key2ends[(round(pt[0] * 2) / 2,
                      round(pt[1] * 2) / 2)].append((ci, side))
    for key, lst in key2ends.items():
        here = {ci for ci, _ in lst}
        if len(here) >= 2:
            for ci, side in lst:
                free[ci][side] = False
            cl = list(here)
            for other in cl[1:]:
                union(cl[0], other)
    # endpoint-to-segment contacts (T contacts and near-miss endpoints)
    CELL = 8.0
    seg_grid = collections.defaultdict(list)
    for ci, ch in enumerate(chains):
        for i in ch["members"]:
            s = unit[i]
            x0, x1 = min(s[0], s[2]) - tol, max(s[0], s[2]) + tol
            y0, y1 = min(s[1], s[3]) - tol, max(s[1], s[3]) + tol
            for cx in range(int(x0 // CELL), int(x1 // CELL) + 1):
                for cy in range(int(y0 // CELL), int(y1 // CELL) + 1):
                    seg_grid[(cx, cy)].append((ci, i))
    for ci, (p, q) in enumerate(ends):
        for side, pt in enumerate((p, q)):
            if not free[ci][side]:
                continue
            cand = seg_grid.get((int(pt[0] // CELL),
                                 int(pt[1] // CELL)), [])
            hit = set()
            for cj, i in cand:
                if cj != ci and _pt_seg_dist(pt, unit[i]) <= tol:
                    hit.add(cj)
            if hit:
                free[ci][side] = False
                for cj in hit:
                    union(ci, cj)
    # components: network = >= 2 chains and >= 1 free end
    comps = collections.defaultdict(list)
    for ci in range(n):
        comps[find(ci)].append(ci)
    layer_chains = set()
    for members in comps.values():
        if len(members) < 2:
            continue
        if any(free[ci][0] or free[ci][1] for ci in members):
            layer_chains.update(members)
    # compact closed-contour exclusion (segment 2-core cycles)
    if layer_chains:
        segset = set()
        for ci in layer_chains:
            segset.update(chains[ci]["members"])

        def kid(pt):
            return (round(pt[0] * 2) / 2, round(pt[1] * 2) / 2)

        edges = []
        adj = collections.defaultdict(list)
        deg = collections.Counter()
        for i in segset:
            s = unit[i]
            u, v = kid((s[0], s[1])), kid((s[2], s[3]))
            ei = len(edges)
            edges.append((u, v, i))
            adj[u].append(ei)
            adj[v].append(ei)
            deg[u] += 1
            deg[v] += 1
        alive = [True] * len(edges)
        degd = dict(deg)
        stack = [v for v, d in degd.items() if d <= 1]
        while stack:
            v = stack.pop()
            for ei in adj[v]:
                if not alive[ei]:
                    continue
                alive[ei] = False
                u, w, _ = edges[ei]
                other = w if u == v else u
                degd[other] -= 1
                if degd[other] == 1:
                    stack.append(other)
        core_segs = {edges[ei][2] for ei, a in enumerate(alive) if a}
        cparent = {}

        def cfind(x):
            cparent.setdefault(x, x)
            while cparent[x] != x:
                cparent[x] = cparent[cparent[x]]
                x = cparent[x]
            return x

        seg_by_key = collections.defaultdict(list)
        for i in core_segs:
            s = unit[i]
            seg_by_key[kid((s[0], s[1]))].append(i)
            seg_by_key[kid((s[2], s[3]))].append(i)
        for lst in seg_by_key.values():
            for other in lst[1:]:
                ra, rb = cfind(lst[0]), cfind(other)
                if ra != rb:
                    cparent[ra] = rb
        cyc_comps = collections.defaultdict(list)
        for i in core_segs:
            cyc_comps[cfind(i)].append(i)
        compact_core = set()
        for members in cyc_comps.values():
            xs = [unit[i][0] for i in members] + [unit[i][2] for i in members]
            ys = [unit[i][1] for i in members] + [unit[i][3] for i in members]
            if (max(xs) - min(xs) <= CYCLE_BBOX_MAX
                    and max(ys) - min(ys) <= CYCLE_BBOX_MAX):
                compact_core.update(members)
        for ci in list(layer_chains):
            mem = chains[ci]["members"]
            if mem and sum(1 for i in mem if i in compact_core) * 2 >= len(mem):
                layer_chains.discard(ci)
    layer = set()
    for ci in layer_chains:
        layer.update(chains[ci]["members"])
    return layer, len(layer_chains)






# ------------------------------------------------------------ prep phase

# ------------------------------------------------------------ geometry helpers
def seg_seg_dist(a, b):
    """Minimum distance between segments a and b (4-tuples)."""
    def pt_seg(p, s):
        vx, vy = s[2] - s[0], s[3] - s[1]
        wx, wy = p[0] - s[0], p[1] - s[1]
        c1 = vx * wx + vy * wy
        if c1 <= 0:
            return math.hypot(wx, wy)
        c2 = vx * vx + vy * vy
        if c2 <= c1:
            return math.hypot(p[0] - s[2], p[1] - s[3])
        t = c1 / c2
        return math.hypot(wx - t * vx, wy - t * vy)
    def orient(p, q, r):
        v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return 0 if abs(v) < 1e-12 else (1 if v > 0 else -1)
    p1, p2 = (a[0], a[1]), (a[2], a[3])
    p3, p4 = (b[0], b[1]), (b[2], b[3])
    if (orient(p1, p2, p3) * orient(p1, p2, p4) < 0
            and orient(p3, p4, p1) * orient(p3, p4, p2) < 0):
        return 0.0
    return min(pt_seg(p1, b), pt_seg(p2, b), pt_seg(p3, a), pt_seg(p4, a))

class GridIndex:
    """Uniform grid over segment bboxes (expanded by pad)."""
    def __init__(self, segs, cell=20.0, pad=0.0):
        self.cell = cell
        self.buckets = collections.defaultdict(list)
        for i, s in enumerate(segs):
            x0, x1 = min(s[0], s[2]) - pad, max(s[0], s[2]) + pad
            y0, y1 = min(s[1], s[3]) - pad, max(s[1], s[3]) + pad
            for cx in range(int(x0 // cell), int(x1 // cell) + 1):
                for cy in range(int(y0 // cell), int(y1 // cell) + 1):
                    self.buckets[(cx, cy)].append(i)
    def near(self, s, pad=0.0):
        x0, x1 = min(s[0], s[2]) - pad, max(s[0], s[2]) + pad
        y0, y1 = min(s[1], s[3]) - pad, max(s[1], s[3]) + pad
        out = set()
        for cx in range(int(x0 // self.cell), int(x1 // self.cell) + 1):
            for cy in range(int(y0 // self.cell), int(y1 // self.cell) + 1):
                out.update(self.buckets.get((cx, cy), ()))
        return out

def in_excluded(mid, excluded):
    mx, my = mid
    for kind, val in excluded:
        if kind == "below_y" and my > val:
            return True
        if kind == "rect" and val[0] <= mx <= val[2] and val[1] <= my <= val[3]:
            return True
    return False

# ------------------------------------------------------------ attachments
ATT_MARGIN_FRAC = PARAMS["att_margin_frac"]  # see PARAMS registry
ATT_AREA_MAX = PARAMS["att_area_max"]        # see PARAMS registry

def _enclosed(center, host_segs):
    """Ray-parity enclosure test: cast rays in 4 directions from the
    small component's bbox center; enclosed if >=3 directions cross the
    host's segments an odd number of times. Bbox containment alone is
    NOT sufficient (measured defect: independent symbols sitting inside
    the bbox span of a larger sparse component — e.g. plain diamond
    markers near a diamond+line component — were absorbed as 'inner
    text': 101 of 111 occurrences of the old diamond pattern)."""
    cx, cy = center
    odd = 0
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        n = 0
        for (x1, y1, x2, y2) in host_segs:
            if dx:
                if (y1 > cy) == (y2 > cy):
                    continue
                xi = x1 + (cy - y1) * (x2 - x1) / (y2 - y1)
                if (xi - cx) * dx > 1e-9:
                    n += 1
            else:
                if (x1 > cx) == (x2 > cx):
                    continue
                yi = y1 + (cx - x1) * (y2 - y1) / (x2 - x1)
                if (yi - cy) * dy > 1e-9:
                    n += 1
        if n % 2 == 1:
            odd += 1
    return odd >= 3

def assign_attachments(comps):
    """comps: list of dicts with 'bbox' and 'segs'. Returns (host list,
    attachments_of, attached_to). A component fully inside another's
    bbox (margin ATT_MARGIN_FRAC of the host's long side), with bbox
    area <= ATT_AREA_MAX of the
    host's, AND enclosed by the host's actual segments (ray-parity,
    >=3 of 4 directions), is an attachment of the smallest such host.
    Attachments may themselves be hosts of smaller components
    (nesting); leak 'explained' propagates transitively."""
    n = len(comps)
    areas = [max((c["bbox"][2] - c["bbox"][0]) * (c["bbox"][3] - c["bbox"][1]), 1e-9)
             for c in comps]
    order = sorted(range(n), key=lambda i: areas[i])
    attachments_of = collections.defaultdict(list)
    attached_to = {}
    # candidate hosts for a small comp: comps whose bbox covers the small
    # comp's center cell (grid over bbox coverage, cell 40pt)
    cover = collections.defaultdict(list)
    for j in range(n):
        hb = comps[j]["bbox"]
        for cx in range(int(hb[0] // 40), int(hb[2] // 40) + 1):
            for cy in range(int(hb[1] // 40), int(hb[3] // 40) + 1):
                cover[(cx, cy)].append(j)
    for i in order:  # small first
        sb = comps[i]["bbox"]
        cx, cy = int((sb[0] + sb[2]) / 2 // 40), int((sb[1] + sb[3]) / 2 // 40)
        best, best_area = None, None
        for j in cover.get((cx, cy), ()):
            if j == i:
                continue
            hb = comps[j]["bbox"]
            if areas[j] <= areas[i] or areas[i] > ATT_AREA_MAX * areas[j]:
                continue
            _m = ATT_MARGIN_FRAC * max(hb[2] - hb[0], hb[3] - hb[1])
            if (sb[0] >= hb[0] + _m and sb[1] >= hb[1] + _m
                    and sb[2] <= hb[2] - _m and sb[3] <= hb[3] - _m):
                if best_area is not None and areas[j] >= best_area:
                    continue
                center = ((sb[0] + sb[2]) / 2, (sb[1] + sb[3]) / 2)
                if _enclosed(center, comps[j]["segs"]):
                    best, best_area = j, areas[j]
        if best is not None:
            attached_to[i] = best
            attachments_of[best].append(i)
    hosts = [i for i in range(n) if i not in attached_to]
    return hosts, attachments_of, attached_to

def hash_of(segs):
    rep = canonical_repr(segs, ROUND_Q)
    return hashlib.sha1(repr(rep).encode()).hexdigest() if rep else None

# ------------------------------------------------------------ on-pipe track
TOUCH_TOL = PARAMS["touch_tol"]   # see PARAMS registry
GROUP_TOL = PARAMS["group_tol"]   # see PARAMS registry

def onpipe_cores(unit, pipe_idx, excluded):
    """Returns list of cores: {'segs': [...], 'bbox': (...)}."""
    layer = [unit[i][:4] for i in sorted(pipe_idx)]
    if not layer:
        return []
    grid = GridIndex(layer, cell=25.0, pad=TOUCH_TOL)
    cand = []
    for i, s in enumerate(unit):
        if i in pipe_idx:
            continue
        s4 = s[:4]
        if B.seg_len(s) > 60.0:
            continue
        mid = ((s[0] + s[2]) / 2, (s[1] + s[3]) / 2)
        if in_excluded(mid, excluded):
            continue
        near = grid.near(s4, pad=TOUCH_TOL)
        if any(seg_seg_dist(s4, layer[j]) <= TOUCH_TOL for j in near):
            cand.append(s4)
    if not cand:
        return []
    # group by proximity
    parent = list(range(len(cand)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    cgrid = GridIndex(cand, cell=25.0, pad=GROUP_TOL)
    for i, s in enumerate(cand):
        for j in cgrid.near(s, pad=GROUP_TOL):
            if j > i and seg_seg_dist(s, cand[j]) <= GROUP_TOL:
                union(i, j)
    groups = collections.defaultdict(list)
    for i, s in enumerate(cand):
        groups[find(i)].append(s)
    cores = []
    for segs in groups.values():
        if len(segs) < 3:
            continue
        xs = [s[0] for s in segs] + [s[2] for s in segs]
        ys = [s[1] for s in segs] + [s[3] for s in segs]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if not (3 <= w <= 170 and 3 <= h <= 170):
            continue
        cores.append({"segs": segs, "bbox": bbox, "n_segments": len(segs)})
    cores.sort(key=lambda c: (c["bbox"][1], c["bbox"][0]))
    return cores

# ------------------------------------------------------------ mining phase
def page_key(cfg):
    return f"{cfg['file'].replace('.pdf', '')}_p{cfg['page']:02d}"

def process_page(cfg, pd):
    """Returns dict with track-A occurrences and track-B occurrences.
    Each occurrence: bbox, n_segments, hash, attachments (list of
    {bbox, hash}); plus the full component/core pools for leak accounting."""
    unit = pd["unit"]
    chains = M.find_pipe_chains(unit)
    pipe_idx, n_pipe_chains = pipe_layer_indices(unit, chains)
    # ---- track A (off-pipe): as mine.py, then the numbers fix
    unit_rest = [s for i, s in enumerate(unit) if i not in pipe_idx]
    comps = M.group_components(unit_rest, pd["path_meta"], pd["excluded"])
    hosts, att_of, att_to = assign_attachments(comps)
    occ_a, pool_a = [], []
    for ci, c in enumerate(comps):
        h = hash_of(c["segs"])
        pool_a.append({"bbox": c["bbox"], "hash": h, "host": ci in att_to and att_to[ci] or None,
                       "is_attachment": ci in att_to})
    for hi in hosts:
        c = comps[hi]
        atts = [{"bbox": [round(v, 1) for v in comps[ai]["bbox"]],
                 "hash": pool_a[ai]["hash"],
                 "n_segments": len(comps[ai]["segs"])}
                for ai in att_of.get(hi, [])]
        occ_a.append({"bbox": [round(v, 1) for v in c["bbox"]],
                      "n_segments": len(c["segs"]), "n_prim": c["n_prim"],
                      "hash": pool_a[hi]["hash"], "attachments": atts,
                      "comp_index": hi})
    # ---- track B (on-pipe)
    cores = onpipe_cores(unit, pipe_idx, pd["excluded"])
    hosts_b, att_of_b, att_to_b = assign_attachments(cores)
    occ_b, pool_b = [], []
    for ci, c in enumerate(cores):
        pool_b.append({"bbox": c["bbox"], "hash": hash_of(c["segs"]),
                       "is_attachment": ci in att_to_b})
    for hi in hosts_b:
        c = cores[hi]
        atts = [{"bbox": [round(v, 1) for v in cores[ai]["bbox"]],
                 "hash": pool_b[ai]["hash"],
                 "n_segments": cores[ai]["n_segments"]}
                for ai in att_of_b.get(hi, [])]
        occ_b.append({"bbox": [round(v, 1) for v in c["bbox"]],
                      "n_segments": c["n_segments"], "n_prim": None,
                      "hash": pool_b[hi]["hash"], "attachments": atts,
                      "comp_index": hi})
    return {"pipe_chains_removed": n_pipe_chains,
            "pipe_segments_removed": len(pipe_idx),
            "segments_after_stage2_preprocess": len(unit),
            "segments_after_pipe_removal": len(unit_rest),
            "components_a": len(comps), "occ_a": occ_a, "pool_a": pool_a,
            "att_of_a": {k: v for k, v in att_of.items()},
            "cores_b": len(cores), "occ_b": occ_b, "pool_b": pool_b,
            "att_of_b": {k: v for k, v in att_of_b.items()},
            "comps": comps, "cores": cores}



def overlap_coef(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if not inter:
        return 0.0
    aa = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    ab = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
    return inter / min(aa, ab)

def contained(inner, outer, margin=0.0):
    return (inner[0] >= outer[0] - margin and inner[1] >= outer[1] - margin
            and inner[2] <= outer[2] + margin and inner[3] <= outer[3] + margin)



