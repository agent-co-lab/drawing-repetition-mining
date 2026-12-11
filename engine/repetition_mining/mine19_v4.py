#!/usr/bin/env python3
"""Repetition clustering per page: A = simplified-hash grouping, B = verified near-merge by bidirectional segment coverage with guard conditions. Counting is per page."""
import json, os, sys, time, pickle, collections, math, statistics
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_ROOT = os.path.dirname(HERE)
WORK = os.path.join(HERE, "work")
sys.path.insert(0, os.path.join(HERE, "simplify_test"))
sys.path.insert(0, HERE)
_argv = sys.argv
sys.argv = [sys.argv[0]]           # keep mine.py defaults, as run_experiment2
import mine19 as M19
import mine as M
from simplify import chains_of, _dp, hash_of as simp_hash_of
from merge import bidirectional_coverage_cached, Rep, total_len
sys.argv = _argv

sys.path.insert(0, ENGINE_ROOT)
from rulebuild import Param, RuleSetBuilder

# A+B rule set (builder form, docs/REFACTOR_PLAN.md): the named
# conditions of the A+B clustering, with every parameter in one
# registry. The module constants below are DERIVED from the
# registry, so the registry is the single source of the values;
# the logic in the workers is unchanged.
_b = RuleSetBuilder()
_b.add("simplification_a",
       what="A: Douglas-Peucker simplification (eps) of anchor-"
            "delimited chains before hashing (simplify_test/"
            "simplify.py).",
       basis="eps is a physical CAD tessellation quantity "
             "(measured endpoint jitter median 0.12pt); eps=0.24 "
             "was measured to split originally identical groups.",
       params=[Param("eps_pt", 0.12, "physical")])
_b.add("verified_merge_b",
       what="B: A-groups are merged by union-find in decreasing "
            "bidirectional coverage order (original segments, "
            "tol 0.2pt in simplify_test/merge.py, both directions "
            ">= cov_min).",
       basis="measured on this set (jitter p99 ~0.12pt); coverage "
             "alone collides on 21 of the 199 legend template "
             "pairs, so the four guard conditions below are part "
             "of the rule.",
       params=[Param("cov_min", 0.9, "measured")])
_b.add("fragment_exclusion",
       what="B condition 1: groups whose representative is not "
            "symbol-like are never merge candidates.",
       basis="measured on p18/p25/p26/p30 (see module docstring).",
       params=[Param("frag_ls", 60.0, "measured"),
               Param("frag_aspect", 3.0, "measured"),
               Param("frag_aspect_ls", 30.0, "measured"),
               Param("frag_len_per_ls", 1.3, "measured"),
               Param("frag_len_ls", 25.0, "measured")])
_b.add("multi_member_verification",
       what="B condition 2: a union also requires coverage "
            "against up to mm_sample sampled groups of the other "
            "side: median >= mm_med_min and min >= mm_floor.",
       basis="measured (stops the representative-chaining drift "
             "seen in the experiment).",
       params=[Param("mm_sample", 3, "provisional"),
               Param("mm_med_min", 0.9, "measured"),
               Param("mm_floor", 0.75, "measured")])
_b.add("safety_valve",
       what="B condition 3: if the combined stage-2 top-1 labels "
            "split into 2 labels with the minority >= 2 and "
            ">= 30%, the union is cancelled.",
       basis="experiment rule, kept unchanged in production.",
       params=[Param("cover_ovl", M19.COVER_OVL, "provisional",
                     "stage-2 candidate overlap coefficient "
                     "(mine19.COVER_OVL)")])
_b.add("tag_kind",
       what="B condition 4: graph-theoretic tag test for "
            "kind='tag' vs 'symbol' (2-core, cycle rank, anchors, "
            "boundary fraction, relative long-side gate).",
       basis="measured on this set's equipment tags; the long-"
             "side gate is relative (threshold audit 2026-12-03: "
             "was an absolute 15pt; non-tag loop passers reach "
             "0.452x of the page median and true tags start at "
             "0.476x, so 0.46x reproduces every kind assignment).",
       params=[Param("tag_loop_frac", 0.85, "measured"),
               Param("tag_min_ls_frac", 0.46, "measured"),
               Param("tag_max_aspect", 2.2, "measured"),
               Param("tag_max_rank", 2, "measured"),
               Param("tag_min_nseg", 12, "measured"),
               Param("tag_max_anchors", 2, "measured"),
               Param("tag_max_boundary_frac", 0.45, "measured")])
RULESET = _b.build()

EPS = RULESET.params("simplification_a")["eps_pt"]
COV_MIN = RULESET.params("verified_merge_b")["cov_min"]
MM_SAMPLE = RULESET.params("multi_member_verification")["mm_sample"]
MM_MED_MIN = RULESET.params("multi_member_verification")["mm_med_min"]
MM_FLOOR = RULESET.params("multi_member_verification")["mm_floor"]
FRAG_LS = RULESET.params("fragment_exclusion")["frag_ls"]
FRAG_ASPECT = RULESET.params("fragment_exclusion")["frag_aspect"]
FRAG_ASPECT_LS = RULESET.params("fragment_exclusion")["frag_aspect_ls"]
FRAG_LEN_PER_LS = RULESET.params("fragment_exclusion")["frag_len_per_ls"]
FRAG_LEN_LS = RULESET.params("fragment_exclusion")["frag_len_ls"]
TAG_LOOP_FRAC = RULESET.params("tag_kind")["tag_loop_frac"]
TAG_MIN_LS_FRAC = RULESET.params("tag_kind")["tag_min_ls_frac"]
TAG_MAX_ASPECT = RULESET.params("tag_kind")["tag_max_aspect"]
TAG_MAX_RANK = RULESET.params("tag_kind")["tag_max_rank"]
TAG_MIN_NSEG = RULESET.params("tag_kind")["tag_min_nseg"]
TAG_MAX_ANCHORS = RULESET.params("tag_kind")["tag_max_anchors"]
TAG_MAX_BOUNDARY_FRAC = RULESET.params("tag_kind")["tag_max_boundary_frac"]
COVER_OVL = RULESET.params("safety_valve")["cover_ovl"]


# ------------------------------------------------------------ page worker
def _rebuild_page(pd):
    unit = pd["unit"]
    pipe_idx, _n_layer_chains = M19.pipe_layer_indices(unit)
    unit_rest = [s for i, s in enumerate(unit) if i not in pipe_idx]
    comps = M.group_components(unit_rest, pd["path_meta"], pd["excluded"])
    cores = M19.onpipe_cores(unit, pipe_idx, pd["excluded"])
    return comps, cores


def _hash_from_chains(chains, eps):
    segs = []
    seen = set()
    for pts in chains:
        sp = _dp(pts, eps)
        for i in range(len(sp) - 1):
            a, b = sp[i], sp[i + 1]
            if a == b:
                continue
            k = (a, b) if a <= b else (b, a)
            if k in seen:
                continue
            seen.add(k)
            segs.append((a[0], a[1], b[0], b[1]))
    return simp_hash_of(segs)


def _frag_excluded(rep):
    """Condition 1: representative geometry that is not symbol-like."""
    if rep["ls"] >= FRAG_LS:
        return True
    if rep["aspect"] >= FRAG_ASPECT and rep["ls"] >= FRAG_ASPECT_LS:
        return True
    if rep["len_per_ls"] <= FRAG_LEN_PER_LS and rep["ls"] >= FRAG_LEN_LS:
        return True
    return False


def _kind_of(segs, rep, min_ls):
    """Condition 4: tag = the outline is (almost) a single closed loop.
    Measured form of the equipment tags on these sheets: an ellipse
    split into two arc chains by its diameter chord -- so the test is
    graph-theoretic, not chain-based: >= TAG_LOOP_FRAC of the total
    length survives leaf-trimming (the 2-core, i.e. lies on cycles)
    and the cycle rank (E - V + components) is <= TAG_MAX_RANK (a
    plain loop is 1; ellipse + diameter chord is 2)."""
    if rep["ls"] < min_ls or rep["aspect"] > TAG_MAX_ASPECT:
        return "symbol"
    # a bare ruled rectangle (text-box frame) is a single loop too, but
    # it is not a tag: the measured tag outlines are drawn curves made
    # of many short segments (ellipse = 65), never 4 long straight
    # sides. Require a many-segment outline.
    if len(segs) < TAG_MIN_NSEG:
        return "symbol"
    edges = []
    deg = collections.Counter()
    for s in segs:
        a, b = (s[0], s[1]), (s[2], s[3])
        if a == b:
            continue
        edges.append((a, b))
        deg[a] += 1
        deg[b] += 1
    if not edges:
        return "symbol"
    # cycle rank via union-find components
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    n_comp = len({find(a) for a, _ in edges})
    rank = len(edges) - len(deg) + n_comp
    if rank > TAG_MAX_RANK or n_comp != 1:
        return "symbol"
    # the loop may carry ONE chord (the tags' diameter line), i.e. at
    # most 2 anchor nodes (degree != 2). Nested outlines (rounded-
    # square equipment frames) fail n_comp; junction-rich symbols
    # (valves etc.) fail the anchor count.
    anchors = sum(1 for d in deg.values() if d != 2)
    if anchors > TAG_MAX_ANCHORS:
        return "symbol"
    # a curve touches its bbox only near the 4 extreme points, while
    # straight-sided outlines (rounded-square equipment frames) have
    # whole runs of vertices ON the bbox boundary. Measured: ellipse
    # tags 0.29-0.33, rounded squares 0.59-0.64.
    xs = [s[0] for s in segs] + [s[2] for s in segs]
    ys = [s[1] for s in segs] + [s[3] for s in segs]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    on = tot = 0
    for s in segs:
        for (x, y) in ((s[0], s[1]), (s[2], s[3])):
            tot += 1
            if abs(x - x0) <= 0.35 or abs(x - x1) <= 0.35 \
                    or abs(y - y0) <= 0.35 or abs(y - y1) <= 0.35:
                on += 1
    if tot and on / tot > TAG_MAX_BOUNDARY_FRAC:
        return "symbol"
    # 2-core by iterative leaf trimming (on segment lengths)
    adj = collections.defaultdict(list)
    for ei, (a, b) in enumerate(edges):
        adj[a].append(ei)
        adj[b].append(ei)
    alive = [True] * len(edges)
    degree = dict(deg)
    stack = [n for n, d in degree.items() if d == 1]
    while stack:
        n = stack.pop()
        if degree.get(n, 0) != 1:
            continue
        for ei in adj[n]:
            if not alive[ei]:
                continue
            alive[ei] = False
            a, b = edges[ei]
            other = b if a == n else a
            degree[other] -= 1
            if degree[other] == 1:
                stack.append(other)
            degree[n] = 0
    total = total_len(segs)
    if total <= 0:
        return "symbol"
    core_len = sum(math.hypot(b[0] - a[0], b[1] - a[1])
                   for (a, b), al in zip(edges, alive) if al)
    return "tag" if core_len / total >= TAG_LOOP_FRAC else "symbol"


def cluster_page(pd_entry, res):
    """A + B clustering for one page, in memory.

    pd_entry: {"unit", "path_meta", "excluded"} after preprocessing.
    res: mine19.process_page output for the same page.
    Returns {"tracks": {track: {"assign": {comp_index: cluster_root},
    "clusters": {...}, "merge_log": {...}, "n_groups": int}},
    "comps": [...], "cores": [...]} where comps/cores are the rebuilt
    component/core pools (their order matches res pool_a/pool_b).

    The stage-2 safety-valve labels of the reference set are not
    available for arbitrary drawing sets, so label_of always returns
    None and the valve never fires (the other three merge conditions
    are unchanged).
    """
    import mine19 as M19w
    import mine as Mw
    from simplify import chains_of as ch_of, _dp as dp_, hash_of as sh_of
    from merge import bidirectional_coverage_cached as bcc, Rep as RepC, \
        total_len as tlen

    if res.get("comps") is not None and res.get("cores") is not None:
        comps, cores = res["comps"], res["cores"]
    else:
        unit = pd_entry["unit"]
        pipe_idx, _n_layer_chains = M19w.pipe_layer_indices(unit)
        unit_rest = [s for i, s in enumerate(unit) if i not in pipe_idx]
        comps = Mw.group_components(unit_rest, pd_entry["path_meta"],
                                    pd_entry["excluded"])
        cores = M19w.onpipe_cores(unit, pipe_idx, pd_entry["excluded"])

    def label_of(bbox):
        return None

    out = {"tracks": {}, "comps": comps, "cores": cores}
    colls = {"a": comps, "b": cores}
    for tr, okey in (("a", "occ_a"), ("b", "occ_b")):
        coll = colls[tr]
        occs = []
        for o in res[okey]:
            segs = coll[o["comp_index"]]["segs"]
            hA = _hash_from_chains(ch_of(segs), EPS)
            gkey = hA if hA else f"orig:{o['hash']}"
            occs.append({"comp_index": o["comp_index"], "bbox": o["bbox"],
                         "n_segments": o["n_segments"], "hash": o["hash"],
                         "gkey": gkey, "segs": segs,
                         "label": label_of(o["bbox"])})
        groups = collections.defaultdict(list)
        for oi, o in enumerate(occs):
            groups[o["gkey"]].append(oi)
        # representatives: median n_segments member (production convention)
        reps = {}
        for g, idxs in groups.items():
            idxs_sorted = sorted(idxs, key=lambda i: occs[i]["n_segments"])
            rep = occs[idxs_sorted[len(idxs_sorted) // 2]]
            bb = rep["bbox"]
            w, h = bb[2] - bb[0], bb[3] - bb[1]
            ls = max(w, h)
            tl = tlen(rep["segs"])
            reps[g] = {"occ_pos": idxs_sorted[len(idxs_sorted) // 2],
                       "w": w, "h": h, "ls": ls,
                       "aspect": ls / max(min(w, h), 1e-9),
                       "nseg": rep["n_segments"], "tlen": tl,
                       "len_per_ls": tl / max(ls, 1e-9)}
            reps[g]["frag"] = _frag_excluded(reps[g])
        mlog = {"pairs_tested": 0, "pairs_passed": 0, "unions": 0,
                "valve_blocked": 0, "valve_events": [],
                "mm_blocked": 0, "mm_events": [],
                "frag_excluded_groups": sum(1 for r in reps.values() if r["frag"]),
                "frag_excluded_occ": sum(len(groups[g]) for g in groups
                                         if reps[g]["frag"])}
        parent = {g: g for g in groups}
        members = {g: [g] for g in groups}          # root -> [gkeys]
        member_occ = {g: list(idxs) for g, idxs in groups.items()}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def cluster_rep_group(root):
            gs = members[root]
            return sorted(gs, key=lambda g: (-len(groups[g]), g))[0]

        live = [g for g in groups if not reps[g]["frag"]]
        if len(live) >= 2:
            hs = sorted(live, key=lambda g: reps[g]["w"])
            cand = []
            for i in range(len(hs)):
                for j in range(i + 1, len(hs)):
                    ra, rb = reps[hs[i]], reps[hs[j]]
                    if rb["w"] / max(ra["w"], 1e-9) > 1.34:
                        break
                    if not (0.75 <= rb["h"] / max(ra["h"], 1e-9) <= 1.34):
                        continue
                    if not (0.45 <= rb["nseg"] / max(ra["nseg"], 1) <= 2.2):
                        continue
                    if not (0.65 <= rb["tlen"] / max(ra["tlen"], 1e-9) <= 1.55):
                        continue
                    cand.append((hs[i], hs[j]))
            rep_cache = {}

            def get_rep(g):
                if g not in rep_cache:
                    rep_cache[g] = RepC(occs[reps[g]["occ_pos"]]["segs"])
                return rep_cache[g]

            scored = []
            for ga, gb in cand:
                mlog["pairs_tested"] += 1
                ca, cb, _k = bcc(get_rep(ga), get_rep(gb))
                if min(ca, cb) >= COV_MIN:
                    mlog["pairs_passed"] += 1
                    scored.append((min(ca, cb), ga, gb, ca, cb))
            scored.sort(key=lambda t: -t[0])

            def labels_of(occ_positions):
                c = collections.Counter()
                for i in occ_positions:
                    lb = occs[i]["label"]
                    if lb:
                        c[lb] += 1
                return c

            for score, ga, gb, ca, cb in scored:
                ra, rb = find(ga), find(gb)
                if ra == rb:
                    continue
                combined_occ = member_occ[ra] + member_occ[rb]
                # condition 3: safety valve
                lc = labels_of(combined_occ)
                if len(lc) >= 2:
                    tot_lab = sum(lc.values())
                    top2 = lc.most_common(2)
                    minority = tot_lab - top2[0][1]
                    if top2[1][1] >= 2 and minority >= 2 \
                            and minority / tot_lab >= 0.30:
                        mlog["valve_blocked"] += 1
                        if len(mlog["valve_events"]) < 40:
                            mlog["valve_events"].append(
                                {"labels": dict(lc),
                                 "cov": [round(ca, 3), round(cb, 3)]})
                        continue
                # condition 2: multi-member verification
                rep_ra = cluster_rep_group(ra)
                rep_rb = cluster_rep_group(rb)
                sample_b = sorted(members[rb],
                                  key=lambda g: (-len(groups[g]), g))[:MM_SAMPLE]
                sample_a = sorted(members[ra],
                                  key=lambda g: (-len(groups[g]), g))[:MM_SAMPLE]
                checks = []
                for g in sample_b:
                    x, y, _k = bcc(get_rep(rep_ra), get_rep(g))
                    checks.append(min(x, y))
                for g in sample_a:
                    x, y, _k = bcc(get_rep(rep_rb), get_rep(g))
                    checks.append(min(x, y))
                med = statistics.median(checks)
                if not (med >= MM_MED_MIN and min(checks) >= MM_FLOOR):
                    mlog["mm_blocked"] += 1
                    if len(mlog["mm_events"]) < 40:
                        mlog["mm_events"].append(
                            {"checks": [round(c, 3) for c in checks],
                             "median": round(med, 3),
                             "n_occ": [len(member_occ[ra]), len(member_occ[rb])]})
                    continue
                parent[rb] = ra
                members[ra] = members[ra] + members[rb]
                member_occ[ra] = combined_occ
                del members[rb], member_occ[rb]
                mlog["unions"] += 1
        # cluster assignment + metadata
        assign = {}
        for o in occs:
            assign[o["comp_index"]] = find(o["gkey"])
        clusters = {}
        for root, gs in members.items():
            occ_pos = [i for g in gs for i in groups[g]]
            rep_g = cluster_rep_group(root)
            rep_occ = occs[reps[rep_g]["occ_pos"]]
            clusters[root] = {
                "gkeys": sorted(gs),
                "n_occ": len(occ_pos),
                "n_groups": len(gs),
                "kind": None,  # filled after both tracks (page scale)
                "_rep_segs": rep_occ["segs"],
                "_rep_ls": reps[rep_g]["ls"],
                "_rep_aspect": reps[rep_g]["aspect"],
                "rep_gkey": rep_g,
                "any_frag": any(reps[g]["frag"] for g in gs),
                "rep_ls": reps[rep_g]["ls"]}
        out["tracks"][tr] = {"assign": {str(k): v for k, v in assign.items()},
                             "clusters": clusters, "merge_log": mlog,
                             "n_groups": len(groups)}
    # tag long-side gate, relative to the page's own cluster sizes:
    # median representative long side over both tracks of this page.
    _all_ls = [c["_rep_ls"] for td in out["tracks"].values()
               for c in td["clusters"].values()]
    _min_ls = TAG_MIN_LS_FRAC * statistics.median(_all_ls) if _all_ls else 0.0
    for td in out["tracks"].values():
        for c in td["clusters"].values():
            c["kind"] = _kind_of(c.pop("_rep_segs"),
                                 {"ls": c.pop("_rep_ls"),
                                  "aspect": c.pop("_rep_aspect")}, _min_ls)
    return out


# ------------------------------------------------------------ patterns


def _explained_from_clusters(res, occ_key, att_key, pat_comp_idxs):
    explained = set()
    stack = list(pat_comp_idxs)
    att_of = {int(k): v for k, v in res[att_key].items()}
    while stack:
        i = stack.pop()
        if i in explained:
            continue
        explained.add(i)
        stack.extend(att_of.get(i, []))
    return explained


def cluster_id_of(page_key_str, tr, root_gkey):
    return f"{page_key_str}:{tr}:{root_gkey.split(':')[-1][:10]}"




