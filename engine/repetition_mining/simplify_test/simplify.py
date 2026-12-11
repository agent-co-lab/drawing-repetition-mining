#!/usr/bin/env python3
"""Chain simplification (Douglas-Peucker) and shape hashing for clustering stage A."""
import math, hashlib, collections, sys, os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "stage2", "clustering"))
from cluster import canonical_repr

ROUND_Q = 0.01


def hash_of(segs):
    rep = canonical_repr(segs, ROUND_Q)
    return hashlib.sha1(repr(rep).encode()).hexdigest() if rep else None


def _dp(pts, eps):
    """Douglas-Peucker on an ordered point list; endpoints always kept."""
    n = len(pts)
    if n <= 2:
        return list(pts)
    keep = bytearray(n)
    keep[0] = keep[n - 1] = 1
    stack = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        ax, ay = pts[i0]
        bx, by = pts[i1]
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        best, bi = -1.0, -1
        for i in range(i0 + 1, i1):
            px, py = pts[i]
            if L < 1e-12:
                d = math.hypot(px - ax, py - ay)
            else:
                d = abs((px - ax) * dy - (py - ay) * dx) / L
            if d > best:
                best, bi = d, i
        if best > eps:
            keep[bi] = 1
            stack.append((i0, bi))
            stack.append((bi, i1))
    return [p for p, k in zip(pts, keep) if k]


def chains_of(segs):
    """Decompose a segment set into ordered polylines (chains) split at
    anchor nodes (degree != 2). Returns list of point lists."""
    edges = []
    adj = collections.defaultdict(list)
    for s in segs:
        a = (s[0], s[1])
        b = (s[2], s[3])
        if a == b:
            continue
        eid = len(edges)
        edges.append((a, b))
        adj[a].append(eid)
        adj[b].append(eid)
    if not edges:
        return []
    anchors = {n for n, es in adj.items() if len(es) != 2}
    used = bytearray(len(edges))

    def other(eid, node):
        a, b = edges[eid]
        return b if a == node else a

    chains = []
    # chains anchored at anchor nodes
    for a0 in anchors:
        for eid in adj[a0]:
            if used[eid]:
                continue
            pts = [a0]
            cur, e = a0, eid
            while True:
                used[e] = 1
                nxt = other(e, cur)
                pts.append(nxt)
                if nxt in anchors or nxt == a0:
                    break
                cand = [x for x in adj[nxt] if not used[x]]
                if not cand:
                    break
                e = cand[0]
                cur = nxt
            chains.append(pts)
    # remaining edges: closed loops of degree-2 nodes (or stray paths
    # between two degree-2 nodes in a degenerate component)
    for eid in range(len(edges)):
        if used[eid]:
            continue
        start = edges[eid][0]
        pts = [start]
        cur, e = start, eid
        closed = False
        while True:
            used[e] = 1
            nxt = other(e, cur)
            if nxt == start:
                closed = True
                break
            pts.append(nxt)
            cand = [x for x in adj[nxt] if not used[x]]
            if not cand:
                break
            e = cand[0]
            cur = nxt
        if closed and len(pts) >= 3:
            # open the loop at the vertex farthest from centroid
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            k = max(range(len(pts)),
                    key=lambda i: ((pts[i][0] - cx) ** 2 + (pts[i][1] - cy) ** 2,
                                   pts[i][0], pts[i][1]))
            pts = pts[k:] + pts[:k]
            pts = pts + [pts[0]]
        chains.append(pts)
    return chains


def simplify(segs, eps):
    """A: simplify a component's segment set with Douglas-Peucker per
    anchor-delimited chain. Returns a new segment list (4-tuples)."""
    out = []
    seen = set()
    for pts in chains_of(segs):
        sp = _dp(pts, eps)
        for i in range(len(sp) - 1):
            a, b = sp[i], sp[i + 1]
            if a == b:
                continue
            seg = (a[0], a[1], b[0], b[1])
            key = (a, b) if a <= b else (b, a)
            if key in seen:
                continue
            seen.add(key)
            out.append(seg)
    return out
