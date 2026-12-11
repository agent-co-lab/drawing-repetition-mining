# 候補を領域にまとめ、成立条件（ガード）で判定する
# 入力: candidates_raw.json (detect_tables.py の出力)
# 出力: regions.json （領域ごとの指標・ガード結果・判定）
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))

def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

def inter(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])

def mergeable(a, b):
    ia = inter(a["bbox"], b["bbox"])
    aa, ab = area(a["bbox"]), area(b["bbox"])
    if ia > 0:
        iou = ia / (aa + ab - ia)
        if iou >= 0.35:
            return True
        # containment, but only when the container is not vastly bigger
        # (a small candidate inside the huge axis-grid band is NOT a fragment)
        if ia >= 0.9 * min(aa, ab) and max(aa, ab) <= 12 * min(aa, ab):
            return True
    # x-aligned vertical neighbours (split parts of one table)
    pa, pb = a["pitch"]["mode"] or 999, b["pitch"]["mode"] or 999
    # Caps: absolute pt in the survey's own runs; RELATIVE to the
    # page's median word height when the caller supplies med_th
    # (production detect_tables19, threshold audit 2026-12-03: pitch
    # 45pt = 5.3x, x drift 6pt = 0.71x, gap cap 60pt = 7.0x at the
    # measured med_th of these sheets).
    med_th = a.get("med_th") or b.get("med_th")
    if med_th:
        pitch_cap, dx_cap, gap_cap = 5.3 * med_th, 0.71 * med_th, 7.0 * med_th
    else:
        pitch_cap, dx_cap, gap_cap = 45.0, 6.0, 60.0
    if pa <= pitch_cap and pb <= pitch_cap:
        if abs(a["bbox"][0] - b["bbox"][0]) <= dx_cap and abs(a["bbox"][2] - b["bbox"][2]) <= dx_cap:
            gap = max(b["bbox"][1] - a["bbox"][3], a["bbox"][1] - b["bbox"][3])
            if gap <= min(2.5 * min(pa, pb), gap_cap):
                return True
    return False

def region_overhang(members, rb):
    up = max(0.0, rb[1] - min(m["bbox"][1] - m["frame_overhang"][0] for m in members))
    down = max(0.0, max(m["bbox"][3] + m["frame_overhang"][1] for m in members) - rb[3])
    left = max(0.0, rb[0] - min(m["bbox"][0] - m["frame_overhang"][2] for m in members))
    right = max(0.0, max(m["bbox"][2] + m["frame_overhang"][3] for m in members) - rb[2])
    H = max(rb[3] - rb[1], 1e-9); W = max(rb[2] - rb[0], 1e-9)
    return {"up": round(up, 1), "down": round(down, 1),
            "left": round(left, 1), "right": round(right, 1),
            "ratio": round(max(up / H, down / H, left / W, right / W), 3)}

GUARDS = [
    ("A_pitch_ratio", lambda r: r["pitch_ratio"] is not None and 1.0 <= r["pitch_ratio"] <= 5.5),
    ("B_near_mode",   lambda r: (r["pitch"]["near_mode_share"] or 0) >= 0.45),
    ("C_pitch_cv",    lambda r: (r["pitch"]["cv"] if r["pitch"]["cv"] is not None else 9) <= 0.42),
    ("D_content",     lambda r: r["content_cell_rate"] >= 0.50),
    ("E_cols_or_text", lambda r: r["n_cols"] >= 1 or r["text_cell_rate"] >= 0.5),
    ("F_overhang",    lambda r: r["_ovh_ratio"] <= 0.6),
    ("G_continuation", lambda r: r.get("level_continuation", 0) <= 0.34),
]


