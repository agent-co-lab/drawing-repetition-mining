"use strict";

/* 繰り返しパターン発掘 フロントエンド（ビルド不要の素のJS）
   API契約:
     POST /api/upload  multipart/form-data, files -> {session, pages:[{id,file,page,title,width,height,thumb_url}]}
     POST /api/analyze JSON {session, assignments:[{id,discipline,kind,floor}]}
                       -> {pages:[結果ページ...], warnings:[...]}
     エラー: HTTP 4xx/5xx + {detail:"メッセージ"}
   座標はすべてページ座標(pt)、原点左上、y下向き。 */

const DISCIPLINES = ["空調配管", "空調ダクト", "衛生配管", "衛生ダクト", "その他"];
const KINDS = ["平面図", "系統図", "機器表", "その他"];
const FLOORS = ["B2", "B1", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", ""];
const UNCHANGED = "__unchanged__";

const PIPE_COLORS = { R: "#16a34a", D: "#dc2626" };
const DUCT_COLORS = {
  EA: "#f59e0b", OA: "#0284c7", RA: "#9333ea", SA: "#059669", SOA: "#db2777",
};
const LEAK_COLOR = "#ea580c";
const HIGHLIGHT_COLOR = "#175cd3";
const GRID_COLOR = "#0891b2";
const TEXT_COLOR = "#7c3aed";

const state = {
  session: null,
  uploadPages: [],            // upload結果ページ
  assignments: new Map(),     // id -> {discipline, kind, floor}（""=未ふりわけ/なし）
  selected: new Set(),        // 選択中の行 id
  lastClickedIndex: null,     // Shift範囲選択の起点
  resultPages: [],            // analyze結果ページ
  warnings: [],
  currentIndex: 0,            // 結果ビュー表示中ページ
  minCount: 3,
  layers: { leak: true, pipe: false, duct: false, text: false, grid: false, excludeInvisible: true },
  selectedClusterId: null,
  pickedUnitId: null,
  view: { scale: 1, tx: 0, ty: 0 },
  image: null,                // 表示中ページの Image
  imageReady: false,
  unitById: new Map(),        // 表示中ページのユニット id -> unit
};

const $ = (id) => document.getElementById(id);

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function floorLabel(floor) {
  if (!floor) return "なし";
  return floor + "階";
}

async function apiError(resp) {
  let msg = "サーバーエラー (HTTP " + resp.status + ")";
  try {
    const data = await resp.json();
    if (data && data.detail) msg = String(data.detail);
  } catch (e) { /* JSONでなければ既定メッセージ */ }
  return new Error(msg);
}

/* ================= 画面1: 投入＋ふりわけ ================= */

function showScreen1Message(text, kind) {
  const el = $("screen1-message");
  if (!text) { el.hidden = true; el.textContent = ""; return; }
  el.hidden = false;
  el.className = "message " + (kind || "info");
  el.textContent = text;
}

function buildOptions(select, values, opts) {
  // opts: {unchanged:bool, emptyLabel:string|null}
  select.innerHTML = "";
  if (opts && opts.unchanged) {
    const o = document.createElement("option");
    o.value = UNCHANGED; o.textContent = "（変更しない）";
    select.appendChild(o);
  }
  for (const v of values) {
    const o = document.createElement("option");
    o.value = v;
    o.textContent = v === "" ? ((opts && opts.emptyLabel) || "なし") : (select.dataset.floor ? floorLabel(v) : v);
    select.appendChild(o);
  }
}

function initBulkSelects() {
  buildOptions($("bulk-discipline"), ["", ...DISCIPLINES], { unchanged: true, emptyLabel: "未選択" });
  buildOptions($("bulk-kind"), ["", ...KINDS], { unchanged: true, emptyLabel: "未選択" });
  $("bulk-floor").dataset.floor = "1";
  buildOptions($("bulk-floor"), FLOORS, { unchanged: true, emptyLabel: "なし" });
}

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []).filter(
    (f) => f.type === "application/pdf" || /\.pdf$/i.test(f.name));
  if (files.length === 0) {
    showScreen1Message("PDFファイルを選択してください。", "error");
    return;
  }
  showScreen1Message("アップロード中…（" + files.length + "ファイル）", "info");
  const form = new FormData();
  for (const f of files) form.append("files", f);
  let data;
  try {
    const resp = await fetch("/api/upload", { method: "POST", body: form });
    if (!resp.ok) throw await apiError(resp);
    data = await resp.json();
  } catch (err) {
    showScreen1Message("アップロードに失敗しました: " + err.message, "error");
    return;
  }
  state.session = data.session;
  state.uploadPages = Array.isArray(data.pages) ? data.pages : [];
  state.assignments = new Map();
  for (const p of state.uploadPages) {
    state.assignments.set(p.id, { discipline: "", kind: "", floor: "" });
  }
  state.selected = new Set();
  state.lastClickedIndex = null;
  showScreen1Message(
    state.uploadPages.length + "ページを読み込みました。各ページの種別・種類・階をふりわけてください。", "info");
  $("assign-area").hidden = state.uploadPages.length === 0;
  renderTable();
}

/* ペア状態の自動判定。
   「空調配管/空調ダクト × 平面図 × 階あり」は同階の「衛生配管 × 平面図」が相手。
   衛生配管・平面図・階ありの行は「除去の相手側」。それ以外は対象外。 */
function pairInfo(page) {
  const a = state.assignments.get(page.id) || { discipline: "", kind: "", floor: "" };
  const isPlanWithFloor = a.kind === "平面図" && a.floor !== "";
  if ((a.discipline === "空調配管" || a.discipline === "空調ダクト") && isPlanWithFloor) {
    const partners = state.uploadPages.filter((p) => {
      if (p.id === page.id) return false;
      const pa = state.assignments.get(p.id);
      return pa && pa.discipline === "衛生配管" && pa.kind === "平面図" && pa.floor === a.floor;
    });
    if (partners.length > 0) {
      const names = partners.map((p) => p.file + " p" + p.page).join("、");
      return { text: "ペア: " + names, cls: "pair-ok" };
    }
    return { text: "相手なし", cls: "pair-missing" };
  }
  if (a.discipline === "衛生配管" && isPlanWithFloor) {
    const referrers = state.uploadPages.filter((p) => {
      if (p.id === page.id) return false;
      const pa = state.assignments.get(p.id);
      return pa && (pa.discipline === "空調配管" || pa.discipline === "空調ダクト") &&
        pa.kind === "平面図" && pa.floor === a.floor;
    });
    return { text: "除去の相手側（" + referrers.length + "件から参照）", cls: "pair-host" };
  }
  return { text: "—", cls: "pair-na" };
}

function rowSelect(page, field, values, emptyLabel, isFloor) {
  const sel = document.createElement("select");
  sel.setAttribute("aria-label", field === "discipline" ? "種別" : field === "kind" ? "種類" : "階");
  if (isFloor) sel.dataset.floor = "1";
  buildOptions(sel, values, { emptyLabel });
  sel.value = state.assignments.get(page.id)[field];
  sel.addEventListener("change", () => {
    state.assignments.get(page.id)[field] = sel.value;
    refreshPairCells(); // ペア状態は他行にも波及するので全行分を更新
  });
  return sel;
}

function refreshPairCells() {
  for (const p of state.uploadPages) {
    const cell = document.querySelector('td.pair-cell[data-page-id="' + CSS.escape(String(p.id)) + '"]');
    if (!cell) continue;
    const info = pairInfo(p);
    cell.textContent = info.text;
    cell.className = "pair-cell " + info.cls;
  }
}

function updateSelectedCount() {
  $("selected-count").textContent = state.selected.size + "行選択中";
}

function renderTable() {
  const tbody = $("page-tbody");
  tbody.innerHTML = "";
  state.uploadPages.forEach((page, index) => {
    const tr = document.createElement("tr");
    if (state.selected.has(page.id)) tr.className = "selected-row";

    const tdCheck = document.createElement("td");
    tdCheck.className = "col-check";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selected.has(page.id);
    cb.setAttribute("aria-label", "この行を選択");
    cb.addEventListener("click", (ev) => {
      if (ev.shiftKey && state.lastClickedIndex !== null) {
        const [from, to] = [Math.min(state.lastClickedIndex, index),
                            Math.max(state.lastClickedIndex, index)];
        for (let i = from; i <= to; i++) {
          const id = state.uploadPages[i].id;
          if (cb.checked) state.selected.add(id); else state.selected.delete(id);
        }
      } else {
        if (cb.checked) state.selected.add(page.id); else state.selected.delete(page.id);
      }
      state.lastClickedIndex = index;
      renderTable();
    });
    tdCheck.appendChild(cb);
    tr.appendChild(tdCheck);

    const tdThumb = document.createElement("td");
    if (page.thumb_url) {
      const img = document.createElement("img");
      img.className = "thumb-img";
      img.src = page.thumb_url;
      img.alt = "";
      img.loading = "lazy";
      img.addEventListener("error", () => {
        const div = document.createElement("div");
        div.className = "thumb-none"; div.textContent = "画像なし";
        img.replaceWith(div);
      });
      tdThumb.appendChild(img);
    } else {
      const div = document.createElement("div");
      div.className = "thumb-none"; div.textContent = "画像なし";
      tdThumb.appendChild(div);
    }
    tr.appendChild(tdThumb);

    const tdFile = document.createElement("td");
    tdFile.className = "file-name";
    tdFile.textContent = page.file;
    tr.appendChild(tdFile);

    const tdPage = document.createElement("td");
    tdPage.className = "col-page";
    tdPage.textContent = "p" + page.page;
    tr.appendChild(tdPage);

    const tdTitle = document.createElement("td");
    tdTitle.className = "title-cell";
    if (page.title) {
      tdTitle.textContent = page.title;
    } else {
      tdTitle.innerHTML = '<span class="title-empty">（名称なし）</span>';
    }
    tr.appendChild(tdTitle);

    const tdDisc = document.createElement("td");
    tdDisc.appendChild(rowSelect(page, "discipline", ["", ...DISCIPLINES], "未選択", false));
    tr.appendChild(tdDisc);

    const tdKind = document.createElement("td");
    tdKind.appendChild(rowSelect(page, "kind", ["", ...KINDS], "未選択", false));
    tr.appendChild(tdKind);

    const tdFloor = document.createElement("td");
    tdFloor.appendChild(rowSelect(page, "floor", FLOORS, "なし", true));
    tr.appendChild(tdFloor);

    const tdPair = document.createElement("td");
    tdPair.dataset.pageId = String(page.id);
    const info = pairInfo(page);
    tdPair.className = "pair-cell " + info.cls;
    tdPair.textContent = info.text;
    tr.appendChild(tdPair);

    tbody.appendChild(tr);
  });
  updateSelectedCount();
}

function applyBulk(clear) {
  if (state.selected.size === 0) {
    showScreen1Message("先に対象の行を選択してください。", "error");
    return;
  }
  const bulk = {
    discipline: $("bulk-discipline").value,
    kind: $("bulk-kind").value,
    floor: $("bulk-floor").value,
  };
  for (const id of state.selected) {
    const a = state.assignments.get(id);
    if (!a) continue;
    if (clear) {
      a.discipline = ""; a.kind = ""; a.floor = "";
    } else {
      if (bulk.discipline !== UNCHANGED) a.discipline = bulk.discipline;
      if (bulk.kind !== UNCHANGED) a.kind = bulk.kind;
      if (bulk.floor !== UNCHANGED) a.floor = bulk.floor;
    }
  }
  renderTable();
}

async function runAnalyze() {
  if (!state.session || state.uploadPages.length === 0) return;
  const btn = $("analyze-btn");
  btn.disabled = true;
  $("analyze-progress").hidden = false;
  showScreen1Message("", "info");
  // 未ふりわけ（""）は契約の選択肢にないため「その他」として送る
  const assignments = state.uploadPages.map((p) => {
    const a = state.assignments.get(p.id);
    return {
      id: p.id,
      discipline: a.discipline || "その他",
      kind: a.kind || "その他",
      floor: a.floor || "",
    };
  });
  let data;
  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session: state.session, assignments }),
    });
    if (!resp.ok) throw await apiError(resp);
    data = await resp.json();
  } catch (err) {
    showScreen1Message("解析に失敗しました: " + err.message, "error");
    btn.disabled = false;
    $("analyze-progress").hidden = true;
    return;
  }
  btn.disabled = false;
  $("analyze-progress").hidden = true;
  state.resultPages = Array.isArray(data.pages) ? data.pages : [];
  state.warnings = Array.isArray(data.warnings) ? data.warnings : [];
  if (state.resultPages.length === 0) {
    showScreen1Message("解析結果が空でした。" +
      (state.warnings.length ? " 警告: " + state.warnings.join(" / ") : ""), "error");
    return;
  }
  openResultView();
}

/* ================= 画面2: 結果ビュー ================= */

function currentPage() {
  return state.resultPages[state.currentIndex] || null;
}

function openResultView() {
  $("screen1").hidden = true;
  $("screen2").hidden = false;
  // ページ切替プルダウン
  const sel = $("page-select");
  sel.innerHTML = "";
  state.resultPages.forEach((p, i) => {
    const o = document.createElement("option");
    o.value = String(i);
    o.textContent = p.file + " p" + p.page + (p.title ? " — " + p.title : "");
    sel.appendChild(o);
  });
  renderWarnings();
  showPage(0);
}

function renderWarnings() {
  const bar = $("warnings-bar");
  if (!state.warnings.length) { bar.hidden = true; bar.innerHTML = ""; return; }
  bar.hidden = false;
  bar.innerHTML = '<span class="warnings-title">警告</span><ul>' +
    state.warnings.map((w) => "<li>" + esc(w) + "</li>").join("") + "</ul>";
}

function showPage(index) {
  if (index < 0 || index >= state.resultPages.length) return;
  state.currentIndex = index;
  state.selectedClusterId = null;
  state.pickedUnitId = null;
  const page = currentPage();
  state.unitById = new Map((page.units || []).map((u) => [u.id, u]));
  $("page-select").value = String(index);
  $("prev-page-btn").disabled = index === 0;
  $("next-page-btn").disabled = index === state.resultPages.length - 1;
  updateLayerAvailability(page);
  renderPageInfo(page);
  setViewerStatus("");
  // ページ画像を読み込む（読み込み完了後にグループのサムネイルも作る）
  state.image = null;
  state.imageReady = false;
  fitView();
  draw();
  renderGroupList();
  if (page.image_url) {
    const img = new Image();
    img.onload = () => {
      if (currentPage() !== page) return; // 既に別ページへ移動済み
      state.image = img;
      state.imageReady = true;
      fitView();
      draw();
      renderGroupList(); // 実画像からサムネイルを切り出す
    };
    img.onerror = () => {
      if (currentPage() !== page) return;
      setViewerStatus("ページ画像を読み込めませんでした。");
      draw();
    };
    img.src = page.image_url;
  }
}

/* データがないレイヤーは「対象外」として無効表示 */
function updateLayerAvailability(page) {
  const avail = {
    pipe: Array.isArray(page.pipe_runs) && page.pipe_runs.length > 0,
    duct: Array.isArray(page.duct_runs) && page.duct_runs.length > 0,
    text: Array.isArray(page.texts) && page.texts.length > 0,
    grid: !!(page.grid && ((page.grid.v || []).length || (page.grid.h || []).length)),
  };
  for (const key of Object.keys(avail)) {
    const input = $("layer-" + key);
    const wrap = $("layer-" + key + "-wrap");
    input.disabled = !avail[key];
    wrap.classList.toggle("disabled", !avail[key]);
    let badge = wrap.querySelector(".na-badge");
    if (!avail[key] && !badge) {
      badge = document.createElement("span");
      badge.className = "na-badge";
      badge.textContent = "対象外";
      wrap.appendChild(badge);
    } else if (avail[key] && badge) {
      badge.remove();
    }
  }
  renderLegends(page);
}

function renderLegends(page) {
  const pipeLegend = $("pipe-legend");
  if (state.layers.pipe && (page.pipe_runs || []).length) {
    const systems = [...new Set(page.pipe_runs.map((r) => r.system))];
    pipeLegend.hidden = false;
    pipeLegend.innerHTML = systems.map((s) =>
      '<span class="legend-item"><span class="legend-swatch" style="background:' +
      (PIPE_COLORS[s] || "#666") + '"></span>' + esc(s) + "配管</span>").join("");
  } else {
    pipeLegend.hidden = true;
    pipeLegend.innerHTML = "";
  }
  const ductLegend = $("duct-legend");
  if (state.layers.duct && (page.duct_runs || []).length) {
    const systems = [...new Set(page.duct_runs.map((r) => r.system))];
    ductLegend.hidden = false;
    ductLegend.innerHTML = systems.map((s) =>
      '<span class="legend-item"><span class="legend-swatch" style="background:' +
      (DUCT_COLORS[s] || "#666") + '"></span>' + esc(s) + "</span>").join("");
  } else {
    ductLegend.hidden = true;
    ductLegend.innerHTML = "";
  }
}

function formatStatValue(v) {
  if (v === null || v === undefined) return "—";
  if (typeof v === "boolean") return v ? "はい" : "いいえ";
  if (typeof v === "number") return v.toLocaleString("ja-JP");
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

function renderPageInfo(page) {
  const rows = [];
  rows.push(["ファイル", page.file + " p" + page.page]);
  if (page.title) rows.push(["図面名称", page.title]);
  rows.push(["ふりわけ",
    (page.discipline || "—") + " / " + (page.kind || "—") + " / " + floorLabel(page.floor)]);
  if (page.overlay) {
    const ov = page.overlay;
    let text = "相手: " + (ov.partner || "—") + "、除去 " +
      (typeof ov.removed === "number" ? ov.removed.toLocaleString("ja-JP") : ov.removed) + "本";
    if (ov.verdict && ov.verdict !== "OK") {
      text += '（<span class="overlay-bad">' + esc(ov.verdict) + "</span>）";
      rows.push(["重ね合わせ除去", text, true]);
    } else {
      rows.push(["重ね合わせ除去", text]);
    }
  } else {
    rows.push(["重ね合わせ除去", "なし"]);
  }
  const stats = page.stats || {};
  for (const key of Object.keys(stats)) {
    rows.push([key, formatStatValue(stats[key])]);
  }
  $("page-info").innerHTML =
    '<div class="info-title">' + esc(page.file) + " p" + esc(page.page) + "</div>" +
    "<dl>" + rows.map(([k, v, raw]) =>
      "<dt>" + esc(k) + "</dt><dd>" + (raw ? v : esc(v)) + "</dd>").join("") + "</dl>";
}

/* ---- パターン／漏れの判定 ---- */

function patternClusters(page) {
  return (page.clusters || [])
    .filter((c) => (typeof c.count === "number" ? c.count : (c.unit_ids || []).length) >= state.minCount)
    .sort((a, b) => (b.count || 0) - (a.count || 0));
}

function patternMemberIds(page) {
  const ids = new Set();
  for (const c of patternClusters(page)) {
    for (const id of c.unit_ids || []) ids.add(id);
  }
  return ids;
}

/* 漏れ = パターンに属さず、パターンメンバーの付属でもないユニット。
   見えない要素を除外ONのときは invisible を対象から外す。 */
function leakUnits(page) {
  const members = patternMemberIds(page);
  return (page.units || []).filter((u) => {
    if (state.layers.excludeInvisible && u.invisible) return false;
    if (members.has(u.id)) return false;
    if (u.attachment && u.host != null && members.has(u.host)) return false;
    return true;
  });
}

function clusterUnits(page, cluster) {
  return (cluster.unit_ids || [])
    .map((id) => state.unitById.get(id))
    .filter((u) => u && !(state.layers.excludeInvisible && u.invisible));
}

/* ---- グループ一覧（サムネイルは実メンバーからページ画像を切り出す） ---- */

function makeThumbnail(unit) {
  const canvas = document.createElement("canvas");
  canvas.className = "group-thumb";
  canvas.width = 152; canvas.height = 112; // 表示 76x56 の2倍
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const page = currentPage();
  if (!unit || !state.imageReady || !state.image || !page) {
    ctx.fillStyle = "#8a94a3";
    ctx.font = "20px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("…", canvas.width / 2, canvas.height / 2 + 7);
    return canvas;
  }
  const sx = state.image.naturalWidth / page.width;
  const sy = state.image.naturalHeight / page.height;
  const [x0, y0, x1, y1] = unit.bbox;
  const padX = Math.max((x1 - x0) * 0.25, 4);
  const padY = Math.max((y1 - y0) * 0.25, 4);
  const cx0 = Math.max(0, (x0 - padX) * sx);
  const cy0 = Math.max(0, (y0 - padY) * sy);
  const cx1 = Math.min(state.image.naturalWidth, (x1 + padX) * sx);
  const cy1 = Math.min(state.image.naturalHeight, (y1 + padY) * sy);
  const cw = Math.max(1, cx1 - cx0);
  const ch = Math.max(1, cy1 - cy0);
  const scale = Math.min(canvas.width / cw, canvas.height / ch);
  const dw = cw * scale, dh = ch * scale;
  ctx.drawImage(state.image, cx0, cy0, cw, ch,
    (canvas.width - dw) / 2, (canvas.height - dh) / 2, dw, dh);
  return canvas;
}

function renderGroupList() {
  const page = currentPage();
  const list = $("group-list");
  list.innerHTML = "";
  if (!page) return;
  const clusters = patternClusters(page);
  $("group-count-note").textContent =
    "（" + state.minCount + "件以上: " + clusters.length + "グループ）";
  if (clusters.length === 0) {
    const div = document.createElement("div");
    div.className = "group-empty";
    div.textContent = state.minCount + "件以上の繰り返しグループはありません。";
    list.appendChild(div);
    return;
  }
  for (const cluster of clusters) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "group-item" + (state.selectedClusterId === cluster.id ? " active" : "");
    btn.setAttribute("aria-pressed", state.selectedClusterId === cluster.id ? "true" : "false");
    const firstUnit = (cluster.unit_ids || [])
      .map((id) => state.unitById.get(id)).find((u) => u);
    btn.appendChild(makeThumbnail(firstUnit));
    const meta = document.createElement("span");
    meta.className = "group-meta";
    const kindLabel = cluster.kind === "tag" ? "タグ" : "記号";
    meta.innerHTML =
      '<span class="group-count">' + esc(cluster.count) + '件</span>' +
      '<span class="group-kind">' + kindLabel + "</span>" +
      '<div class="group-sub">' +
      (state.selectedClusterId === cluster.id ? "ハイライト中（クリックで解除）" : "クリックでハイライト") +
      "</div>";
    btn.appendChild(meta);
    btn.addEventListener("click", () => {
      state.selectedClusterId =
        state.selectedClusterId === cluster.id ? null : cluster.id;
      state.pickedUnitId = null;
      renderGroupList();
      draw();
    });
    list.appendChild(btn);
  }
}

/* ---- canvas 描画 ---- */

function fitView() {
  const page = currentPage();
  const viewer = $("viewer");
  if (!page || !viewer.clientWidth || !viewer.clientHeight) return;
  const scale = Math.min(viewer.clientWidth / page.width, viewer.clientHeight / page.height) * 0.98;
  state.view.scale = scale;
  state.view.tx = (viewer.clientWidth - page.width * scale) / 2;
  state.view.ty = (viewer.clientHeight - page.height * scale) / 2;
}

function setViewerStatus(text) {
  const el = $("viewer-status");
  el.hidden = !text;
  el.textContent = text || "";
}

/* segments 配列を1本のパスにまとめて描く（大量でも固まらないように） */
function strokeSegments(ctx, segments, color, widthPt) {
  if (!segments.length) return;
  ctx.beginPath();
  for (const s of segments) {
    ctx.moveTo(s[0], s[1]);
    ctx.lineTo(s[2], s[3]);
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = widthPt;
  ctx.lineCap = "round";
  ctx.stroke();
}

function drawUnits(ctx, units, color, fillAlpha) {
  if (!units.length) return;
  const px = 1 / state.view.scale; // 画面1px相当のpt
  // bbox の塗り（一括パス）
  ctx.beginPath();
  for (const u of units) {
    const [x0, y0, x1, y1] = u.bbox;
    ctx.rect(x0, y0, Math.max(x1 - x0, px), Math.max(y1 - y0, px));
  }
  ctx.fillStyle = color;
  ctx.globalAlpha = fillAlpha;
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.4 * px;
  ctx.stroke();
  // 実線分（一括パス）
  const segs = [];
  for (const u of units) for (const s of u.segs || []) segs.push(s);
  strokeSegments(ctx, segs, color, 1.6 * px);
}

function draw() {
  const canvas = $("drawing-canvas");
  const viewer = $("viewer");
  const page = currentPage();
  if (!page || $("screen2").hidden) return;
  const dpr = window.devicePixelRatio || 1;
  const w = viewer.clientWidth, h = viewer.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#3a4149";
  ctx.fillRect(0, 0, w, h);

  const { scale, tx, ty } = state.view;
  if (state.imageReady && state.image) {
    ctx.drawImage(state.image, tx, ty, page.width * scale, page.height * scale);
  } else {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(tx, ty, page.width * scale, page.height * scale);
    ctx.fillStyle = "#5b6675";
    ctx.font = "14px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("ページ画像を読み込み中…", tx + page.width * scale / 2, ty + page.height * scale / 2);
  }

  // ここからページ座標(pt)で描く
  ctx.setTransform(dpr * scale, 0, 0, dpr * scale, dpr * tx, dpr * ty);
  const px = 1 / scale;
  const layers = state.layers;

  if (layers.grid && page.grid) {
    ctx.beginPath();
    for (const x of page.grid.v || []) { ctx.moveTo(x, 0); ctx.lineTo(x, page.height); }
    for (const y of page.grid.h || []) { ctx.moveTo(0, y); ctx.lineTo(page.width, y); }
    ctx.strokeStyle = GRID_COLOR;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1 * px;
    ctx.setLineDash([6 * px, 4 * px]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  }

  if (layers.duct) {
    const bySystem = new Map();
    for (const run of page.duct_runs || []) {
      if (!bySystem.has(run.system)) bySystem.set(run.system, []);
      for (const s of run.segments || []) bySystem.get(run.system).push(s);
    }
    for (const [system, segs] of bySystem) {
      strokeSegments(ctx, segs, DUCT_COLORS[system] || "#666666", 2.2 * px);
    }
  }

  if (layers.pipe) {
    const bySystem = new Map();
    for (const run of page.pipe_runs || []) {
      if (!bySystem.has(run.system)) bySystem.set(run.system, []);
      for (const s of run.segments || []) bySystem.get(run.system).push(s);
    }
    for (const [system, segs] of bySystem) {
      strokeSegments(ctx, segs, PIPE_COLORS[system] || "#666666", 2.2 * px);
    }
  }

  if (layers.text) {
    ctx.strokeStyle = TEXT_COLOR;
    ctx.lineWidth = 1 * px;
    ctx.fillStyle = TEXT_COLOR;
    ctx.font = (11 * px) + "px sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    for (const t of page.texts || []) {
      const [x0, y0, x1, y1] = t.bbox;
      ctx.strokeRect(x0, y0, Math.max(x1 - x0, px), Math.max(y1 - y0, px));
      if (t.text) ctx.fillText(t.text, x0, y0 - 1 * px);
    }
  }

  if (layers.leak) {
    drawUnits(ctx, leakUnits(page), LEAK_COLOR, 0.16);
  }

  if (state.selectedClusterId != null) {
    const cluster = (page.clusters || []).find((c) => c.id === state.selectedClusterId);
    if (cluster) drawUnits(ctx, clusterUnits(page, cluster), HIGHLIGHT_COLOR, 0.22);
  }

  if (state.pickedUnitId != null) {
    const u = state.unitById.get(state.pickedUnitId);
    if (u && !(layers.excludeInvisible && u.invisible)) {
      drawUnits(ctx, [u], "#111827", 0.1);
    }
  }
}

/* ---- ズーム・パン・クリック判定 ---- */

function zoomAt(cx, cy, factor) {
  const v = state.view;
  const newScale = Math.min(20, Math.max(0.02, v.scale * factor));
  const ratio = newScale / v.scale;
  v.tx = cx - (cx - v.tx) * ratio;
  v.ty = cy - (cy - v.ty) * ratio;
  v.scale = newScale;
  draw();
}

function initViewerEvents() {
  const canvas = $("drawing-canvas");
  let drag = null;

  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const rect = canvas.getBoundingClientRect();
    zoomAt(ev.clientX - rect.left, ev.clientY - rect.top,
      ev.deltaY < 0 ? 1.15 : 1 / 1.15);
  }, { passive: false });

  canvas.addEventListener("pointerdown", (ev) => {
    drag = { x: ev.clientX, y: ev.clientY, tx: state.view.tx, ty: state.view.ty, moved: false };
    canvas.setPointerCapture(ev.pointerId);
    canvas.classList.add("dragging");
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (!drag) return;
    const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
    if (drag.moved) {
      state.view.tx = drag.tx + dx;
      state.view.ty = drag.ty + dy;
      draw();
    }
  });
  canvas.addEventListener("pointerup", (ev) => {
    canvas.classList.remove("dragging");
    const wasDrag = drag && drag.moved;
    drag = null;
    if (!wasDrag) pickUnit(ev);
  });
  canvas.addEventListener("pointercancel", () => {
    drag = null;
    canvas.classList.remove("dragging");
  });

  $("zoom-in-btn").addEventListener("click", () => {
    const r = $("viewer").getBoundingClientRect();
    zoomAt(r.width / 2, r.height / 2, 1.3);
  });
  $("zoom-out-btn").addEventListener("click", () => {
    const r = $("viewer").getBoundingClientRect();
    zoomAt(r.width / 2, r.height / 2, 1 / 1.3);
  });
  $("zoom-fit-btn").addEventListener("click", () => { fitView(); draw(); });

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(draw, 80);
  });
}

/* 図面クリックでユニットを拾う。見えない要素を除外ONなら invisible は判定しない。 */
function pickUnit(ev) {
  const page = currentPage();
  if (!page) return;
  const rect = $("drawing-canvas").getBoundingClientRect();
  const x = (ev.clientX - rect.left - state.view.tx) / state.view.scale;
  const y = (ev.clientY - rect.top - state.view.ty) / state.view.scale;
  let best = null, bestArea = Infinity;
  for (const u of page.units || []) {
    if (state.layers.excludeInvisible && u.invisible) continue;
    const [x0, y0, x1, y1] = u.bbox;
    if (x >= x0 && x <= x1 && y >= y0 && y <= y1) {
      const area = Math.max(x1 - x0, 1) * Math.max(y1 - y0, 1);
      if (area < bestArea) { bestArea = area; best = u; }
    }
  }
  if (!best) {
    state.pickedUnitId = null;
    setViewerStatus("");
    draw();
    return;
  }
  state.pickedUnitId = best.id;
  const members = patternMemberIds(page);
  let label;
  if (best.cluster != null && members.has(best.id)) {
    const c = (page.clusters || []).find((cl) => cl.id === best.cluster);
    label = "繰り返しグループのメンバー（" + (c ? c.count + "件" : "") + "）";
  } else if (best.attachment && best.host != null && members.has(best.host)) {
    label = "パターンメンバーの付属要素";
  } else {
    label = "漏れ（どの繰り返しグループにも属していません）";
  }
  setViewerStatus(label + (best.invisible ? "／見えない要素" : ""));
  draw();
}

/* ================= 初期化 ================= */

function init() {
  initBulkSelects();

  const dropZone = $("drop-zone");
  const fileInput = $("file-input");
  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); fileInput.click(); }
  });
  fileInput.addEventListener("change", () => {
    uploadFiles(fileInput.files);
    fileInput.value = "";
  });
  for (const type of ["dragenter", "dragover"]) {
    dropZone.addEventListener(type, (ev) => {
      ev.preventDefault();
      dropZone.classList.add("drag-over");
    });
  }
  for (const type of ["dragleave", "drop"]) {
    dropZone.addEventListener(type, (ev) => {
      ev.preventDefault();
      dropZone.classList.remove("drag-over");
    });
  }
  dropZone.addEventListener("drop", (ev) => {
    uploadFiles(ev.dataTransfer && ev.dataTransfer.files);
  });

  $("select-all-btn").addEventListener("click", () => {
    for (const p of state.uploadPages) state.selected.add(p.id);
    renderTable();
  });
  $("select-none-btn").addEventListener("click", () => {
    state.selected.clear();
    renderTable();
  });
  $("keyword-select-btn").addEventListener("click", () => {
    const kw = $("keyword-input").value.trim();
    if (!kw) {
      showScreen1Message("キーワードを入力してください。", "error");
      return;
    }
    let hit = 0;
    for (const p of state.uploadPages) {
      if ((p.title || "").includes(kw)) { state.selected.add(p.id); hit++; }
    }
    renderTable();
    showScreen1Message("図面名称に「" + kw + "」を含む " + hit + "行を選択しました。", "info");
  });
  $("keyword-input").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") $("keyword-select-btn").click();
  });
  $("bulk-apply-btn").addEventListener("click", () => applyBulk(false));
  $("bulk-clear-btn").addEventListener("click", () => applyBulk(true));
  $("analyze-btn").addEventListener("click", runAnalyze);

  $("back-btn").addEventListener("click", () => {
    $("screen2").hidden = true;
    $("screen1").hidden = false;
    if (state.warnings.length) {
      showScreen1Message("警告:\n" + state.warnings.join("\n"), "info");
    }
  });
  $("page-select").addEventListener("change", (ev) => showPage(Number(ev.target.value)));
  $("prev-page-btn").addEventListener("click", () => showPage(state.currentIndex - 1));
  $("next-page-btn").addEventListener("click", () => showPage(state.currentIndex + 1));
  $("min-count-select").addEventListener("change", (ev) => {
    state.minCount = Number(ev.target.value);
    // 最小件数を上げて対象外になったグループのハイライトは解除
    const page = currentPage();
    if (page && state.selectedClusterId != null &&
        !patternClusters(page).some((c) => c.id === state.selectedClusterId)) {
      state.selectedClusterId = null;
    }
    renderGroupList();
    draw();
  });

  const layerBindings = [
    ["layer-leak", "leak"], ["layer-pipe", "pipe"], ["layer-duct", "duct"],
    ["layer-text", "text"], ["layer-grid", "grid"],
    ["layer-exclude-invisible", "excludeInvisible"],
  ];
  for (const [id, key] of layerBindings) {
    $(id).addEventListener("change", (ev) => {
      state.layers[key] = ev.target.checked;
      const page = currentPage();
      if (page) renderLegends(page);
      draw();
    });
  }

  initViewerEvents();
}

document.addEventListener("DOMContentLoaded", init);
