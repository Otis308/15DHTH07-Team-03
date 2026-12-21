/* ==========================================================================
   app.js — Điều khiển 4 tab (Playground / Dữ liệu / Thử nghiệm & Huấn luyện /
   Báo cáo), gọi API FastAPI thật, không alert(), toast tự ẩn thay banner.
   ========================================================================== */
"use strict";

const PG_N_SAMPLE = 2500;
const TRAIN_N_MAU_MAX = 5000;
const TRAIN_POLL_MS = 400;
const PG_CLUSTER_DEBOUNCE_MS = 250;
const PG_PCA_DEBOUNCE_MS = 250;
const PG_FETCH_TIMEOUT_MS = 15000;
/* cluster chạy PAM/K-Means NumPy thật ở backend trong luồng threadpool không hủy
   được giữa chừng bằng AbortController — cho thời gian dài hơn (25–30s) để
   trường hợp chuan_hoa=false (nhiều bước SWAP hơn, có lúc ~9–10s) không bị ngắt oan. */
const PG_CLUSTER_TIMEOUT_MS = 28000;

const APP = {
  tab: "playground",
  thongKe: null,
  featureLabels: {},

  pg: {
    loaded: false,
    beans: [],
    bounds: null,
    k: 7, d: 16, std: true, outlier: false,
    highlightVariety: null,
    vp: { scale: 1, ox: 0, oy: 0 },
    result: null,
    cleanCenters: null,
    phuongSai: null,
    pcaDetail: null,
    pcaReqId: 0,
    showBands: false,
    drawerOpen: false,
    selectedMedoid: 0,
    pamDraw: null,
    hoverPoint: null,
  },

  dl: { loaded: false, sampleFull: false, sampleData: null },

  tr: {
    predictModelsLoaded: false,
    currentSample: null,
    featDirty: false,
    trainPolling: null,
  },

  rep: { loaded: false, results: null, dim: 16, kTableRows: [] },
};

/* ---------------------------------- Utils ---------------------------------- */
function $(sel, root) { return (root || document).querySelector(sel); }
function $all(sel, root) { return Array.from((root || document).querySelectorAll(sel)); }

function fmt(v, d) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number(v).toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });
}

function toast(message, kind) {
  const stack = $("#toastStack");
  const el = document.createElement("div");
  el.className = "toast" + (kind ? ` is-${kind}` : "");
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => el.remove(), 3000);
}

async function apiGet(url, signal) {
  const res = await fetch(url, { signal });
  if (!res.ok) {
    let detail = res.statusText;
    try { const j = await res.json(); if (j.detail) detail = j.detail; } catch (_e) { /* no body */ }
    throw new Error(detail);
  }
  return res.json();
}

/**
 * Hàng đợi "single-flight" kiểu hủy-rồi-thay (dùng cho luồng `pca`, vốn luôn
 * nhanh — 60–160ms — nên hủy request cũ khi có request mới là an toàn): hủy
 * ngay (AbortController) request trước đó của cùng luồng trước khi gửi request
 * mới, và luôn có timeout — để không bao giờ tồn tại quá 1 request của cùng
 * luồng đang bay cùng lúc (tránh cạn 6 kết nối HTTP/1.1).
 * Luồng `cluster` KHÔNG dùng kiểu này nữa (xem queuePlaygroundCluster/
 * runPlaygroundCluster bên dưới): vì abort() ở trình duyệt không dừng được
 * phép tính NumPy đang chạy ở backend, hủy-rồi-thay chỉ khiến nhiều job PAM
 * chạy chồng nhau ở backend mà không ích gì — nên đổi sang single-flight kiểu
 * gộp yêu cầu (isFetching + pendingParams): không bao giờ gửi quá 1 request
 * cluster cùng lúc, và khi đang bận thì chỉ ghi nhớ tham số mới nhất để gửi
 * đúng 1 lần ngay sau khi request hiện tại kết thúc.
 */
function makeSingleFlight(label) {
  let controller = null;
  return {
    begin() {
      if (controller) controller.abort();
      controller = new AbortController();
      const mine = controller;
      const timeoutId = setTimeout(() => mine.abort(), PG_FETCH_TIMEOUT_MS);
      return {
        signal: mine.signal,
        finish() {
          clearTimeout(timeoutId);
          if (controller === mine) controller = null;
        },
      };
    },
    reportError(e) {
      if (e && e.name === "AbortError") return;
      console.error(`[${label}]`, e);
    },
  };
}

async function apiPost(url, body, signal) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
    signal,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { const j = await res.json(); if (j.detail) detail = j.detail; } catch (_e) { /* no body */ }
    throw new Error(detail);
  }
  return res.json();
}

function debounce(fn, ms) {
  let t = null;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

let resultsPromise = null;
async function ensureResultsLoaded() {
  if (APP.rep.results) return APP.rep.results;
  if (!resultsPromise) {
    resultsPromise = apiGet("/api/results").then((d) => { APP.rep.results = d; return d; });
  }
  return resultsPromise;
}

function buildKCurveSeries(d) {
  const rows = APP.rep.results.bang_truoc_sau.filter((r) => Number(r.d) === d);
  const pamRows = {}, kmRows = {};
  rows.forEach((r) => {
    if (r.thuat_toan === "pam") pamRows[Number(r.kc)] = r;
    else if (r.thuat_toan === "kmeans") kmRows[Number(r.kc)] = r;
  });
  const kArr = Array.from(new Set([...Object.keys(pamRows), ...Object.keys(kmRows)].map(Number))).sort((a, b) => a - b);
  const ariPam = kArr.map((k) => (pamRows[k] ? pamRows[k].ari_sach_mean : 0));
  const ariKm = kArr.map((k) => (kmRows[k] ? kmRows[k].ari_sach_mean : 0));
  const sil = kArr.map((k) => (pamRows[k] ? pamRows[k].sil_sach_mean : 0));
  const sd = {
    pam: kArr.map((k) => (pamRows[k] ? pamRows[k].ari_sach_std : 0)),
    km: kArr.map((k) => (kmRows[k] ? kmRows[k].ari_sach_std : 0)),
    sil: kArr.map((k) => (pamRows[k] ? pamRows[k].sil_sach_std : 0)),
  };
  return { kArr, ariPam, ariKm, sil, sd };
}

/* ---------------------------------- Bootstrap ---------------------------------- */
async function bootstrap() {
  try {
    const health = await apiGet("/api/health");
    setStatus(true, `Sẵn sàng · ${fmt(health.so_mau, 0)} hạt`);
  } catch (e) {
    setStatus(false, "Mất kết nối máy chủ");
    toast("Không thể kết nối máy chủ: " + e.message, "error");
  }
  try {
    APP.thongKe = await apiGet("/api/thong_ke");
    (APP.thongKe.bang_dac_trung || []).forEach((r) => {
      APP.featureLabels[r.cot] = { ten_viet: r.ten_viet, don_vi: r.don_vi };
    });
  } catch (e) {
    toast("Không tải được thống kê dữ liệu: " + e.message, "error");
  }
  wireGlobalUI();
  wirePlayground();
  wireData();
  wireTrainTab();
  wireReportTab();
  activateTab("playground");
}

function setStatus(ok, text) {
  const pill = $("#statusPill");
  pill.classList.toggle("is-error", !ok);
  $("#statusText").textContent = text;
}

document.addEventListener("DOMContentLoaded", bootstrap);

/* ---------------------------------- Shell: tabs, quick help, subtabs ---------------------------------- */
function wireGlobalUI() {
  $all(".navtab").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });

  $("#btnQuickHelp").addEventListener("click", () => { $("#quickHelpOverlay").hidden = false; });
  $("#quickHelpClose").addEventListener("click", () => { $("#quickHelpOverlay").hidden = true; });
  $("#quickHelpOverlay").addEventListener("click", (e) => {
    if (e.target.id === "quickHelpOverlay") $("#quickHelpOverlay").hidden = true;
  });

  wireSubtabGroup("[data-subtab]", "subtab");
  wireSubtabGroup("[data-subtab2]", "subtab2");
  wireSubtabGroup("[data-subtab3]", "subtab3");

  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    closeDrawer();
    $("#quickHelpOverlay").hidden = true;
    $("#repCsvMenu").hidden = true;
  });
}

function wireSubtabGroup(btnSel, dataKey) {
  const bodyKey = dataKey + "Body";
  $all(btnSel).forEach((btn) => {
    btn.addEventListener("click", () => {
      const val = btn.dataset[dataKey];
      $all(btnSel).forEach((b) => b.classList.toggle("is-active", b === btn));
      $all(`[data-${dataKey.replace(/([A-Z])/g, "-$1").toLowerCase()}-body]`).forEach((b) => {
        b.classList.toggle("is-active", b.dataset[bodyKey] === val);
      });
      if (dataKey === "subtab" && val === "pca") redrawPgPcaCharts();
    });
  });
}

function activateTab(name) {
  APP.tab = name;
  $all(".navtab").forEach((b) => b.classList.toggle("is-active", b.dataset.tab === name));
  $all(".tabpanel").forEach((p) => p.classList.toggle("is-active", p.id === "tab-" + name));
  if (name === "playground" && !APP.pg.loaded) loadPlaygroundBase();
  if (name === "data" && !APP.dl.loaded) loadDataTab();
  if (name === "train" && !APP.tr.predictModelsLoaded) initTrainTab();
  if (name === "report" && !APP.rep.loaded) loadReportTab();
}

/* =========================================================================
   TAB 1 — PLAYGROUND TƯƠNG TÁC
   ========================================================================= */
function wirePlayground() {
  const legend = $("#pgLegend");
  BEAN_ORDER.forEach((variety) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.dataset.variety = variety;
    chip.innerHTML = `<span class="dot" style="background:${beanColor(variety)}"></span>${variety}`;
    chip.addEventListener("click", () => {
      APP.pg.highlightVariety = APP.pg.highlightVariety === variety ? null : variety;
      renderVarietyChips();
      redrawPgScatter();
    });
    legend.appendChild(chip);
  });
  renderVarietyChips();
  $("#pgLegendAll").addEventListener("click", () => {
    APP.pg.highlightVariety = null;
    renderVarietyChips();
    redrawPgScatter();
  });

  const kSlider = $("#pgK"), dSlider = $("#pgD");
  kSlider.addEventListener("input", () => {
    APP.pg.k = Number(kSlider.value);
    $("#pgKLabel").textContent = `k = ${APP.pg.k}`;
    redrawPgCurveChart();
    schedulePgCluster();
  });
  dSlider.addEventListener("input", () => {
    APP.pg.d = Number(dSlider.value);
    $("#pgDLabel").textContent = `d = ${APP.pg.d}`;
    redrawPgPcaCharts();
    schedulePgCluster();
    schedulePgPcaDetail();
  });
  $("#pgStd").addEventListener("change", () => {
    APP.pg.std = $("#pgStd").checked;
    $("#pgStdNote").hidden = APP.pg.std;
    schedulePgCluster();
  });
  $("#pgOutlier").addEventListener("change", () => {
    APP.pg.outlier = $("#pgOutlier").checked;
    schedulePgCluster();
  });
  $("#pgReset").addEventListener("click", () => {
    kSlider.value = "7"; dSlider.value = "16";
    APP.pg.k = 7; APP.pg.d = 16; APP.pg.std = true; APP.pg.outlier = false;
    $("#pgStd").checked = true; $("#pgOutlier").checked = false;
    $("#pgKLabel").textContent = "k = 7";
    $("#pgDLabel").textContent = "d = 16";
    $("#pgStdNote").hidden = true;
    resetPgView();
    redrawPgPcaCharts();
    redrawPgCurveChart();
    schedulePgCluster();
    schedulePgPcaDetail();
  });

  $("#pgBandsToggle").addEventListener("click", () => {
    APP.pg.showBands = !APP.pg.showBands;
    $("#pgBandsToggle").setAttribute("aria-pressed", String(APP.pg.showBands));
    redrawPgCurveChart();
  });

  $("#pgResetView").addEventListener("click", resetPgView);
  $("#pgDrawerClose").addEventListener("click", closeDrawer);
  $("#pgDrawerOverlay").addEventListener("click", closeDrawer);

  wireScatterPanZoom($("#pgCanvasKm"));
  wireScatterPanZoom($("#pgCanvasPam"));
  wirePamHover();

  window.addEventListener("resize", debounce(() => redrawPgScatter(), 120));
}

function renderVarietyChips() {
  $all("#pgLegend .chip").forEach((c) => c.classList.toggle("is-active", c.dataset.variety === APP.pg.highlightVariety));
  $("#pgLegendAll").classList.toggle("is-active", !APP.pg.highlightVariety);
}

async function loadPlaygroundBase() {
  APP.pg.loaded = true;
  try {
    const data = await apiGet(`/api/screen6_data?n_sample=${PG_N_SAMPLE}`);
    APP.pg.beans = data.beans;
    APP.pg.bounds = computeBounds(data.beans.map((b) => ({ x: b.pc[0], y: b.pc[1] })));
  } catch (e) {
    toast("Không tải được dữ liệu Playground: " + e.message, "error");
    return;
  }
  try {
    APP.pg.phuongSai = await apiGet("/api/phuong_sai");
  } catch (e) {
    toast("Không tải được phổ phương sai PCA: " + e.message, "error");
  }
  redrawPgPcaCharts();
  redrawPgCurveChart();
  queuePlaygroundCluster();
  schedulePgPcaDetail(true);
}

const schedulePgCluster = debounce(() => queuePlaygroundCluster(), PG_CLUSTER_DEBOUNCE_MS);

/* Single-flight kiểu gộp yêu cầu cho luồng `cluster` (xem giải thích ở
   makeSingleFlight phía trên): isFetching chặn mọi request cluster thứ hai
   trong khi request hiện tại còn đang chạy; pendingParams chỉ giữ tham số mới
   nhất (k/d/chuan_hoa/outlier) cần chạy tiếp — khi request hiện tại kết thúc
   (dù thành công hay lỗi), nếu còn pendingParams thì gửi đúng 1 request nữa
   với tham số mới nhất đó. */
let pgClusterFetching = false;
let pgClusterPendingParams = null;

function queuePlaygroundCluster() {
  const params = { k: APP.pg.k, d: APP.pg.d, std: APP.pg.std, outlier: APP.pg.outlier };
  if (pgClusterFetching) {
    pgClusterPendingParams = params;
    return;
  }
  runPlaygroundCluster(params);
}

async function runPlaygroundCluster(params) {
  pgClusterFetching = true;
  const { k, d, std, outlier } = params;
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), PG_CLUSTER_TIMEOUT_MS);
  try {
    const calls = [apiPost("/api/screen6/cluster", { k, d, chuan_hoa: std, co_ngoai_lai: outlier, n_sample: PG_N_SAMPLE }, controller.signal)];
    if (outlier) {
      calls.push(apiPost("/api/screen6/cluster", { k, d, chuan_hoa: std, co_ngoai_lai: false, n_sample: PG_N_SAMPLE }, controller.signal));
    }
    const resolved = await Promise.all(calls);
    APP.pg.result = resolved[0];
    APP.pg.cleanCenters = outlier ? resolved[1].km_centroids_2d : null;
    if (APP.pg.drawerOpen && APP.pg.selectedMedoid >= APP.pg.result.k) {
      APP.pg.selectedMedoid = 0;
    }
    renderPgAfterCluster();
  } catch (e) {
    if (e.name === "AbortError") {
      console.error(`[cluster] Hết thời gian chờ (quá ${PG_CLUSTER_TIMEOUT_MS}ms).`);
    } else {
      console.error("[cluster]", e);
      toast("Không chạy được gom cụm: " + e.message, "error");
    }
  } finally {
    clearTimeout(timeoutId);
    pgClusterFetching = false;
    if (pgClusterPendingParams) {
      const next = pgClusterPendingParams;
      pgClusterPendingParams = null;
      runPlaygroundCluster(next);
    }
  }
}

function renderPgAfterCluster() {
  const r = APP.pg.result;
  $("#pgAriKm").textContent = `ARI = ${fmt(r.ari_km, 3)}`;
  $("#pgAriPam").textContent = `ARI = ${fmt(r.ari_med, 3)}`;
  updateCenterShift();
  redrawPgScatter();
  redrawPgCurveChart();
  if (APP.pg.drawerOpen) renderDrawerContent();
}

function updateCenterShift() {
  const r = APP.pg.result;
  const el = $("#pgCenterShift");
  if (!r || !APP.pg.cleanCenters) {
    el.textContent = "Lệch tâm (+): 0,00 σ";
    el.classList.remove("is-warn");
    return;
  }
  let sum = 0, n = 0;
  r.km_centroids_2d.forEach((c, i) => {
    const c0 = APP.pg.cleanCenters[i];
    if (!c0) return;
    sum += Math.hypot(c.x - c0.x, c.y - c0.y);
    n++;
  });
  const avg = n ? sum / n : 0;
  el.textContent = `Lệch tâm (+): ${fmt(avg, 2)} σ`;
  el.classList.toggle("is-warn", avg > 0.05);
}

function pgPointsForPanel() {
  const r = APP.pg.result;
  return APP.pg.beans.map((b, i) => ({
    x: b.pc[0], y: b.pc[1], variety: b.variety,
    isOutlier: r ? !!r.is_outlier[i] : false,
  }));
}

function redrawPgScatter() {
  if (!APP.pg.bounds) return;
  const r = APP.pg.result;
  const points = pgPointsForPanel();
  drawClusterPanel($("#pgCanvasKm"), APP.pg.bounds, APP.pg.vp, {
    mode: "kmeans",
    points,
    centers: r ? r.km_centroids_2d : [],
    cleanCenters: APP.pg.cleanCenters,
    highlightVariety: APP.pg.highlightVariety,
  });
  const medoidCenters = r ? r.med_indices.map((idx) => ({ x: APP.pg.beans[idx].pc[0], y: APP.pg.beans[idx].pc[1] })) : [];
  APP.pg.pamDraw = drawClusterPanel($("#pgCanvasPam"), APP.pg.bounds, APP.pg.vp, {
    mode: "pam",
    points,
    centers: medoidCenters,
    highlightVariety: APP.pg.highlightVariety,
    hover: APP.pg.hoverPoint,
  });
  $("#pgZoomInfo").textContent = `Zoom: ${fmt(APP.pg.vp.scale, 1)}×`;
}

function resetPgView() {
  APP.pg.vp.scale = 1; APP.pg.vp.ox = 0; APP.pg.vp.oy = 0;
  redrawPgScatter();
}

function wireScatterPanZoom(canvas) {
  canvas.addEventListener("wheel", (e) => {
    if (!APP.pg.bounds) return;
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const tf = makeTransform(APP.pg.bounds, rect.width, rect.height, SCATTER_PAD, APP.pg.vp);
    const wx = tf.toWorldX(mx), wy = tf.toWorldY(my);
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    APP.pg.vp.scale = Math.min(20, Math.max(0.4, APP.pg.vp.scale * factor));
    const tf2 = makeTransform(APP.pg.bounds, rect.width, rect.height, SCATTER_PAD, APP.pg.vp);
    const wx2 = tf2.toWorldX(mx), wy2 = tf2.toWorldY(my);
    APP.pg.vp.ox += (wx - wx2);
    APP.pg.vp.oy += (wy - wy2);
    redrawPgScatter();
  }, { passive: false });

  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener("mousedown", (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
  window.addEventListener("mousemove", (e) => {
    if (!dragging || !APP.pg.bounds) return;
    const rect = canvas.getBoundingClientRect();
    const tf = makeTransform(APP.pg.bounds, rect.width, rect.height, SCATTER_PAD, APP.pg.vp);
    const sx = tf.innerW / (tf.x1 - tf.x0);
    const sy = tf.innerH / (tf.y1 - tf.y0);
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    APP.pg.vp.ox -= dx / sx;
    APP.pg.vp.oy += dy / sy;
    lastX = e.clientX; lastY = e.clientY;
    redrawPgScatter();
  });
  window.addEventListener("mouseup", () => { dragging = false; });
}

function wirePamHover() {
  const canvas = $("#pgCanvasPam");
  canvas.addEventListener("mousemove", (e) => {
    const hit = hitTestMedoid(canvas, e);
    canvas.style.cursor = hit ? "pointer" : "grab";
    const point = hit ? medoidPointFor(hit.i) : null;
    if (JSON.stringify(point) !== JSON.stringify(APP.pg.hoverPoint)) {
      APP.pg.hoverPoint = point;
      redrawPgScatter();
    }
    showPamTooltip(hit);
  });
  canvas.addEventListener("mouseleave", () => {
    APP.pg.hoverPoint = null;
    hidePamTooltip();
    redrawPgScatter();
  });
  canvas.addEventListener("click", (e) => {
    const hit = hitTestMedoid(canvas, e);
    if (hit) openDrawerFor(hit.i);
  });
}

function hitTestMedoid(canvas, e) {
  if (!APP.pg.pamDraw) return null;
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let best = null, bestDist = 12;
  APP.pg.pamDraw.screenCenters.forEach((c) => {
    const dist = Math.hypot(c.px - mx, c.py - my);
    if (dist < bestDist) { bestDist = dist; best = c; }
  });
  return best;
}

function medoidPointFor(i) {
  const r = APP.pg.result;
  if (!r) return null;
  const idx = r.med_indices[i];
  const b = APP.pg.beans[idx];
  return { x: b.pc[0], y: b.pc[1] };
}

let pamTooltipEl = null;
function showPamTooltip(hit) {
  if (!hit) { hidePamTooltip(); return; }
  const card = $("#pgCanvasPam").closest(".scatter-card");
  if (!pamTooltipEl) {
    pamTooltipEl = document.createElement("div");
    pamTooltipEl.className = "scatter-tooltip";
    card.appendChild(pamTooltipEl);
  }
  const r = APP.pg.result;
  const idx = r.med_indices[hit.i];
  const b = APP.pg.beans[idx];
  pamTooltipEl.textContent = `M${hit.i + 1} · ${b.variety} · #${b.id}`;
  pamTooltipEl.style.left = `${hit.px + 14}px`;
  pamTooltipEl.style.top = `${hit.py - 10}px`;
  pamTooltipEl.hidden = false;
}
function hidePamTooltip() { if (pamTooltipEl) pamTooltipEl.hidden = true; }

function openDrawerFor(i) {
  APP.pg.selectedMedoid = i;
  APP.pg.drawerOpen = true;
  $("#pgDrawer").classList.add("is-open");
  $("#pgDrawer").setAttribute("aria-hidden", "false");
  $("#pgDrawerOverlay").hidden = false;
  renderDrawerContent();
}
function closeDrawer() {
  APP.pg.drawerOpen = false;
  $("#pgDrawer").classList.remove("is-open");
  $("#pgDrawer").setAttribute("aria-hidden", "true");
  $("#pgDrawerOverlay").hidden = true;
}

function renderDrawerContent() {
  const r = APP.pg.result;
  if (!r) return;
  const nav = $("#pgDrawerNav");
  nav.innerHTML = "";
  for (let i = 0; i < r.k; i++) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `M${i + 1}`;
    b.className = i === APP.pg.selectedMedoid ? "is-active" : "";
    b.addEventListener("click", () => { APP.pg.selectedMedoid = i; renderDrawerContent(); });
    nav.appendChild(b);
  }
  const idx = r.med_indices[APP.pg.selectedMedoid];
  const bean = APP.pg.beans[idx];
  $("#pgDrawerTitle").innerHTML = `Medoid M${APP.pg.selectedMedoid + 1} <span class="chip-inline" style="color:${beanColor(bean.variety)}">${bean.variety}</span>`;
  $("#pgDrawerSub").textContent = `Hạt #${bean.id} · PC1 = ${fmt(bean.pc[0], 3)} · PC2 = ${fmt(bean.pc[1], 3)}`;
  const tbody = $("#pgDrawerTable");
  tbody.innerHTML = "";
  Object.entries(bean.features).forEach(([col, val]) => {
    const info = APP.featureLabels[col];
    const label = info ? info.ten_viet : col;
    const unit = info ? info.don_vi : "";
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${label}${unit ? ` (${unit})` : ""}</td><td>${fmt(val, 3)}</td>`;
    tbody.appendChild(tr);
  });
}

async function redrawPgCurveChart() {
  try {
    await ensureResultsLoaded();
  } catch (e) {
    toast("Không tải được dữ liệu đường cong theo k: " + e.message, "error");
    return;
  }
  const s = buildKCurveSeries(16);
  drawThreeLinesWithBands($("#cPgCurve"), s.kArr, s.ariPam, s.ariKm, s.sil, s.sd, APP.pg.k, APP.pg.showBands);
}

function redrawPgPcaCharts() {
  if (!APP.pg.phuongSai) return;
  drawPcaVarianceChart($("#cPgVariance"), APP.pg.phuongSai.cac_pc, APP.pg.phuongSai.cac_moc, APP.pg.d);
  drawPcaPerfChart($("#cPgPerf"), APP.pg.phuongSai.hieu_nang_theo_d, APP.pg.d);
  const moc = APP.pg.phuongSai.cac_moc;
  $("#pgKpiMoc").textContent = `80→d${moc["80"]} · 90→d${moc["90"]} · 95→d${moc["95"]} · 99→d${moc["99"]}`;
}

const schedulePgPcaDetail = (() => {
  let timer = null;
  return (immediate) => {
    clearTimeout(timer);
    if (immediate) fetchPgPcaDetail();
    else timer = setTimeout(fetchPgPcaDetail, PG_PCA_DEBOUNCE_MS);
  };
})();

const pgPcaFlight = makeSingleFlight("pca");

async function fetchPgPcaDetail() {
  const myReq = ++APP.pg.pcaReqId;
  const d = APP.pg.d;
  const flight = pgPcaFlight.begin();
  try {
    const res = await apiGet(`/api/pca?k=${d}&n_sample=500`, flight.signal);
    if (myReq !== APP.pg.pcaReqId) return;
    APP.pg.pcaDetail = res;
    renderPgPcaDetail();
  } catch (e) {
    pgPcaFlight.reportError(e);
    if (e.name === "AbortError") return;
    if (myReq !== APP.pg.pcaReqId) return;
    toast("Không tải được chi tiết PCA: " + e.message, "error");
  } finally {
    flight.finish();
  }
}

function renderPgPcaDetail() {
  const res = APP.pg.pcaDetail;
  if (!res) return;
  $("#pgKpiVar").textContent = `${fmt(res.phuong_sai_tich_luy_pct, 2)}%`;
  $("#pgKpiMse").textContent = fmt(res.mse_dung_nguoc_test, 5);
  const nPc = res.so_pc_hien_thi;
  $("#pgLoadHead").innerHTML = "<th>Đặc trưng gốc</th>" + Array.from({ length: nPc }, (_, i) => `<th>PC${i + 1}</th>`).join("");

  const colMaxRow = Array.from({ length: nPc }, (_, j) => {
    let best = -1, bestAbs = -1;
    res.loadings.forEach((row, ri) => {
      const v = Math.abs(row[`PC${j + 1}`] || 0);
      if (v > bestAbs) { bestAbs = v; best = ri; }
    });
    return best;
  });

  const body = $("#pgLoadBody");
  body.innerHTML = "";
  res.loadings.forEach((row, ri) => {
    const tr = document.createElement("tr");
    let cells = `<td>${row.ten_viet}</td>`;
    for (let j = 0; j < nPc; j++) {
      const v = row[`PC${j + 1}`];
      const strong = colMaxRow[j] === ri;
      cells += `<td${strong ? ' style="color:var(--accent);font-weight:700"' : ""}>${fmt(v, 3)}</td>`;
    }
    tr.innerHTML = cells;
    body.appendChild(tr);
  });
}

/* =========================================================================
   TAB 2 — DỮ LIỆU
   ========================================================================= */
function wireData() {
  $("#dlSampleToggle").addEventListener("click", () => {
    APP.dl.sampleFull = !APP.dl.sampleFull;
    $("#dlSampleToggle").textContent = APP.dl.sampleFull ? "Thu gọn cột" : "Xem đủ 16 cột";
    renderDlSampleTable();
  });
  $("#dlSampleReload").addEventListener("click", loadDlSamples);
}

async function loadDataTab() {
  APP.dl.loaded = true;
  renderDlKpis();
  if (APP.thongKe && APP.thongKe.phan_bo_lop) {
    drawClassBarChart($("#cDlClassDist"), APP.thongKe.phan_bo_lop);
    const maxR = APP.thongKe.phan_bo_lop.reduce((a, b) => (a.ty_le_pct > b.ty_le_pct ? a : b));
    const minR = APP.thongKe.phan_bo_lop.reduce((a, b) => (a.ty_le_pct < b.ty_le_pct ? a : b));
    $("#dlDistNote").textContent = `Lệch giữa lớp lớn nhất và nhỏ nhất: ${fmt(maxR.ty_le_pct - minR.ty_le_pct, 1)} điểm % (${maxR.lop} so với ${minR.lop}).`;
  }
  renderDlFeatureTable();
  await loadDlSamples();
}

function renderDlKpis() {
  const tk = APP.thongKe;
  if (!tk) return;
  $("#dlRows").textContent = fmt(tk.so_mau, 0);
  $("#dlMissingDup").textContent = `${fmt(tk.so_o_khuyet, 0)} khuyết · ${fmt(tk.so_trung_lap, 0)} trùng`;
  $("#dlCorr").textContent = `${tk.so_cap_tuong_quan_09} cặp |r| > 0,9`;
  $("#dlCond").textContent = `cond(Z) = ${fmt(tk.cond_z_train, 2)}`;
}

function renderDlFeatureTable() {
  const tbody = $("#dlFeatTableBody");
  tbody.innerHTML = "";
  (APP.thongKe.bang_dac_trung || []).forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${r.cot}</td><td>${r.ten_viet}</td><td>${r.don_vi}</td><td>${fmt(r.min, 2)}</td><td>${fmt(r.max, 2)}</td><td>${r.o_khuyet}</td>`;
    tbody.appendChild(tr);
  });
}

const DL_SHORT_COLS = [
  ["Area", "Area"], ["Perimeter", "Perimeter"], ["MajorAxisLength", "MajorAxis"],
  ["MinorAxisLength", "MinorAxis"], ["AspectRation", "AspectRation"],
  ["Eccentricity", "Eccentricity"], ["Solidity", "Solidity"],
];

async function loadDlSamples() {
  try {
    APP.dl.sampleData = await apiGet("/api/mau?n=7&split=train");
    renderDlSampleTable();
  } catch (e) {
    toast("Không tải được 7 mẫu đại diện: " + e.message, "error");
  }
}

function renderDlSampleTable() {
  const res = APP.dl.sampleData;
  if (!res) return;
  const cols = APP.dl.sampleFull ? res.ten_cot.map((c) => [c, c]) : DL_SHORT_COLS;
  $("#dlSampleHead").innerHTML = "<th>#Train</th><th>Giống đậu</th>" + cols.map((c) => `<th>${c[1]}</th>`).join("");
  const body = $("#dlSampleBody");
  body.innerHTML = "";
  res.mau.forEach((row) => {
    const tr = document.createElement("tr");
    let cells = `<td>${row.index}</td><td><span class="chip-inline" style="color:${beanColor(row.label)}">${row.label}</span></td>`;
    cols.forEach(([key]) => { cells += `<td>${fmt(row.features[key], 2)}</td>`; });
    tr.innerHTML = cells;
    body.appendChild(tr);
  });
}

/* =========================================================================
   TAB 3 — THỬ NGHIỆM & HUẤN LUYỆN
   ========================================================================= */
function wireTrainTab() {
  $("#trLoadSample").addEventListener("click", () => loadSample(Number($("#trSampleIdx").value) || 0));
  $("#trRandomSample").addEventListener("click", () => {
    const maxIdx = Number($("#trSampleIdx").max) || 2722;
    const idx = Math.floor(Math.random() * (maxIdx + 1));
    $("#trSampleIdx").value = String(idx);
    loadSample(idx);
  });
  $("#trRunPredict").addEventListener("click", runPredictCompare);
  $("#trainStart").addEventListener("click", startTraining);
  $("#trainStop").addEventListener("click", stopTraining);
}

function initTrainTab() {
  APP.tr.predictModelsLoaded = true;
  const maxIdx = (APP.thongKe && APP.thongKe.so_mau_test) ? APP.thongKe.so_mau_test - 1 : 2722;
  $("#trSampleIdx").max = String(maxIdx);
  $("#trainNMauMaxLabel").textContent = String(TRAIN_N_MAU_MAX);
  buildTrFeatForm();
  loadSample(0);
}

function buildTrFeatForm() {
  const form = $("#trFeatForm");
  form.innerHTML = "";
  (APP.thongKe.bang_dac_trung || []).forEach((r) => {
    const label = document.createElement("label");
    label.innerHTML = `<span>${r.ten_viet}</span>`;
    const input = document.createElement("input");
    input.type = "number";
    input.step = "any";
    input.dataset.col = r.cot;
    input.addEventListener("input", () => { APP.tr.featDirty = true; });
    label.appendChild(input);
    form.appendChild(label);
  });
}

async function loadSample(idx) {
  try {
    const res = await apiPost("/api/du_doan", { sample_index: idx, models: [] });
    APP.tr.currentSample = { sample_index: idx, nhan_that: res.nhan_that };
    $("#trTrueLabel").textContent = res.nhan_that || "—";
    $("#trTrueLabel").style.color = res.nhan_that ? beanColor(res.nhan_that) : "";
    $("#trPcaCoord").textContent = `PC1 = ${fmt(res.toa_do_pca2d[0], 3)} · PC2 = ${fmt(res.toa_do_pca2d[1], 3)}`;
    $all("#trFeatForm input").forEach((inp) => { inp.value = res.dac_trung_dau_vao[inp.dataset.col]; });
    APP.tr.featDirty = false;
  } catch (e) {
    toast("Không nạp được mẫu: " + e.message, "error");
  }
}

async function runPredictCompare() {
  const models = $all("#trModelChecks input:checked").map((c) => c.value);
  if (!models.length) { toast("Hãy chọn ít nhất 1 mô hình.", "error"); return; }
  const body = { models };
  if (APP.tr.featDirty) {
    const features = {};
    $all("#trFeatForm input").forEach((inp) => { features[inp.dataset.col] = Number(inp.value); });
    body.features = features;
  } else {
    body.sample_index = APP.tr.currentSample ? APP.tr.currentSample.sample_index : 0;
  }
  try {
    const res = await apiPost("/api/du_doan", body);
    renderPredictResults(res);
  } catch (e) {
    toast("Không chạy được suy luận: " + e.message, "error");
  }
}

function renderPredictResults(res) {
  const grid = $("#trResultsGrid");
  grid.innerHTML = "";
  res.ket_qua_mo_hinh.forEach((m) => {
    const card = document.createElement("div");
    card.className = "result-card";
    const match = res.nhan_that ? (m.giong_suy_dien === res.nhan_that) : null;
    const badge = match === null ? "" : (match ? '<span class="badge-ok">✓ Khớp</span>' : '<span class="badge-no">✗ Khác</span>');
    const probBars = BEAN_ORDER.filter((v) => m.xac_suat_lop && m.xac_suat_lop[v] > 0)
      .map((v) => `<span style="width:${(m.xac_suat_lop[v] * 100).toFixed(1)}%;background:${beanColor(v)}" title="${v}: ${(m.xac_suat_lop[v] * 100).toFixed(1)}%"></span>`).join("");
    let meta = "";
    if (m.do_thuan_cum !== null && m.do_thuan_cum !== undefined) meta += `<div>Độ thuần cụm: ${fmt(m.do_thuan_cum * 100, 1)}%</div>`;
    if (m.do_gan_tam !== null && m.do_gan_tam !== undefined) meta += `<div>Độ gần tâm: ${fmt(m.do_gan_tam * 100, 1)}%</div>`;
    meta += `<div>Thời gian: ${fmt(m.thoi_gian_ms, 2)} ms</div>`;
    let note = "";
    if (m.ghi_chu) note += `<div class="result-card-note">${m.ghi_chu}</div>`;
    if (m.medoid_that) note += `<div class="result-card-note" style="color:var(--text-muted)">Medoid thật: hạt train #${m.medoid_that.train_index} (${m.medoid_that.giong_that})</div>`;
    card.innerHTML = `
      <div class="result-card-head"><b>${m.ten}</b>${badge}</div>
      <div class="result-card-group">${m.nhom}</div>
      <div class="result-card-pred" style="color:${beanColor(m.giong_suy_dien)}">${m.giong_suy_dien}</div>
      <div class="result-card-meta">${meta}</div>
      <div class="prob-bar">${probBars}</div>
      ${note}
    `;
    grid.appendChild(card);
  });
  if (res.canh_bao && res.canh_bao.length) toast(res.canh_bao[0], "error");
}

async function startTraining() {
  const body = {
    thuat_toan: $("#trainAlgo").value,
    k: Number($("#trainK").value),
    d: Number($("#trainD").value),
    n_mau: Number($("#trainNMau").value),
    chuan_hoa: $("#trainStd").checked,
    co_ngoai_lai: $("#trainOutlier").checked,
  };
  try {
    await apiPost("/api/train", body);
  } catch (e) {
    toast("Không khởi chạy được huấn luyện: " + e.message, "error");
    return;
  }
  $("#trainStart").disabled = true;
  $("#trainStop").disabled = false;
  pollTrainStatus();
}

async function stopTraining() {
  try { await apiPost("/api/train/stop", {}); } catch (e) { toast(e.message, "error"); }
}

function pollTrainStatus() {
  if (APP.tr.trainPolling) clearInterval(APP.tr.trainPolling);
  APP.tr.trainPolling = setInterval(async () => {
    let st;
    try { st = await apiGet("/api/train/status"); } catch (_e) { return; }
    $("#trainProgressBar").style.width = `${st.progress}%`;
    $("#trainSummary").textContent = st.message;
    $("#trainLogBox").textContent = st.logs.join("\n");
    $("#trainLogCount").textContent = String(st.logs.length);
    if (st.status === "running") return;
    clearInterval(APP.tr.trainPolling);
    APP.tr.trainPolling = null;
    $("#trainStart").disabled = false;
    $("#trainStop").disabled = true;
    if (st.status === "completed" && st.result) {
      renderTrainResult(st.result);
      toast("Huấn luyện hoàn tất.", "success");
    } else if (st.status === "error") {
      toast(st.message, "error");
    } else if (st.status === "stopped") {
      toast("Đã dừng huấn luyện.", "error");
    }
  }, TRAIN_POLL_MS);
}

function renderTrainResult(result) {
  $("#trainKpiAri").textContent = fmt(result.ari, 4);
  $("#trainKpiNmi").textContent = fmt(result.nmi, 4);
  $("#trainKpiSil").textContent = fmt(result.silhouette, 4);

  const bc = result.bang_cheo;
  const maxV = Math.max(1, ...bc.values.flat());
  let html = '<table class="data-table"><thead><tr><th>Giống \\ Cụm</th>' +
    bc.cols.map((c) => `<th>${c.replace("Cum_", "Cụm ")}</th>`).join("") + "</tr></thead><tbody>";
  bc.rows.forEach((rowLabel, ri) => {
    html += `<tr><td><b>${rowLabel}</b></td>`;
    bc.values[ri].forEach((v) => {
      const alpha = (v / maxV) * 0.35;
      html += `<td style="background:rgba(15,118,110,${alpha.toFixed(2)})">${v}</td>`;
    });
    html += "</tr>";
  });
  html += "</tbody></table>";
  $("#trainCrossTableWrap").innerHTML = html;

  const tbody = $("#trainPrfTableBody");
  tbody.innerHTML = "";
  result.bang_lop.forEach((r) => {
    const tr = document.createElement("tr");
    const missing = (result.giong_mat_cum || []).includes(r.lop);
    tr.innerHTML = `<td><span class="chip-inline" style="color:${beanColor(r.lop)}">${r.lop}</span>${missing ? ' <span class="badge-no">không có cụm</span>' : ""}</td>` +
      `<td>${fmt(r.precision, 3)}</td><td>${fmt(r.recall, 3)}</td><td>${fmt(r.f1, 3)}</td><td>${r.support}</td>`;
    tbody.appendChild(tr);
  });
}

/* =========================================================================
   TAB 4 — BÁO CÁO THỰC NGHIỆM
   ========================================================================= */
function wireReportTab() {
  $("#repCsvBtn").addEventListener("click", () => { $("#repCsvMenu").hidden = !$("#repCsvMenu").hidden; });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".csv-menu")) $("#repCsvMenu").hidden = true;
  });
  $all("#repDimSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $all("#repDimSeg .seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
      APP.rep.dim = Number(btn.dataset.dim);
      renderReportCurve();
    });
  });
  $all(".data-table.sortable th").forEach((th) => {
    th.addEventListener("click", () => sortReportKTable(th.dataset.sort));
  });
}

async function loadReportTab() {
  APP.rep.loaded = true;
  try {
    await ensureResultsLoaded();
  } catch (e) {
    toast("Không tải được dữ liệu báo cáo: " + e.message, "error");
    return;
  }
  renderReportBars();
  renderReportCurve();
  renderReportKTable();
  renderReportWilcoxon();
  renderReportWard();
}

function renderReportBars() {
  const res = APP.rep.results;
  const rf = res.phan_lop_moc_tren.find((r) => r.cau_hinh === "RF_16D_StandardScaler");
  const d16 = res.bang_truoc_sau.filter((r) => Number(r.d) === 16);
  const pam = d16.find((r) => r.thuat_toan === "pam" && Number(r.kc) === 7);
  const km = d16.find((r) => r.thuat_toan === "kmeans" && Number(r.kc) === 7);
  const raw = d16.find((r) => r.thuat_toan === "kmeans_chua_chuan_hoa");
  const floor = d16.find((r) => r.thuat_toan === "mot_cum");
  const wardAri = res.ward_kiem_chung ? res.ward_kiem_chung.ari_k7 : 0;

  const rows = [
    { label: "RF 16D (Mốc trên)", value: rf ? rf.test_ari : 0, sd: 0, color: "#64748B" },
    { label: "PAM — Sạch", value: pam ? pam.ari_sach_mean : 0, sd: pam ? pam.ari_sach_std : 0, color: "#0F766E" },
    { label: "PAM — 1% Nhiễu", value: pam ? pam.ari_ngoai_lai_mean : 0, sd: pam ? pam.ari_ngoai_lai_std : 0, color: "#0F766E" },
    { label: "K-Means — Sạch", value: km ? km.ari_sach_mean : 0, sd: km ? km.ari_sach_std : 0, color: "#1D4ED8" },
    { label: "K-Means — 1% Nhiễu", value: km ? km.ari_ngoai_lai_mean : 0, sd: km ? km.ari_ngoai_lai_std : 0, color: "#1D4ED8" },
    { label: "Ward (k=7)", value: wardAri, sd: 0, color: "#7C3AED" },
    { label: "K-Means Thô (chưa chuẩn hóa)", value: raw ? raw.ari_sach_mean : 0, sd: raw ? raw.ari_sach_std : 0, color: "#D97706" },
    { label: "1 cụm (Sàn)", value: floor ? floor.ari_sach_mean : 0, sd: 0, color: "#CBD5E1" },
  ].sort((a, b) => b.value - a.value);

  drawHorizontalBarChart($("#cRepBars"), rows);
}

function renderReportCurve() {
  const s = buildKCurveSeries(APP.rep.dim);
  drawThreeLinesWithBands($("#cRepCurve"), s.kArr, s.ariPam, s.ariKm, s.sil, s.sd, null, true);
}

function renderReportKTable() {
  const rows = APP.rep.results.bang_truoc_sau.filter((r) => Number(r.d) === 16);
  const byK = {};
  rows.forEach((r) => {
    if (r.thuat_toan !== "pam" && r.thuat_toan !== "kmeans") return;
    const k = Number(r.kc);
    byK[k] = byK[k] || {};
    byK[k][r.thuat_toan] = r;
  });
  APP.rep.kTableRows = Object.keys(byK).map(Number).sort((a, b) => a - b).map((k) => {
    const pam = byK[k].pam, km = byK[k].kmeans;
    return {
      k,
      ari_pam: pam ? pam.ari_sach_mean : null,
      ari_km: km ? km.ari_sach_mean : null,
      sil: pam ? pam.sil_sach_mean : null,
      ari_pam_out: pam ? pam.ari_ngoai_lai_mean : null,
      ari_km_out: km ? km.ari_ngoai_lai_mean : null,
      d_pam: pam ? pam.delta_ari_mean : null,
      d_km: km ? km.delta_ari_mean : null,
    };
  });
  renderReportKTableBody();
}

let repKSort = { key: "k", dir: 1 };
function sortReportKTable(key) {
  if (!key) return;
  if (repKSort.key === key) repKSort.dir *= -1; else { repKSort.key = key; repKSort.dir = 1; }
  renderReportKTableBody();
}

function renderReportKTableBody() {
  const rows = [...APP.rep.kTableRows].sort((a, b) => ((a[repKSort.key] ?? 0) - (b[repKSort.key] ?? 0)) * repKSort.dir);
  const tbody = $("#repKTableBody");
  tbody.innerHTML = "";
  const deltaBadge = (v) => (v === null ? "—" : `<span class="badge-delta ${v >= 0 ? "pos" : "neg"}">${fmt(v, 4)}</span>`);
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    if (r.k === 7) tr.classList.add("row-highlight");
    tr.innerHTML = `<td>${r.k}</td><td>${fmt(r.ari_pam, 4)}</td><td>${fmt(r.ari_km, 4)}</td><td>${fmt(r.sil, 4)}</td>` +
      `<td>${fmt(r.ari_pam_out, 4)}</td><td>${fmt(r.ari_km_out, 4)}</td><td>${deltaBadge(r.d_pam)}</td><td>${deltaBadge(r.d_km)}</td>`;
    tbody.appendChild(tr);
  });
}

const WILCOXON_VI = {
  ARI_sach_PAM_vs_KMeans: "Dữ liệu sạch: PAM so với K-Means (ARI)",
  ARI_ngoai_lai_PAM_vs_KMeans: "1% ngoại lai: PAM so với K-Means (ARI)",
  Sil_sach_PAM_vs_KMeans: "Dữ liệu sạch: PAM so với K-Means (Hệ số bóng)",
  Delta_ARI_PAM_vs_KMeans: "Độ sụt ARI khi nhiễu: PAM so với K-Means",
  Time_sach_PAM_vs_KMeans: "Thời gian chạy: PAM so với K-Means (giây)",
};

function renderReportWilcoxon() {
  const tbody = $("#repWilcoxonBody");
  tbody.innerHTML = "";
  APP.rep.results.kiem_dinh_wilcoxon.forEach((r) => {
    const tr = document.createElement("tr");
    const name = WILCOXON_VI[r.phep_so] || String(r.phep_so).replace(/_/g, " ");
    const sig = r.co_y_nghia_005 === true || r.co_y_nghia_005 === "True";
    tr.innerHTML = `<td>${name}</td><td>${r.d}</td><td>${fmt(r.trung_binh_pam, 4)}</td><td>${fmt(r.trung_binh_kmeans, 4)}</td>` +
      `<td>${fmt(r.chenh_lech_tb, 4)}</td><td>${fmt(r.wilcoxon_stat, 2)}</td><td>${fmt(r.p_value, 4)}</td>` +
      `<td>${sig ? '<span class="badge-ok">Có</span>' : '<span class="badge-no">Không</span>'}</td>`;
    tbody.appendChild(tr);
  });
}

function renderReportWard() {
  const tbody = $("#repWardBody");
  tbody.innerHTML = "";
  APP.rep.results.ward_quet_k.forEach((r) => {
    const tr = document.createElement("tr");
    if (Number(r.k) === 7) tr.classList.add("row-highlight");
    tr.innerHTML = `<td>${r.k}</td><td>${fmt(r.ari, 4)}</td><td>${fmt(r.silhouette, 4)}</td><td>${fmt(r.chieu_cao_cat, 2)}</td>`;
    tbody.appendChild(tr);
  });
}
