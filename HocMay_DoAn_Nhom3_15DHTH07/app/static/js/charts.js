/**
 * Thư viện vẽ Canvas 2D thuần (không CDN, không thư viện ngoài) cho DA-14.
 * Một hằng số màu duy nhất (BEAN_COLORS) dùng xuyên suốt mọi biểu đồ + chip lọc giống.
 */

const BEAN_COLORS = {
  DERMASON: "#2563EB",
  SIRA: "#0D9488",
  SEKER: "#D97706",
  HOROZ: "#DC2626",
  CALI: "#7C3AED",
  BARBUNYA: "#16A34A",
  BOMBAY: "#DB2777",
};
const BEAN_ORDER = ["DERMASON", "SIRA", "SEKER", "HOROZ", "CALI", "BARBUNYA", "BOMBAY"];

/** Màu cho tối đa 12 cụm (k <= 12) khi tô theo chỉ số cụm thay vì giống thật. */
const CLUSTER_PALETTE = [
  "#2563EB", "#DC2626", "#16A34A", "#D97706", "#7C3AED", "#0D9488",
  "#DB2777", "#64748B", "#059669", "#B45309", "#4338CA", "#9D174D",
];

function beanColor(variety) {
  return BEAN_COLORS[variety] || "#94A3B8";
}

/** Chuẩn bị canvas nét căng theo devicePixelRatio; trả {ctx, w, h}. */
function prepCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function fmtNum(v, digits) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number(v).toLocaleString("vi-VN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Tính biên dữ liệu (có đệm) từ danh sách điểm {x,y}. */
function computeBounds(points) {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of points) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  if (!Number.isFinite(minX)) { minX = -1; maxX = 1; minY = -1; maxY = 1; }
  const padX = (maxX - minX) * 0.08 || 1;
  const padY = (maxY - minY) * 0.08 || 1;
  return { minX: minX - padX, maxX: maxX + padX, minY: minY - padY, maxY: maxY + padY };
}

/**
 * Tạo phép biến đổi dữ liệu -> màn hình, có zoom/pan (vp = {scale, ox, oy}).
 * ox/oy tính bằng đơn vị dữ liệu (dịch tâm nhìn), scale > 1 = phóng to.
 */
function makeTransform(bounds, w, h, pad, vp) {
  const innerW = Math.max(1, w - pad.l - pad.r);
  const innerH = Math.max(1, h - pad.t - pad.b);
  const spanX = (bounds.maxX - bounds.minX) / (vp.scale || 1);
  const spanY = (bounds.maxY - bounds.minY) / (vp.scale || 1);
  const cx = (bounds.minX + bounds.maxX) / 2 + (vp.ox || 0);
  const cy = (bounds.minY + bounds.maxY) / 2 + (vp.oy || 0);
  const x0 = cx - spanX / 2, x1 = cx + spanX / 2;
  const y0 = cy - spanY / 2, y1 = cy + spanY / 2;
  const sx = innerW / (x1 - x0 || 1);
  const sy = innerH / (y1 - y0 || 1);
  return {
    x0, x1, y0, y1, pad, innerW, innerH,
    toX(x) { return pad.l + (x - x0) * sx; },
    toY(y) { return pad.t + innerH - (y - y0) * sy; },
    toWorldX(px) { return x0 + (px - pad.l) / sx; },
    toWorldY(py) { return y0 + (innerH - (py - pad.t)) / sy; },
  };
}

function niceTicks(min, max, count) {
  const span = max - min || 1;
  const raw = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  let step;
  if (norm < 1.5) step = 1 * mag;
  else if (norm < 3) step = 2 * mag;
  else if (norm < 7) step = 5 * mag;
  else step = 10 * mag;
  const start = Math.ceil(min / step) * step;
  const ticks = [];
  for (let v = start; v <= max + 1e-9; v += step) ticks.push(Math.round(v * 1e6) / 1e6);
  return ticks;
}

/** Vẽ lưới mờ + trục + nhãn trục cho một hệ tọa độ tuyến tính (dùng cho đường/chuỗi). */
function drawLinearAxes(ctx, w, h, pad, xMin, xMax, yMin, yMax, xLabel, yLabel, xTicks, yFmt) {
  ctx.save();
  ctx.strokeStyle = "#F1F5F9";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#64748B";
  ctx.font = "11px system-ui, sans-serif";
  const yTicks = niceTicks(yMin, yMax, 5);
  for (const yt of yTicks) {
    const py = pad.t + (h - pad.t - pad.b) * (1 - (yt - yMin) / (yMax - yMin || 1));
    ctx.beginPath();
    ctx.moveTo(pad.l, py);
    ctx.lineTo(w - pad.r, py);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(yFmt ? yFmt(yt) : String(yt), pad.l - 8, py);
  }
  ctx.strokeStyle = "#CBD5E1";
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, h - pad.b);
  ctx.lineTo(w - pad.r, h - pad.b);
  ctx.stroke();

  ctx.fillStyle = "#64748B";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const xtk = xTicks && xTicks.length ? xTicks : niceTicks(xMin, xMax, 8);
  for (const xt of xtk) {
    const px = pad.l + (w - pad.l - pad.r) * ((xt - xMin) / (xMax - xMin || 1));
    ctx.fillText(String(xt), px, h - pad.b + 8);
  }
  ctx.font = "12px system-ui, sans-serif";
  ctx.fillStyle = "#475569";
  ctx.textAlign = "center";
  ctx.fillText(xLabel, pad.l + (w - pad.l - pad.r) / 2, h - 6);
  ctx.save();
  ctx.translate(12, pad.t + (h - pad.t - pad.b) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();
  ctx.restore();
}

/** Biểu đồ cột phân bố 7 giống đậu (tô theo BEAN_COLORS). */
function drawClassBarChart(canvas, distribution) {
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 56, r: 16, t: 16, b: 46 };
  const maxV = Math.max(1, ...distribution.map((d) => d.so_luong));
  drawLinearAxes(ctx, w, h, pad, 0, distribution.length, 0, maxV, "", "Số hạt", [], (v) => fmtNum(v, 0));

  const innerW = w - pad.l - pad.r;
  const bw = innerW / distribution.length;
  ctx.font = "11px system-ui, sans-serif";
  distribution.forEach((d, i) => {
    const x = pad.l + i * bw + bw * 0.18;
    const bh = (h - pad.t - pad.b) * (d.so_luong / maxV);
    const y = h - pad.b - bh;
    ctx.fillStyle = beanColor(d.lop);
    ctx.fillRect(x, y, bw * 0.64, bh);
    ctx.fillStyle = "#334155";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(`${fmtNum(d.so_luong, 0)} (${fmtNum(d.ty_le_pct, 1)}%)`, x + bw * 0.32, y - 4);
    ctx.fillStyle = "#475569";
    ctx.textBaseline = "top";
    ctx.fillText(d.lop, x + bw * 0.32, h - pad.b + 8);
  });
}

/** Phổ phương sai tích lũy PCA: cột phương sai từng PC + đường tích lũy + ngưỡng 95% + vạch dọc tại d hiện tại. */
function drawPcaVarianceChart(canvas, cacPc, cacMoc, currentD) {
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 50, r: 16, t: 18, b: 40 };
  const n = cacPc.length;
  drawLinearAxes(ctx, w, h, pad, 1, n, 0, 100, "Thành phần chính (PC)", "Phương sai (%)",
    cacPc.map((p) => p.pc), (v) => fmtNum(v, 0));

  const innerW = w - pad.l - pad.r;
  const innerH = h - pad.t - pad.b;
  const bw = innerW / n;
  const xOf = (pc) => pad.l + (pc - 1) * bw;
  const yOf = (pct) => pad.t + innerH * (1 - pct / 100);

  cacPc.forEach((p) => {
    const bh = innerH * (p.phuong_sai_pct / 100);
    ctx.fillStyle = "#99F6E4";
    ctx.fillRect(xOf(p.pc) + bw * 0.2, h - pad.b - bh, bw * 0.6, bh);
  });

  ctx.strokeStyle = "#CBD5E1";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad.l, yOf(95));
  ctx.lineTo(w - pad.r, yOf(95));
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#94A3B8";
  ctx.font = "10px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("95%", w - pad.r - 26, yOf(95) - 4);

  ctx.strokeStyle = "#0F766E";
  ctx.lineWidth = 2;
  ctx.beginPath();
  cacPc.forEach((p, i) => {
    const x = xOf(p.pc) + bw / 2, y = yOf(p.tich_luy_pct);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  const used = [];
  const placeLabel = (x, text) => {
    let y = pad.t + 10;
    while (used.some((u) => Math.abs(u.x - x) < 34 && Math.abs(u.y - y) < 12)) y += 13;
    used.push({ x, y });
    ctx.fillStyle = "#115E59";
    ctx.font = "10px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(text, x, y);
  };
  Object.entries(cacMoc || {}).forEach(([pct, d]) => {
    if (d >= 1 && d <= n) placeLabel(xOf(d) + bw / 2, `${pct}%: d=${d}`);
  });

  if (currentD >= 1 && currentD <= n) {
    const xd = xOf(currentD) + bw / 2;
    ctx.strokeStyle = "#0F172A";
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    ctx.moveTo(xd, pad.t);
    ctx.lineTo(xd, h - pad.b);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

/** ARI theo số chiều PCA d (PAM/K-Means, Sạch/1% Ngoại lai) — 4 đường, 2 màu, nét liền/đứt. */
function drawPcaPerfChart(canvas, hieuNangTheoD, currentD) {
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 50, r: 16, t: 16, b: 40 };
  const ds = hieuNangTheoD.map((r) => r.d);
  const dMin = Math.min(...ds), dMax = Math.max(...ds);
  let yMin = 1, yMax = 0;
  hieuNangTheoD.forEach((r) => {
    [r.ari_pam_sach, r.ari_pam_ngoai_lai, r.ari_kmeans_sach, r.ari_kmeans_ngoai_lai].forEach((v) => {
      if (v < yMin) yMin = v; if (v > yMax) yMax = v;
    });
  });
  yMin = Math.max(0, Math.floor(yMin * 10) / 10 - 0.05);
  yMax = Math.min(1, Math.ceil(yMax * 10) / 10 + 0.05);
  drawLinearAxes(ctx, w, h, pad, dMin, dMax, yMin, yMax, "Số chiều PCA giữ lại (d)", "ARI", ds,
    (v) => fmtNum(v, 1));

  const innerW = w - pad.l - pad.r, innerH = h - pad.t - pad.b;
  const xOf = (d) => pad.l + innerW * ((d - dMin) / (dMax - dMin || 1));
  const yOf = (v) => pad.t + innerH * (1 - (v - yMin) / (yMax - yMin || 1));

  const seriesDef = [
    { key: "ari_pam_sach", color: "#0F766E", dash: [] },
    { key: "ari_pam_ngoai_lai", color: "#0F766E", dash: [5, 4] },
    { key: "ari_kmeans_sach", color: "#1D4ED8", dash: [] },
    { key: "ari_kmeans_ngoai_lai", color: "#1D4ED8", dash: [5, 4] },
  ];
  seriesDef.forEach((s) => {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.setLineDash(s.dash);
    ctx.beginPath();
    hieuNangTheoD.forEach((r, i) => {
      const x = xOf(r.d), y = yOf(r[s.key]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
  ctx.setLineDash([]);

  if (currentD >= dMin && currentD <= dMax) {
    ctx.strokeStyle = "#0F172A";
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    ctx.moveTo(xOf(currentD), pad.t);
    ctx.lineTo(xOf(currentD), h - pad.b);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const legend = [
    ["PAM — sạch", "#0F766E", []],
    ["PAM — 1% nhiễu", "#0F766E", [5, 4]],
    ["K-Means — sạch", "#1D4ED8", []],
    ["K-Means — 1% nhiễu", "#1D4ED8", [5, 4]],
  ];
  let lx = pad.l + 4;
  ctx.font = "10px system-ui, sans-serif";
  legend.forEach(([label, color, dash]) => {
    ctx.strokeStyle = color;
    ctx.setLineDash(dash);
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(lx, pad.t + 6);
    ctx.lineTo(lx + 16, pad.t + 6);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#475569";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(label, lx + 20, pad.t + 6);
    lx += ctx.measureText(label).width + 36;
  });
}

/**
 * 3 đường theo k (ARI PAM, ARI K-Means, Hệ số bóng) với dải ±SD tùy chọn
 * và vạch dọc đứt nét tại k đang chọn.
 */
function drawThreeLinesWithBands(canvas, kArr, ariPam, ariKm, sil, sd, currentK, showBands) {
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 50, r: 16, t: 16, b: 40 };
  const kMin = Math.min(...kArr), kMax = Math.max(...kArr);
  const yMin = 0, yMax = 1;
  drawLinearAxes(ctx, w, h, pad, kMin, kMax, yMin, yMax, "Số cụm (k)", "Giá trị", kArr, (v) => fmtNum(v, 1));

  const innerW = w - pad.l - pad.r, innerH = h - pad.t - pad.b;
  const xOf = (k) => pad.l + innerW * ((k - kMin) / (kMax - kMin || 1));
  const yOf = (v) => pad.t + innerH * (1 - (v - yMin) / (yMax - yMin || 1));

  const seriesDef = [
    { key: "pam", data: ariPam, color: "#0F766E", sdKey: "pam" },
    { key: "km", data: ariKm, color: "#1D4ED8", sdKey: "km" },
    { key: "sil", data: sil, color: "#D97706", sdKey: "sil" },
  ];

  if (showBands && sd) {
    seriesDef.forEach((s) => {
      const sdArr = sd[s.sdKey];
      if (!sdArr) return;
      ctx.fillStyle = s.color + "22";
      ctx.beginPath();
      kArr.forEach((k, i) => ctx.lineTo(xOf(k), yOf(Math.min(1, s.data[i] + (sdArr[i] || 0)))));
      for (let i = kArr.length - 1; i >= 0; i--) {
        ctx.lineTo(xOf(kArr[i]), yOf(Math.max(0, s.data[i] - (sdArr[i] || 0))));
      }
      ctx.closePath();
      ctx.fill();
    });
  }

  seriesDef.forEach((s) => {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    kArr.forEach((k, i) => {
      const x = xOf(k), y = yOf(s.data[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });

  if (currentK >= kMin && currentK <= kMax) {
    ctx.strokeStyle = "#0F172A";
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    ctx.moveTo(xOf(currentK), pad.t);
    ctx.lineTo(xOf(currentK), h - pad.b);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const legend = [["ARI · PAM", "#0F766E"], ["ARI · K-Means", "#1D4ED8"], ["Hệ số bóng (PAM)", "#D97706"]];
  let lx = pad.l + 4;
  ctx.font = "10px system-ui, sans-serif";
  legend.forEach(([label, color]) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(lx, pad.t + 6);
    ctx.lineTo(lx + 16, pad.t + 6);
    ctx.stroke();
    ctx.fillStyle = "#475569";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(label, lx + 20, pad.t + 6);
    lx += ctx.measureText(label).width + 36;
  });
}

/** Biểu đồ thanh ngang có sai số ±SD — dễ đọc khi trình chiếu. */
function drawHorizontalBarChart(canvas, rows) {
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 168, r: 44, t: 10, b: 30 };
  const maxV = Math.max(0.1, ...rows.map((r) => r.value + (r.sd || 0)));
  const innerW = w - pad.l - pad.r, innerH = h - pad.t - pad.b;
  const rh = innerH / rows.length;
  const xOf = (v) => pad.l + innerW * (v / maxV);

  ctx.strokeStyle = "#F1F5F9";
  const ticks = niceTicks(0, maxV, 5);
  ticks.forEach((t) => {
    const x = xOf(t);
    ctx.beginPath();
    ctx.moveTo(x, pad.t);
    ctx.lineTo(x, h - pad.b);
    ctx.stroke();
    ctx.fillStyle = "#94A3B8";
    ctx.font = "10px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(fmtNum(t, 2), x, h - pad.b + 14);
  });

  rows.forEach((r, i) => {
    const y = pad.t + i * rh + rh * 0.2;
    const bh = rh * 0.6;
    ctx.fillStyle = r.color || "#0F766E";
    ctx.fillRect(pad.l, y, Math.max(1, xOf(r.value) - pad.l), bh);
    if (r.sd) {
      const cx = xOf(r.value), cy = y + bh / 2;
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(xOf(Math.max(0, r.value - r.sd)), cy);
      ctx.lineTo(xOf(r.value + r.sd), cy);
      ctx.moveTo(xOf(Math.max(0, r.value - r.sd)), cy - 4);
      ctx.lineTo(xOf(Math.max(0, r.value - r.sd)), cy + 4);
      ctx.moveTo(xOf(r.value + r.sd), cy - 4);
      ctx.lineTo(xOf(r.value + r.sd), cy + 4);
      ctx.stroke();
    }
    ctx.fillStyle = "#1E293B";
    ctx.font = "13px system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(r.label, pad.l - 10, y + bh / 2);
    ctx.textAlign = "left";
    ctx.fillStyle = "#0F172A";
    ctx.fillText(fmtNum(r.value, 3), xOf(r.value) + (r.sd || 0) * (innerW / maxV) + 8, y + bh / 2);
  });
}

/**
 * Vẽ 1 bảng phân tán (scatter) của Playground: nền điểm tô theo giống (mờ theo bộ lọc),
 * tâm K-Means (+) hoặc medoid PAM (◉) kèm nhãn M1..Mk, và (tùy chọn) đường đứt nối tâm sạch -> tâm nhiễu.
 * `vp` được DÙNG CHUNG giữa 2 canvas để đồng bộ zoom/pan.
 */
const SCATTER_PAD = { l: 46, r: 14, t: 14, b: 34 };

function drawClusterPanel(canvas, bounds, vp, opts) {
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = SCATTER_PAD;
  const tf = makeTransform(bounds, w, h, pad, vp);

  ctx.strokeStyle = "#F1F5F9";
  ctx.lineWidth = 1;
  for (const gx of niceTicks(tf.x0, tf.x1, 6)) {
    const px = tf.toX(gx);
    if (px < pad.l || px > w - pad.r) continue;
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, h - pad.b); ctx.stroke();
  }
  for (const gy of niceTicks(tf.y0, tf.y1, 6)) {
    const py = tf.toY(gy);
    if (py < pad.t || py > h - pad.b) continue;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(w - pad.r, py); ctx.stroke();
  }
  ctx.strokeStyle = "#CBD5E1";
  ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
  ctx.fillStyle = "#94A3B8";
  ctx.font = "10px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(opts.xLabel || "PC1 — Trục kích thước (thang σ)", pad.l + (w - pad.l - pad.r) / 2, h - 6);
  ctx.save();
  ctx.translate(10, pad.t + (h - pad.t - pad.b) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(opts.yLabel || "PC2 — Trục độ thuôn dài (thang σ)", 0, 0);
  ctx.restore();

  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
  ctx.clip();

  const n = opts.points.length;
  const highlight = opts.highlightVariety;
  for (let i = 0; i < n; i++) {
    const p = opts.points[i];
    const px = tf.toX(p.x), py = tf.toY(p.y);
    if (px < pad.l - 4 || px > w - pad.r + 4 || py < pad.t - 4 || py > h - pad.b + 4) continue;
    let alpha = 0.78;
    if (highlight && highlight !== p.variety) alpha = 0.08;
    ctx.globalAlpha = alpha;
    ctx.fillStyle = beanColor(p.variety);
    ctx.beginPath();
    ctx.arc(px, py, p.isOutlier ? 3.4 : 2.3, 0, Math.PI * 2);
    ctx.fill();
    if (p.isOutlier) {
      ctx.globalAlpha = Math.min(1, alpha + 0.2);
      ctx.strokeStyle = "#B91C1C";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;

  const screenCenters = [];
  if (opts.mode === "kmeans") {
    opts.centers.forEach((c, i) => {
      const px = tf.toX(c.x), py = tf.toY(c.y);
      screenCenters.push({ px, py, i });
      if (opts.cleanCenters && opts.cleanCenters[i]) {
        const cx0 = tf.toX(opts.cleanCenters[i].x), cy0 = tf.toY(opts.cleanCenters[i].y);
        ctx.strokeStyle = "#94A3B8";
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(cx0, cy0);
        ctx.lineTo(px, py);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 3.5;
      drawPlus(ctx, px, py, 8);
      ctx.strokeStyle = CLUSTER_PALETTE[i % CLUSTER_PALETTE.length];
      ctx.lineWidth = 2.2;
      drawPlus(ctx, px, py, 8);
    });
  } else {
    opts.centers.forEach((c, i) => {
      const px = tf.toX(c.x), py = tf.toY(c.y);
      screenCenters.push({ px, py, i });
      ctx.beginPath();
      ctx.arc(px, py, 7, 0, Math.PI * 2);
      ctx.fillStyle = "#FFFFFF";
      ctx.fill();
      ctx.lineWidth = 2.4;
      ctx.strokeStyle = CLUSTER_PALETTE[i % CLUSTER_PALETTE.length];
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(px, py, 2.6, 0, Math.PI * 2);
      ctx.fillStyle = CLUSTER_PALETTE[i % CLUSTER_PALETTE.length];
      ctx.fill();
    });
  }

  ctx.restore();

  const used = [];
  screenCenters.forEach((c) => {
    let lx = c.px + 10, ly = c.py - 10;
    while (used.some((u) => Math.abs(u.lx - lx) < 30 && Math.abs(u.ly - ly) < 14)) ly -= 14;
    used.push({ lx, ly });
    const label = `M${c.i + 1}`;
    ctx.font = "600 11px system-ui, sans-serif";
    const tw = ctx.measureText(label).width;
    ctx.fillStyle = "rgba(255,255,255,0.85)";
    ctx.fillRect(lx - 3, ly - 10, tw + 6, 14);
    ctx.fillStyle = "#0F172A";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(label, lx, ly - 3);
  });

  if (opts.hover) {
    const hx = tf.toX(opts.hover.x), hy = tf.toY(opts.hover.y);
    ctx.beginPath();
    ctx.arc(hx, hy, 9, 0, Math.PI * 2);
    ctx.strokeStyle = "#0F172A";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  return { tf, screenCenters };
}

function drawPlus(ctx, cx, cy, size) {
  ctx.beginPath();
  ctx.moveTo(cx - size, cy);
  ctx.lineTo(cx + size, cy);
  ctx.moveTo(cx, cy - size);
  ctx.lineTo(cx, cy + size);
  ctx.stroke();
}
