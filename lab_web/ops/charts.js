// Chart data (fixed history + deterministic live series) and <canvas> drawing with hover tooltips.
function mulberry32(a) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rnd = (seed) => mulberry32(seed * 2654435761 + 0x5eed)();

const DAYS7 = ["Mon 7 Dec", "Tue 8 Dec", "Wed 9 Dec", "Thu 10 Dec", "Fri 11 Dec", "Sat 12 Dec", "Sun 13 Dec"];
const HOURS = Array.from({ length: 24 }, (_, h) => `${String(h).padStart(2, "0")}:00`);
const SCANS_24H = [12, 8, 5, 4, 6, 22, 64, 140, 210, 265, 318, 412, 296, 255, 270, 330, 284, 220, 150, 96, 60, 38, 24, 15];
const DEPOT_DAY = {
  // 13 Dec delivered / failed per depot
  LDS: [64, 3], LWD: [0, 0], BRS: [71, 5], CDF: [22, 1], GLA: [38, 2], ABZ: [19, 0], NWI: [17, 1],
};
const SCANS_7D = [3420, 3610, 3380, 3550, 3890, 2210, 1340];
const DELIV_7D = [182, 190, 176, 185, 201, 96, 41];
const FAILED_7D = [8, 11, 31, 9, 12, 6, 3];

function days30() {
  const out = [];
  const start = Date.UTC(2026, 10, 14); // 14 Nov
  for (let i = 0; i < 30; i++) {
    const d = new Date(start + i * 86400000);
    const dow = d.getUTCDay();
    const base = dow === 0 ? 1300 : dow === 6 ? 2200 : 3400;
    out.push({ label: `${d.getUTCDate()} ${["Nov", "Dec"][d.getUTCMonth() - 10]}`, v: Math.round(base + rnd(i + 300) * 420) });
  }
  return out;
}
const WEEKS4 = ["w/c 16 Nov", "w/c 23 Nov", "w/c 30 Nov", "w/c 7 Dec"];
const WEEK_DELIV = [1012, 1046, 988, 1071];
const WEEK_FAILED = [44, 39, 51, 80];

// series for a range; tick is the live tick, simMin the simulated minute of day, state for "today" bars
function chartData(range, tick, simMin, state) {
  if (range === "1h") {
    const bucket = Math.floor(simMin / 5);
    const pts = [];
    for (let i = 11; i >= 0; i--) {
      const b = bucket - i;
      const m = b * 5;
      const label = `${String(Math.floor(m / 60) % 24).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
      pts.push({ label, v: Math.round(26 + rnd(b + 9000) * 18 + (i === 0 ? (tick % 20) : 0)) });
    }
    const depots = state.depots.filter((d) => d.serves.length);
    const bars = depots.map((d) => ({
      label: d.name.split(" ")[0] === "Leeds" ? "Leeds W." : d.name.split(" ")[0],
      a: state.deliveries.filter((x) => x.depot === d.id && x.status === "Delivered").length,
      b: state.deliveries.filter((x) => x.depot === d.id && x.status === "Failed").length,
    }));
    return { lineTitle: "Scans per 5 minutes, last hour", line: pts, barTitle: "Today by depot: delivered vs failed", bars };
  }
  if (range === "24h") {
    const bars = Object.entries(DEPOT_DAY)
      .filter(([k]) => k !== "LWD")
      .map(([k, [a, b]]) => ({ label: state.depots.find((d) => d.id === k).name.split(" ")[0] + (k === "LDS" ? " W." : ""), a, b }));
    return {
      lineTitle: "Scans per hour, Sun 13 Dec",
      line: SCANS_24H.map((v, i) => ({ label: HOURS[i], v })),
      barTitle: "Sun 13 Dec by depot: delivered vs failed",
      bars,
    };
  }
  if (range === "7d") {
    return {
      lineTitle: "Scans per day, last 7 days",
      line: SCANS_7D.map((v, i) => ({ label: DAYS7[i], v })),
      barTitle: "Last 7 days: delivered vs failed",
      bars: DAYS7.map((label, i) => ({ label: label.slice(0, 3), a: DELIV_7D[i], b: FAILED_7D[i], full: label })),
    };
  }
  return {
    lineTitle: "Scans per day, last 30 days",
    line: days30(),
    barTitle: "Last 4 weeks: delivered vs failed",
    bars: WEEKS4.map((label, i) => ({ label, a: WEEK_DELIV[i], b: WEEK_FAILED[i] })),
  };
}

function setupCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth;
  const h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

const CH = { grid: "#22324a", axis: "#7d8fa8", line: "#3ad1c5", fill: "rgba(58,209,197,0.12)", a: "#3b82f6", b: "#f2555a" };

function niceMax(v) {
  const p = 10 ** Math.floor(Math.log10(Math.max(v, 1)));
  return Math.ceil(v / p) * p;
}

function drawLine(cv, pts) {
  const { ctx, w, h } = setupCanvas(cv);
  const L = 44, R = 12, T = 12, B = 26;
  const max = niceMax(Math.max(...pts.map((p) => p.v)) * 1.1);
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.fillStyle = CH.axis;
  ctx.strokeStyle = CH.grid;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = T + ((h - T - B) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(L, y);
    ctx.lineTo(w - R, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(String(Math.round(max * (1 - i / 4))), L - 6, y + 4);
  }
  const xs = pts.map((_, i) => L + ((w - L - R) * i) / Math.max(pts.length - 1, 1));
  const ys = pts.map((p) => T + (h - T - B) * (1 - p.v / max));
  ctx.beginPath();
  xs.forEach((x, i) => (i ? ctx.lineTo(x, ys[i]) : ctx.moveTo(x, ys[i])));
  ctx.lineTo(xs[xs.length - 1], h - B);
  ctx.lineTo(xs[0], h - B);
  ctx.closePath();
  ctx.fillStyle = CH.fill;
  ctx.fill();
  ctx.beginPath();
  xs.forEach((x, i) => (i ? ctx.lineTo(x, ys[i]) : ctx.moveTo(x, ys[i])));
  ctx.strokeStyle = CH.line;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = CH.axis;
  ctx.textAlign = "center";
  const every = Math.ceil(pts.length / 8);
  pts.forEach((p, i) => {
    if (i % every === 0) ctx.fillText(p.label.replace(/^(\w{3}) (\d+) \w{3}$/, "$1 $2"), xs[i], h - 8);
  });
  cv._hit = (mx) => {
    let best = 0;
    xs.forEach((x, i) => {
      if (Math.abs(x - mx) < Math.abs(xs[best] - mx)) best = i;
    });
    return { x: xs[best], y: ys[best], text: `${pts[best].label}: ${pts[best].v.toLocaleString("en-GB")} scans` };
  };
}

function drawBars(cv, bars) {
  const { ctx, w, h } = setupCanvas(cv);
  const L = 40, R = 10, T = 12, B = 26;
  const max = niceMax(Math.max(...bars.map((b) => b.a), 1) * 1.1);
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.strokeStyle = CH.grid;
  for (let i = 0; i <= 4; i++) {
    const y = T + ((h - T - B) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(L, y);
    ctx.lineTo(w - R, y);
    ctx.stroke();
    ctx.fillStyle = CH.axis;
    ctx.textAlign = "right";
    ctx.fillText(String(Math.round(max * (1 - i / 4))), L - 6, y + 4);
  }
  const slot = (w - L - R) / bars.length;
  const bw = Math.min(22, slot / 3);
  const rects = [];
  bars.forEach((b, i) => {
    const cx = L + slot * i + slot / 2;
    const ha = ((h - T - B) * b.a) / max;
    const hb = ((h - T - B) * b.b) / max;
    ctx.fillStyle = CH.a;
    ctx.fillRect(cx - bw - 1, h - B - ha, bw, ha);
    ctx.fillStyle = CH.b;
    ctx.fillRect(cx + 1, h - B - hb, bw, hb);
    ctx.fillStyle = CH.axis;
    ctx.textAlign = "center";
    ctx.fillText(b.label, cx, h - 8);
    rects.push({ x0: L + slot * i, x1: L + slot * (i + 1), cx, y: h - B - Math.max(ha, hb), b });
  });
  cv._hit = (mx) => {
    const r = rects.find((q) => mx >= q.x0 && mx < q.x1);
    if (!r) return null;
    return { x: r.cx, y: r.y, text: `${r.b.full || r.b.label}: ${r.b.a} delivered, ${r.b.b} failed` };
  };
}
