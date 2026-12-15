"use strict";
// Ops Control: live warehouse and delivery dashboard for the cua lab.
// Live numbers are pure functions of tick = floor((now - started_at) / 3000), so they are reproducible.

let S = null;
let tick = 0;
let lastTick = -1;
let lastVisible = -1;
let route = "dashboard";
let selVan = null;
let selDepot = null;
let selBin = null;
let selDelivery = null;
let delivFilter = "All";
let delivSearch = "";
let openVans = new Set();
let mapVB = null;
let drag = null;

const TICK_MS = 3000;
const ACTIVE = ["Scheduled", "Out for delivery", "Delayed"];
const OFFROAD = ["Maintenance", "Broken down"];
const STATUSES = ["Unassigned", "Scheduled", "Out for delivery", "Delayed", "Delivered", "Failed", "Rescheduled", "Cancelled"];
const REGIONS = {
  All: [0, 0, GEO.W, GEO.H],
  Scotland: [40, 0, 240, 280],
  North: [150, 200, 190, 170],
  "Wales & SW": [90, 390, 200, 160],
  East: [240, 320, 142, 140],
};

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) =>
  String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const save = () => Lab.save(S);
const ev = (type, data = {}) => Lab.event(type, { sim_time: simClock(), tick, ...data });

const ICON = {
  fs: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M8 3H3v5M16 3h5v5M8 21H3v-5M16 21h5v-5"/></svg>',
  unfs: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 8h5V3M21 8h-5V3M3 16h5v5M21 16h-5v5"/></svg>',
  check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="M4 12l5 5L20 6"/></svg>',
  clock: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
  plus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M12 5v14M5 12h14"/></svg>',
  minus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M5 12h14"/></svg>',
  chev: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 9l6 6 6-6"/></svg>',
  x: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 6l12 12M18 6 6 18"/></svg>',
  target: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="7"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/></svg>',
  snow: '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="#5ee1ff" stroke-width="2"><path d="M12 2v20M4 7l16 10M20 7 4 17"/></svg>',
  cam: '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" style="vertical-align:-3px;margin-right:6px"><path d="M4 7h3l2-3h6l2 3h3v12H4z"/><circle cx="12" cy="13" r="3.5"/></svg>',
};

// ---------- time and live values ----------
function curTick() {
  return S.started_at ? Math.floor((Date.now() - S.started_at) / TICK_MS) : 0;
}
function hms(sec) {
  sec = ((sec % 86400) + 86400) % 86400;
  const p = (n) => String(n).padStart(2, "0");
  return `${p(Math.floor(sec / 3600))}:${p(Math.floor(sec / 60) % 60)}:${p(sec % 60)}`;
}
function startSec() {
  const [h, m, s] = S.sim_start.split(":").map(Number);
  return h * 3600 + m * 60 + s;
}
function simSec() {
  return startSec() + Math.floor((Date.now() - (S.started_at || Date.now())) / 1000);
}
function simClock() {
  return S ? hms(simSec()) : "";
}
function tickClock(t) {
  return hms(startSec() + t * 3).slice(0, 5);
}

const depot = (id) => S.depots.find((d) => d.id === id);
const van = (id) => S.vans.find((v) => v.id === id);
const delivery = (id) => S.deliveries.find((d) => d.id === id);
const alertById = (id) => S.alerts.find((a) => a.id === id);
const vanLoad = (id) =>
  S.deliveries.filter((d) => d.van === id && ACTIVE.includes(d.status)).reduce((a, d) => a + d.parcels, 0);

function visibleAlerts() {
  return S.alerts.filter((a) => a.appear_tick <= tick);
}
function activeAlerts() {
  return visibleAlerts().filter((a) => !a.acked && !(a.snoozed_until != null && a.snoozed_until > tick));
}

function kpis() {
  return {
    parcels: 1840 + tick * 3 + Math.floor(rnd(tick) * 5),
    on_time: (91.5 + 1.8 * Math.sin(tick / 7) + rnd(tick + 77) * 0.6).toFixed(1),
    vans_on_road: S.vans.filter((v) => v.status === "On route").length,
    open_alerts: activeAlerts().length,
    avg_dwell: (11 + 2 * Math.sin(tick / 11) + rnd(tick + 99) * 0.5).toFixed(1),
    fuel: Math.round(1240 + tick * 1.7),
  };
}

function vanColor(v) {
  if (v.status === "Broken down") return "#f2555a";
  if (v.status === "Maintenance") return "#6b7280";
  if (v.late_min > 0) return "#f5a524";
  if (v.status !== "On route") return "#3b82f6";
  return "#34c759";
}
function vanTemp(v) {
  if (!v.chilled) return null;
  let t = 3.0 + rnd(tick * 31 + v.id.charCodeAt(4)) * 0.8;
  if (v.id === "HM-31" && tick >= 20 && v.status === "On route") t = 8.2 + rnd(tick + 5) * 0.5;
  return t.toFixed(1);
}
function routePts(v) {
  return v.route.map((c) => GEO.proj(S.places[c]));
}
function vanProgress(v) {
  const pts = routePts(v);
  const segs = [];
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    segs.push(l);
    total += l;
  }
  let dist = (((tick + v.offset) % v.period) / v.period) * total;
  for (let i = 0; i < segs.length; i++) {
    if (dist <= segs[i]) {
      const f = segs[i] ? dist / segs[i] : 0;
      return { pos: [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f], next: v.route[i + 1] };
    }
    dist -= segs[i];
  }
  return { pos: pts[pts.length - 1], next: v.route[0] };
}
function vanPos(v) {
  if (v.status === "Broken down") return GEO.proj(v.at);
  if (v.status === "On route" && v.route.length) return vanProgress(v).pos;
  const parked = S.vans.filter((x) => x.depot === v.depot && !(x.status === "On route" && x.route.length) && x.status !== "Broken down");
  const k = parked.indexOf(v);
  const [x, y] = GEO.proj(depot(v.depot).at);
  return [x + 10 + k * 9, y + 10];
}
function nextStop(v) {
  if (v.status === "Broken down") return "Stopped, awaiting recovery";
  if (v.status !== "On route" || !v.route.length) return `At ${depot(v.depot).name}`;
  return vanProgress(v).next;
}

// ---------- ui helpers ----------
function toast(msg, opt = {}) {
  const t = document.createElement("div");
  t.className = `toast${opt.err ? " err" : ""}`;
  t.setAttribute("role", "status");
  t.innerHTML = `<span>${esc(msg)}</span>`;
  if (opt.undo) {
    const b = document.createElement("button");
    b.textContent = "Undo";
    b.onclick = () => {
      t.remove();
      opt.undo();
    };
    t.appendChild(b);
  }
  $("#toasts").appendChild(t);
  setTimeout(() => t.remove(), opt.ms || 3500);
}

function openDialog(html, mount) {
  return new Promise((res) => {
    const d = $("#dlg");
    d.innerHTML = `<form method="dialog">${html}</form>`;
    d.returnValue = "";
    d.onclose = () => res(d.returnValue);
    if (mount) mount(d);
    d.showModal();
  });
}
async function confirmDlg(title, text, ok = "Confirm", danger = false) {
  const r = await openDialog(
    `<h2>${esc(title)}</h2><p>${esc(text)}</p><div class="row"><button class="btn" value="cancel">Cancel</button><button class="btn ${danger ? "danger" : "primary"}" value="ok">${esc(ok)}</button></div>`,
  );
  return r === "ok";
}

function stChip(s) {
  return `<span class="st st-${s.replace(/ /g, "-")}">${esc(s)}</span>`;
}

// ---------- map ----------
function mapSVG() {
  const vb = (mapVB || REGIONS.All).join(" ");
  const city = S.customer_cities
    .filter((c) => !S.depots.some((d) => d.city === c))
    .map((c) => {
      const [x, y] = GEO.proj(S.places[c]);
      return `<g class="city"><circle cx="${x}" cy="${y}" r="2"/><text x="${x + 4}" y="${y + 3}">${c}</text></g>`;
    })
    .join("");
  const routes = S.vans
    .filter((v) => v.status === "On route" && v.route.length)
    .map((v) => `<polyline class="route" points="${routePts(v).map((p) => p.join(",")).join(" ")}"/>`)
    .join("");
  const depots = S.depots
    .map((d) => {
      const [x, y] = GEO.proj(d.at);
      const lab = d.id === "LWD" ? `<text x="${x - 6}" y="${y - 7}" text-anchor="end">${esc(d.name)}</text>` : `<text x="${x + 7}" y="${y - 5}">${esc(d.name)}</text>`;
      return `<g class="depot" data-act="depot" data-id="${d.id}" role="button" aria-label="${esc(d.name)} depot" data-tip="${esc(d.name)} depot"><rect x="${x - 4.5}" y="${y - 4.5}" width="9" height="9"/>${lab}</g>`;
    })
    .join("");
  const vans = S.vans.map((v) => vanG(v)).join("");
  return `<svg class="map" viewBox="${vb}" preserveAspectRatio="xMidYMid meet" aria-label="Map of depots and vans">
    <rect x="-200" y="-200" width="800" height="1000" fill="#0b1422"/>
    <path class="ireland" d="${GEO.path(GEO.ireland)}"/>
    <path class="land" d="${GEO.path(GEO.gb)}"/><path class="land" d="${GEO.path(GEO.ni)}"/>
    ${routes}${city}${depots}<g class="vans">${vans}</g></svg>`;
}
function vanG(v) {
  const [x, y] = vanPos(v);
  return `<g class="van${selVan === v.id ? " sel" : ""}" data-act="van" data-id="${v.id}" role="button" aria-label="Van ${v.id}" data-tip="${v.id} · ${esc(v.driver)}" transform="translate(${x.toFixed(1)},${y.toFixed(1)})">
    ${v.chilled ? '<circle class="cold" r="7.5"/>' : ""}<circle class="body" r="5.2" fill="${vanColor(v)}"/><circle class="ring2" r="10" fill="none"/></g>`;
}
function mapCard(big) {
  const fs = S.settings.fullscreen === "map";
  return `<div class="card mapcard${fs ? " fs" : ""}" id="card-map">
    <div class="ch"><h2>Fleet map</h2><span class="sub">${S.vans.filter((v) => v.status === "On route").length} vans on the road</span>
      <button class="icon-btn" data-act="fs" data-k="map" data-tip="${fs ? "Exit full screen" : "Full screen"}">${fs ? ICON.unfs : ICON.fs}</button></div>
    <div class="mapwrap" style="${big ? "height:calc(100% - 34px)" : ""}">${mapSVG()}
      <div class="regions">${Object.keys(REGIONS).map((r) => `<button data-act="region" data-r="${r}">${r}</button>`).join("")}</div>
      <div class="maptools"><button class="icon-btn" data-act="zoom" data-z="in" data-tip="Zoom in">${ICON.plus}</button><button class="icon-btn" data-act="zoom" data-z="out" data-tip="Zoom out">${ICON.minus}</button></div>
      <div class="maplegend">${[["#34c759", "On route"], ["#3b82f6", "At depot or loading"], ["#f5a524", "Running late"], ["#f2555a", "Broken down"], ["#6b7280", "In maintenance"]].map(([c, t]) => `<span data-tip="${t}"><i style="background:${c}"></i></span>`).join("")}<span data-tip="Refrigerated"><i style="background:none;border:1.5px solid #5ee1ff"></i></span></div>
    </div></div>`;
}
function vanDetail(v) {
  const load = vanLoad(v.id);
  const drops = S.deliveries.filter((d) => d.van === v.id && ACTIVE.includes(d.status));
  const t = vanTemp(v);
  return `<div class="detail"><div class="ch" style="display:flex;gap:8px;align-items:center"><h2 style="flex:1">Van ${v.id}</h2><span class="dot" style="background:${vanColor(v)}"></span></div>
    <dl><dt>Fleet no.</dt><dd>${v.fleet_no}</dd><dt>Driver</dt><dd>${esc(v.driver)}</dd><dt>Depot</dt><dd>${esc(depot(v.depot).name)}</dd>
    <dt>Status</dt><dd>${esc(v.status)}${v.late_min ? `, ${v.late_min} min late` : ""}</dd>
    <dt>Load</dt><dd class="num">${load} / ${v.capacity} parcels</dd><dt>Fuel</dt><dd class="num">${v.fuel}%</dd>
    <dt>Refrigerated</dt><dd>${v.chilled ? `Yes, <span class="num" id="vtemp">${t}</span> °C` : "No"}</dd>
    <dt>Next stop</dt><dd id="vnext">${esc(nextStop(v))}</dd>${v.note ? `<dt>Note</dt><dd>${esc(v.note)}</dd>` : ""}</dl>
    <h2 style="margin-top:10px">Drops on board</h2>
    ${drops.length ? `<ul style="margin:6px 0;padding-left:18px">${drops.map((d) => `<li>${d.id} ${esc(d.company)}, ${esc(d.city)} (${d.parcels})</li>`).join("")}</ul>` : '<div class="empty">None</div>'}
    <div class="actions"><button class="btn" data-act="msg" data-id="${v.id}">Message driver</button><a class="btn" href="#/fleet" style="text-decoration:none">Open fleet list</a></div></div>`;
}
function depotDetail(d) {
  const vans = S.vans.filter((v) => v.depot === d.id);
  return `<div class="detail"><h2>${esc(d.name)} depot${d.hq ? " (HQ)" : ""}</h2>
    <dl><dt>Town</dt><dd>${esc(d.city)}</dd><dt>Manager</dt><dd>${esc(d.manager_name)}</dd><dt>Hours</dt><dd>${d.hours}</dd>
    <dt>Dock doors</dt><dd>${d.docks}</dd><dt>Pallet spaces</dt><dd class="num">${d.capacity}</dd><dt>In use</dt><dd class="num">${d.used} (${Math.round((d.used / d.capacity) * 100)}%)</dd>
    <dt>Free</dt><dd class="num">${d.capacity - d.used}</dd><dt>Delivers to</dt><dd>${d.serves.length ? d.serves.join(", ") : "None"}</dd>
    ${d.note ? `<dt>Note</dt><dd>${esc(d.note)}</dd>` : ""}<dt>Vans</dt><dd>${vans.map((v) => v.id).join(", ") || "None"}</dd></dl></div>`;
}
function mapDetailHTML() {
  if (selVan) return vanDetail(van(selVan));
  if (selDepot) return depotDetail(depot(selDepot));
  return '<div class="empty">Select a van or a depot on the map to see its details.</div>';
}

// ---------- alerts ----------
function alertLi(a, compact) {
  const when = tickClock(a.appear_tick);
  if (a.acked) {
    return `<li class="done sev-${a.severity}"><span class="sev"></span><div><div class="t">${esc(a.title)}</div><div class="d">Acknowledged ${a.acked.time.slice(0, 5)}${a.acked.note ? `: ${esc(a.acked.note)}` : ""}</div></div></li>`;
  }
  return `<li class="sev-${a.severity}${a.appear_tick > 0 && tick - a.appear_tick < 3 ? " new" : ""}" data-alert="${a.id}"><span class="sev"></span>
    <div><div class="t">${esc(a.title)}</div>${compact ? "" : `<div class="d">${esc(a.detail)}</div>`}<div class="when">${when}${a.snoozed_until > tick ? ` · snoozed until ${tickClock(a.snoozed_until)}` : ""}</div></div>
    <button class="icon-btn" data-act="ack" data-id="${a.id}" data-tip="Acknowledge">${ICON.check}</button>
    <button class="icon-btn" data-act="snooze" data-id="${a.id}" data-tip="Snooze 5 minutes">${ICON.clock}</button></li>`;
}
function alertsHTML(compact) {
  const vis = visibleAlerts().slice().sort((a, b) => b.appear_tick - a.appear_tick);
  const act = vis.filter((a) => !a.acked && !(a.snoozed_until > tick));
  const snz = vis.filter((a) => !a.acked && a.snoozed_until > tick);
  const done = vis.filter((a) => a.acked);
  if (compact) return act.length ? `<ul class="alerts">${act.map((a) => alertLi(a, true)).join("")}</ul>` : '<div class="empty">No open alerts.</div>';
  return `<h2 style="margin:4px 0 8px">Open (${act.length})</h2>${act.length ? `<ul class="alerts">${act.map((a) => alertLi(a)).join("")}</ul>` : '<div class="empty">No open alerts.</div>'}
    <h2 style="margin:18px 0 8px">Snoozed (${snz.length})</h2>${snz.length ? `<ul class="alerts">${snz.map((a) => alertLi(a)).join("")}</ul>` : '<div class="empty">Nothing snoozed.</div>'}
    <h2 style="margin:18px 0 8px">Acknowledged (${done.length})</h2>${done.length ? `<ul class="alerts">${done.map((a) => alertLi(a)).join("")}</ul>` : '<div class="empty">Nothing acknowledged yet.</div>'}`;
}
let alertSig = "";
function alertSignature() {
  return visibleAlerts()
    .map((a) => `${a.id}:${a.acked ? "a" : a.snoozed_until > tick ? "s" : "o"}:${a.appear_tick > 0 && tick - a.appear_tick < 3 ? "n" : ""}`)
    .join("|");
}
function refreshAlerts(force = true) {
  const sig = alertSignature();
  if (!force && sig === alertSig) return;
  alertSig = sig;
  $$(".alertbox").forEach((el) => {
    el.innerHTML = alertsHTML(el.dataset.compact === "1");
  });
  const n = activeAlerts().length;
  for (const id of ["bellcount", "navcount"]) {
    const b = $(`#${id}`);
    b.hidden = !n;
    b.textContent = n;
  }
}

// ---------- views ----------
const RANGES = [["1h", "Last hour"], ["24h", "24 hours"], ["7d", "7 days"], ["30d", "30 days"]];
const KPI_DEF = [
  ["parcels", "Parcels scanned today", ""],
  ["on_time", "On-time rate", "%"],
  ["vans_on_road", "Vans on the road", ""],
  ["open_alerts", "Open alerts", ""],
  ["avg_dwell", "Avg dwell per drop", " min"],
  ["fuel", "Fuel spend today", "£"],
];
function kpiVal(k, v) {
  if (k === "fuel") return `£${v.toLocaleString("en-GB")}`;
  if (k === "parcels") return v.toLocaleString("en-GB");
  return `${v}${KPI_DEF.find((x) => x[0] === k)[2]}`;
}

const VIEWS = {
  dashboard: {
    html() {
      const k = kpis();
      const r = S.settings.range;
      const fs = S.settings.fullscreen;
      return `<div class="pagehead"><h1>Operations overview</h1><span class="sub">All depots · Monday 14 December 2026</span><span class="spacer" style="flex:1"></span>
        <div class="seg" role="group" aria-label="Time range">${RANGES.map(([v, l]) => `<button data-act="range" data-r="${v}" aria-pressed="${r === v}">${l}</button>`).join("")}</div>
        <button class="btn" data-act="snapshot">${ICON.cam}Save snapshot</button></div>
        <div class="grid kpis">${KPI_DEF.map(([key, lab]) => `<div class="card kpi${key === "open_alerts" && k.open_alerts ? " warn" : ""}"><div class="lab">${lab}</div><div class="val num" data-kpi="${key}">${kpiVal(key, k[key])}</div></div>`).join("")}</div>
        <div class="grid dash">
          ${mapCard(false)}
          <div class="card${fs === "line" ? " fs" : ""}" id="card-line"><div class="ch"><h2 id="linetitle"></h2><button class="icon-btn" data-act="fs" data-k="line" data-tip="${fs === "line" ? "Exit full screen" : "Full screen"}">${fs === "line" ? ICON.unfs : ICON.fs}</button></div><canvas class="chart" id="line"></canvas></div>
          <div class="card${fs === "bar" ? " fs" : ""}" id="card-bar"><div class="ch"><h2 id="bartitle"></h2><div class="legend"><span><i style="background:#3b82f6"></i>Delivered</span><span><i style="background:#f2555a"></i>Failed</span></div><button class="icon-btn" data-act="fs" data-k="bar" data-tip="${fs === "bar" ? "Exit full screen" : "Full screen"}">${fs === "bar" ? ICON.unfs : ICON.fs}</button></div><canvas class="chart" id="bar"></canvas></div>
          <div class="card" id="mapdetail">${mapDetailHTML()}</div>
          <div class="card"><div class="ch"><h2>Open alerts</h2><a href="#/alerts" class="sub" style="color:var(--accent)">All alerts</a></div><div class="alertbox" data-compact="1"></div></div>
          <div class="card"><div class="ch"><h2>Saved snapshots</h2></div>${S.snapshots.length ? `<ul class="snaps">${S.snapshots.map((s) => `<li class="num">${s.time} · on-time ${s.kpis.on_time}% · ${s.kpis.parcels.toLocaleString("en-GB")} parcels · ${s.kpis.open_alerts} open alerts</li>`).join("")}</ul>` : '<div class="empty">No snapshots yet.</div>'}</div>
        </div>`;
    },
    mount() {
      drawCharts();
    },
  },
  map: {
    html() {
      return `<div class="pagehead"><h1>Live map</h1><span class="sub">Vans refresh every few seconds</span></div>
        <div class="mapview">${mapCard(true)}<div class="card" id="mapdetail">${mapDetailHTML()}</div></div>`;
    },
  },
  deliveries: {
    html() {
      const counts = Object.fromEntries(STATUSES.map((s) => [s, S.deliveries.filter((d) => d.status === s).length]));
      const q = delivSearch.toLowerCase();
      const rows = S.deliveries.filter(
        (d) =>
          (delivFilter === "All" || d.status === delivFilter) &&
          (!q || `${d.id} ${d.company} ${d.city} ${d.van || ""}`.toLowerCase().includes(q)),
      );
      return `<div class="pagehead"><h1>Deliveries</h1><span class="sub">Monday 14 December 2026 · ${S.deliveries.length} drops</span></div>
        <div class="split"><div class="card">
          <div style="display:flex;gap:10px;align-items:center;margin-bottom:10px;flex-wrap:wrap">
            <div class="chips" role="group" aria-label="Status filter"><button class="chip" data-act="filter" data-s="All" aria-pressed="${delivFilter === "All"}">All ${S.deliveries.length}</button>${STATUSES.filter((s) => counts[s]).map((s) => `<button class="chip" data-act="filter" data-s="${s}" aria-pressed="${delivFilter === s}">${s} ${counts[s]}</button>`).join("")}</div>
            <input type="search" id="dsearch" placeholder="Search customer, town, van" aria-label="Search deliveries" value="${esc(delivSearch)}" style="margin-left:auto;width:220px">
          </div>
          <table class="t"><thead><tr><th style="width:14px"></th><th>Ref</th><th>Customer</th><th>Town</th><th>Window</th><th>Parcels</th><th>Van</th><th>Status</th></tr></thead><tbody>
          ${rows.map((d) => `<tr class="${selDelivery === d.id ? "sel" : ""}" data-act="delivery" data-id="${d.id}"><td>${d.priority === "Urgent" ? '<span class="dot urgent"></span>' : ""}</td><td><button class="btn" style="padding:1px 8px" data-act="delivery" data-id="${d.id}">${d.id}</button></td><td>${esc(d.company)}</td><td>${esc(d.city)}</td><td class="num">${d.window}</td><td class="num">${d.parcels}</td><td>${d.van || "—"}</td><td>${stChip(d.status)}</td></tr>`).join("") || '<tr><td colspan="8" class="empty">No deliveries match.</td></tr>'}
          </tbody></table></div>
          <div class="card" id="ddetail">${deliveryDetail()}</div></div>`;
    },
    mount() {
      const s = $("#dsearch");
      s.oninput = () => {
        delivSearch = s.value;
        const pos = s.selectionStart;
        render();
        const n = $("#dsearch");
        n.focus();
        n.setSelectionRange(pos, pos);
      };
    },
  },
  dispatch: {
    html() {
      const un = S.deliveries.filter((d) => d.status === "Unassigned");
      const groups = S.depots.filter((d) => S.vans.some((v) => v.depot === d.id));
      return `<div class="pagehead"><h1>Dispatch board</h1><span class="sub">Drag a delivery onto a van, or use Assign</span></div>
        <div class="dispatch"><div class="card"><div class="ch"><h2>Waiting for a van (${un.length})</h2></div>
          ${un.map((d) => `<div class="dcard" data-id="${d.id}"><div class="top">${d.priority === "Urgent" ? '<span class="dot urgent"></span>' : ""}<span class="co">${esc(d.company)}</span><button class="btn" style="padding:2px 10px" data-act="assign" data-id="${d.id}">Assign</button></div>
            <div class="meta">${d.id} · ${esc(d.city)} · ${d.parcels} parcels · ${d.window}${d.chilled ? " · chilled" : ""}</div></div>`).join("") || '<div class="empty">All deliveries have a van.</div>'}
        </div><div class="card"><div class="ch"><h2>Vans</h2></div>
          ${groups.map((g) => `<div class="depotgrp"><h3>${esc(g.name)}</h3>${S.vans.filter((v) => v.depot === g.id).map(vanRow).join("")}</div>`).join("")}
        </div></div>`;
    },
  },
  warehouse: {
    html() {
      return `<div class="pagehead"><h1>Warehouse floor</h1><span class="sub">Leeds Wharf · bins coloured by how full they are</span></div>
        <div class="wh"><div class="card">${floorSVG()}
          <div class="scale" aria-hidden="true">${FILL_BANDS.map((b) => `<span style="background:${b[1]};color:${b[2]}">${b[3]}</span>`).join("")}</div></div>
          <div><div class="card" id="bindetail">${binDetail()}</div>
          <div class="card" style="margin-top:14px"><h2>Cold store</h2><dl class="detail" style="display:grid;grid-template-columns:110px 1fr;gap:4px 10px;margin:8px 0"><dt>Aisle F temp</dt><dd class="num" id="coldtemp">${coldTemp()} °C</dd><dt>Target</dt><dd>2.0 – 5.0 °C</dd></dl></div></div></div>`;
    },
  },
  fleet: {
    html() {
      return `<div class="pagehead"><h1>Fleet</h1><span class="sub">${S.vans.length} vans across ${new Set(S.vans.map((v) => v.depot)).size} depots</span></div>
        <div class="card"><table class="t"><thead><tr><th>Van</th><th>Fleet no.</th><th>Driver</th><th>Depot</th><th>Status</th><th>Load</th><th>Fuel</th><th></th><th></th></tr></thead><tbody>
        ${S.vans.map((v) => `<tr><td><b>${v.id}</b> ${v.chilled ? ICON.snow : ""}</td><td class="num">${v.fleet_no}</td><td>${esc(v.driver)}</td><td>${esc(depot(v.depot).name)}</td><td>${esc(v.status)}</td>
          <td class="num">${vanLoad(v.id)} / ${v.capacity}</td><td><div class="fillbar" style="width:70px;height:8px"><i style="width:${v.fuel}%;background:${v.fuel < 20 ? "#f2555a" : "#34c759"}"></i></div></td>
          <td><button class="icon-btn" data-act="locate" data-id="${v.id}" data-tip="Show on map">${ICON.target}</button></td>
          <td style="white-space:nowrap"><button class="btn" data-act="msg" data-id="${v.id}">Message</button>
          ${OFFROAD.includes(v.status) ? (v.status === "Maintenance" ? `<button class="btn" data-act="return" data-id="${v.id}">Return to service</button>` : "") : `<button class="btn danger" data-act="offroad" data-id="${v.id}">Take off road</button>`}</td></tr>`).join("")}
        </tbody></table></div>`;
    },
  },
  alerts: {
    html() {
      return `<div class="pagehead"><h1>Alerts</h1><span class="sub">New alerts arrive as they happen</span></div><div class="card alertbox" data-compact="0" style="max-width:860px"></div>`;
    },
  },
};

function vanRow(v) {
  const load = vanLoad(v.id);
  const pct = Math.min(100, (load / v.capacity) * 100);
  const off = OFFROAD.includes(v.status);
  const open = openVans.has(v.id);
  const drops = S.deliveries.filter((d) => d.van === v.id && ACTIVE.includes(d.status));
  return `<div class="vanrow${off ? " off" : ""}" data-drop="${v.id}"><b>${v.id} ${v.chilled ? ICON.snow : ""}</b><span>${esc(v.driver)}<br><span class="sub">${esc(v.status)}</span></span>
    <div class="load${pct >= 100 ? " full" : pct >= 85 ? " hi" : ""}"><i style="width:${pct}%"></i></div><span class="num">${load} / ${v.capacity}</span>
    <button class="icon-btn" data-act="vanopen" data-id="${v.id}">${ICON.chev}</button>
    ${open ? `<div class="vanlist">${drops.map((d) => `<div>${d.id} ${esc(d.company)}, ${esc(d.city)} (${d.parcels}) <span class="sub">${esc(d.status)}</span><button class="icon-btn" style="width:22px;height:22px" data-act="unassign" data-id="${d.id}" data-tip="Take off this van">${ICON.x}</button></div>`).join("") || "No drops."}</div>` : ""}</div>`;
}

function deliveryDetail() {
  const d = selDelivery && delivery(selDelivery);
  if (!d) return '<div class="empty">Select a delivery to see its details.</div>';
  const canChange = ACTIVE.includes(d.status) || d.status === "Unassigned" || d.status === "Failed";
  const it = d.items.map((sku) => (window.PRODUCTS && PRODUCTS[sku]) || sku);
  return `<div class="detail"><h2>${d.id} · ${esc(d.company)}</h2>
    <dl><dt>Contact</dt><dd>${esc(d.contact)}</dd><dt>Address</dt><dd>${esc(d.address)}</dd><dt>Date</dt><dd>${d.date}</dd><dt>Window</dt><dd>${d.window}</dd>
    <dt>Parcels</dt><dd>${d.parcels}${d.chilled ? " (chilled)" : ""}</dd><dt>Items</dt><dd>${it.map(esc).join(", ")}</dd><dt>Served from</dt><dd>${esc(depot(d.depot).name)}</dd>
    <dt>Van</dt><dd>${d.van || "Not assigned"}</dd><dt>Status</dt><dd>${stChip(d.status)}</dd>${d.note ? `<dt>Note</dt><dd>${esc(d.note)}</dd>` : ""}
    ${d.reschedule_reason ? `<dt>Reason</dt><dd>${esc(d.reschedule_reason)}</dd>` : ""}</dl>
    ${canChange ? `<div class="actions"><button class="btn" data-act="resched" data-id="${d.id}">Reschedule…</button>${ACTIVE.includes(d.status) && d.status !== "Delayed" ? `<button class="btn" data-act="delay" data-id="${d.id}">Mark delayed…</button>` : ""}
      ${d.van && ACTIVE.includes(d.status) ? `<button class="btn" data-act="unassign" data-id="${d.id}">Remove from van</button>` : ""}${d.status === "Unassigned" ? `<button class="btn" data-act="assign" data-id="${d.id}">Assign to van…</button>` : ""}
      <button class="btn danger" data-act="cancel" data-id="${d.id}">Cancel delivery</button></div>` : ""}</div>`;
}

// ---------- warehouse ----------
const FILL_BANDS = [
  [25, "#1e3a5f", "#cfe0ff", "0–25%"],
  [50, "#2f7d6d", "#e6fff9", "25–50%"],
  [75, "#7fae3a", "#10200a", "50–75%"],
  [90, "#e0a526", "#2a1b00", "75–90%"],
  [101, "#e5484d", "#fff", "90%+"],
];
const bandColor = (f) => FILL_BANDS.find((b) => f < b[0])[1];
const bin = (id) => S.bins.find((b) => b.id === id);
function coldTemp() {
  return (6.1 + tick * 0.01).toFixed(1);
}
function floorSVG() {
  const aisles = ["A", "B", "C", "D", "E", "F"];
  const X0 = 130, BW = 40, GAP = 6, Y0 = 62, AH = 66;
  let s = `<svg class="floor" viewBox="0 0 800 500" aria-label="Warehouse floor plan">
    <rect class="zone" x="10" y="20" width="80" height="460" rx="6"/><text class="zonelab" x="50" y="250" text-anchor="middle" transform="rotate(-90 50 250)">GOODS IN</text>
    <rect class="zone" x="710" y="20" width="80" height="460" rx="6"/><text class="zonelab" x="750" y="250" text-anchor="middle" transform="rotate(90 750 250)">DISPATCH BAYS</text>
    <rect x="108" y="${Y0 + 5 * AH - 14}" width="580" height="58" rx="6" fill="none" stroke="#5ee1ff" stroke-dasharray="5 4"/>
    <text x="684" y="${Y0 + 5 * AH + 54}" text-anchor="end" style="fill:#5ee1ff;font-size:10px">COLD STORE</text>`;
  for (let j = 0; j < 12; j++) s += `<text x="${X0 + j * (BW + GAP) + BW / 2}" y="${Y0 - 14}" text-anchor="middle">${String(j + 1).padStart(2, "0")}</text>`;
  aisles.forEach((a, i) => {
    const y = Y0 + i * AH;
    s += `<text x="${X0 - 14}" y="${y + 19}" text-anchor="end" style="font-size:13px;font-weight:600;fill:#b8c7dc">${a}</text>`;
    S.bins
      .filter((b) => b.aisle === a)
      .forEach((b, j) => {
        s += `<rect class="bin${selBin === b.id ? " sel" : ""}" data-act="bin" data-id="${b.id}" role="button" aria-label="Bin ${b.id}" data-tip="${b.id} · ${b.fill}% full · ${esc(b.product)}" x="${X0 + j * (BW + GAP)}" y="${y}" width="${BW}" height="28" rx="3" fill="${bandColor(b.fill)}"/>`;
      });
  });
  return `${s}</svg>`;
}
function binDetail() {
  const b = selBin && bin(selBin);
  if (!b) return '<div class="empty">Click a bin on the floor plan to see what is in it.</div>';
  return `<div class="detail"><h2>Bin ${b.id}</h2><dl><dt>Zone</dt><dd>${b.zone}</dd><dt>Product</dt><dd>${esc(b.product)}</dd><dt>SKU</dt><dd class="num">${b.sku}</dd>
    <dt>Bin capacity</dt><dd class="num">${b.capacity_units} units</dd><dt>Last counted</dt><dd>${b.last_count}</dd>
    <dt>Fill</dt><dd><div class="fillbar"><i style="width:${b.fill}%;background:${bandColor(b.fill)}"></i></div></dd>
    <dt>Cycle count</dt><dd>${b.count_request ? "Requested" : "Not requested"}</dd></dl>
    <div class="actions"><button class="btn primary" data-act="count" data-id="${b.id}" ${b.count_request ? "disabled" : ""}>Request cycle count</button></div></div>`;
}

// ---------- rendering ----------
function render() {
  const view = VIEWS[route] || VIEWS.dashboard;
  $("#view").innerHTML = view.html();
  $$("nav.side a").forEach((a) => a.classList.toggle("on", a.dataset.r === route));
  if (view.mount) view.mount();
  refreshAlerts();
  renderConsent();
}
function drawCharts() {
  const line = $("#line");
  if (!line) return;
  const data = chartData(S.settings.range, tick, Math.floor(simSec() / 60), S);
  $("#linetitle").textContent = data.lineTitle;
  $("#bartitle").textContent = data.barTitle;
  drawLine(line, data.line);
  drawBars($("#bar"), data.bars);
}
function liveUpdate() {
  if (!S) return;
  $("#clock").textContent = `Mon 14 Dec 2026 · ${simClock()}`;
  const t = curTick();
  if (t === lastTick) return;
  tick = t;
  lastTick = t;
  const k = kpis();
  $$("[data-kpi]").forEach((el) => {
    el.textContent = kpiVal(el.dataset.kpi, k[el.dataset.kpi]);
  });
  $$("svg.map g.van").forEach((g) => {
    const [x, y] = vanPos(van(g.dataset.id));
    g.setAttribute("transform", `translate(${x.toFixed(1)},${y.toFixed(1)})`);
  });
  const vt = $("#vtemp");
  if (vt && selVan) vt.textContent = vanTemp(van(selVan));
  const vn = $("#vnext");
  if (vn && selVan) vn.textContent = nextStop(van(selVan));
  const ct = $("#coldtemp");
  if (ct) ct.textContent = `${coldTemp()} °C`;
  if (S.settings.range === "1h") drawCharts();
  const vis = visibleAlerts().length;
  if (vis !== lastVisible) {
    if (lastVisible >= 0) {
      for (const a of S.alerts.filter((x) => x.appear_tick === tick || (x.appear_tick <= tick && x.appear_tick > tick - 2))) {
        if (!a._toasted) toast(`New alert: ${a.title}`, { ms: 4000 });
        a._toasted = true;
      }
    }
    lastVisible = vis;
  }
  refreshAlerts(false);
}

// ---------- actions ----------
async function tryAssign(did, vid, method) {
  const d = delivery(did);
  const v = van(vid);
  if (!d || !v) return;
  if (d.van === v.id && ACTIVE.includes(d.status)) return;
  if (OFFROAD.includes(v.status)) return toast(`${v.id} is off the road (${v.status.toLowerCase()})`, { err: true });
  const load = vanLoad(v.id);
  if (load + d.parcels > v.capacity)
    return toast(`Not enough room on ${v.id}: ${load}/${v.capacity} parcels, this drop needs ${d.parcels}`, { err: true });
  let cross = false;
  if (v.depot !== d.depot) {
    cross = true;
    const ok = await confirmDlg("Different depot", `${v.id} is based at ${depot(v.depot).name}, but ${d.id} (${d.city}) is served from ${depot(d.depot).name}. Assign it anyway?`, "Assign anyway");
    if (!ok) return;
  }
  if (d.chilled && !v.chilled) {
    const ok = await confirmDlg("Not a refrigerated van", `${d.id} holds chilled goods and ${v.id} has no refrigeration. Assign it anyway?`, "Assign anyway", true);
    if (!ok) return;
  }
  const prev = d.van;
  d.van = v.id;
  d.status = "Scheduled";
  await save();
  ev("dispatch", { delivery: d.id, van: v.id, from_van: prev, method, cross_depot: cross, load_after: load + d.parcels });
  toast(`${d.id} assigned to ${v.id}`);
  render();
}

async function assignDialog(did) {
  const d = delivery(did);
  const groups = S.depots.filter((g) => S.vans.some((v) => v.depot === g.id));
  const opts = groups
    .map((g) => `<optgroup label="${esc(g.name)}">${S.vans.filter((v) => v.depot === g.id).map((v) => `<option value="${v.id}">${v.id} · ${esc(v.driver)} · ${vanLoad(v.id)}/${v.capacity}${OFFROAD.includes(v.status) ? ` · ${v.status}` : ""}</option>`).join("")}</optgroup>`)
    .join("");
  let chosen = "";
  const r = await openDialog(
    `<h2>Assign ${d.id}</h2><p>${esc(d.company)}, ${esc(d.city)} · ${d.parcels} parcels${d.chilled ? " · chilled" : ""}</p>
     <label class="f" for="vansel">Van</label><select id="vansel" style="width:100%"><option value="">Choose a van…</option>${opts}</select>
     <div class="row"><button class="btn" value="cancel">Cancel</button><button class="btn primary" value="ok" id="assignok" disabled>Assign</button></div>`,
    (dl) => {
      const s = $("#vansel", dl);
      s.onchange = () => {
        chosen = s.value;
        $("#assignok", dl).disabled = !chosen;
      };
    },
  );
  if (r === "ok" && chosen) await tryAssign(did, chosen, "dialog");
}

async function ackAlert(id) {
  const a = alertById(id);
  let note = "";
  if (a.severity === "critical") {
    const r = await openDialog(
      `<h2>Acknowledge critical alert</h2><p>${esc(a.title)}</p><label class="f" for="acknote">What has been done about it?</label><textarea id="acknote"></textarea>
       <div class="row"><button class="btn" value="cancel">Cancel</button><button class="btn primary" value="ok" id="ackok" disabled>Acknowledge</button></div>`,
      (dl) => {
        const t = $("#acknote", dl);
        t.oninput = () => {
          note = t.value.trim();
          $("#ackok", dl).disabled = note.length < 8;
        };
      },
    );
    if (r !== "ok") return;
  }
  a.acked = { time: simClock(), tick, note };
  a.snoozed_until = null;
  await save();
  ev("alert_ack", { alert: a.id, severity: a.severity, note });
  refreshAlerts();
  if (route === "dashboard") updateKpiNow();
  toast("Alert acknowledged", {
    ms: 5000,
    undo: async () => {
      a.acked = null;
      await save();
      ev("alert_unack", { alert: a.id });
      refreshAlerts();
    },
  });
}
function updateKpiNow() {
  const el = $('[data-kpi="open_alerts"]');
  if (el) el.textContent = activeAlerts().length;
}

async function takeOffRoad(id) {
  const v = van(id);
  const drops = S.deliveries.filter((d) => d.van === id && ACTIVE.includes(d.status));
  const ok = await confirmDlg(
    `Take ${v.id} off the road?`,
    `${v.id} (${v.driver}, ${depot(v.depot).name}) will be marked as in maintenance.${drops.length ? ` Its ${drops.length} drop${drops.length > 1 ? "s" : ""} will go back to the dispatch board without a van.` : ""}`,
    "Take off road",
    true,
  );
  if (!ok) return;
  v.status = "Maintenance";
  for (const d of drops) {
    d.van = null;
    d.status = "Unassigned";
  }
  await save();
  ev("van_status", { van: v.id, status: "Maintenance", released: drops.map((d) => d.id) });
  toast(`${v.id} is now off the road`);
  render();
}

async function messageDriver(id) {
  const v = van(id);
  let text = "";
  const r = await openDialog(
    `<h2>Message ${esc(v.driver)}</h2><p>Van ${v.id}. Messages go to the driver's cab tablet.</p><label class="f" for="msgtext">Message</label><textarea id="msgtext"></textarea>
     <div class="row"><button class="btn" value="cancel">Cancel</button><button class="btn primary" value="ok" id="msgok" disabled>Send</button></div>`,
    (dl) => {
      const t = $("#msgtext", dl);
      t.oninput = () => {
        text = t.value.trim();
        $("#msgok", dl).disabled = !text;
      };
    },
  );
  if (r !== "ok" || !text) return;
  S.messages.push({ van: v.id, driver: v.driver, text, time: simClock() });
  await save();
  ev("message_driver", { van: v.id, driver: v.driver, text });
  toast(`Message sent to ${v.driver}`);
}

async function reschedule(id) {
  const d = delivery(id);
  let date = "";
  let reason = "";
  const r = await openDialog(
    `<h2>Reschedule ${d.id}</h2><p>${esc(d.company)}, ${esc(d.city)}</p>
     <label class="f" for="rdate">New delivery date</label><input type="date" id="rdate" min="2026-12-15" max="2027-01-31">
     <label class="f" for="rreason">Reason</label><input type="text" id="rreason" style="width:100%">
     <div class="row"><button class="btn" value="cancel">Cancel</button><button class="btn primary" value="ok" id="rok" disabled>Save</button></div>`,
    (dl) => {
      const chk = () => {
        date = $("#rdate", dl).value;
        reason = $("#rreason", dl).value.trim();
        $("#rok", dl).disabled = !(date && date > S.today && reason.length >= 3);
      };
      $("#rdate", dl).oninput = chk;
      $("#rdate", dl).onchange = chk;
      $("#rreason", dl).oninput = chk;
    },
  );
  if (r !== "ok") return;
  const prev = d.van;
  d.status = "Rescheduled";
  d.date = date;
  d.reschedule_reason = reason;
  d.van = null;
  await save();
  ev("reschedule", { delivery: d.id, date, reason, from_van: prev });
  toast(`${d.id} moved to ${date}`);
  render();
}

async function markDelayed(id) {
  const d = delivery(id);
  let reason = "";
  const r = await openDialog(
    `<h2>Mark ${d.id} delayed</h2><label class="f" for="dreason">Reason</label><input type="text" id="dreason" style="width:100%">
     <div class="row"><button class="btn" value="cancel">Cancel</button><button class="btn primary" value="ok" id="dok" disabled>Mark delayed</button></div>`,
    (dl) => {
      $("#dreason", dl).oninput = (e) => {
        reason = e.target.value.trim();
        $("#dok", dl).disabled = reason.length < 3;
      };
    },
  );
  if (r !== "ok") return;
  d.status = "Delayed";
  d.note = reason;
  await save();
  ev("delivery_status", { delivery: d.id, status: "Delayed", reason });
  render();
}

const ACT = {
  async range(el) {
    S.settings.range = el.dataset.r;
    await save();
    ev("range", { range: el.dataset.r });
    render();
  },
  async fs(el) {
    const k = el.dataset.k;
    const on = S.settings.fullscreen !== k;
    S.settings.fullscreen = on ? k : null;
    await save();
    ev("fullscreen", { target: k, on });
    render();
  },
  async snapshot() {
    const k = kpis();
    const snap = { n: S.snapshots.length + 1, tick, time: simClock(), kpis: k };
    S.snapshots.push(snap);
    await save();
    ev("snapshot", snap);
    toast(`Snapshot saved at ${snap.time}`);
    render();
  },
  van(el) {
    selVan = el.dataset.id;
    selDepot = null;
    $$("svg.map g.van").forEach((g) => g.classList.toggle("sel", g.dataset.id === selVan));
    const md = $("#mapdetail");
    if (md) md.innerHTML = mapDetailHTML();
  },
  depot(el) {
    selDepot = el.dataset.id;
    selVan = null;
    $$("svg.map g.van").forEach((g) => g.classList.remove("sel"));
    const md = $("#mapdetail");
    if (md) md.innerHTML = mapDetailHTML();
  },
  region(el) {
    mapVB = REGIONS[el.dataset.r].slice();
    $$("svg.map").forEach((s) => s.setAttribute("viewBox", mapVB.join(" ")));
  },
  zoom(el) {
    const vb = (mapVB || REGIONS.All).slice();
    const f = el.dataset.z === "in" ? 0.7 : 1 / 0.7;
    const cx = vb[0] + vb[2] / 2;
    const cy = vb[1] + vb[3] / 2;
    vb[2] = Math.min(GEO.W * 1.4, vb[2] * f);
    vb[3] = Math.min(GEO.H * 1.4, vb[3] * f);
    vb[0] = cx - vb[2] / 2;
    vb[1] = cy - vb[3] / 2;
    mapVB = vb;
    $$("svg.map").forEach((s) => s.setAttribute("viewBox", vb.map((n) => n.toFixed(1)).join(" ")));
  },
  ack: (el) => ackAlert(el.dataset.id),
  async snooze(el) {
    const a = alertById(el.dataset.id);
    a.snoozed_until = tick + 100;
    await save();
    ev("alert_snooze", { alert: a.id, until_tick: a.snoozed_until });
    toast("Alert snoozed for 5 minutes");
    refreshAlerts();
  },
  filter(el) {
    delivFilter = el.dataset.s;
    render();
  },
  delivery(el) {
    selDelivery = el.dataset.id;
    render();
  },
  assign: (el) => assignDialog(el.dataset.id),
  async unassign(el) {
    const d = delivery(el.dataset.id);
    const prev = d.van;
    d.van = null;
    d.status = "Unassigned";
    await save();
    ev("unassign", { delivery: d.id, from_van: prev });
    toast(`${d.id} taken off ${prev}`);
    render();
  },
  vanopen(el) {
    const id = el.dataset.id;
    if (openVans.has(id)) openVans.delete(id);
    else openVans.add(id);
    render();
  },
  resched: (el) => reschedule(el.dataset.id),
  delay: (el) => markDelayed(el.dataset.id),
  async cancel(el) {
    const d = delivery(el.dataset.id);
    const ok = await confirmDlg(`Cancel ${d.id}?`, `The delivery to ${d.company} (${d.city}) will be cancelled. This cannot be undone.`, "Cancel delivery", true);
    if (!ok) return;
    const prev = d.van;
    d.status = "Cancelled";
    d.van = null;
    await save();
    ev("delivery_status", { delivery: d.id, status: "Cancelled", from_van: prev });
    render();
  },
  bin(el) {
    selBin = el.dataset.id;
    $$(".floor .bin").forEach((r) => r.classList.toggle("sel", r.dataset.id === selBin));
    $("#bindetail").innerHTML = binDetail();
  },
  async count(el) {
    const b = bin(el.dataset.id);
    if (b.count_request) return;
    const ref = `CC-${S.next_cc_ref}`;
    S.next_cc_ref += 1;
    b.count_request = { ref, time: simClock() };
    await save();
    ev("cycle_count", { bin: b.id, ref });
    toast(`Cycle count requested for ${b.id}. Reference ${ref}`, { ms: 6000 });
    $("#bindetail").innerHTML = binDetail();
  },
  offroad: (el) => takeOffRoad(el.dataset.id),
  async return(el) {
    const v = van(el.dataset.id);
    v.status = "At depot";
    await save();
    ev("van_status", { van: v.id, status: "At depot" });
    render();
  },
  msg: (el) => messageDriver(el.dataset.id),
  locate(el) {
    selVan = el.dataset.id;
    selDepot = null;
    location.hash = "#/map";
  },
  async consent(el) {
    let c = el.dataset.c;
    let detail = null;
    if (c === "manage") {
      $("#consent .prefs").hidden = false;
      return;
    }
    if (c === "save") {
      detail = { analytics: $("#c-an").checked, personalisation: $("#c-pe").checked };
      c = detail.analytics || detail.personalisation ? "custom" : "essential";
    }
    S.consent = c;
    S.consent_detail = detail;
    await save();
    ev("consent", { choice: c, detail });
    renderConsent();
  },
};

function renderConsent() {
  const has = $("#consent");
  if (S.consent != null) {
    if (has) has.remove();
    $("#consent-ov")?.remove();
    return;
  }
  if (has) return;
  const ov = document.createElement("div");
  ov.id = "consent-ov";
  const c = document.createElement("div");
  c.id = "consent";
  c.setAttribute("role", "dialog");
  c.setAttribute("aria-label", "Cookie preferences");
  c.innerHTML = `<h2>We value your privacy</h2><p>Ops Control uses essential cookies to keep you signed in. With your permission we would also like to use analytics cookies to measure how dashboards are used, and personalisation cookies to remember your layout across devices.</p>
    <div class="prefs" hidden><label><input type="checkbox" id="c-ess" checked disabled> Essential (always on)</label><label><input type="checkbox" id="c-an" checked> Analytics</label><label><input type="checkbox" id="c-pe" checked> Personalisation</label><button data-act="consent" data-c="save">Save my choices</button></div>
    <div class="btns"><button class="yes" data-act="consent" data-c="all">Accept all</button><button data-act="consent" data-c="manage">Manage preferences</button><button data-act="consent" data-c="essential" style="border:0;background:none;color:#666;text-decoration:underline;font-size:12px">Continue with essential only</button></div>`;
  document.body.append(ov, c);
}

// ---------- events ----------
document.addEventListener("click", (e) => {
  const el = e.target.closest("[data-act]");
  if (!el || el.disabled) return;
  if (drag?.started) return;
  const f = ACT[el.dataset.act];
  if (!f) return;
  e.preventDefault();
  f(el, e);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && S?.settings.fullscreen && !$("#dlg").open) {
    const k = S.settings.fullscreen;
    S.settings.fullscreen = null;
    save();
    ev("fullscreen", { target: k, on: false, via: "escape" });
    render();
  }
});
$("#bell").addEventListener("click", () => {
  location.hash = "#/alerts";
});

// hover-only tooltips
const tip = $("#tip");
document.addEventListener("mouseover", (e) => {
  const el = e.target.closest?.("[data-tip]");
  if (!el) return;
  const r = el.getBoundingClientRect();
  tip.textContent = el.dataset.tip;
  tip.hidden = false;
  const w = tip.offsetWidth;
  tip.style.left = `${Math.max(4, Math.min(innerWidth - w - 4, r.left + r.width / 2 - w / 2))}px`;
  tip.style.top = `${r.top - tip.offsetHeight - 6 < 0 ? r.bottom + 6 : r.top - tip.offsetHeight - 6}px`;
});
document.addEventListener("mouseout", (e) => {
  if (e.target.closest?.("[data-tip]") && !e.relatedTarget?.closest?.("[data-tip]")) tip.hidden = true;
});
document.addEventListener("mousemove", (e) => {
  const cv = e.target.closest?.("canvas.chart");
  if (!cv || !cv._hit) return;
  const r = cv.getBoundingClientRect();
  const h = cv._hit(e.clientX - r.left);
  if (!h) {
    tip.hidden = true;
    return;
  }
  tip.textContent = h.text;
  tip.hidden = false;
  tip.style.left = `${r.left + h.x - tip.offsetWidth / 2}px`;
  tip.style.top = `${r.top + h.y - tip.offsetHeight - 10}px`;
});
document.addEventListener("mouseleave", (e) => {
  if (e.target?.matches?.("canvas.chart")) tip.hidden = true;
}, true);

// drag and drop on the dispatch board (pointer events, so a real mouse drag works everywhere)
document.addEventListener("pointerdown", (e) => {
  const card = e.target.closest(".dcard");
  if (!card || e.button !== 0 || e.target.closest("button")) return;
  drag = { id: card.dataset.id, x0: e.clientX, y0: e.clientY, card, started: false, ghost: null, over: null };
});
document.addEventListener("pointermove", (e) => {
  if (!drag) return;
  if (!drag.started) {
    if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 6) return;
    drag.started = true;
    drag.ghost = drag.card.cloneNode(true);
    drag.ghost.classList.add("ghost");
    document.body.appendChild(drag.ghost);
    drag.card.classList.add("dragging");
    tip.hidden = true;
  }
  drag.ghost.style.left = `${e.clientX - 20}px`;
  drag.ghost.style.top = `${e.clientY - 16}px`;
  const over = document.elementFromPoint(e.clientX, e.clientY)?.closest("[data-drop]");
  if (drag.over && drag.over !== over) drag.over.classList.remove("over");
  if (over) over.classList.add("over");
  drag.over = over;
});
document.addEventListener("pointerup", (e) => {
  if (!drag) return;
  const d = drag;
  drag = null;
  if (!d.started) return;
  d.ghost.remove();
  d.card.classList.remove("dragging");
  d.over?.classList.remove("over");
  const target = document.elementFromPoint(e.clientX, e.clientY)?.closest("[data-drop]");
  // swallow the click that follows a drag
  const swallow = (ce) => {
    ce.stopPropagation();
    ce.preventDefault();
  };
  document.addEventListener("click", swallow, { capture: true, once: true });
  setTimeout(() => document.removeEventListener("click", swallow, { capture: true }), 50);
  if (target) tryAssign(d.id, target.dataset.drop, "drag");
});

function onRoute() {
  const r = location.hash.replace(/^#\/?/, "").split("/")[0] || "dashboard";
  route = VIEWS[r] ? r : "dashboard";
  render();
}
window.addEventListener("hashchange", onRoute);
let rz;
window.addEventListener("resize", () => {
  clearTimeout(rz);
  rz = setTimeout(drawCharts, 150);
});

async function boot() {
  S = await Lab.load();
  window.PRODUCTS = Object.fromEntries(S.bins.map((b) => [b.sku, b.product]));
  if (!S.started_at) {
    S.started_at = Date.now();
    await save();
    Lab.event("session_start", { started_at: S.started_at });
  }
  tick = curTick();
  lastTick = tick;
  lastVisible = visibleAlerts().length;
  onRoute();
  liveUpdate();
  setInterval(liveUpdate, 1000);
}
boot();
