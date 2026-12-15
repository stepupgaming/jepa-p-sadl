"use strict";
/* Halden CRM - lab app. All data lives in the lab server state (Lab.load/Lab.save); every change is saved at once
   and meaningful actions are logged with Lab.event so tasks can be graded from state/events only. */

const TODAY = "2026-12-14";
const CITIES = ["Aberdeen", "Bath", "Bristol", "Cardiff", "Derry", "Exeter", "Glasgow", "Hull", "Leeds", "Norwich", "Oxford", "York"];
const STAGES = ["Lead", "Qualified", "Proposal", "Won", "Lost"];
const OPEN_STAGES = ["Lead", "Qualified", "Proposal"];
const PAGE_SIZE = 25;
const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[a-z]{2,}$/i;
const POSTCODE_RE = /^[A-Z]{1,2}[0-9][A-Z0-9]? ?[0-9][A-Z]{2}$/i;
const PHONE_RE = /^\+?[0-9 ()-]{7,20}$/;

let S = null;
let chain = Promise.resolve();
const UI = { sort: { key: "company", dir: 1 }, q: "", tier: "", city: "", mgr: "", page: 1, sel: new Set(),
  actFilter: "all", year: "2026", pipeOwner: "", pipeQ: "", loginError: "" };

/* ---------- helpers ---------- */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pad = (n) => String(n).padStart(2, "0");
const money = (v) => "£" + Number(v).toLocaleString("en-GB");
const fmtDate = (iso) => { if (!iso) return ""; const d = new Date(iso.slice(0, 10) + "T12:00:00"); return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }); };
const fmtDateTime = (iso) => fmtDate(iso) + (iso.length > 10 ? ", " + iso.slice(11, 16) : "");
const nowIso = () => { const t = new Date(); return `${TODAY}T${pad(t.getHours())}:${pad(t.getMinutes())}:${pad(t.getSeconds())}`; };
const emp = (id) => S.employees.find((e) => e.id === id);
const empName = (id) => emp(id)?.name ?? "—";
const cust = (id) => S.customers.find((c) => c.id === id);
const openDeals = (cid) => S.deals.filter((d) => d.customer_id === cid && OPEN_STAGES.includes(d.stage));
const initials = (n) => n.split(" ").map((p) => p[0]).join("").slice(0, 2).toUpperCase();
function persist() { chain = chain.then(() => Lab.save(S)).catch(() => {}); return chain; }
function ev(type, data = {}) { Lab.event(type, data); }

const I = {
  logo: '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12l4-8h10l4 8-4 8H7z"/><path d="M9 12h6"/></svg>',
  dash: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="9"/><rect x="14" y="3" width="7" height="5"/><rect x="14" y="12" width="7" height="9"/><rect x="3" y="16" width="7" height="5"/></svg>',
  users: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="9" cy="8" r="4"/><path d="M2 21c0-4 3-7 7-7s7 3 7 7"/><path d="M16 4a4 4 0 010 8M22 21c0-3-2-5-4-6"/></svg>',
  pipe: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="5" height="16"/><rect x="10" y="4" width="5" height="11"/><rect x="17" y="4" width="4" height="7"/></svg>',
  star: '<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2l3 7 7 .6-5.3 4.7 1.6 7.2L12 17.8 5.7 21.5l1.6-7.2L2 9.6 9 9z"/></svg>',
  pencil: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 20h4L20 8l-4-4L4 16z"/></svg>',
  x: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  trash: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/></svg>',
  cal: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/></svg>',
  dots: '<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><circle cx="5" cy="12" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="12" r="2"/></svg>',
  phone: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M5 3h4l2 5-3 2a12 12 0 006 6l2-3 5 2v4a2 2 0 01-2 2A18 18 0 013 5a2 2 0 012-2z"/></svg>',
  mail: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 7l9 6 9-6"/></svg>',
  meet: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="8" r="4"/><path d="M4 21c1-5 4-7 8-7s7 2 8 7"/></svg>',
  note: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M5 3h10l4 4v14H5z"/><path d="M9 12h6M9 16h6"/></svg>',
  sort: '<svg width="10" height="10" viewBox="0 0 10 10" fill="currentColor"><path d="M5 1l3 3H2zM5 9L2 6h6z"/></svg>',
};

/* ---------- toasts ---------- */
function toast(msg, { undo = null, ms = 5000 } = {}) {
  const el = document.createElement("div");
  el.className = "toast";
  el.setAttribute("role", "status");
  el.innerHTML = `<span>${esc(msg)}</span>` + (undo ? '<button type="button">Undo</button>' : "");
  $("#toasts").appendChild(el);
  const t = setTimeout(() => el.remove(), ms);
  if (undo) el.querySelector("button").onclick = () => { clearTimeout(t); el.remove(); undo(); };
}

/* ---------- modal ---------- */
let modalOnClose = null;
function openModal(html, { wide = false, onClose = null, label = "" } = {}) {
  $("#modal-root").innerHTML = `<div class="overlay"><div class="modal ${wide ? "wide" : ""}" role="dialog" aria-modal="true" aria-label="${esc(label)}">${html}</div></div>`;
  modalOnClose = onClose;
  const m = $("#modal-root .modal");
  const first = m.querySelector("input:not([readonly]):not([type=radio]):not([type=checkbox]), textarea, select");
  if (first) setTimeout(() => first.focus(), 30);
  return m;
}
function closeModal() { $("#modal-root").innerHTML = ""; const f = modalOnClose; modalOnClose = null; if (f) f(); }
const modalOpen = () => !!$("#modal-root").firstElementChild;

/* ---------- menus ---------- */
function closeMenus() { $$(".menu.floating, .popover.floating").forEach((m) => m.remove()); }
function openMenu(anchor, items, { label = "Menu" } = {}) {
  closeMenus();
  const m = document.createElement("div");
  m.className = "menu floating";
  m.setAttribute("role", "menu");
  m.setAttribute("aria-label", label);
  m.innerHTML = items.map((it, i) => it === "-" ? '<div class="sep"></div>' : it.head ? `<div class="mhead">${esc(it.head)}</div>` :
    `<button type="button" role="menuitem" data-i="${i}">${esc(it.label)}</button>`).join("");
  const r = anchor.getBoundingClientRect();
  m.style.position = "fixed";
  m.style.top = r.bottom + 4 + "px";
  m.style.left = Math.max(8, Math.min(window.innerWidth - 230, r.right - 200)) + "px";
  m.style.right = "auto";
  document.body.appendChild(m);
  m.addEventListener("click", (e) => { const b = e.target.closest("button[data-i]"); if (!b) return; closeMenus(); items[+b.dataset.i].run(); });
  setTimeout(() => m.querySelector("button")?.focus(), 10);
}
document.addEventListener("mousedown", (e) => {
  if (!e.target.closest(".menu.floating, .popover.floating, [data-menu-anchor]")) closeMenus();
  if (!e.target.closest(".dp")) $$(".dp .cal").forEach((c) => c.remove());
});

/* ---------- date picker ---------- */
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
function dpHtml(id, label, value, { clearable = false, required = false } = {}) {
  return `<div class="dp field" data-dp="${id}"><label for="${id}">${esc(label)}${required ? " *" : ""}</label><div class="dpin">
    <input type="text" id="${id}" readonly placeholder="Select a date" value="${value ? esc(fmtDate(value)) : ""}" data-value="${value || ""}">
    <button type="button" class="iconbtn" data-dpbtn aria-label="Open calendar">${I.cal}</button>
    ${clearable ? '<button type="button" class="btn sm" data-dpclear>Clear</button>' : ""}</div></div>`;
}
function dpOpen(wrap) {
  $$(".dp .cal").forEach((c) => c.remove());
  const input = wrap.querySelector("input");
  const base = input.dataset.value || TODAY;
  let y = +base.slice(0, 4), mo = +base.slice(5, 7) - 1;
  const cal = document.createElement("div");
  cal.className = "cal";
  cal.setAttribute("role", "dialog");
  cal.setAttribute("aria-label", "Calendar");
  const draw = () => {
    const first = new Date(y, mo, 1);
    const lead = (first.getDay() + 6) % 7;
    const days = new Date(y, mo + 1, 0).getDate();
    let cells = "";
    for (let i = 0; i < lead; i++) cells += "<span></span>";
    for (let d = 1; d <= days; d++) {
      const iso = `${y}-${pad(mo + 1)}-${pad(d)}`;
      const lab = new Date(y, mo, d).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long", year: "numeric" });
      cells += `<button type="button" data-day="${iso}" aria-label="${lab}" class="${iso === TODAY ? "today" : ""} ${iso === input.dataset.value ? "sel" : ""}">${d}</button>`;
    }
    cal.innerHTML = `<div class="calhead"><button type="button" data-nav="-1">‹</button><span>${MONTHS[mo]} ${y}</span><button type="button" data-nav="1">›</button></div>
      <div class="wk">${["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"].map((w) => `<span>${w}</span>`).join("")}${cells}</div>`;
  };
  draw();
  cal.addEventListener("click", (e) => {
    const nav = e.target.closest("[data-nav]");
    if (nav) { mo += +nav.dataset.nav; if (mo < 0) { mo = 11; y--; } if (mo > 11) { mo = 0; y++; } draw(); return; }
    const day = e.target.closest("[data-day]");
    if (day) { input.dataset.value = day.dataset.day; input.value = fmtDate(day.dataset.day); cal.remove(); input.dispatchEvent(new Event("change", { bubbles: true })); input.focus(); }
  });
  wrap.querySelector(".dpin").after(cal);
}
document.addEventListener("click", (e) => {
  const w = e.target.closest(".dp");
  if (!w) return;
  if (e.target.closest("[data-dpclear]")) { const i = w.querySelector("input"); i.dataset.value = ""; i.value = ""; i.dispatchEvent(new Event("change", { bubbles: true })); return; }
  if (e.target.closest("[data-dpbtn]") || e.target.matches(".dpin input")) { if (w.querySelector(".cal")) w.querySelector(".cal").remove(); else dpOpen(w); }
});
const dpVal = (id) => $("#" + id)?.dataset.value || "";

/* ---------- boot & routing ---------- */
async function boot() {
  S = await Lab.load();
  window.addEventListener("hashchange", onRoute);
  window.addEventListener("focus", async () => { if (modalOpen() || dragState) return; await chain; S = await Lab.load(); render(); });
  render();
}
async function onRoute() { closeMenus(); await chain; S = await Lab.load(); if (modalOpen() && !$("#modal-root [data-keep]")) closeModal(); render(); }
function route() {
  const p = location.hash.replace(/^#\/?/, "").split("/");
  if (p[0] === "customers" && p[1]) return { name: "customer", id: p[1], tab: p[2] || "overview" };
  if (p[0] === "customers") return { name: "customers" };
  if (p[0] === "pipeline") return { name: "pipeline" };
  if (p[0] === "login") return { name: "login" };
  return { name: "dashboard" };
}
function render() {
  renderConsent();
  if (!S.session.logged_in) { renderLogin(); return; }
  const r = route();
  if (r.name === "login") { location.hash = "#/dashboard"; return; }
  $("#app").innerHTML = `<div class="shell">
    <header class="topbar"><div class="brand">${I.logo}<span>Halden CRM</span></div>
      <div class="topsearch"><label class="sr" for="gsearch">Search customers</label><input id="gsearch" type="search" placeholder="Search customers…  (press Enter)"></div>
      <div class="userbox"><button type="button" class="userbtn" id="userbtn" data-menu-anchor aria-haspopup="menu"><span class="avatar">SR</span><span>Sam Rivera</span></button></div>
    </header>
    <aside class="side"><nav aria-label="Main">
      <a href="#/dashboard" class="${r.name === "dashboard" ? "active" : ""}">${I.dash}Dashboard</a>
      <a href="#/customers" class="${r.name.startsWith("customer") ? "active" : ""}">${I.users}Customers</a>
      <a href="#/pipeline" class="${r.name === "pipeline" ? "active" : ""}">${I.pipe}Pipeline</a>
    </nav><div class="foot">Halden &amp; Moss Supply<br>CRM 4.2 · ${fmtDate(TODAY)}</div></aside>
    <main id="main"></main></div>`;
  $("#gsearch").addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    UI.q = e.target.value; UI.page = 1;
    if (route().name === "customers") renderCustomers(); else location.hash = "#/customers";
  });
  $("#userbtn").onclick = (e) => openMenu(e.currentTarget, [{ head: "Signed in as sam.rivera" }, { label: "Sign out", run: signOut }], { label: "Account" });
  if (r.name === "dashboard") renderDashboard();
  else if (r.name === "customers") renderCustomers();
  else if (r.name === "customer") renderCustomer(r.id, r.tab);
  else if (r.name === "pipeline") renderPipeline();
  if (!S.ui.whats_new_seen && !modalOpen()) showWhatsNew();
}
function signOut() {
  S.session.logged_in = false; S.session.return_to = null; S.session.expired_notice = false;
  persist(); ev("logout"); location.hash = "#/login"; render();
}

/* session expiry: in the 'expiry' variant the first save of any form throws the user back to the login page */
function sessionExpired() {
  if (S.session.expire_on !== "first_save") return false;
  S.session.expire_on = null; S.session.logged_in = false; S.session.expired_notice = true;
  S.session.return_to = location.hash || "#/dashboard";
  persist(); ev("session_expired", { route: location.hash });
  modalOnClose = null; $("#modal-root").innerHTML = "";
  render();
  return true;
}

/* ---------- consent ---------- */
function renderConsent() {
  const root = $("#banner-root");
  if (S.consent) { root.innerHTML = ""; return; }
  if (root.firstElementChild) return;
  root.innerHTML = `<section class="consent" role="region" aria-label="Cookie consent">
    <div><h2>Your privacy</h2><p>Halden CRM uses cookies to keep you signed in. With your permission we also use analytics cookies to measure usage and marketing cookies to personalise product news. You can change this at any time.</p></div>
    <div class="acts"><button type="button" class="btn" data-c="manage">Manage preferences</button><button type="button" class="btn" data-c="necessary">Necessary only</button><button type="button" class="btn primary" data-c="all">Accept all</button></div></section>`;
  root.onclick = (e) => {
    const b = e.target.closest("[data-c]"); if (!b) return;
    if (b.dataset.c === "all") setConsent({ choice: "all", analytics: true, marketing: true });
    else if (b.dataset.c === "necessary") setConsent({ choice: "necessary", analytics: false, marketing: false });
    else {
      const m = openModal(`<header><h2>Cookie preferences</h2><button type="button" class="iconbtn" data-x>${I.x}</button></header><div class="body">
        <label class="cb" style="display:flex;gap:8px;font-size:14px;color:var(--text)"><input type="checkbox" checked disabled> Strictly necessary (always on)</label>
        <label class="cb" style="display:flex;gap:8px;font-size:14px;color:var(--text)"><input type="checkbox" id="ck-an" checked> Analytics</label>
        <label class="cb" style="display:flex;gap:8px;font-size:14px;color:var(--text)"><input type="checkbox" id="ck-mk" checked> Marketing</label></div>
        <footer><button type="button" class="btn primary" id="ck-save">Save preferences</button></footer>`, { label: "Cookie preferences" });
      m.querySelector("[data-x]").onclick = closeModal;
      m.querySelector("#ck-save").onclick = () => {
        const an = $("#ck-an").checked, mk = $("#ck-mk").checked;
        closeModal(); setConsent({ choice: an || mk ? "custom" : "necessary", analytics: an, marketing: mk });
      };
    }
  };
}
function setConsent(c) { S.consent = { ...c, at: nowIso() }; persist(); ev("consent", c); $("#banner-root").innerHTML = ""; }

/* ---------- login ---------- */
function renderLogin() {
  if (location.hash !== "#/login") history.replaceState(null, "", "#/login");
  $("#app").innerHTML = `<div class="loginwrap"><form class="loginbox" id="loginform" novalidate>
    <div class="brand">${I.logo}<span>Halden CRM</span></div>
    <h1>Sign in</h1><p class="sub">Halden &amp; Moss Supply · staff access</p>
    ${S.session.expired_notice ? '<div class="alert info" role="alert">Your session has expired. Please sign in again to continue. Unsaved changes were lost.</div>' : ""}
    ${UI.loginError ? `<div class="alert" role="alert">${esc(UI.loginError)}</div>` : ""}
    <div class="field"><label for="lg-user">Username</label><input type="text" id="lg-user" autocomplete="off"></div>
    <div class="field"><label for="lg-pass">Password</label><input type="password" id="lg-pass" autocomplete="off"></div>
    <div class="field"><label style="display:flex;gap:8px;align-items:center;color:var(--text);font-size:14px"><input type="checkbox" id="lg-rem"> Keep me signed in</label></div>
    <button class="btn primary" style="width:100%;justify-content:center" id="lg-go" disabled>Sign in</button>
    <p class="sub" style="margin-top:14px;font-size:12px">Forgot your password? Contact IT on ext. 4400.</p></form></div>`;
  const u = $("#lg-user"), p = $("#lg-pass"), go = $("#lg-go");
  const upd = () => { go.disabled = !(u.value.trim() && p.value); };
  u.oninput = upd; p.oninput = upd;
  setTimeout(() => u.focus(), 30);
  $("#loginform").onsubmit = (e) => {
    e.preventDefault();
    if (go.disabled) return;
    if (u.value.trim() === S.credentials.username && p.value === S.credentials.password) {
      UI.loginError = "";
      const target = S.session.return_to || "#/dashboard";
      S.session.logged_in = true; S.session.expired_notice = false; S.session.return_to = null;
      persist(); ev("login", { user: u.value.trim() });
      history.replaceState(null, "", target);
      render();
    } else {
      UI.loginError = "Incorrect username or password.";
      ev("login_failed", { user: u.value.trim() });
      renderLogin();
    }
  };
}

/* ---------- what's new modal ---------- */
function showWhatsNew() {
  const m = openModal(`<header><h2>What's new in Halden CRM 4.2</h2><button type="button" class="iconbtn" data-x>${I.x}</button></header>
    <div class="body"><ul style="margin:0;padding-left:18px;line-height:1.9">
    <li>Drag deals between pipeline stages, or use the card menu.</li>
    <li>Merge duplicate customer records from the customer page.</li>
    <li>Choose which columns the customer table shows.</li>
    <li>Log calls with follow-up dates straight from a customer.</li>
    <li>Export customer lists as CSV or a summary report.</li></ul></div>
    <footer><button type="button" class="btn" data-later>Remind me later</button><button type="button" class="btn primary" data-ok>Got it</button></footer>`,
  { label: "What's new", onClose: () => { if (!S.ui.whats_new_seen) { S.ui.whats_new_seen = true; persist(); ev("whats_new_dismissed"); } } });
  m.querySelector("[data-x]").onclick = closeModal;
  m.querySelector("[data-ok]").onclick = closeModal;
  m.querySelector("[data-later]").onclick = closeModal;
}

/* ---------- dashboard ---------- */
function renderDashboard() {
  const open = S.deals.filter((d) => OPEN_STAGES.includes(d.stage) && cust(d.customer_id));
  const won = S.deals.filter((d) => d.stage === "Won" && d.close_date?.startsWith("2026"));
  const calls = S.activities.filter((a) => a.type === "call" && a.at.startsWith("2026-12"));
  const recent = [...S.activities].sort((a, b) => b.at.localeCompare(a.at)).slice(0, 8);
  $("#main").innerHTML = `<h1>Dashboard</h1><div class="sub">Good afternoon, Sam. Here is how the book looks today.</div>
    <div class="cards">
      <div class="card kpi"><div class="l">Active customers</div><div class="v">${S.customers.length}</div></div>
      <div class="card kpi"><div class="l">Open pipeline</div><div class="v">${money(open.reduce((s, d) => s + d.value, 0))}</div></div>
      <div class="card kpi"><div class="l">Won in 2026</div><div class="v">${money(won.reduce((s, d) => s + d.value, 0))}</div></div>
      <div class="card kpi"><div class="l">Calls this month</div><div class="v">${calls.length}</div></div></div>
    <div class="charts">
      <div class="card"><div class="row" style="margin-bottom:10px"><h2 style="margin:0">Revenue by quarter</h2>
        <div style="margin-left:auto" class="row"><label for="yr" style="margin:0">Year</label><select id="yr"><option>2026</option><option>2025</option></select></div></div>
        <canvas id="revchart" width="620" height="300" role="img" aria-label="Revenue bar chart"></canvas></div>
      <div class="card"><h2>Open pipeline by stage</h2><canvas id="stagechart" width="440" height="300" role="img" aria-label="Pipeline chart"></canvas></div></div>
    <div class="card" style="margin-top:14px"><h2>Recent activity</h2><ul class="timeline">${recent.map(actItem).join("")}</ul></div>`;
  $("#yr").value = UI.year;
  $("#yr").onchange = (e) => { UI.year = e.target.value; drawRevenue(); };
  drawRevenue();
  const sums = OPEN_STAGES.map((st) => open.filter((d) => d.stage === st).reduce((s, d) => s + d.value, 0));
  drawHBars($("#stagechart"), OPEN_STAGES, sums);
}
function setupCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = +cv.getAttribute("width"), h = +cv.getAttribute("height");
  cv.style.width = "100%"; cv.style.maxWidth = w + "px"; cv.style.height = "auto";
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr);
  return [g, w, h];
}
function drawRevenue() {
  const cv = $("#revchart"); if (!cv) return;
  const [g, w, h] = setupCanvas(cv);
  const data = S.revenue[UI.year];
  const qs = ["Q1", "Q2", "Q3", "Q4"], vals = qs.map((q) => data[q]);
  const max = 500, L = 50, B = h - 40, T = 20;
  g.fillStyle = "#151e22"; g.fillRect(0, 0, w, h);
  g.font = "12px Segoe UI"; g.strokeStyle = "#263439"; g.fillStyle = "#8aa0a6"; g.textAlign = "right";
  for (let v = 0; v <= max; v += 100) {
    const y = B - (v / max) * (B - T);
    g.beginPath(); g.moveTo(L, y); g.lineTo(w - 10, y); g.stroke();
    g.fillText("£" + v + "k", L - 6, y + 4);
  }
  const bw = (w - L - 30) / 4;
  qs.forEach((q, i) => {
    const x = L + 15 + i * bw, bh = (vals[i] / max) * (B - T);
    g.fillStyle = UI.year === "2026" && q === "Q4" ? "#1f8f83" : "#2fc4b2";
    g.fillRect(x + bw * 0.18, B - bh, bw * 0.64, bh);
    g.fillStyle = "#dbe6e8"; g.textAlign = "center"; g.font = "bold 13px Segoe UI";
    g.fillText("£" + vals[i] + "k", x + bw / 2, B - bh - 6);
    g.font = "12px Segoe UI"; g.fillStyle = "#8aa0a6";
    g.fillText(q + (UI.year === "2026" && q === "Q4" ? " (to date)" : ""), x + bw / 2, B + 18);
  });
}
function drawHBars(cv, labels, vals) {
  const [g, w, h] = setupCanvas(cv);
  g.fillStyle = "#151e22"; g.fillRect(0, 0, w, h);
  const max = Math.max(...vals, 1), L = 90, rowH = (h - 20) / labels.length;
  labels.forEach((lab, i) => {
    const y = 10 + i * rowH + rowH * 0.2, bh = rowH * 0.6, bw = (vals[i] / max) * (w - L - 90);
    g.fillStyle = "#8aa0a6"; g.font = "13px Segoe UI"; g.textAlign = "right"; g.fillText(lab, L - 10, y + bh / 2 + 4);
    g.fillStyle = ["#2a7f9e", "#2fa3b8", "#2fc4b2"][i % 3]; g.fillRect(L, y, bw, bh);
    g.fillStyle = "#dbe6e8"; g.textAlign = "left"; g.font = "bold 12px Segoe UI"; g.fillText(money(vals[i]), L + bw + 8, y + bh / 2 + 4);
  });
}

/* ---------- customers list ---------- */
const COLS = {
  contact: { label: "Contact", get: (c) => c.contact },
  city: { label: "City", get: (c) => c.city },
  tier: { label: "Tier", get: (c) => c.tier, html: (c) => `<span class="tier ${c.tier}">${c.tier}</span>`, sortv: (c) => ({ Gold: 0, Silver: 1, Bronze: 2 })[c.tier] },
  account_manager: { label: "Account manager", get: (c) => empName(c.account_manager) },
  since: { label: "Customer since", get: (c) => c.since, html: (c) => fmtDate(c.since) },
  health: { label: "Health", get: () => "", html: (c) => `<span class="dot ${c.health}"></span>`, sortv: (c) => ({ good: 0, watch: 1, risk: 2 })[c.health] },
  email: { label: "Email", get: (c) => c.email },
  phone: { label: "Phone", get: (c) => c.phone },
  postcode: { label: "Postcode", get: (c) => c.postcode },
  industry: { label: "Industry", get: (c) => c.industry },
  open_deals: { label: "Open deals", get: (c) => openDeals(c.id).length, num: true },
  tags: { label: "Tags", get: (c) => c.tags.join(", "), html: (c) => c.tags.map((t) => `<span class="chip">${esc(t)}</span>`).join("") },
};
function filteredCustomers() {
  let L = S.customers.filter((c) => (!UI.tier || c.tier === UI.tier) && (!UI.city || c.city === UI.city) && (!UI.mgr || c.account_manager === UI.mgr));
  const q = UI.q.trim().toLowerCase();
  if (q) L = L.filter((c) => [c.company, c.contact, c.email, c.id, c.city, c.postcode].some((x) => (x || "").toLowerCase().includes(q)));
  const k = UI.sort.key;
  const val = (c) => k === "company" ? c.company.toLowerCase() : COLS[k].sortv ? COLS[k].sortv(c) : COLS[k].get(c);
  L.sort((a, b) => { const x = val(a), y = val(b); return (x < y ? -1 : x > y ? 1 : 0) * UI.sort.dir || a.company.localeCompare(b.company); });
  return L;
}
function renderCustomers() {
  const mgrs = [...new Set(S.customers.map((c) => c.account_manager))].map((id) => emp(id)).filter(Boolean).sort((a, b) => a.name.localeCompare(b.name));
  $("#main").innerHTML = `<div class="row" style="margin-bottom:4px"><h1>Customers</h1>
      <div style="margin-left:auto" class="row"><button type="button" class="btn" id="exportbtn">Export</button><button type="button" class="btn primary" id="newcust">New customer</button></div></div>
    <div class="sub">All accounts managed by Halden &amp; Moss Supply.</div>
    <div class="toolbar">
      <div><label for="f-q">Search</label><input type="search" id="f-q" placeholder="Company, contact, email…" value="${esc(UI.q)}" style="width:260px"></div>
      <div><label for="f-tier">Tier</label><select id="f-tier"><option value="">All tiers</option><option>Gold</option><option>Silver</option><option>Bronze</option></select></div>
      <div><label for="f-city">City</label><select id="f-city"><option value="">All cities</option>${CITIES.map((c) => `<option>${c}</option>`).join("")}</select></div>
      <div><label for="f-mgr">Account manager</label><select id="f-mgr"><option value="">Anyone</option>${mgrs.map((e) => `<option value="${e.id}">${esc(e.name)}</option>`).join("")}</select></div>
      <div class="grow"></div>
      <div style="position:relative"><label>&nbsp;</label><button type="button" class="btn" id="colbtn" data-menu-anchor aria-haspopup="dialog">Columns</button></div>
    </div>
    <div id="bulk"></div><div class="tablewrap"><table id="ctable"></table></div><div class="pager" id="pager"></div>`;
  $("#f-tier").value = UI.tier; $("#f-city").value = UI.city; $("#f-mgr").value = UI.mgr;
  $("#f-q").oninput = (e) => { UI.q = e.target.value; UI.page = 1; renderCustTable(); };
  $("#f-tier").onchange = (e) => { UI.tier = e.target.value; UI.page = 1; renderCustTable(); };
  $("#f-city").onchange = (e) => { UI.city = e.target.value; UI.page = 1; renderCustTable(); };
  $("#f-mgr").onchange = (e) => { UI.mgr = e.target.value; UI.page = 1; renderCustTable(); };
  $("#colbtn").onclick = (e) => openColumnChooser(e.currentTarget);
  $("#exportbtn").onclick = () => openExport();
  $("#newcust").onclick = () => openCustomerForm(null);
  renderCustTable();
}
function renderCustTable() {
  const L = filteredCustomers();
  const pages = Math.max(1, Math.ceil(L.length / PAGE_SIZE));
  if (UI.page > pages) UI.page = pages;
  const rows = L.slice((UI.page - 1) * PAGE_SIZE, UI.page * PAGE_SIZE);
  const cols = S.ui.columns.filter((k) => COLS[k]);
  const th = (key, label) => {
    const s = UI.sort.key === key ? (UI.sort.dir === 1 ? "ascending" : "descending") : "none";
    return `<th aria-sort="${s}"><button type="button" data-sort="${key}">${esc(label)} ${I.sort}</button></th>`;
  };
  const allSel = rows.length && rows.every((c) => UI.sel.has(c.id));
  $("#ctable").innerHTML = `<thead><tr><th><input type="checkbox" id="selall" aria-label="Select all on this page" ${allSel ? "checked" : ""}></th><th></th>
    ${th("company", "Company")}${cols.map((k) => th(k, COLS[k].label)).join("")}<th></th></tr></thead>
    <tbody>${rows.map((c) => `<tr data-id="${c.id}" class="${UI.sel.has(c.id) ? "selected" : ""}">
      <td><input type="checkbox" data-sel aria-label="Select ${esc(c.company)}" ${UI.sel.has(c.id) ? "checked" : ""}></td>
      <td><button type="button" class="iconbtn star ${c.starred ? "on" : ""}" data-star>${I.star}</button></td>
      <td><a href="#/customers/${c.id}">${esc(c.company)}</a></td>
      ${cols.map((k) => `<td class="${COLS[k].num ? "num" : ""}">${COLS[k].html ? COLS[k].html(c) : esc(COLS[k].get(c))}</td>`).join("")}
      <td><button type="button" class="iconbtn" data-qedit>${I.pencil}</button></td></tr>`).join("") ||
      `<tr><td colspan="${cols.length + 4}" class="empty">No customers match these filters.</td></tr>`}</tbody>`;
  $("#pager").innerHTML = `<span class="info">Showing ${L.length ? (UI.page - 1) * PAGE_SIZE + 1 : 0}–${Math.min(UI.page * PAGE_SIZE, L.length)} of ${L.length} customers</span>
    <button type="button" class="btn sm" data-pg="prev" ${UI.page === 1 ? "disabled" : ""}>Previous</button>
    ${Array.from({ length: pages }, (_, i) => `<button type="button" class="btn sm ${i + 1 === UI.page ? "cur" : ""}" data-pg="${i + 1}" aria-label="Page ${i + 1}" ${i + 1 === UI.page ? 'aria-current="page"' : ""}>${i + 1}</button>`).join("")}
    <button type="button" class="btn sm" data-pg="next" ${UI.page === pages ? "disabled" : ""}>Next</button>`;
  $("#pager").onclick = (e) => {
    const b = e.target.closest("[data-pg]"); if (!b || b.disabled) return;
    UI.page = b.dataset.pg === "prev" ? UI.page - 1 : b.dataset.pg === "next" ? UI.page + 1 : +b.dataset.pg;
    renderCustTable(); $("main").scrollTop = 0;
  };
  const t = $("#ctable");
  t.onclick = (e) => {
    const s = e.target.closest("[data-sort]");
    if (s) { const k = s.dataset.sort; UI.sort = { key: k, dir: UI.sort.key === k ? -UI.sort.dir : 1 }; renderCustTable(); return; }
    const tr = e.target.closest("tr[data-id]"); if (!tr) return;
    const c = cust(tr.dataset.id);
    if (e.target.closest("[data-star]")) {
      if (sessionExpired()) return;
      c.starred = !c.starred; persist(); ev("customer_star", { id: c.id, starred: c.starred }); renderCustTable();
    } else if (e.target.closest("[data-qedit]")) openCustomerForm(c);
  };
  t.onchange = (e) => {
    if (e.target.id === "selall") { rows.forEach((c) => e.target.checked ? UI.sel.add(c.id) : UI.sel.delete(c.id)); renderCustTable(); return; }
    const tr = e.target.closest("tr[data-id]");
    if (tr && e.target.matches("[data-sel]")) { e.target.checked ? UI.sel.add(tr.dataset.id) : UI.sel.delete(tr.dataset.id); renderCustTable(); }
  };
  renderBulk();
}
function renderBulk() {
  const b = $("#bulk"); if (!b) return;
  for (const id of [...UI.sel]) if (!cust(id)) UI.sel.delete(id);
  if (!UI.sel.size) { b.innerHTML = ""; return; }
  const emps = [...S.employees].sort((a, b2) => a.name.localeCompare(b2.name));
  b.innerHTML = `<div class="bulkbar" role="region" aria-label="Bulk actions"><b>${UI.sel.size} selected</b>
    <label for="b-tier" style="margin:0">Set tier</label><select id="b-tier"><option value="">Choose…</option><option>Gold</option><option>Silver</option><option>Bronze</option></select><button type="button" class="btn sm" id="b-tier-go">Apply</button>
    <label for="b-mgr" style="margin:0">Assign to</label><select id="b-mgr"><option value="">Choose…</option>${emps.map((e) => `<option value="${e.id}">${esc(e.name)}</option>`).join("")}</select><button type="button" class="btn sm" id="b-mgr-go">Apply</button>
    <label for="b-tag" style="margin:0">Add tag</label><input type="text" id="b-tag" style="width:120px"><button type="button" class="btn sm" id="b-tag-go">Add</button>
    <button type="button" class="btn sm" id="b-exp">Export selected</button><button type="button" class="btn sm danger" id="b-del">Delete</button><button type="button" class="btn sm" id="b-clr">Clear selection</button></div>`;
  const ids = [...UI.sel];
  const bulk = (field, value, label) => {
    if (sessionExpired()) return;
    const before = ids.map((id) => [id, JSON.parse(JSON.stringify(cust(id)[field]))]);
    ids.forEach((id) => { const c = cust(id); if (field === "tags") { if (!c.tags.includes(value)) c.tags.push(value); } else c[field] = value; });
    persist(); ev("bulk_update", { ids, field, value });
    UI.sel.clear(); renderCustTable();
    toast(`Updated ${ids.length} customer${ids.length > 1 ? "s" : ""}: ${label}`, { ms: 6000, undo: () => {
      before.forEach(([id, v]) => { const c = cust(id); if (c) c[field] = v; }); persist(); ev("bulk_undo", { ids, field }); renderCustTable();
    } });
  };
  $("#b-tier-go").onclick = () => { const v = $("#b-tier").value; if (v) bulk("tier", v, "tier " + v); };
  $("#b-mgr-go").onclick = () => { const v = $("#b-mgr").value; if (v) bulk("account_manager", v, "assigned to " + empName(v)); };
  $("#b-tag-go").onclick = () => { const v = $("#b-tag").value.trim().toLowerCase(); if (v) bulk("tags", v, "tag " + v); };
  $("#b-exp").onclick = () => openExport("selected");
  $("#b-clr").onclick = () => { UI.sel.clear(); renderCustTable(); };
  $("#b-del").onclick = () => confirmDelete(ids);
}
function openColumnChooser(anchor) {
  closeMenus();
  const p = document.createElement("div");
  p.className = "popover floating";
  p.setAttribute("role", "dialog"); p.setAttribute("aria-label", "Choose columns");
  p.innerHTML = `<b>Show columns</b>${Object.entries(COLS).map(([k, c]) => `<label class="cb"><input type="checkbox" value="${k}" ${S.ui.columns.includes(k) ? "checked" : ""}> ${esc(c.label)}</label>`).join("")}
    <div class="row" style="margin-top:10px"><button type="button" class="btn sm" data-reset>Reset</button><button type="button" class="btn sm primary" data-done style="margin-left:auto">Done</button></div>`;
  const r = anchor.getBoundingClientRect();
  p.style.position = "fixed"; p.style.top = r.bottom + 4 + "px"; p.style.left = r.right - 240 + "px";
  document.body.appendChild(p);
  p.onchange = () => {
    const order = Object.keys(COLS);
    S.ui.columns = $$("input:checked", p).map((i) => i.value).sort((a, b) => order.indexOf(a) - order.indexOf(b));
    persist(); ev("columns_change", { columns: S.ui.columns }); renderCustTable();
  };
  p.querySelector("[data-done]").onclick = closeMenus;
  p.querySelector("[data-reset]").onclick = () => {
    S.ui.columns = ["contact", "city", "tier", "account_manager", "since", "health"];
    persist(); ev("columns_change", { columns: S.ui.columns }); closeMenus(); renderCustTable();
  };
}

/* ---------- export ---------- */
function openExport(defScope) {
  const filtered = filteredCustomers();
  const nsel = UI.sel.size;
  const m = openModal(`<header><h2>Export customers</h2><button type="button" class="iconbtn" data-x>${I.x}</button></header><div class="body">
    <div class="field"><label>Which customers</label><div class="radio-row">
      <label><input type="radio" name="ex-scope" value="all"> All customers (${S.customers.length})</label>
      <label><input type="radio" name="ex-scope" value="filtered"> Current list (${filtered.length})</label>
      <label><input type="radio" name="ex-scope" value="selected" ${nsel ? "" : "disabled"}> Selected rows (${nsel})</label></div></div>
    <div class="field"><label for="ex-fmt">Format</label><select id="ex-fmt"><option value="csv">CSV spreadsheet</option><option value="summary">Summary report</option></select></div>
    <button type="button" class="btn" id="ex-prev">Generate preview</button>
    <div id="ex-out" style="margin-top:14px"></div></div>
    <footer><button type="button" class="btn" data-x>Cancel</button><button type="button" class="btn primary" id="ex-dl" disabled>Download</button></footer>`, { wide: true, label: "Export customers" });
  const scopeIn = $$("input[name=ex-scope]", m);
  (scopeIn.find((i) => i.value === (defScope || (UI.q || UI.tier || UI.city || UI.mgr ? "filtered" : "all"))) || scopeIn[0]).checked = true;
  $$("[data-x]", m).forEach((b) => b.onclick = closeModal);
  let pending = null;
  const invalidate = () => { pending = null; $("#ex-dl").disabled = true; $("#ex-out").innerHTML = ""; };
  m.querySelector("#ex-fmt").onchange = invalidate;
  scopeIn.forEach((i) => i.onchange = invalidate);
  m.querySelector("#ex-prev").onclick = () => {
    const scope = scopeIn.find((i) => i.checked).value, fmt = $("#ex-fmt").value;
    const list = scope === "all" ? [...S.customers].sort((a, b) => a.company.localeCompare(b.company)) : scope === "filtered" ? filtered : [...UI.sel].map(cust).filter(Boolean);
    const cols = ["id", "company", ...S.ui.columns.filter((k) => COLS[k])];
    let out;
    if (fmt === "csv") {
      const q = (v) => /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v);
      out = `<div class="pre">${esc([cols.map((k) => k === "id" ? "ID" : k === "company" ? "Company" : COLS[k].label).join(","),
        ...list.map((c) => cols.map((k) => q(k === "id" ? c.id : k === "company" ? c.company : COLS[k].get(c))).join(","))].join("\n"))}</div>`;
    } else {
      const by = (f) => Object.entries(list.reduce((a, c) => { a[c[f]] = (a[c[f]] || 0) + 1; return a; }, {})).map(([k, v]) => `${k}: ${v}`).join(" · ");
      out = `<div class="card"><h2>Customer summary report</h2><p>${list.length} customers · generated ${fmtDate(TODAY)} by Sam Rivera</p>
        <p><b>By tier</b> — ${esc(by("tier"))}</p><p><b>By city</b> — ${esc(by("city"))}</p>
        <p><b>Open pipeline</b> — ${money(list.reduce((s, c) => s + openDeals(c.id).reduce((t, d) => t + d.value, 0), 0))}</p></div>`;
    }
    pending = { scope, format: fmt, ids: list.map((c) => c.id) };
    $("#ex-out").innerHTML = `<label>Preview (${list.length} rows)</label>` + out;
    $("#ex-dl").disabled = false;
  };
  m.querySelector("#ex-dl").onclick = () => {
    if (!pending) return;
    if (sessionExpired()) return;
    const ref = "EXP-" + (1000 + Math.floor(Math.random() * 9000));
    const rec = { ref, at: nowIso(), ...pending, count: pending.ids.length, filters: { q: UI.q, tier: UI.tier, city: UI.city, mgr: UI.mgr } };
    S.exports.push(rec); persist(); ev("export", { ref, format: rec.format, scope: rec.scope, count: rec.count });
    closeModal();
    toast(`Export ${ref} is ready (${rec.count} customers, ${rec.format === "csv" ? "CSV" : "summary"}) — saved to Downloads`, { ms: 8000 });
  };
}

/* ---------- delete ---------- */
function confirmDelete(ids) {
  const names = ids.map((id) => cust(id)?.company).filter(Boolean);
  const m = openModal(`<header><h2>Delete ${ids.length === 1 ? esc(names[0]) : ids.length + " customers"}?</h2><button type="button" class="iconbtn" data-x>${I.x}</button></header>
    <div class="body"><div class="alert">This permanently deletes ${ids.length === 1 ? "this customer" : "these customers"} with all contacts, notes and activity. Deals are archived. This cannot be undone.</div>
    ${ids.length > 1 ? `<p>${names.map(esc).join(", ")}</p>` : ""}
    <div class="field"><label for="del-confirm">Type DELETE to confirm</label><input type="text" id="del-confirm" autocomplete="off"></div></div>
    <footer><button type="button" class="btn" data-x>Cancel</button><button type="button" class="btn danger" id="del-go" disabled>Delete permanently</button></footer>`, { label: "Confirm delete" });
  $$("[data-x]", m).forEach((b) => b.onclick = closeModal);
  $("#del-confirm").oninput = (e) => { $("#del-go").disabled = e.target.value !== "DELETE"; };
  $("#del-go").onclick = () => {
    if ($("#del-confirm").value !== "DELETE") return;
    if (sessionExpired()) return;
    for (const id of ids) {
      const c = cust(id); if (!c) continue;
      S.trash.push({ customer: c, contacts: S.contacts.filter((p) => p.customer_id === id), at: nowIso() });
      S.customers = S.customers.filter((x) => x.id !== id);
      S.contacts = S.contacts.filter((p) => p.customer_id !== id);
      S.notes = S.notes.filter((n) => n.customer_id !== id);
      S.activities = S.activities.filter((a) => a.customer_id !== id);
      S.deals.forEach((d) => { if (d.customer_id === id) d.archived = true; });
      UI.sel.delete(id);
    }
    persist(); ev("customer_delete", { ids });
    closeModal();
    toast(ids.length === 1 ? `${names[0]} was deleted` : `${ids.length} customers deleted`);
    if (route().name === "customers") renderCustTable(); else location.hash = "#/customers";
  };
}

/* ---------- customer form (edit / new) ---------- */
function openCustomerForm(c) {
  const isNew = !c;
  const v = c ? { ...c, tags: c.tags.join(", ") } : { company: "", contact: "", email: "", phone: "", address: "", city: "Leeds", postcode: "", tier: "Bronze", account_manager: "E199", tags: "" };
  const emps = [...S.employees].sort((a, b) => a.name.localeCompare(b.name));
  const m = openModal(`<header><h2>${isNew ? "New customer" : "Edit " + esc(c.company)}</h2><button type="button" class="iconbtn" data-x>${I.x}</button></header>
    <form class="body" id="cform" novalidate>
      <div class="grid2">
        <div class="field" data-f="company"><label for="cf-company">Company name *</label><input type="text" id="cf-company" value="${esc(v.company)}"><div class="err"></div></div>
        <div class="field" data-f="contact"><label for="cf-contact">Primary contact *</label><input type="text" id="cf-contact" value="${esc(v.contact)}"><div class="err"></div></div>
        <div class="field" data-f="email"><label for="cf-email">Email *</label><input type="email" id="cf-email" value="${esc(v.email)}"><div class="err"></div></div>
        <div class="field" data-f="phone"><label for="cf-phone">Phone</label><input type="text" id="cf-phone" value="${esc(v.phone)}"><div class="err"></div></div>
        <div class="field" data-f="address"><label for="cf-address">Street address</label><input type="text" id="cf-address" value="${esc(v.address)}"><div class="err"></div></div>
        <div class="field" data-f="city"><label for="cf-city">City</label><select id="cf-city">${CITIES.map((x) => `<option ${x === v.city ? "selected" : ""}>${x}</option>`).join("")}</select></div>
        <div class="field" data-f="postcode"><label for="cf-postcode">Postcode *</label><input type="text" id="cf-postcode" value="${esc(v.postcode)}"><div class="err"></div></div>
        <div class="field" data-f="account_manager"><label for="cf-am">Account manager</label><select id="cf-am">${emps.map((e) => `<option value="${e.id}" ${e.id === v.account_manager ? "selected" : ""}>${esc(e.name)} (${e.dept})</option>`).join("")}</select></div>
      </div>
      <div class="field"><label>Tier</label><div class="radio-row" role="radiogroup" aria-label="Tier">${["Gold", "Silver", "Bronze"].map((t) => `<label><input type="radio" name="cf-tier" value="${t}" ${t === v.tier ? "checked" : ""}> ${t}</label>`).join("")}</div></div>
      <div class="field" data-f="tags"><label for="cf-tags">Tags (comma separated)</label><input type="text" id="cf-tags" value="${esc(v.tags)}"></div>
    </form>
    <footer><span id="cf-hint" style="margin-right:auto;color:var(--muted);font-size:12px"></span><button type="button" class="btn" data-x>Cancel</button><button type="button" class="btn primary" id="cf-save" disabled>Save changes</button></footer>`, { label: isNew ? "New customer" : "Edit customer" });
  $$("[data-x]", m).forEach((b) => b.onclick = closeModal);
  const read = () => ({
    company: $("#cf-company").value.trim(), contact: $("#cf-contact").value.trim(), email: $("#cf-email").value.trim(),
    phone: $("#cf-phone").value.trim(), address: $("#cf-address").value.trim(), city: $("#cf-city").value,
    postcode: $("#cf-postcode").value.trim().toUpperCase().replace(/\s+/g, " "), account_manager: $("#cf-am").value,
    tier: $$("input[name=cf-tier]", m).find((i) => i.checked)?.value, tags: $("#cf-tags").value.split(",").map((t) => t.trim().toLowerCase()).filter(Boolean),
  });
  const errors = (d) => {
    const e = {};
    if (!d.company) e.company = "Company name is required.";
    if (!d.contact) e.contact = "Primary contact is required.";
    if (!d.email) e.email = "Email is required."; else if (!EMAIL_RE.test(d.email)) e.email = "Enter a valid email address, like name@example.com.";
    if (d.phone && !PHONE_RE.test(d.phone)) e.phone = "Phone may only contain digits, spaces, + ( ) and -.";
    if (!d.postcode) e.postcode = "Postcode is required."; else if (!POSTCODE_RE.test(d.postcode)) e.postcode = "Enter a valid UK postcode, like LS1 4AB.";
    return e;
  };
  const touched = new Set();
  const orig = JSON.stringify(read());
  const check = () => {
    const d = read(), e = errors(d);
    $$("[data-f]", m).forEach((f) => { const k = f.dataset.f; const er = f.querySelector(".err"); if (!er) return; const show = touched.has(k) && e[k]; er.textContent = show ? e[k] : ""; f.classList.toggle("invalid", !!show); });
    const dirty = JSON.stringify(d) !== orig;
    $("#cf-save").disabled = !!Object.keys(e).length || (!isNew && !dirty);
    $("#cf-hint").textContent = Object.keys(e).length ? "Fix the highlighted fields to save." : !dirty && !isNew ? "No changes yet." : "";
  };
  m.addEventListener("input", (e) => { const f = e.target.closest("[data-f]"); if (f) touched.add(f.dataset.f); check(); });
  m.addEventListener("change", check);
  m.addEventListener("focusout", (e) => { const f = e.target.closest("[data-f]"); if (f) { touched.add(f.dataset.f); check(); } });
  check();
  $("#cf-save").onclick = () => {
    const d = read();
    if (Object.keys(errors(d)).length) return;
    if (sessionExpired()) return;
    if (isNew) {
      const id = "C" + (Math.max(...S.customers.map((x) => +x.id.slice(1)), ...S.trash.map((t) => +t.customer.id.slice(1)), 1060) + 1);
      const nc = { id, ...d, since: TODAY, industry: "Other", health: "good", starred: false };
      S.customers.push(nc);
      S.contacts.push({ id: "P" + (Date.now() % 100000), customer_id: id, name: d.contact, role: "", email: d.email, phone: d.phone, primary: true });
      persist(); ev("customer_create", { id, company: d.company });
      closeModal(); toast(`${d.company} created`); location.hash = `#/customers/${id}`;
      return;
    }
    const changes = {};
    for (const k of Object.keys(d)) if (JSON.stringify(c[k]) !== JSON.stringify(d[k])) { changes[k] = [c[k], d[k]]; c[k] = d[k]; }
    const prim = S.contacts.find((p) => p.customer_id === c.id && p.primary);
    if (prim && changes.contact) prim.name = d.contact;
    if (prim && changes.email) prim.email = d.email;
    persist(); ev("customer_update", { id: c.id, changes });
    closeModal(); toast("Customer saved");
    render();
  };
}

/* ---------- customer detail ---------- */
const TABS = [["overview", "Overview"], ["contacts", "Contacts"], ["deals", "Deals"], ["notes", "Notes"], ["activity", "Activity"]];
function renderCustomer(id, tab) {
  const c = cust(id);
  if (!c) {
    const m = S.merges.find((x) => x.from === id);
    $("#main").innerHTML = `<div class="empty"><h2>Customer not found</h2><p>${m ? `This record was merged into <a href="#/customers/${m.into}">${esc(cust(m.into)?.company || m.into)}</a>.` : "It may have been deleted."}</p><a href="#/customers">Back to customers</a></div>`;
    return;
  }
  const od = openDeals(c.id);
  $("#main").innerHTML = `<a href="#/customers">← Customers</a>
    <div class="dhead" style="margin-top:10px"><h1>${esc(c.company)}</h1><span class="tier ${c.tier}">${c.tier}</span><span class="dot ${c.health}"></span>
      <button type="button" class="iconbtn star ${c.starred ? "on" : ""}" id="d-star">${I.star}</button>
      <div class="dactions"><button type="button" class="btn" id="d-edit">${I.pencil} Edit</button><button type="button" class="btn" id="d-call">${I.phone} Log call</button>
        <button type="button" class="btn" id="d-more" data-menu-anchor aria-haspopup="menu">More ▾</button></div></div>
    <div class="sub">${c.id} · ${esc(c.city)} · ${esc(c.industry)} · Account manager ${esc(empName(c.account_manager))}</div>
    <div class="tabs" role="tablist">${TABS.map(([k, l]) => `<button type="button" role="tab" aria-selected="${k === tab}" data-tab="${k}">${l}${k === "deals" ? ` (${od.length} open)` : ""}</button>`).join("")}</div>
    <div id="tabbody" role="tabpanel"></div>`;
  $(".tabs").onclick = (e) => { const b = e.target.closest("[data-tab]"); if (b) location.hash = `#/customers/${c.id}/${b.dataset.tab}`; };
  $("#d-star").onclick = () => { if (sessionExpired()) return; c.starred = !c.starred; persist(); ev("customer_star", { id: c.id, starred: c.starred }); $("#d-star").classList.toggle("on", c.starred); };
  $("#d-edit").onclick = () => openCustomerForm(c);
  $("#d-call").onclick = () => openLogCall(c);
  $("#d-more").onclick = (e) => openMenu(e.currentTarget, [
    { label: "Merge with another customer…", run: () => openMerge(c) },
    { label: "Export this customer", run: () => { UI.sel = new Set([c.id]); openExport("selected"); } },
    "-",
    { label: "Delete customer…", run: () => confirmDelete([c.id]) },
  ], { label: "More actions" });
  const body = $("#tabbody");
  if (tab === "contacts") tabContacts(c, body);
  else if (tab === "deals") tabDeals(c, body);
  else if (tab === "notes") tabNotes(c, body);
  else if (tab === "activity") tabActivity(c, body);
  else tabOverview(c, body);
}
function tabOverview(c, body) {
  const od = openDeals(c.id);
  const recent = S.activities.filter((a) => a.customer_id === c.id).sort((a, b) => b.at.localeCompare(a.at)).slice(0, 3);
  body.innerHTML = `<div class="charts"><div class="card"><h2>Details</h2><dl class="details">
    <dt>Primary contact</dt><dd>${esc(c.contact)}</dd><dt>Email</dt><dd>${esc(c.email)}</dd><dt>Phone</dt><dd>${esc(c.phone)}</dd>
    <dt>Address</dt><dd>${esc(c.address)}<br>${esc(c.city)} ${esc(c.postcode)}</dd><dt>Industry</dt><dd>${esc(c.industry)}</dd>
    <dt>Customer since</dt><dd>${fmtDate(c.since)}</dd><dt>Account manager</dt><dd>${esc(empName(c.account_manager))}</dd>
    <dt>Tags</dt><dd>${c.tags.map((t) => `<span class="chip">${esc(t)}</span>`).join("") || '<span style="color:var(--muted)">None</span>'}</dd></dl></div>
    <div><div class="card" style="margin-bottom:14px"><h2>Open deals</h2><div class="kpi"><div class="v">${money(od.reduce((s, d) => s + d.value, 0))}</div><div class="l">${od.length} open deal${od.length === 1 ? "" : "s"}</div></div></div>
    <div class="card"><h2>Recent activity</h2><ul class="timeline">${recent.map(actItem).join("") || '<li><span></span><span class="meta">No activity yet</span></li>'}</ul></div></div></div>`;
}
function tabContacts(c, body) {
  const L = S.contacts.filter((p) => p.customer_id === c.id);
  body.innerHTML = `<div class="toolbar"><h2 style="margin:0">Contacts</h2><div class="grow"></div><button type="button" class="btn primary" id="addcon">Add contact</button></div>
    <div class="tablewrap"><table><thead><tr><th>Name</th><th>Role</th><th>Email</th><th>Phone</th><th></th></tr></thead><tbody>
    ${L.map((p) => `<tr><td>${esc(p.name)} ${p.primary ? '<span class="chip">Primary</span>' : ""}</td><td>${esc(p.role)}</td><td>${esc(p.email)}</td><td>${esc(p.phone)}</td>
      <td>${p.primary ? "" : `<button type="button" class="btn sm" data-prim="${p.id}">Make primary</button>`}</td></tr>`).join("")}</tbody></table></div>`;
  body.querySelector("#addcon").onclick = () => openAddContact(c);
  body.onclick = (e) => {
    const b = e.target.closest("[data-prim]"); if (!b) return;
    if (sessionExpired()) return;
    const p = S.contacts.find((x) => x.id === b.dataset.prim);
    S.contacts.forEach((x) => { if (x.customer_id === c.id) x.primary = x === p; });
    c.contact = p.name; if (p.email) c.email = p.email;
    persist(); ev("contact_primary", { customer_id: c.id, contact_id: p.id }); render();
  };
}
function openAddContact(c) {
  const m = openModal(`<header><h2>Add contact to ${esc(c.company)}</h2><button type="button" class="iconbtn" data-x>${I.x}</button></header><div class="body">
    <div class="grid2"><div class="field"><label for="ac-name">Full name *</label><input type="text" id="ac-name"></div>
    <div class="field"><label for="ac-role">Job title</label><input type="text" id="ac-role"></div>
    <div class="field"><label for="ac-email">Email *</label><input type="email" id="ac-email"><div class="err" id="ac-err"></div></div>
    <div class="field"><label for="ac-phone">Phone</label><input type="text" id="ac-phone"></div></div>
    <label style="display:flex;gap:8px;align-items:center;color:var(--text);font-size:14px"><input type="checkbox" id="ac-prim"> Make this the primary contact</label></div>
    <footer><button type="button" class="btn" data-x>Cancel</button><button type="button" class="btn primary" id="ac-save" disabled>Add contact</button></footer>`, { label: "Add contact" });
  $$("[data-x]", m).forEach((b) => b.onclick = closeModal);
  const ok = () => $("#ac-name").value.trim() && EMAIL_RE.test($("#ac-email").value.trim());
  m.oninput = () => { $("#ac-save").disabled = !ok(); const em = $("#ac-email").value.trim(); $("#ac-err").textContent = em && !EMAIL_RE.test(em) ? "Enter a valid email address." : ""; };
  $("#ac-save").onclick = () => {
    if (!ok()) return;
    if (sessionExpired()) return;
    const p = { id: "P" + (4000 + S.contacts.length + Math.floor(Math.random() * 900)), customer_id: c.id, name: $("#ac-name").value.trim(), role: $("#ac-role").value.trim(),
      email: $("#ac-email").value.trim(), phone: $("#ac-phone").value.trim(), primary: $("#ac-prim").checked };
    if (p.primary) { S.contacts.forEach((x) => { if (x.customer_id === c.id) x.primary = false; }); c.contact = p.name; c.email = p.email; }
    S.contacts.push(p); persist(); ev("contact_add", { customer_id: c.id, name: p.name });
    closeModal(); toast("Contact added"); render();
  };
}
function tabDeals(c, body) {
  const L = S.deals.filter((d) => d.customer_id === c.id && !d.archived);
  body.innerHTML = `<div class="toolbar"><h2 style="margin:0">Deals</h2><div class="grow"></div><a class="btn" href="#/pipeline">Open pipeline</a><button type="button" class="btn primary" id="newdeal">New deal</button></div>
    <div class="tablewrap"><table><thead><tr><th>Deal</th><th>Stage</th><th style="text-align:right">Value</th><th>Owner</th><th>Close date</th></tr></thead><tbody>
    ${L.map((d) => `<tr><td>${esc(d.title)}</td><td>${d.stage}${d.lost_reason ? ` <span style="color:var(--muted)">(${esc(d.lost_reason)})</span>` : ""}</td><td class="num">${money(d.value)}</td><td>${esc(empName(d.owner))}</td><td>${fmtDate(d.close_date)}</td></tr>`).join("") ||
      '<tr><td colspan="5" class="empty">No deals yet.</td></tr>'}</tbody></table></div>`;
  body.querySelector("#newdeal").onclick = () => openNewDeal(c);
}
function openNewDeal(c) {
  const owners = S.employees.filter((e) => e.dept === "Sales" || e.id === "E199");
  const m = openModal(`<header><h2>New deal for ${esc(c.company)}</h2><button type="button" class="iconbtn" data-x>${I.x}</button></header><div class="body">
    <div class="field"><label for="nd-title">Deal name *</label><input type="text" id="nd-title"></div>
    <div class="grid2"><div class="field"><label for="nd-value">Value (£) *</label><input type="number" id="nd-value" min="1" step="50"></div>
    <div class="field"><label for="nd-stage">Stage</label><select id="nd-stage">${OPEN_STAGES.map((s) => `<option>${s}</option>`).join("")}</select></div>
    <div class="field"><label for="nd-owner">Owner</label><select id="nd-owner">${owners.map((e) => `<option value="${e.id}" ${e.id === "E199" ? "selected" : ""}>${esc(e.name)}</option>`).join("")}</select></div>
    ${dpHtml("nd-close", "Expected close date", "", { required: true })}</div></div>
    <footer><button type="button" class="btn" data-x>Cancel</button><button type="button" class="btn primary" id="nd-save" disabled>Create deal</button></footer>`, { label: "New deal" });
  $$("[data-x]", m).forEach((b) => b.onclick = closeModal);
  const ok = () => $("#nd-title").value.trim() && +$("#nd-value").value > 0 && dpVal("nd-close");
  const upd = () => { $("#nd-save").disabled = !ok(); };
  m.addEventListener("input", upd); m.addEventListener("change", upd);
  $("#nd-save").onclick = () => {
    if (!ok()) return;
    if (sessionExpired()) return;
    const id = "D-" + (Math.max(...S.deals.map((d) => +d.id.slice(2))) + 1);
    const d = { id, customer_id: c.id, title: $("#nd-title").value.trim(), value: Math.round(+$("#nd-value").value), stage: $("#nd-stage").value,
      owner: $("#nd-owner").value, close_date: dpVal("nd-close"), created: TODAY };
    S.deals.push(d); persist(); ev("deal_add", { id, customer_id: c.id, title: d.title, value: d.value, stage: d.stage });
    closeModal(); toast("Deal created"); render();
  };
}
function tabNotes(c, body) {
  const L = S.notes.filter((n) => n.customer_id === c.id).sort((a, b) => b.at.localeCompare(a.at));
  body.innerHTML = `<div class="card" style="margin-bottom:16px"><label for="note-text">Add a note</label><textarea id="note-text" rows="3" style="width:100%" placeholder="Write a note for the team…"></textarea>
    <div class="row" style="margin-top:8px"><span style="color:var(--muted);font-size:12px">Notes are visible to everyone at Halden &amp; Moss.</span><button type="button" class="btn primary" id="note-save" style="margin-left:auto" disabled>Save note</button></div></div>
    ${L.map((n) => `<div class="note"><div class="meta">${esc(empName(n.author))} · ${fmtDateTime(n.at)}</div><div>${esc(n.text)}</div><button type="button" class="iconbtn" data-delnote="${n.id}" aria-label="Delete note">${I.trash}</button></div>`).join("") || '<div class="empty">No notes yet.</div>'}`;
  const ta = $("#note-text");
  ta.oninput = () => { $("#note-save").disabled = !ta.value.trim(); };
  $("#note-save").onclick = () => {
    if (!ta.value.trim()) return;
    if (sessionExpired()) return;
    const n = { id: "N-" + (Math.max(...S.notes.map((x) => +x.id.slice(2)), 5000) + 1), customer_id: c.id, author: "E199", at: nowIso(), text: ta.value.trim() };
    S.notes.push(n); persist(); ev("note_add", { customer_id: c.id, id: n.id, text: n.text });
    toast("Note saved"); render();
  };
  body.onclick = (e) => {
    const b = e.target.closest("[data-delnote]"); if (!b) return;
    const m = openModal(`<header><h2>Delete note?</h2></header><div class="body">The note will be removed for everyone.</div>
      <footer><button type="button" class="btn" data-x>Cancel</button><button type="button" class="btn danger" id="dn-go">Delete</button></footer>`, { label: "Delete note" });
    m.querySelector("[data-x]").onclick = closeModal;
    m.querySelector("#dn-go").onclick = () => { if (sessionExpired()) return; S.notes = S.notes.filter((n) => n.id !== b.dataset.delnote); persist(); ev("note_delete", { id: b.dataset.delnote }); closeModal(); render(); };
  };
}
function actItem(a) {
  const c = cust(a.customer_id);
  const ic = { call: I.phone, email: I.mail, meeting: I.meet, note: I.note }[a.type] || I.note;
  let meta = "";
  if (a.type === "call") meta = `Call · ${a.direction === "inbound" ? "Inbound" : "Outbound"} · ${a.duration_min} min · ${esc(a.outcome)}${a.contact ? " · with " + esc(a.contact) : ""}`;
  else if (a.type === "meeting") meta = `Meeting · ${esc(a.location || "")}`;
  else meta = "Email";
  return `<li><span class="ic">${ic}</span><div><div><b>${esc(a.subject)}</b>${route().name !== "customer" && c ? ` — <a href="#/customers/${c.id}">${esc(c.company)}</a>` : ""}</div>
    <div class="meta">${meta} · by ${esc(empName(a.by))} · ${fmtDateTime(a.at)}</div>${a.notes ? `<div>${esc(a.notes)}</div>` : ""}${a.follow_up ? `<div class="meta">Follow-up: ${fmtDate(a.follow_up)}</div>` : ""}</div></li>`;
}
function tabActivity(c, body) {
  const f = UI.actFilter;
  const L = S.activities.filter((a) => a.customer_id === c.id && (f === "all" || a.type === f)).sort((a, b) => b.at.localeCompare(a.at));
  body.innerHTML = `<div class="toolbar"><div class="filters" role="group" aria-label="Filter activity">${[["all", "All"], ["call", "Calls"], ["email", "Emails"], ["meeting", "Meetings"]].map(([k, l]) => `<button type="button" aria-pressed="${f === k}" data-af="${k}">${l}</button>`).join("")}</div>
    <div class="grow"></div><button type="button" class="btn primary" id="act-call">${I.phone} Log call</button></div>
    <ul class="timeline">${L.map(actItem).join("") || '<li><span></span><span class="meta">Nothing here yet.</span></li>'}</ul>`;
  body.querySelector(".filters").onclick = (e) => { const b = e.target.closest("[data-af]"); if (b) { UI.actFilter = b.dataset.af; tabActivity(c, body); } };
  body.querySelector("#act-call").onclick = () => openLogCall(c);
}

/* ---------- log call ---------- */
function openLogCall(c) {
  const cons = S.contacts.filter((p) => p.customer_id === c.id);
  const m = openModal(`<header><h2>Log a call — ${esc(c.company)}</h2><button type="button" class="iconbtn" data-x>${I.x}</button></header><div class="body">
    <div class="grid2"><div class="field"><label for="lc-contact">Contact</label><select id="lc-contact">${cons.map((p) => `<option ${p.primary ? "selected" : ""}>${esc(p.name)}</option>`).join("")}</select></div>
    <div class="field"><label>Direction</label><div class="radio-row" role="radiogroup" aria-label="Direction"><label><input type="radio" name="lc-dir" value="outbound" checked> Outbound</label><label><input type="radio" name="lc-dir" value="inbound"> Inbound</label></div></div>
    ${dpHtml("lc-date", "Call date", TODAY, { required: true })}
    <div class="field"><label for="lc-dur">Duration (minutes) *</label><input type="number" id="lc-dur" min="1" max="600"></div>
    <div class="field"><label for="lc-outcome">Outcome *</label><select id="lc-outcome"><option value="">Choose…</option><option>Connected</option><option>Left voicemail</option><option>No answer</option><option>Wrong number</option></select></div>
    ${dpHtml("lc-fu", "Follow-up date (optional)", "", { clearable: true })}</div>
    <div class="field"><label for="lc-subj">Subject *</label><input type="text" id="lc-subj" placeholder="What was the call about?"></div>
    <div class="field"><label for="lc-notes">Call notes</label><textarea id="lc-notes" rows="3"></textarea></div></div>
    <footer><button type="button" class="btn" data-x>Cancel</button><button type="button" class="btn primary" id="lc-save" disabled>Save call</button></footer>`, { wide: true, label: "Log a call" });
  $$("[data-x]", m).forEach((b) => b.onclick = closeModal);
  const ok = () => $("#lc-subj").value.trim() && $("#lc-outcome").value && +$("#lc-dur").value > 0 && dpVal("lc-date");
  const upd = () => { $("#lc-save").disabled = !ok(); };
  m.addEventListener("input", upd); m.addEventListener("change", upd);
  $("#lc-save").onclick = () => {
    if (!ok()) return;
    if (sessionExpired()) return;
    const t = new Date();
    const a = { id: "A-" + (Math.max(...S.activities.map((x) => +x.id.slice(2)), 7000) + 1), customer_id: c.id, type: "call",
      at: `${dpVal("lc-date")}T${pad(t.getHours())}:${pad(t.getMinutes())}:00`, by: "E199", subject: $("#lc-subj").value.trim(),
      direction: $$("input[name=lc-dir]", m).find((i) => i.checked).value, duration_min: Math.round(+$("#lc-dur").value),
      outcome: $("#lc-outcome").value, contact: $("#lc-contact").value, notes: $("#lc-notes").value.trim(), follow_up: dpVal("lc-fu") || null };
    S.activities.push(a); persist(); ev("call_log", { customer_id: c.id, id: a.id });
    closeModal(); toast("Call logged"); render();
  };
}

/* ---------- merge ---------- */
function openMerge(c) {
  let other = null;
  const step1 = () => {
    const m = openModal(`<header><h2>Merge ${esc(c.company)} with…</h2><button type="button" class="iconbtn" data-x>${I.x}</button></header><div class="body">
      <p class="sub">Find the duplicate record. You choose which record to keep on the next step.</p>
      <div class="field"><label for="mg-q">Search customers</label><input type="search" id="mg-q" placeholder="Name, city or ID"></div>
      <div id="mg-list" role="radiogroup" aria-label="Duplicate record"></div></div>
      <footer><button type="button" class="btn" data-x>Cancel</button><button type="button" class="btn primary" id="mg-next" disabled>Next: review</button></footer>`, { wide: true, label: "Merge customers" });
    $$("[data-x]", m).forEach((b) => b.onclick = closeModal);
    const draw = () => {
      const q = $("#mg-q").value.trim().toLowerCase();
      const L = S.customers.filter((x) => x.id !== c.id && (!q || `${x.company} ${x.city} ${x.id} ${x.contact}`.toLowerCase().includes(q))).slice(0, 10);
      $("#mg-list").innerHTML = L.map((x) => `<label style="display:flex;gap:8px;align-items:center;color:var(--text);font-size:14px;padding:6px 0;border-bottom:1px solid var(--line)">
        <input type="radio" name="mg-pick" value="${x.id}" ${other === x.id ? "checked" : ""}> ${esc(x.company)} <span style="color:var(--muted)">— ${esc(x.city)} · ${x.id} · ${esc(x.contact)}</span></label>`).join("") || '<div class="empty">No match.</div>';
    };
    $("#mg-q").oninput = draw;
    $("#mg-list").onchange = (e) => { other = e.target.value; $("#mg-next").disabled = false; };
    draw();
    $("#mg-next").onclick = () => { if (other) step2(); };
  };
  const step2 = () => {
    const o = cust(other);
    const rows = [["Company", "company"], ["Contact", "contact"], ["Email", "email"], ["City", "city"], ["Postcode", "postcode"], ["Tier", "tier"], ["Customer since", "since"]];
    const cnt = (id) => `${S.contacts.filter((p) => p.customer_id === id).length} contacts, ${S.deals.filter((d) => d.customer_id === id).length} deals, ${S.notes.filter((n) => n.customer_id === id).length} notes`;
    const m = openModal(`<header><h2>Review merge</h2><button type="button" class="iconbtn" data-x>${I.x}</button></header><div class="body">
      <div class="cmp"><span class="h"></span><b>${c.id}</b><b>${o.id}</b>${rows.map(([l, k]) => `<span class="h">${l}</span><span>${esc(c[k])}</span><span>${esc(o[k])}</span>`).join("")}
      <span class="h">Records</span><span>${cnt(c.id)}</span><span>${cnt(o.id)}</span></div>
      <div class="field" style="margin-top:18px"><label>Which record should be kept as the main record?</label><div class="radio-row" role="radiogroup" aria-label="Main record">
        <label><input type="radio" name="mg-keep" value="${c.id}" checked> ${esc(c.company)} (${c.id})</label><label><input type="radio" name="mg-keep" value="${o.id}"> ${esc(o.company)} (${o.id})</label></div></div>
      <div class="alert info">Contacts, deals, notes and activity from the other record move to the main record. The other record is removed. This cannot be undone.</div></div>
      <footer><button type="button" class="btn" id="mg-back">Back</button><button type="button" class="btn danger" id="mg-go">Merge records</button></footer>`, { wide: true, label: "Review merge" });
    m.querySelector("[data-x]").onclick = closeModal;
    $("#mg-back").onclick = step1;
    $("#mg-go").onclick = () => {
      if (sessionExpired()) return;
      const keepId = $$("input[name=mg-keep]", m).find((i) => i.checked).value;
      const keep = cust(keepId), lose = cust(keepId === c.id ? o.id : c.id);
      S.contacts.forEach((p) => { if (p.customer_id === lose.id) { p.customer_id = keep.id; p.primary = false; } });
      for (const k of ["deals", "notes", "activities"]) S[k].forEach((x) => { if (x.customer_id === lose.id) x.customer_id = keep.id; });
      keep.tags = [...new Set([...keep.tags, ...lose.tags])];
      S.customers = S.customers.filter((x) => x.id !== lose.id);
      S.merges.push({ from: lose.id, into: keep.id, at: nowIso(), from_company: lose.company });
      persist(); ev("merge", { from: lose.id, into: keep.id });
      closeModal(); toast(`${lose.company} merged into ${keep.company}`);
      location.hash = `#/customers/${keep.id}`;
      if (route().id === keep.id) render();
    };
  };
  step1();
}

/* ---------- pipeline ---------- */
let dragState = null;
function renderPipeline() {
  const owners = S.employees.filter((e) => S.deals.some((d) => d.owner === e.id));
  const ownerLabel = UI.pipeOwner ? empName(UI.pipeOwner) : "Everyone";
  $("#main").innerHTML = `<h1>Pipeline</h1><div class="sub">Drag a deal to another stage, or use its menu.</div>
    <div class="toolbar"><div><label for="pq">Filter deals</label><input type="search" id="pq" placeholder="Deal or customer…" value="${esc(UI.pipeQ)}" style="width:240px"></div>
      <div><label id="owner-lab">Owner</label><button type="button" class="btn" id="ownerbtn" data-menu-anchor aria-haspopup="listbox" aria-labelledby="owner-lab ownerbtn">${esc(ownerLabel)} ▾</button></div></div>
    <div class="board" id="board"></div>`;
  $("#pq").oninput = (e) => { UI.pipeQ = e.target.value; drawBoard(); };
  $("#ownerbtn").onclick = (e) => openMenu(e.currentTarget, [{ label: "Everyone", run: () => { UI.pipeOwner = ""; renderPipeline(); } },
    ...owners.map((o) => ({ label: o.name, run: () => { UI.pipeOwner = o.id; renderPipeline(); } }))], { label: "Owner" });
  drawBoard();
}
function drawBoard() {
  const q = UI.pipeQ.trim().toLowerCase();
  const deals = S.deals.filter((d) => !d.archived && cust(d.customer_id) && (!UI.pipeOwner || d.owner === UI.pipeOwner) &&
    (!q || `${d.title} ${cust(d.customer_id).company}`.toLowerCase().includes(q)));
  $("#board").innerHTML = STAGES.map((st) => {
    const L = deals.filter((d) => d.stage === st).sort((a, b) => b.value - a.value);
    return `<section class="col ${st}" data-stage="${st}" aria-label="${st}"><header><b>${st}</b><span>${L.length} · ${money(L.reduce((s, d) => s + d.value, 0))}</span></header>
      <div class="list">${L.map((d) => `<article class="dcard" data-deal="${d.id}" aria-label="${esc(d.title)} — ${esc(cust(d.customer_id).company)}">
        <div class="t">${esc(d.title)}</div><div class="c">${esc(cust(d.customer_id).company)}</div>
        <div class="v">${money(d.value)}<small>${fmtDate(d.close_date)} · ${initials(empName(d.owner))}</small></div>
        <button type="button" class="iconbtn" data-dmenu aria-label="Deal actions">${I.dots}</button></article>`).join("")}</div></section>`;
  }).join("");
  const board = $("#board");
  board.onclick = (e) => {
    const b = e.target.closest("[data-dmenu]"); if (!b) return;
    const d = S.deals.find((x) => x.id === b.closest("[data-deal]").dataset.deal);
    openMenu(b, [{ head: "Move to stage" }, ...STAGES.filter((s) => s !== d.stage).map((s) => ({ label: "Move to " + s, run: () => moveDeal(d, s, "menu") })),
      "-", { label: "Open customer", run: () => { location.hash = `#/customers/${d.customer_id}/deals`; } }], { label: "Deal actions" });
  };
  board.onpointerdown = (e) => {
    const card = e.target.closest(".dcard");
    if (!card || e.target.closest("[data-dmenu]") || e.button !== 0) return;
    dragState = { card, id: card.dataset.deal, x: e.clientX, y: e.clientY, ghost: null };
    card.setPointerCapture?.(e.pointerId);
  };
  board.onpointermove = (e) => {
    if (!dragState) return;
    const dx = e.clientX - dragState.x, dy = e.clientY - dragState.y;
    if (!dragState.ghost && Math.hypot(dx, dy) > 5) {
      const r = dragState.card.getBoundingClientRect();
      const g = dragState.card.cloneNode(true); g.classList.add("ghost"); g.style.width = r.width + "px";
      dragState.offX = dragState.x - r.left; dragState.offY = dragState.y - r.top;
      document.body.appendChild(g); dragState.ghost = g; dragState.card.classList.add("dragging");
    }
    if (dragState.ghost) {
      dragState.ghost.style.left = e.clientX - dragState.offX + "px"; dragState.ghost.style.top = e.clientY - dragState.offY + "px";
      $$(".col", board).forEach((c) => c.classList.remove("over"));
      colAt(e.clientX, e.clientY)?.classList.add("over");
    }
  };
  const end = (e) => {
    if (!dragState) return;
    const st = dragState; dragState = null;
    st.ghost?.remove(); st.card.classList.remove("dragging");
    $$(".col", board).forEach((c) => c.classList.remove("over"));
    if (Math.hypot(e.clientX - st.x, e.clientY - st.y) <= 5) return;
    const col = colAt(e.clientX, e.clientY);
    const d = S.deals.find((x) => x.id === st.id);
    if (col && d && col.dataset.stage !== d.stage) moveDeal(d, col.dataset.stage, "drag");
  };
  board.onpointerup = end;
  board.onpointercancel = () => { if (dragState) { dragState.ghost?.remove(); dragState.card.classList.remove("dragging"); dragState = null; } };
}
function colAt(x, y) { const el = document.elementFromPoint(x, y); return el?.closest?.(".col") || null; }
function moveDeal(d, to, via) {
  const from = d.stage;
  const commit = (extra = {}) => {
    if (sessionExpired()) return;
    d.stage = to; Object.assign(d, extra);
    if (to === "Won") d.close_date = TODAY;
    if (to !== "Lost") delete d.lost_reason;
    persist(); ev("deal_move", { id: d.id, from, to, via });
    toast(`${d.title} moved to ${to}`);
    drawBoard();
  };
  if (to !== "Lost") { commit(); return; }
  const m = openModal(`<header><h2>Mark “${esc(d.title)}” as lost</h2><button type="button" class="iconbtn" data-x>${I.x}</button></header><div class="body">
    <div class="field"><label for="lr">Reason *</label><select id="lr"><option value="">Choose a reason…</option><option>Price</option><option>Went with competitor</option><option>No budget</option><option>Timing</option><option>Other</option></select></div></div>
    <footer><button type="button" class="btn" data-x>Cancel</button><button type="button" class="btn danger" id="lr-go" disabled>Mark as lost</button></footer>`, { label: "Lost reason", onClose: drawBoard });
  $$("[data-x]", m).forEach((b) => b.onclick = closeModal);
  $("#lr").onchange = (e) => { $("#lr-go").disabled = !e.target.value; };
  $("#lr-go").onclick = () => { const r = $("#lr").value; modalOnClose = null; closeModal(); commit({ lost_reason: r }); };
}

/* ---------- keyboard ---------- */
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if ($(".dp .cal")) { $$(".dp .cal").forEach((c) => c.remove()); return; }
  if ($(".menu.floating, .popover.floating")) { closeMenus(); return; }
  if (modalOpen()) closeModal();
});

boot();
