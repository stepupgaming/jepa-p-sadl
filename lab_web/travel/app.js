// Travel & Expenses (Halden & Moss) - core: state, helpers, router, shared widgets, home and policy pages.
"use strict";
const TODAY = "2026-12-14";
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
let S = null; // app state (server)
let C = null; // static catalog
const Views = {};

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const gbp = (n) => "£" + Number(n || 0).toFixed(2).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
const round2 = (n) => Math.round(n * 100) / 100;

// ---- dates (ISO strings, UTC maths so time zones never shift a day)
const D = {
  parse(iso) { const [y, m, d] = iso.split("-").map(Number); return new Date(Date.UTC(y, m - 1, d)); },
  iso(dt) { return dt.toISOString().slice(0, 10); },
  add(iso, n) { const d = D.parse(iso); d.setUTCDate(d.getUTCDate() + n); return D.iso(d); },
  diff(a, b) { return Math.round((D.parse(b) - D.parse(a)) / 864e5); },
  nice(iso) { if (!iso) return ""; const d = D.parse(iso); return `${DAYS[d.getUTCDay()].slice(0, 3)} ${d.getUTCDate()} ${MONTHS[d.getUTCMonth()].slice(0, 3)} ${d.getUTCFullYear()}`; },
  long(iso) { const d = D.parse(iso); return `${DAYS[d.getUTCDay()]} ${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`; },
  dmy(iso) { return iso ? `${iso.slice(8, 10)}/${iso.slice(5, 7)}/${iso.slice(0, 4)}` : ""; },
  fromInput(s) {
    s = (s || "").trim();
    let m = s.match(/^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})$/);
    let y, mo, d;
    if (m) { d = +m[1]; mo = +m[2]; y = +m[3]; } else if ((m = s.match(/^(\d{4})-(\d{2})-(\d{2})$/))) { y = +m[1]; mo = +m[2]; d = +m[3]; } else return null;
    if (mo < 1 || mo > 12 || d < 1 || d > 31) return null;
    const iso = `${y}-${String(mo).padStart(2, "0")}-${String(d).padStart(2, "0")}`;
    return D.iso(D.parse(iso)) === iso ? iso : null;
  },
};

// ---- persistence: every change is saved at once; a poll picks up resets done from outside
let saveSeq = 0, inflight = 0, chain$ = Promise.resolve();
function persist() {
  S.rev = (S.rev || 0) + 1;
  saveSeq++;
  inflight++;
  const snap = JSON.parse(JSON.stringify(S));
  chain$ = chain$.then(() => Lab.save(snap)).catch(() => {}).finally(() => { inflight--; });
  return chain$;
}
function ev(type, data = {}) { Lab.event(type, data); }
async function poll() {
  const seq = saveSeq;
  try {
    const st = await (await fetch(`/api/${Lab.app}/state`)).json();
    if (seq !== saveSeq || inflight > 0) return;
    if ((st.rev || 0) !== (S.rev || 0)) { S = st; App.render(); }
  } catch (e) { /* server away */ }
}

// ---- small widgets
function toast(msg, ms = 3500) {
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = msg;
  $("#toasts").appendChild(t);
  setTimeout(() => t.remove(), ms);
}

function dialog({ title, body, ok = "OK", cancel = "Cancel", danger = false, reason = null, wide = false, onOpen = null, okEnabled = null }) {
  return new Promise((resolve) => {
    const dlg = $("#dlg");
    dlg.style.width = wide ? "900px" : "480px";
    dlg.innerHTML = `<form method="dialog"><div class="dlg-h">${esc(title)}</div><div class="dlg-b">${body}
      ${reason ? `<label for="dlgreason" style="margin-top:10px">${esc(reason)}</label><textarea id="dlgreason"></textarea>` : ""}</div>
      <div class="dlg-f">${cancel ? `<button type="button" class="btn ghost" data-x="cancel">${esc(cancel)}</button>` : ""}
      ${ok ? `<button type="button" class="btn ${danger ? "danger" : ""}" data-x="ok">${esc(ok)}</button>` : ""}</div></form>`;
    const okb = $('[data-x="ok"]', dlg);
    const check = () => {
      if (!okb) return;
      let en = true;
      if (reason) en = $("#dlgreason", dlg).value.trim().length >= 3;
      if (okEnabled) en = en && okEnabled(dlg);
      okb.disabled = !en;
    };
    if (reason) $("#dlgreason", dlg).addEventListener("input", check);
    const done = (v) => { dlg.close(); resolve(v); };
    $('[data-x="cancel"]', dlg)?.addEventListener("click", () => done({ ok: false }));
    okb?.addEventListener("click", () => done({ ok: true, reason: reason ? $("#dlgreason", dlg).value.trim() : null, dlg }));
    dlg.onclose = () => resolve({ ok: false });
    dlg.showModal();
    if (onOpen) onOpen(dlg, check, done);
    check();
  });
}

// hover-only tooltips (data-tip is not exposed to assistive tech on purpose)
function initTips() {
  const tip = $("#tip");
  document.addEventListener("mouseover", (e) => {
    const el = e.target.closest?.("[data-tip]");
    if (!el) { tip.hidden = true; return; }
    tip.textContent = el.getAttribute("data-tip");
    tip.hidden = false;
  });
  document.addEventListener("mousemove", (e) => {
    if (tip.hidden) return;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - 290) + "px";
    tip.style.top = e.clientY + 16 + "px";
  });
}

const ICON = {
  cal: '<svg viewBox="0 0 24 24" width="18" height="18"><rect x="3" y="5" width="18" height="16" rx="2" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M3 10h18M8 3v4M16 3v4" stroke="currentColor" stroke-width="1.8"/></svg>',
  clip: '<svg viewBox="0 0 24 24" width="18" height="18"><path d="M8 12.5l6.5-6.5a3 3 0 0 1 4.2 4.2l-8 8a5 5 0 0 1-7-7l7.5-7.5" fill="none" stroke="currentColor" stroke-width="1.8"/></svg>',
  trash: '<svg viewBox="0 0 24 24" width="18" height="18"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13" fill="none" stroke="currentColor" stroke-width="1.8"/></svg>',
  copy: '<svg viewBox="0 0 24 24" width="18" height="18"><rect x="8" y="8" width="12" height="12" rx="2" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M4 16V4h12" fill="none" stroke="currentColor" stroke-width="1.8"/></svg>',
  swap: '<svg viewBox="0 0 24 24" width="18" height="18"><path d="M4 8h14l-4-4M20 16H6l4 4" fill="none" stroke="currentColor" stroke-width="1.8"/></svg>',
  plus: '<svg viewBox="0 0 24 24" width="18" height="18"><path d="M12 5v14M5 12h14" stroke="currentColor" stroke-width="2"/></svg>',
  zoomin: '<svg viewBox="0 0 24 24" width="18" height="18"><circle cx="10" cy="10" r="6" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M15 15l5 5M7 10h6M10 7v6" stroke="currentColor" stroke-width="1.8"/></svg>',
  zoomout: '<svg viewBox="0 0 24 24" width="18" height="18"><circle cx="10" cy="10" r="6" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M15 15l5 5M7 10h6" stroke="currentColor" stroke-width="1.8"/></svg>',
};

// ---- calendar popup: single date or a range (two clicks)
const Cal = {
  open(anchor, { mode = "single", start = null, end = null, min = null, max = null, onPick }) {
    const cal = $("#cal");
    const base = start || (min && min > TODAY ? min : TODAY);
    Cal.st = { mode, start, end, min, max, onPick, view: base.slice(0, 7) + "-01", picking: mode === "range" ? (start && !end ? "end" : "start") : "single" };
    if (mode === "range" && start && end) Cal.st.picking = "start";
    const r = anchor.getBoundingClientRect();
    cal.style.left = Math.min(r.left + scrollX, innerWidth - 560) + "px";
    cal.style.top = r.bottom + scrollY + 4 + "px";
    cal.hidden = false;
    Cal.draw();
    setTimeout(() => document.addEventListener("mousedown", Cal.outside), 0);
  },
  outside(e) { if (!e.target.closest("#cal")) Cal.close(); },
  close() { $("#cal").hidden = true; document.removeEventListener("mousedown", Cal.outside); },
  month(first) {
    const d = D.parse(first), y = d.getUTCFullYear(), m = d.getUTCMonth();
    const lead = (d.getUTCDay() + 6) % 7;
    const n = new Date(Date.UTC(y, m + 1, 0)).getUTCDate();
    const st = Cal.st;
    let cells = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"].map((x) => `<span>${x}</span>`).join("");
    cells += "<span></span>".repeat(lead);
    for (let i = 1; i <= n; i++) {
      const iso = `${y}-${String(m + 1).padStart(2, "0")}-${String(i).padStart(2, "0")}`;
      const dis = (st.min && iso < st.min) || (st.max && iso > st.max);
      const sel = iso === st.start || iso === st.end;
      const inr = st.start && st.end && iso > st.start && iso < st.end;
      cells += `<button type="button" data-d="${iso}" aria-label="${D.long(iso)}" ${dis ? "disabled" : ""} class="${sel ? "sel" : ""} ${inr ? "inr" : ""} ${iso === TODAY ? "today" : ""}">${i}</button>`;
    }
    return `<div class="mon"><div class="mh">${MONTHS[m]} ${y}</div><div class="dg">${cells}</div></div>`;
  },
  draw() {
    const st = Cal.st, cal = $("#cal");
    const next = D.parse(st.view); next.setUTCMonth(next.getUTCMonth() + 1);
    cal.innerHTML = `<button type="button" class="iconbtn" data-nav="-1" style="align-self:flex-start">&#8249;</button>${Cal.month(st.view)}${Cal.month(D.iso(next))}<button type="button" class="iconbtn" data-nav="1" style="align-self:flex-start">&#8250;</button>
      <div class="calfoot">${st.mode === "range" ? (st.picking === "end" ? "Now choose the return date" : "Choose the outward date") : ""}</div>`;
    $$("[data-nav]", cal).forEach((b) => b.addEventListener("click", () => {
      const v = D.parse(st.view); v.setUTCMonth(v.getUTCMonth() + Number(b.dataset.nav)); st.view = D.iso(v); Cal.draw();
    }));
    $$("[data-d]", cal).forEach((b) => b.addEventListener("click", () => {
      const iso = b.dataset.d;
      if (st.mode === "single") { Cal.close(); st.onPick(iso); return; }
      if (st.picking === "start" || (st.start && iso < st.start)) { st.start = iso; st.end = null; st.picking = "end"; Cal.draw(); st.onPick(iso, null, false); return; }
      st.end = iso; Cal.close(); st.onPick(st.start, iso, true);
    }));
  },
};

function dateField(id, label, value, extra = "") {
  return `<div class="field"><label for="${id}">${esc(label)}</label><div class="dateinput"><input id="${id}" placeholder="DD/MM/YYYY" value="${esc(D.dmy(value))}" autocomplete="off" ${extra}><button type="button" class="iconbtn" data-calfor="${id}" data-tip="Open calendar">${ICON.cal}</button></div></div>`;
}

// ---- city combobox
function comboField(id, label, value, placeholder = "Start typing a city") {
  return `<div class="field combo" data-combo="${id}"><label for="${id}">${esc(label)}</label>
    <input id="${id}" role="combobox" aria-autocomplete="list" aria-expanded="false" aria-controls="${id}-list" autocomplete="off" placeholder="${esc(placeholder)}" value="${esc(value || "")}">
    <ul id="${id}-list" role="listbox" hidden></ul><div class="err" data-err="${id}"></div></div>`;
}
function bindCombo(id, onSet) {
  const inp = $("#" + id), ul = $("#" + id + "-list");
  const names = C.cities.map((c) => c.name);
  let act = -1, items = [];
  const show = () => {
    const q = inp.value.trim().toLowerCase();
    items = q ? names.filter((n) => n.toLowerCase().includes(q)).sort((a, b) => (b.toLowerCase().startsWith(q) - a.toLowerCase().startsWith(q)) || a.localeCompare(b)) : names.slice().sort();
    items = items.slice(0, 10);
    act = -1;
    ul.innerHTML = items.map((n, i) => `<li role="option" id="${id}-o${i}" aria-selected="false" data-v="${esc(n)}">${esc(n)}</li>`).join("") || `<li aria-disabled="true" class="muted">No matching city</li>`;
    ul.hidden = false; inp.setAttribute("aria-expanded", "true");
  };
  const hide = () => { ul.hidden = true; inp.setAttribute("aria-expanded", "false"); inp.removeAttribute("aria-activedescendant"); };
  const pick = (v) => { inp.value = v; hide(); $(`[data-err="${id}"]`).textContent = ""; onSet(v); };
  inp.addEventListener("input", show);
  inp.addEventListener("focus", show);
  inp.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      if (ul.hidden) show();
      e.preventDefault();
      act = Math.max(0, Math.min(items.length - 1, act + (e.key === "ArrowDown" ? 1 : -1)));
      $$("li", ul).forEach((li, i) => li.setAttribute("aria-selected", i === act ? "true" : "false"));
      inp.setAttribute("aria-activedescendant", `${id}-o${act}`);
    } else if (e.key === "Enter") {
      if (!ul.hidden && act >= 0 && items[act]) { e.preventDefault(); pick(items[act]); }
    } else if (e.key === "Escape") hide();
  });
  ul.addEventListener("mousedown", (e) => { const li = e.target.closest("li[data-v]"); if (li) { e.preventDefault(); pick(li.dataset.v); } });
  inp.addEventListener("blur", () => {
    setTimeout(hide, 120);
    const exact = names.find((n) => n.toLowerCase() === inp.value.trim().toLowerCase());
    if (exact) { if (exact !== inp.value) inp.value = exact; $(`[data-err="${id}"]`).textContent = ""; onSet(exact); }
    else if (inp.value.trim()) { $(`[data-err="${id}"]`).textContent = "Choose a city from the list."; onSet(null); }
    else onSet(null);
  });
}

// ---- people / approvals
const initials = (name) => name.replace(/\(.*\)/, "").trim().split(/\s+/).map((w) => w[0]).slice(0, 2).join("").toUpperCase();
const STATUS_WORD = { approved: "Approved", pending: "Awaiting decision", waiting: "Not reached yet", rejected: "Rejected", cancelled: "Cancelled" };
function chainHtml(steps) {
  return `<div class="chain" role="list">${steps.map((s, i) => `${i ? '<div class="bar"></div>' : ""}<div class="step" role="listitem">
    <span class="ring ${s.status}" data-tip="${esc(s.name)} - ${esc(s.role)} - ${STATUS_WORD[s.status] || s.status}${s.at ? " (" + D.nice(s.at) + ")" : ""}"><span class="avatar">${initials(s.name)}</span></span>
    <span style="margin-top:4px">${esc(s.role)}</span></div>`).join("")}</div>`;
}
const miniChain = (steps) => `<span class="minichain">${steps.map((s) => `<i class="${s.status}"></i>`).join("")}</span>`;
const chip = (st) => `<span class="chip st-${st}">${st}</span>`;

// ---- consent banner
function consentBanner() {
  const el = $("#consent");
  if (S.consent?.decided) { el.hidden = true; return; }
  el.hidden = false;
  el.innerHTML = `<p><b>Cookies on the Travel Desk.</b> We use essential cookies to keep you signed in. With your permission we'd also like to use analytics cookies to understand how the booking tool is used, and personalisation cookies to remember suggested routes.</p>
    <div class="row"><button class="btn ghost" id="cmanage">Manage preferences</button><button class="btn" id="caccept">Accept all cookies</button></div>`;
  $("#caccept").onclick = () => setConsent(true, true);
  $("#cmanage").onclick = async () => {
    const r = await dialog({
      title: "Cookie preferences", ok: "Save preferences",
      body: `<p class="muted">Essential cookies are always on.</p>
        <label class="inline"><input type="checkbox" checked disabled> Essential</label><br><br>
        <label class="inline"><input type="checkbox" id="c-an" checked> Analytics</label><br><br>
        <label class="inline"><input type="checkbox" id="c-pe" checked> Personalisation</label>`,
    });
    if (r.ok) setConsent($("#c-an", r.dlg).checked, $("#c-pe", r.dlg).checked);
  };
}
function setConsent(an, pe) {
  S.consent = { decided: true, analytics: an, personalisation: pe };
  persist();
  ev("consent", { analytics: an, personalisation: pe });
  consentBanner();
  toast("Cookie preferences saved");
}

// ---- notifications (bell)
function notifications() {
  const n = [];
  for (const c of S.claims) if (c.status === "Queried") n.push(`Finance queried claim ${c.id} "${c.title}".`);
  for (const t of S.trips) if (t.status === "Approved" && t.depart_date >= TODAY) n.push(`Trip ${t.id} to ${t.destination} is approved.`);
  for (const c of S.claims) if (c.status === "Rejected") n.push(`Claim ${c.id} was rejected.`);
  return n;
}

// ---- home
Views.home = () => {
  const up = S.trips.filter((t) => t.depart_date >= TODAY && !["Cancelled", "Draft"].includes(t.status)).sort((a, b) => a.depart_date.localeCompare(b.depart_date));
  const drafts = S.trips.filter((t) => t.status === "Draft");
  const attention = S.claims.filter((c) => ["Queried", "Draft"].includes(c.status));
  const open = S.claims.filter((c) => ["Submitted", "Queried"].includes(c.status)).reduce((a, c) => a + c.total, 0);
  return `<h1>Good morning, ${esc(S.user.name.split(" ")[0])}</h1>
  <div class="kpis">
    <div class="kpi"><b>${up.length}</b><span>Upcoming trips</span></div>
    <div class="kpi"><b>${S.trips.filter((t) => t.status === "Submitted").length}</b><span>Trips awaiting approval</span></div>
    <div class="kpi"><b>${gbp(open)}</b><span>Expenses in progress</span></div>
    <div class="kpi"><b>${(S.mileage.ytd_miles + App.mileageClaimed()).toLocaleString("en-GB")}</b><span>Business miles this tax year</span></div>
  </div>
  <div class="grid2">
  <div class="card"><h2 style="margin-top:0">Upcoming trips</h2>
    <table><tbody>${up.map((t) => `<tr class="clickable" data-go="#/trips/${t.id}"><td>${D.nice(t.depart_date)}</td><td>${esc(t.destination)}</td><td>${esc(t.purpose)}</td><td>${chip(t.status)}</td></tr>`).join("") || "<tr><td class=muted>Nothing booked.</td></tr>"}</tbody></table>
    ${drafts.length ? `<h3>Drafts</h3>${drafts.map((t) => `<p><a href="#/trip/${t.id}/edit">Continue draft ${t.id}: ${esc(t.origin)} to ${esc(t.destination)}, ${D.nice(t.depart_date)}</a></p>`).join("")}` : ""}
    <p><a class="btn" href="#/new" style="text-decoration:none;display:inline-block">Plan a trip</a></p></div>
  <div class="card"><h2 style="margin-top:0">Expenses needing you</h2>
    <table><tbody>${attention.map((c) => `<tr class="clickable" data-go="#/claims/${c.id}"><td>${c.id}</td><td>${esc(c.title)}</td><td>${chip(c.status)}</td><td class="right">${gbp(c.total)}</td></tr>`).join("") || "<tr><td class=muted>All clear.</td></tr>"}</tbody></table>
    <p class="row"><a href="#/claims">All claims</a> <a href="#/mileage">Mileage calculator</a></p></div>
  </div>`;
};

// ---- policy
Views.policy = () => {
  const caps = C.policy.hotel_caps;
  return `<div class="policy"><h1>Travel and expenses policy</h1>
  <div class="card"><p class="muted">Version 7, effective 1 April 2026. Applies to all Halden &amp; Moss staff travelling on company business.</p>
  <h2>1. Booking</h2><p>All trips must be booked through the Travel Desk and approved before travel. The approval chain is: line manager, budget holder, Travel Desk. Any trip with a policy exception also goes to Finance review before the Travel Desk.</p>
  <h2>2. Rail</h2><ul><li>Standard class only. First class is an exception and needs a written justification.</li><li>Any single rail fare over ${gbp(C.policy.rail_single_max)} is an exception.</li><li>Advance fares are preferred where your plans are firm. Optional extras such as FlexiCover are not reimbursed unless your manager asks for them.</li></ul>
  <h2>3. Air</h2><p>Flights within the UK are only allowed where the fastest rail journey for the same route takes more than 4 hours. Book the Basic fare unless you need to check a bag.</p>
  <h2>4. Car hire</h2><p>Economy or Compact class only. Return the car with a full tank.</p>
  <h2>5. Hotels</h2><p>Nightly room caps (including VAT, excluding breakfast):</p>
  <table style="max-width:420px"><tbody>${Object.entries(caps).map(([c, v]) => `<tr><td>${c}</td><td>${gbp(v)}</td></tr>`).join("")}<tr><td>Anywhere else</td><td>${gbp(C.policy.hotel_cap_default)}</td></tr></tbody></table>
  <h2>6. Exceptions</h2><p>If a trip breaks any of the rules above it can still be submitted, but you must give a justification of at least 20 characters. It then needs Finance review.</p>
  <h2>7. Expenses</h2><ul><li>Claim within 60 days. Every line needs a receipt, or a short reason why there isn't one.</li><li>VAT is worked out from the category: standard rated (20%) for taxis, car hire, fuel, parking, hotels, meals, phone and stationery; zero for rail, air, mileage and other.</li><li>Meals on your own are "subsistence". Meals with customers are "client entertainment". Meals with colleagues only are "staff entertainment".</li></ul>
  <h2>8. Mileage in your own vehicle</h2><p>Car or van: 45p a mile for the first 10,000 business miles in the tax year (from 6 April), then 25p a mile. Add 5p a mile for each colleague carried as a passenger. Motorcycle 24p, bicycle 20p a mile. Fuel receipts are not claimed on top of mileage.</p>
  </div></div>`;
};

// ---- app shell
const App = {
  mileageClaimed() {
    let m = 0;
    for (const c of S.claims) if (["Submitted", "Approved", "Paid"].includes(c.status)) for (const l of c.lines) if (l.mileage) m += l.mileage.miles;
    return m;
  },
  route() {
    const h = location.hash.replace(/^#\/?/, "");
    const [path, q] = h.split("?");
    return { parts: path.split("/").filter(Boolean), query: new URLSearchParams(q || "") };
  },
  render() {
    Cal.close();
    $("#tip").hidden = true;
    const { parts, query } = App.route();
    const p0 = parts[0] || "home";
    let html, after;
    const nav = { "": "home", home: "home", new: "new", trip: "new", trips: "trips", hotels: "hotels", claims: "claims", receipts: "receipts", mileage: "mileage", policy: "policy" }[p0] || "home";
    $$(".side a").forEach((a) => a.classList.toggle("on", a.dataset.nav === nav));
    try {
      if (p0 === "home") html = Views.home();
      else if (p0 === "policy") html = Views.policy();
      else if (p0 === "new") ({ html, after } = Views.wizard(null));
      else if (p0 === "trip" && parts[2] === "edit") ({ html, after } = Views.wizard(parts[1]));
      else if (p0 === "trips" && parts[1]) ({ html, after } = Views.trip(parts[1]));
      else if (p0 === "trips") ({ html, after } = Views.trips());
      else if (p0 === "hotels") ({ html, after } = Views.hotels(query));
      else if (p0 === "claims" && parts[1]) ({ html, after } = Views.claim(parts[1]));
      else if (p0 === "claims") ({ html, after } = Views.claims());
      else if (p0 === "receipts") ({ html, after } = Views.receipts());
      else if (p0 === "mileage") ({ html, after } = Views.mileage(query));
      else html = "<h1>Page not found</h1>";
    } catch (e) {
      console.error(e);
      html = `<h1>Something went wrong</h1><p class="muted">${esc(e.message)}</p>`;
    }
    $("#main").innerHTML = html;
    $$("[data-go]").forEach((el) => el.addEventListener("click", () => { location.hash = el.dataset.go; }));
    if (after) after();
    consentBanner();
    $("#belldot").hidden = !notifications().length;
  },
  async start() {
    initTips();
    [S, C] = await Promise.all([Lab.load(), fetch("catalog.json").then((r) => r.json())]);
    $("#today").textContent = D.long(TODAY);
    $("#bell").onclick = () => {
      const n = $("#notif");
      n.hidden = !n.hidden;
      n.innerHTML = `<b>Notifications</b>${notifications().map((x) => `<p>${esc(x)}</p>`).join("") || "<p class=muted>Nothing new.</p>"}`;
    };
    window.addEventListener("hashchange", () => { $("#notif").hidden = true; App.render(); window.scrollTo(0, 0); });
    App.render();
    setInterval(poll, 2500);
  },
};
