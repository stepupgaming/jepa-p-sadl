// Halden & Moss Trade Store. State lives on the lab server (/api/shop/state); every action reloads it,
// changes it and saves it back at once, so the task checker sees exactly what was done.
"use strict";
let S = null;
const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const r2 = (x) => Math.round((x + 1e-9) * 100) / 100;
const money = (x) => "£" + r2(x).toLocaleString("en-GB", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const PAGE = 12;
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const POSTCODE_RE = /^([A-Z]{1,2}\d[A-Z\d]?) ?(\d[A-Z]{2})$/i;
let shown = PAGE; // products loaded by the infinite list
let observer = null;

// ---------- state plumbing ----------
let chain = Promise.resolve();
function act(fn, opts = {}) {
  // serialised: load fresh state, apply, save, re-render
  chain = chain.then(async () => {
    S = await Lab.load();
    const r = fn(S);
    await Lab.save(S);
    if (opts.render !== false) render();
    else refreshHeader();
    return r;
  }).catch((e) => console.warn("action failed", e));
  return chain;
}
const ev = (type, data) => Lab.event(type, data);
const prod = (sku) => S.products.find((p) => p.sku === sku);
const cust = (id) => S.customers.find((c) => c.id === id);
const vkey = (v) => JSON.stringify(Object.keys(v || {}).sort().map((k) => [k, v[k]]));
const vtext = (v) => Object.entries(v || {}).map(([k, x]) => `${k[0].toUpperCase() + k.slice(1)}: ${x}`).join(", ");

function tierPct(p, qty) {
  let pct = 0;
  for (const t of p.bulk || []) if (qty >= t.min) pct = t.pct;
  return pct;
}
function unitPrice(p, qty, variant) {
  let base = p.price;
  for (const v of Object.values(variant || {})) base += p.variants?.surcharge?.[v] || 0;
  const pct = tierPct(p, qty);
  return { unit: r2(base * (1 - pct / 100)), pct, base: r2(base) };
}
function cartLines(s = S) {
  return s.cart.lines.map((l) => {
    const p = s.products.find((x) => x.sku === l.sku);
    const u = unitPrice(p, l.qty, l.variant);
    return { ...l, p, unit: u.unit, pct: u.pct, base: u.base, total: r2(u.unit * l.qty) };
  });
}
function couponCheck(s, code, subtotal) {
  const c = s.coupons.find((x) => x.code === code.trim().toUpperCase());
  if (!c) return { ok: false, msg: `We don't recognise the code "${code.trim().toUpperCase()}".` };
  if (c.expires < s.today) return { ok: false, msg: `${c.code} expired on ${fmtDate(c.expires)} and can no longer be used.` };
  if (subtotal < c.min) return { ok: false, msg: `${c.code} needs at least ${money(c.min)} of goods (ex VAT) in the basket. The basket has ${money(subtotal)}.` };
  return { ok: true, c };
}
function totals(s = S) {
  const lines = cartLines(s);
  const subtotal = r2(lines.reduce((a, l) => a + l.total, 0));
  let discount = 0;
  const c = s.cart.coupon && s.coupons.find((x) => x.code === s.cart.coupon);
  if (c) discount = c.kind === "pct" ? r2(subtotal * c.value / 100) : Math.min(c.value, subtotal);
  const net = r2(subtotal - discount);
  const delivery = lines.length === 0 ? 0 : net >= 250 ? 0 : 9.95;
  const vat = r2((net + delivery) * 0.2);
  return { lines, subtotal, discount, delivery, vat, total: r2(net + delivery + vat), coupon: c || null };
}
function revalidateCoupon(s) {
  if (!s.cart.coupon) return null;
  const t = totals(s);
  const chk = couponCheck(s, s.cart.coupon, t.subtotal);
  if (!chk.ok) {
    const code = s.cart.coupon;
    s.cart.coupon = null;
    return `${code} was removed: ${chk.msg}`;
  }
  return null;
}
function fmtDate(iso) {
  const d = new Date(iso + "T12:00:00");
  return `${d.getDate()} ${MONTHS[d.getMonth()].slice(0, 3)} ${d.getFullYear()}`;
}
function fmtLong(iso) {
  const d = new Date(iso + "T12:00:00");
  return `${DAYS[d.getDay()]} ${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}`;
}
const isoOf = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;

// ---------- toasts, tooltip ----------
function toast(msg, ms = 3500) {
  const t = document.createElement("div");
  t.className = "toast";
  t.setAttribute("role", "status");
  t.textContent = msg;
  $("#toasts").append(t);
  setTimeout(() => t.remove(), ms);
}
document.addEventListener("mouseover", (e) => {
  const b = e.target.closest("[data-tip]");
  const tip = $("#tip");
  if (!b) { tip.hidden = true; return; }
  const r = b.getBoundingClientRect();
  tip.textContent = b.dataset.tip;
  tip.style.left = `${r.left}px`;
  tip.style.top = `${r.bottom + 6}px`;
  tip.hidden = false;
});

// ---------- header ----------
function refreshHeader() {
  const n = S.cart.lines.reduce((a, l) => a + l.qty, 0);
  $("#cartn").textContent = n;
  $("#cmpn").textContent = S.compare.length;
  const r = location.hash.split("/")[1] || "";
  $$(".mainnav a").forEach((a) => a.classList.toggle("on", a.dataset.nav === ({ "": "cat", compare: "compare", orders: "orders" }[r] || "")));
  renderCompareBar();
  if (!$("#mini").hidden) renderMini();
}
function renderMini() {
  const t = totals();
  const m = $("#mini");
  m.innerHTML = `<h2>Basket (${t.lines.length} line${t.lines.length === 1 ? "" : "s"}) <button class="icon link" data-act="mini-close" aria-label="Close basket preview">✕</button></h2>
    ${t.lines.length ? `<ul>${t.lines.map((l) => `<li>${Pics.svg(l.p, 0, l.p.swatch?.[l.variant?.colour])}<div><div>${esc(l.p.name)}</div><div class="mute">${esc(vtext(l.variant))} ${l.qty} × ${money(l.unit)}</div></div><strong>${money(l.total)}</strong></li>`).join("")}</ul>
    <div class="row"><span>Subtotal (ex VAT)</span><strong>${money(t.subtotal)}</strong></div>
    <div class="btns"><a class="btnlink" href="#/cart"><button type="button" data-act="mini-go" data-to="#/cart">View basket</button></a><button class="primary" data-act="mini-go" data-to="#/checkout">Checkout</button></div>`
      : `<p class="mute">Your basket is empty.</p>`}`;
}
function openMini(open) {
  const m = $("#mini");
  m.hidden = !open;
  $("#cartbtn").setAttribute("aria-expanded", String(open));
  if (open) renderMini();
}
$("#cartbtn").addEventListener("click", () => openMini($("#mini").hidden));
document.addEventListener("click", (e) => {
  const m = $("#mini");
  if (!m.hidden && !m.contains(e.target) && !$("#cartbtn").contains(e.target) && !e.target.closest("[data-add],[data-act=add]")) openMini(false);
});

// ---------- search with suggestions ----------
const q = $("#q");
let sel = -1;
function matches(term) {
  const t = term.trim().toLowerCase();
  if (!t) return [];
  return S.products.filter((p) => p.name.toLowerCase().includes(t) || p.sku.toLowerCase().includes(t) || p.category.toLowerCase().includes(t));
}
function showSugg() {
  const list = $("#sugg");
  const ms = matches(q.value).slice(0, 8);
  sel = -1;
  if (!ms.length) { list.hidden = true; q.setAttribute("aria-expanded", "false"); return; }
  list.innerHTML = ms.map((p, i) => `<li role="option" id="sg${i}" data-sku="${p.sku}" aria-selected="false">${Pics.svg(p)}<span>${esc(p.name)} <span class="mute">${p.sku}</span></span></li>`).join("");
  list.hidden = false;
  q.setAttribute("aria-expanded", "true");
}
q.addEventListener("input", showSugg);
q.addEventListener("keydown", (e) => {
  const items = $$("#sugg li");
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    if (!items.length) return;
    e.preventDefault();
    sel = (sel + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
    items.forEach((li, i) => li.setAttribute("aria-selected", String(i === sel)));
    q.setAttribute("aria-activedescendant", `sg${sel}`);
  } else if (e.key === "Enter") {
    e.preventDefault();
    if (sel >= 0 && items[sel]) return pickSugg(items[sel].dataset.sku);
    const term = q.value.trim();
    $("#sugg").hidden = true;
    ev("search", { query: term });
    act((s) => { s.ui.query = term; s.ui.category = "All"; }, { render: false }).then(() => { shown = PAGE; go("#/"); render(); });
  } else if (e.key === "Escape") {
    $("#sugg").hidden = true;
  }
});
$("#sugg").addEventListener("mousedown", (e) => {
  const li = e.target.closest("li");
  if (li) { e.preventDefault(); pickSugg(li.dataset.sku); }
});
q.addEventListener("blur", () => setTimeout(() => { $("#sugg").hidden = true; q.setAttribute("aria-expanded", "false"); }, 150));
function pickSugg(sku) {
  $("#sugg").hidden = true;
  q.value = "";
  ev("search_suggestion", { sku });
  go(`#/p/${sku}`);
}
function go(h) {
  if (location.hash === h) render(); else location.hash = h;
}

// ---------- catalogue ----------
function filtered() {
  const u = S.ui;
  const term = (u.query || "").toLowerCase();
  let ps = S.products.filter((p) =>
    (u.category === "All" || p.category === u.category) &&
    (!term || p.name.toLowerCase().includes(term) || p.sku.toLowerCase().includes(term) || p.category.toLowerCase().includes(term)) &&
    p.price >= u.min_price && p.price <= u.max_price &&
    (!u.in_stock || p.stock > 0) &&
    (!u.suppliers.length || u.suppliers.includes(p.supplier)));
  const by = {
    relevance: (a, b) => a.sku.localeCompare(b.sku),
    "price-asc": (a, b) => a.price - b.price,
    "price-desc": (a, b) => b.price - a.price,
    "name-asc": (a, b) => a.name.localeCompare(b.name),
    "best": (a, b) => b.sold_90d - a.sold_90d,
    "rating": (a, b) => b.rating - a.rating,
  }[u.sort] || ((a, b) => 0);
  return ps.sort(by);
}
function stockBadge(p) {
  if (p.stock <= 0) return `<span class="stock out">Out of stock</span>`;
  if (p.stock <= 12) return `<span class="stock low">Low stock: ${p.stock} left</span>`;
  return `<span class="stock ok">In stock</span>`;
}
const ICON_GRID = `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="3" width="7" height="7" fill="currentColor"/><rect x="14" y="3" width="7" height="7" fill="currentColor"/><rect x="3" y="14" width="7" height="7" fill="currentColor"/><rect x="14" y="14" width="7" height="7" fill="currentColor"/></svg>`;
const ICON_LIST = `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="3" fill="currentColor"/><rect x="3" y="10.5" width="18" height="3" fill="currentColor"/><rect x="3" y="17" width="18" height="3" fill="currentColor"/></svg>`;
function renderCatalogue() {
  const u = S.ui;
  const cats = ["All", "Fasteners", "Tools", "Paint", "Electrical", "Safety", "Garden"];
  const sups = [...new Set(S.products.map((p) => p.supplier))].sort();
  $("#main").innerHTML = `<div class="catwrap">
    <aside class="side" aria-label="Filters">
      <h2 id="h-cat">Categories</h2>
      <ul class="cats" aria-labelledby="h-cat">${cats.map((c) => `<li><button data-act="cat" data-cat="${c}" aria-current="${u.category === c}">${c === "All" ? "All products" : c}<span class="mute">${c === "All" ? S.products.length : S.products.filter((p) => p.category === c).length}</span></button></li>`).join("")}</ul>
      <h2>Price (ex VAT)</h2>
      <div class="range">
        <label for="pmin">Minimum price <span class="rv" id="pminv">${money(u.min_price)}</span></label>
        <input id="pmin" type="range" min="0" max="150" step="1" value="${u.min_price}">
        <label for="pmax">Maximum price <span class="rv" id="pmaxv">${money(u.max_price)}</span></label>
        <input id="pmax" type="range" min="0" max="150" step="1" value="${u.max_price}">
      </div>
      <h2>Availability</h2>
      <label class="chk"><input type="checkbox" id="instock" ${u.in_stock ? "checked" : ""}> In stock only</label>
      <h2>Supplier</h2>
      ${sups.map((s) => `<label class="chk"><input type="checkbox" data-sup="${esc(s)}" ${u.suppliers.includes(s) ? "checked" : ""}> ${esc(s)}</label>`).join("")}
      <p><button class="link" data-act="clear-filters">Clear all filters</button></p>
    </aside>
    <section aria-label="Products"><div id="results"></div></section></div>`;
  const onRange = (persistIt) => {
    let mn = +$("#pmin").value, mx = +$("#pmax").value;
    if (mn > mx) { if (document.activeElement === $("#pmin")) mn = mx; else mx = mn; $("#pmin").value = mn; $("#pmax").value = mx; }
    S.ui.min_price = mn; S.ui.max_price = mx;
    $("#pminv").textContent = money(mn); $("#pmaxv").textContent = money(mx);
    shown = PAGE;
    renderResults();
    if (persistIt) {
      ev("filter", { min_price: mn, max_price: mx });
      act((s) => { s.ui.min_price = mn; s.ui.max_price = mx; }, { render: false });
    }
  };
  ["#pmin", "#pmax"].forEach((id) => {
    $(id).addEventListener("input", () => onRange(false));
    $(id).addEventListener("change", () => onRange(true));
  });
  $("#instock").addEventListener("change", (e) => {
    const v = e.target.checked; shown = PAGE;
    ev("filter", { in_stock: v });
    act((s) => { s.ui.in_stock = v; }, { render: false }).then(renderResults);
  });
  $$("[data-sup]").forEach((cb) => cb.addEventListener("change", () => {
    const list = $$("[data-sup]").filter((x) => x.checked).map((x) => x.dataset.sup); shown = PAGE;
    ev("filter", { suppliers: list });
    act((s) => { s.ui.suppliers = list; }, { render: false }).then(renderResults);
  }));
  renderResults();
}
function cardHtml(p) {
  const hasVar = !!p.variants;
  const inCmp = S.compare.includes(p.sku);
  return `<article class="card" aria-label="${esc(p.name)}">
    <a class="pic" href="#/p/${p.sku}" tabindex="-1" aria-hidden="true">${Pics.svg(p)}</a>
    <div class="meta"><div><a class="name" href="#/p/${p.sku}">${esc(p.name)}</a><div class="sku">${p.sku} · ${esc(p.supplier)}</div></div>
      <div class="price">${money(p.price)} <small>ex VAT</small></div>${stockBadge(p)}</div>
    <div class="acts"><label class="chk"><input type="checkbox" data-cmp="${p.sku}" ${inCmp ? "checked" : ""}> Compare</label>
      ${p.stock <= 0 ? `<button disabled>Unavailable</button>` : hasVar ? `<a href="#/p/${p.sku}"><button type="button" tabindex="-1">Choose options</button></a>` : `<button class="primary" data-add="${p.sku}">Add</button>`}</div></article>`;
}
function renderResults() {
  const box = $("#results");
  if (!box) return;
  const u = S.ui;
  const ps = filtered();
  const vis = ps.slice(0, shown);
  box.innerHTML = `<div class="toolbar">
      <h1 style="margin:0">${u.query ? `Results for “${esc(u.query)}”` : u.category === "All" ? "All products" : esc(u.category)}</h1>
      ${u.query ? `<span class="qchip">${esc(u.query)} <button class="link" data-act="clear-query" aria-label="Clear search">✕</button></span>` : ""}
      <span class="count" role="status">Showing ${vis.length} of ${ps.length}</span>
      <label>Sort by <select id="sort">
        ${[["relevance", "Featured"], ["best", "Best selling"], ["price-asc", "Price: low to high"], ["price-desc", "Price: high to low"], ["name-asc", "Name: A to Z"], ["rating", "Customer rating"]].map(([v, t]) => `<option value="${v}" ${u.sort === v ? "selected" : ""}>${t}</option>`).join("")}
      </select></label>
      <div class="views"><button class="icon" data-view="grid" aria-pressed="${u.view === "grid"}">${ICON_GRID}</button><button class="icon" data-view="list" aria-pressed="${u.view === "list"}">${ICON_LIST}</button></div>
    </div>
    ${ps.length ? `<div class="grid ${u.view === "list" ? "list" : ""}">${vis.map(cardHtml).join("")}</div>` : `<p class="mute">No products match these filters.</p>`}
    ${vis.length < ps.length ? `<div class="more" id="sentinel"><span class="mute">Scroll for more</span><button data-act="more">Load more products</button></div>` : ps.length ? `<p class="mute more">That's everything: ${ps.length} products.</p>` : ""}`;
  $("#sort").addEventListener("change", (e) => {
    const v = e.target.value;
    ev("sort", { sort: v }); shown = PAGE;
    act((s) => { s.ui.sort = v; }, { render: false }).then(renderResults);
  });
  if (observer) observer.disconnect();
  const sen = $("#sentinel");
  if (sen) {
    observer = new IntersectionObserver((ents) => {
      if (ents.some((x) => x.isIntersecting)) { observer.disconnect(); setTimeout(() => { shown += PAGE; renderResults(); }, 600); }
    }, { rootMargin: "0px 0px -40px 0px" });
    observer.observe(sen);
  }
}

// ---------- product page ----------
let pdp = { sku: null, view: 0, variant: {}, qty: 1 };
function renderProduct(sku) {
  const p = prod(sku);
  if (!p) { $("#main").innerHTML = `<h1>Product not found</h1><p><a href="#/">Back to catalogue</a></p>`; return; }
  if (pdp.sku !== sku) pdp = { sku, view: 0, variant: {}, qty: 1 };
  const opts = p.variants ? Object.keys(p.variants).filter((k) => k !== "surcharge") : [];
  const chosenAll = opts.every((k) => pdp.variant[k]);
  const colour = p.swatch?.[pdp.variant.colour];
  const u = unitPrice(p, pdp.qty, pdp.variant);
  const inCart = S.cart.lines.filter((l) => l.sku === sku).reduce((a, l) => a + l.qty, 0);
  const max = Math.max(0, p.stock - inCart);
  let warn = "";
  if (p.stock <= 0) warn = `<div class="note bad" role="alert">Out of stock. We expect more soon.</div>`;
  else if (pdp.qty > max) warn = `<div class="note bad" role="alert">Only ${max} more available${inCart ? ` (you already have ${inCart} in the basket)` : ""}.</div>`;
  else if (p.stock <= 12) warn = `<div class="note">Hurry: only ${p.stock} left in stock.</div>`;
  const notified = S.notify.includes(sku);
  $("#main").innerHTML = `<nav class="crumbs" aria-label="Breadcrumb"><a href="#/" data-act="cat" data-cat="All">Catalogue</a> › <a href="#/" data-act="cat" data-cat="${p.category}">${p.category}</a> › ${esc(p.name)}</nav>
  <div class="pdp">
    <div class="gallery"><div class="main" role="img" aria-label="Product picture ${pdp.view + 1} of 3">${Pics.svg(p, pdp.view, colour)}</div>
      <div class="thumbs">${[0, 1, 2].map((i) => `<button data-act="view" data-i="${i}" aria-pressed="${pdp.view === i}" aria-label="Show picture ${i + 1}">${Pics.svg(p, i, colour)}</button>`).join("")}</div></div>
    <div class="pinfo">
      <h1>${esc(p.name)}</h1>
      <div class="mute">SKU ${p.sku} · Supplier: ${esc(p.supplier)} · Rated ${p.rating} / 5 (${p.reviews} reviews)</div>
      <p class="price" style="margin:12px 0 2px">${money(u.unit)} <small>each, ex VAT${u.pct ? ` (includes ${u.pct}% bulk discount)` : ""}</small></p>
      ${stockBadge(p)}
      ${opts.map((k) => `<div class="opts"><div class="lbl" id="lbl-${k}">${k[0].toUpperCase() + k.slice(1)}${pdp.variant[k] ? `: ${esc(pdp.variant[k])}` : ": choose one"}</div>
        <div class="seg" role="group" aria-labelledby="lbl-${k}">${p.variants[k].map((v) => k === "colour"
          ? `<button class="sw" style="background:${p.swatch[v]}" data-act="var" data-k="${k}" data-v="${esc(v)}" aria-label="${esc(v)}" aria-pressed="${pdp.variant[k] === v}"></button>`
          : `<button data-act="var" data-k="${k}" data-v="${esc(v)}" aria-pressed="${pdp.variant[k] === v}">${esc(v)}${p.variants.surcharge?.[v] ? ` (+${money(p.variants.surcharge[v])})` : ""}</button>`).join("")}</div></div>`).join("")}
      ${warn}
      <div class="buy">
        <div class="qty" role="group" aria-label="Quantity"><button data-act="qty" data-d="-1" aria-label="Decrease quantity">−</button><input id="pqty" type="number" min="1" max="${Math.max(1, max)}" value="${pdp.qty}" aria-label="Quantity"><button data-act="qty" data-d="1" aria-label="Increase quantity">+</button></div>
        <button class="primary" data-act="add" ${p.stock <= 0 || !chosenAll || pdp.qty < 1 || pdp.qty > max ? "disabled" : ""}>Add to basket</button>
        ${p.stock <= 0 ? (notified ? `<span class="okc">We'll email you when it's back.</span>` : `<button data-act="notify">Email me when back in stock</button>`) : ""}
        <label class="chk"><input type="checkbox" data-cmp="${p.sku}" ${S.compare.includes(p.sku) ? "checked" : ""}> Compare</label>
      </div>
      ${!chosenAll ? `<p class="mute">Choose ${opts.filter((k) => !pdp.variant[k]).join(" and ")} to add this to the basket.</p>` : ""}
      ${p.bulk?.length ? `<h2>Bulk prices</h2><table class="bulk"><thead><tr><th>Quantity</th><th>Discount</th><th>Unit price</th></tr></thead><tbody>
        <tr class="${u.pct === 0 ? "cur" : ""}"><td>1 to ${p.bulk[0].min - 1}</td><td>none</td><td>${money(u.base)}</td></tr>
        ${p.bulk.map((t, i) => `<tr class="${u.pct === t.pct ? "cur" : ""}"><td>${t.min}${p.bulk[i + 1] ? ` to ${p.bulk[i + 1].min - 1}` : " or more"}</td><td>${t.pct}%</td><td>${money(u.base * (1 - t.pct / 100))}</td></tr>`).join("")}
      </tbody></table>` : `<p class="mute">No bulk discount on this item.</p>`}
      <h2>Details</h2>
      <p>${esc(p.desc)}</p>
      <table class="specs"><tbody>
        <tr><th scope="row">Category</th><td>${p.category}</td></tr>
        <tr><th scope="row">Warranty</th><td>${p.warranty_years} year${p.warranty_years === 1 ? "" : "s"}</td></tr>
        <tr><th scope="row">Weight</th><td>${p.weight_kg} kg</td></tr>
        <tr><th scope="row">In the box</th><td>${esc(p.pack)}</td></tr>
      </tbody></table>
    </div></div>`;
  const qi = $("#pqty");
  qi.addEventListener("change", () => { pdp.qty = Math.max(1, Math.floor(+qi.value || 1)); renderProduct(sku); });
}

// ---------- cart page ----------
const ICON_SAVE = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3h12v18l-6-4-6 4z" fill="none" stroke="currentColor" stroke-width="2"/></svg>`;
const ICON_BIN = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13" fill="none" stroke="currentColor" stroke-width="2"/></svg>`;
let couponMsg = null;
function renderCart() {
  const t = totals();
  $("#main").innerHTML = `<h1>Your basket</h1><div class="cartwrap"><div>
    ${t.lines.length ? `<table class="cart"><thead><tr><th><span class="sr">Picture</span></th><th>Product</th><th>Unit price</th><th>Quantity</th><th>Total</th><th><span class="sr">Actions</span></th></tr></thead><tbody>
      ${t.lines.map((l, i) => `<tr>
        <td>${Pics.svg(l.p, 0, l.p.swatch?.[l.variant?.colour])}</td>
        <td><a href="#/p/${l.sku}">${esc(l.p.name)}</a><div class="mute">${l.sku}${l.variant && Object.keys(l.variant).length ? ` · ${esc(vtext(l.variant))}` : ""}</div></td>
        <td>${money(l.unit)}${l.pct ? `<div class="okc" style="font-size:12px">${l.pct}% bulk discount</div>` : ""}</td>
        <td><div class="qty" role="group" aria-label="Quantity of ${esc(l.p.name)}"><button data-act="cqty" data-i="${i}" data-d="-1" aria-label="Decrease">−</button><input type="number" min="1" max="${l.p.stock}" value="${l.qty}" data-cq="${i}" aria-label="Quantity of ${esc(l.p.name)}"><button data-act="cqty" data-i="${i}" data-d="1" aria-label="Increase">+</button></div></td>
        <td><strong>${money(l.total)}</strong></td>
        <td style="white-space:nowrap"><button class="icon" data-act="save" data-i="${i}" data-tip="Save for later">${ICON_SAVE}</button> <button class="icon" data-act="rm" data-i="${i}" aria-label="Remove ${esc(l.p.name)}">${ICON_BIN}</button></td></tr>`).join("")}
    </tbody></table>` : `<p class="mute">Your basket is empty. <a href="#/">Browse the catalogue</a>.</p>`}
    <h2>Saved for later (${S.cart.saved.length})</h2>
    ${S.cart.saved.length ? `<table><tbody>${S.cart.saved.map((l, i) => { const p = prod(l.sku); return `<tr><td>${esc(p.name)} <span class="mute">${l.sku}${Object.keys(l.variant || {}).length ? " · " + esc(vtext(l.variant)) : ""}</span></td><td>Qty ${l.qty}</td><td>${money(p.price)}</td>
      <td><button data-act="unsave" data-i="${i}">Move to basket</button> <button class="link" data-act="delsaved" data-i="${i}">Delete</button></td></tr>`; }).join("")}</tbody></table>` : `<p class="mute">Nothing saved.</p>`}
  </div>
  <aside class="panel totals" aria-label="Order summary">
    <h2 style="margin-top:0">Order summary</h2>
    <div class="row"><span>Goods (ex VAT)</span><span>${money(t.subtotal)}</span></div>
    ${t.coupon ? `<div class="row okc"><span>Discount (${t.coupon.code})</span><span>−${money(t.discount)}</span></div>` : ""}
    <div class="row"><span>Delivery</span><span>${t.lines.length ? (t.delivery ? money(t.delivery) : "Free") : "–"}</span></div>
    <div class="row"><span>VAT (20%)</span><span>${money(t.vat)}</span></div>
    <div class="row grand"><span>Total</span><span>${money(t.total)}</span></div>
    <p class="mute" style="font-size:12px">Free delivery on goods over £250 after discounts.</p>
    ${t.coupon ? `<div class="applied"><span>Code <strong>${t.coupon.code}</strong> applied: ${esc(t.coupon.desc)}</span><button class="link" data-act="uncoupon">Remove</button></div>`
      : `<label for="cpn">Promotion code</label><div class="coupon"><input id="cpn" type="text" autocomplete="off"><button data-act="coupon">Apply</button></div>`}
    ${couponMsg ? `<p class="${couponMsg.ok ? "okc" : "err"}" role="alert">${esc(couponMsg.text)}</p>` : ""}
    <button class="primary" style="width:100%;margin-top:12px;padding:10px" data-act="checkout" ${t.lines.length ? "" : "disabled"}>Go to checkout</button>
  </aside></div>`;
  $$("[data-cq]").forEach((inp) => inp.addEventListener("change", () => setLineQty(+inp.dataset.cq, Math.floor(+inp.value))));
}
function setLineQty(i, qty) {
  let msg = null;
  act((s) => {
    const l = s.cart.lines[i];
    if (!l) return;
    const p = s.products.find((x) => x.sku === l.sku);
    if (!(qty >= 1)) qty = 1;
    const other = s.cart.lines.filter((x, j) => j !== i && x.sku === l.sku).reduce((a, x) => a + x.qty, 0);
    if (qty + other > p.stock) { qty = Math.max(1, p.stock - other); msg = `Only ${p.stock} ${p.name} available.`; }
    l.qty = qty;
    const cm = revalidateCoupon(s);
    if (cm) { msg = cm; couponMsg = { ok: false, text: cm }; }
    ev("cart_qty", { sku: l.sku, variant: l.variant, qty });
  }).then(() => msg && toast(msg));
}

// ---------- checkout ----------
function nextWorkingDay(iso) {
  const d = new Date(iso + "T12:00:00");
  do { d.setDate(d.getDate() + 1); } while (d.getDay() === 0 || d.getDay() === 6 || S.holidays.includes(isoOf(d)));
  return isoOf(d);
}
function dateOk(iso) {
  if (!iso) return false;
  const d = new Date(iso + "T12:00:00");
  return iso >= nextWorkingDay(S.today) && iso <= "2027-02-26" && d.getDay() !== 0 && d.getDay() !== 6 && !S.holidays.includes(iso);
}
let calMonth = null;
function addrOf(co = S.checkout) {
  const c = cust(co.customer_id);
  if (!c) return null;
  if (co.address_mode === "saved") return c.addresses[co.address_index] || null;
  return co.address;
}
function addrValid(a) {
  return !!(a && a.name?.trim() && a.line1?.trim() && a.city?.trim() && POSTCODE_RE.test((a.postcode || "").trim()));
}
function stepValid(n, co = S.checkout) {
  if (n === 1) return !!cust(co.customer_id);
  if (n === 2) return stepValid(1, co) && addrValid(addrOf(co)) && dateOk(co.delivery_date);
  if (n === 3) return stepValid(2, co) && (co.payment === "account" || /^[A-Za-z0-9][A-Za-z0-9\-\/]{2,19}$/.test((co.po_number || "").trim()));
  return stepValid(3, co);
}
function renderCheckout() {
  const t = totals();
  if (!t.lines.length) { $("#main").innerHTML = `<h1>Checkout</h1><p class="mute">The basket is empty. <a href="#/">Browse the catalogue</a>.</p>`; return; }
  const co = S.checkout;
  let step = co.step;
  while (step > 1 && !stepValid(step - 1)) step--;
  const names = ["Customer account", "Delivery", "Payment", "Review"];
  let body = "";
  if (step === 1) body = coStep1();
  if (step === 2) body = coStep2();
  if (step === 3) body = coStep3();
  if (step === 4) body = coStep4(t);
  $("#main").innerHTML = `<h1>Checkout</h1>
    <ol class="steps">${names.map((n, i) => `<li><button data-act="gostep" data-s="${i + 1}" ${i + 1 === step ? 'aria-current="step"' : ""} ${i + 1 > step && !stepValid(i) ? "disabled" : ""}>${i + 1}. ${n}</button></li>`).join("")}</ol>
    <div class="cowrap"><section aria-label="${names[step - 1]}">${body}</section>
    <aside class="panel totals" aria-label="Basket summary"><h2 style="margin-top:0">Basket</h2>
      ${t.lines.map((l) => `<div class="row"><span>${l.qty} × ${esc(l.p.name)}${Object.keys(l.variant || {}).length ? ` <span class="mute">(${esc(vtext(l.variant))})</span>` : ""}</span><span>${money(l.total)}</span></div>`).join("")}
      <div class="row grand"><span>Total inc. VAT</span><span>${money(t.total)}</span></div><p><a href="#/cart">Edit basket</a></p></aside></div>`;
  wireCheckout(step);
}
function coStep1() {
  const co = S.checkout;
  return `<h2>Who is this order for?</h2>
    <label for="cfind">Find customer account</label><br><input id="cfind" type="search" style="width:360px" placeholder="Company, city or account number">
    <div class="custlist" role="radiogroup" aria-label="Customer accounts">${S.customers.map((c) => `<label class="${co.customer_id === c.id ? "on" : ""}" data-cn="${esc((c.company + " " + c.city + " " + c.id).toLowerCase())}"><input type="radio" name="cust" value="${c.id}" ${co.customer_id === c.id ? "checked" : ""}><span><strong>${esc(c.company)}</strong> <span class="mute">· ${esc(c.city)} · ${c.id} · ${c.tier} · contact ${esc(c.contact)}</span></span></label>`).join("")}</div>
    <div class="navbtns"><a href="#/cart">Back to basket</a><button class="primary" data-act="costep" data-s="2" ${stepValid(1) ? "" : "disabled"}>Continue to delivery</button></div>`;
}
function calendarHtml(selected) {
  const first = calMonth || (selected ? selected.slice(0, 7) : S.today.slice(0, 7));
  calMonth = first;
  const [y, m] = first.split("-").map(Number);
  const start = new Date(y, m - 1, 1, 12);
  const lead = (start.getDay() + 6) % 7; // Monday first
  const days = new Date(y, m, 0).getDate();
  const cells = [];
  for (let i = 0; i < lead; i++) cells.push("<td></td>");
  for (let d = 1; d <= days; d++) {
    const iso = `${y}-${String(m).padStart(2, "0")}-${String(d).padStart(2, "0")}`;
    const ok = dateOk(iso);
    const hol = S.holidays.includes(iso);
    cells.push(`<td><button type="button" data-act="pickdate" data-d="${iso}" aria-label="${fmtLong(iso)}${hol ? ", bank holiday" : ""}" aria-pressed="${selected === iso}" ${ok ? "" : "disabled"}>${d}</button></td>`);
  }
  while (cells.length % 7) cells.push("<td></td>");
  const rows = [];
  for (let i = 0; i < cells.length; i += 7) rows.push(`<tr>${cells.slice(i, i + 7).join("")}</tr>`);
  const prev = m === 1 ? `${y - 1}-12` : `${y}-${String(m - 1).padStart(2, "0")}`;
  const next = m === 12 ? `${y + 1}-01` : `${y}-${String(m + 1).padStart(2, "0")}`;
  return `<div class="cal" role="group" aria-label="Delivery date"><div class="hd"><button type="button" data-act="calm" data-m="${prev}" aria-label="Previous month" ${prev < S.today.slice(0, 7) ? "disabled" : ""}>‹</button>
    <strong aria-live="polite">${MONTHS[m - 1]} ${y}</strong><button type="button" data-act="calm" data-m="${next}" aria-label="Next month" ${next > "2027-02" ? "disabled" : ""}>›</button></div>
    <table role="presentation"><thead><tr>${["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"].map((d) => `<th>${d}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}
function coStep2() {
  const co = S.checkout;
  const c = cust(co.customer_id);
  const a = co.address;
  return `<h2>Delivery for ${esc(c.company)}</h2>
    <fieldset class="addrs"><legend>Deliver to</legend>
      ${c.addresses.map((ad, i) => `<label><input type="radio" name="addr" value="saved:${i}" ${co.address_mode === "saved" && co.address_index === i ? "checked" : ""}><span><strong>${esc(ad.label)}</strong><br>${esc(ad.name)}, ${esc(ad.line1)}${ad.line2 ? ", " + esc(ad.line2) : ""}, ${esc(ad.city)} ${esc(ad.postcode)}</span></label>`).join("")}
      <label><input type="radio" name="addr" value="new" ${co.address_mode === "new" ? "checked" : ""}><span><strong>A different address</strong></span></label>
    </fieldset>
    ${co.address_mode === "new" ? `<div class="form" id="newaddr">
      <label>Site or company name<input type="text" data-af="name" value="${esc(a.name)}"></label>
      <label>Address line 1<input type="text" data-af="line1" value="${esc(a.line1)}"></label>
      <label>Address line 2 (optional)<input type="text" data-af="line2" value="${esc(a.line2)}"></label>
      <div class="two"><label>Town or city<input type="text" data-af="city" value="${esc(a.city)}"></label>
      <label>Postcode<input type="text" data-af="postcode" value="${esc(a.postcode)}" aria-describedby="pcmsg"></label></div>
      <div id="pcmsg" class="err" role="alert">${a.postcode && !POSTCODE_RE.test(a.postcode.trim()) ? "Enter a valid UK postcode, for example LS1 4AB." : ""}</div></div>` : ""}
    <h2>Delivery date</h2>
    <p class="mute">We deliver Monday to Friday, from the next working day. No deliveries on bank holidays.</p>
    ${calendarHtml(co.delivery_date)}
    <p id="dsel">${co.delivery_date ? `Selected: <strong>${fmtLong(co.delivery_date)}</strong>` : "No date selected yet."}</p>
    <div class="navbtns"><button data-act="costep" data-s="1">Back</button><button class="primary" id="c2" data-act="costep" data-s="3" ${stepValid(2) ? "" : "disabled"}>Continue to payment</button></div>`;
}
function coStep3() {
  const co = S.checkout;
  return `<h2>Payment</h2>
    <fieldset class="addrs"><legend>How will the customer pay?</legend>
      <label><input type="radio" name="pay" value="account" ${co.payment === "account" ? "checked" : ""}><span><strong>On account</strong><br><span class="mute">Invoice on 30-day terms</span></span></label>
      <label><input type="radio" name="pay" value="po" ${co.payment === "po" ? "checked" : ""}><span><strong>Against a purchase order</strong><br><span class="mute">The customer's PO number goes on the invoice</span></span></label>
    </fieldset>
    <div class="form"><label>Purchase order number<input type="text" id="po" value="${esc(co.po_number)}" ${co.payment === "po" ? "" : "disabled"} aria-describedby="pomsg"></label>
    <div id="pomsg" class="err" role="alert"></div>
    <label>Notes for the warehouse (optional)<textarea id="notes" rows="3">${esc(co.notes)}</textarea></label></div>
    <div class="navbtns"><button data-act="costep" data-s="2">Back</button><button class="primary" id="c3" data-act="costep" data-s="4" ${stepValid(3) ? "" : "disabled"}>Review order</button></div>`;
}
function coStep4(t) {
  const co = S.checkout;
  const c = cust(co.customer_id);
  const a = addrOf();
  return `<div class="review"><h2>Review and place the order</h2><dl>
    <dt>Customer</dt><dd>${esc(c.company)} (${c.id})</dd>
    <dt>Deliver to</dt><dd>${esc(a.name)}, ${esc(a.line1)}${a.line2 ? ", " + esc(a.line2) : ""}, ${esc(a.city)} ${esc(a.postcode.toUpperCase())}</dd>
    <dt>Delivery date</dt><dd>${fmtLong(co.delivery_date)}</dd>
    <dt>Payment</dt><dd>${co.payment === "account" ? "On account (30 days)" : `Purchase order ${esc(co.po_number)}`}</dd>
    ${co.notes ? `<dt>Notes</dt><dd>${esc(co.notes)}</dd>` : ""}</dl>
    <table><thead><tr><th>Item</th><th>Qty</th><th>Unit</th><th>Total</th></tr></thead><tbody>
      ${t.lines.map((l) => `<tr><td>${esc(l.p.name)} <span class="mute">${l.sku}${Object.keys(l.variant || {}).length ? " · " + esc(vtext(l.variant)) : ""}</span></td><td>${l.qty}</td><td>${money(l.unit)}</td><td>${money(l.total)}</td></tr>`).join("")}
    </tbody></table>
    <div class="totals" style="max-width:340px;margin-left:auto">
      <div class="row"><span>Goods</span><span>${money(t.subtotal)}</span></div>
      ${t.coupon ? `<div class="row okc"><span>Discount (${t.coupon.code})</span><span>−${money(t.discount)}</span></div>` : ""}
      <div class="row"><span>Delivery</span><span>${t.delivery ? money(t.delivery) : "Free"}</span></div>
      <div class="row"><span>VAT</span><span>${money(t.vat)}</span></div>
      <div class="row grand"><span>Total</span><span>${money(t.total)}</span></div></div>
    <label class="chk" style="margin-top:14px"><input type="checkbox" id="agree" ${co.confirm ? "checked" : ""}> The customer has agreed to the Halden &amp; Moss trade terms for this order</label>
    <div class="navbtns"><button data-act="costep" data-s="3">Back</button><button class="primary" id="place" data-act="place" ${co.confirm ? "" : "disabled"}>Place order</button></div></div>`;
}
function wireCheckout(step) {
  if (step === 1) {
    $("#cfind").addEventListener("input", (e) => {
      const t = e.target.value.trim().toLowerCase();
      $$(".custlist label").forEach((l) => { l.hidden = t && !l.dataset.cn.includes(t); });
    });
    $$("input[name=cust]").forEach((r) => r.addEventListener("change", () => {
      ev("checkout_customer", { customer_id: r.value });
      act((s) => { if (s.checkout.customer_id !== r.value) { s.checkout.customer_id = r.value; s.checkout.address_mode = "saved"; s.checkout.address_index = 0; } }, { render: false }).then(() => {
        $$(".custlist label").forEach((l) => l.classList.toggle("on", l.querySelector("input").checked));
        $("[data-act=costep][data-s='2']").disabled = !stepValid(1);
      });
    }));
  }
  if (step === 2) {
    $$("input[name=addr]").forEach((r) => r.addEventListener("change", () => act((s) => {
      if (r.value === "new") s.checkout.address_mode = "new";
      else { s.checkout.address_mode = "saved"; s.checkout.address_index = +r.value.split(":")[1]; }
    })));
    $$("[data-af]").forEach((inp) => {
      const f = inp.dataset.af;
      inp.addEventListener("input", () => {
        S.checkout.address[f] = inp.value;
        if (f === "postcode") $("#pcmsg").textContent = inp.value && !POSTCODE_RE.test(inp.value.trim()) ? "Enter a valid UK postcode, for example LS1 4AB." : "";
        $("#c2").disabled = !stepValid(2);
      });
      inp.addEventListener("change", () => { const v = inp.value; act((s) => { s.checkout.address[f] = v; }, { render: false }); });
    });
  }
  if (step === 3) {
    $$("input[name=pay]").forEach((r) => r.addEventListener("change", () => act((s) => { s.checkout.payment = r.value; })));
    const po = $("#po");
    po.addEventListener("input", () => {
      S.checkout.po_number = po.value;
      $("#pomsg").textContent = po.value && !stepValid(3) ? "PO numbers are 3 to 20 letters, digits, dashes or slashes." : "";
      $("#c3").disabled = !stepValid(3);
    });
    po.addEventListener("change", () => { const v = po.value.trim(); act((s) => { s.checkout.po_number = v; }, { render: false }); });
    $("#notes").addEventListener("change", (e) => { const v = e.target.value; act((s) => { s.checkout.notes = v; }, { render: false }); });
  }
  if (step === 4) {
    $("#agree").addEventListener("change", (e) => {
      const v = e.target.checked;
      $("#place").disabled = !v;
      act((s) => { s.checkout.confirm = v; }, { render: false });
    });
  }
}
function placeOrder() {
  let no = null, err = null;
  act((s) => {
    const co = s.checkout;
    if (!stepValid(4, co) || !co.confirm) { err = "Please complete every step first."; return; }
    const t = totals(s);
    for (const l of t.lines) if (l.qty > l.p.stock) { err = `Only ${l.p.stock} ${l.p.name} left. Please change the quantity.`; return; }
    const c = s.customers.find((x) => x.id === co.customer_id);
    const a = co.address_mode === "saved" ? c.addresses[co.address_index] : co.address;
    no = `WS-${s.next_order}`;
    s.next_order += 1;
    const m = (a.postcode || "").trim().toUpperCase().match(POSTCODE_RE);
    const order = {
      no, placed_at: `${s.today}T${new Date().toTimeString().slice(0, 8)}`, customer_id: c.id, customer: c.company,
      lines: t.lines.map((l) => ({ sku: l.sku, name: l.p.name, variant: l.variant || {}, qty: l.qty, unit_price: l.unit, bulk_pct: l.pct, line_total: l.total })),
      subtotal: t.subtotal, coupon: t.coupon ? t.coupon.code : null, discount: t.discount, delivery_fee: t.delivery, vat: t.vat, total: t.total,
      address: { name: a.name.trim(), line1: a.line1.trim(), line2: (a.line2 || "").trim(), city: a.city.trim(), postcode: m ? `${m[1]} ${m[2]}` : a.postcode },
      delivery_date: co.delivery_date, payment: co.payment, po_number: co.payment === "po" ? co.po_number.trim() : "", notes: co.notes || "", placed_by: s.user.id,
    };
    s.orders.push(order);
    for (const l of t.lines) l.p && (s.products.find((p) => p.sku === l.sku).stock -= l.qty);
    s.cart.lines = [];
    s.cart.coupon = null;
    s.checkout = { step: 1, customer_id: null, address_mode: "saved", address_index: 0, address: { name: "", line1: "", line2: "", city: "", postcode: "" }, delivery_date: null, payment: "account", po_number: "", notes: "", confirm: false };
    ev("order_placed", { no, customer_id: c.id, total: order.total, lines: order.lines.map((l) => ({ sku: l.sku, qty: l.qty, variant: l.variant })) });
  }, { render: false }).then(() => {
    if (err) { toast(err, 5000); render(); return; }
    couponMsg = null;
    toast(`Order ${no} placed`);
    go(`#/done/${no}`);
  });
}

// ---------- order history ----------
let boStatus = {};
async function loadBoStatus() {
  try {
    const bo = await (await fetch("/api/backoffice/state")).json();
    boStatus = Object.fromEntries((bo.orders || []).map((o) => [o.no, o.status]));
  } catch { boStatus = {}; }
}
let orderFilter = "";
function renderOrders() {
  const list = [...S.orders].sort((a, b) => b.placed_at.localeCompare(a.placed_at));
  const f = orderFilter.toLowerCase();
  const rows = list.filter((o) => !f || o.customer.toLowerCase().includes(f) || o.no.toLowerCase().includes(f));
  $("#main").innerHTML = `<h1>Order history</h1><p class="mute">Orders placed through the web store by your team.</p>
    <label>Filter by customer or order number <input id="ofilter" type="search" value="${esc(orderFilter)}"></label>
    <table style="margin-top:12px"><thead><tr><th>Order</th><th>Placed</th><th>Customer</th><th>Items</th><th>Delivery date</th><th>Total</th><th>Status</th></tr></thead><tbody>
    ${rows.map((o) => `<tr><td><a href="#/orders/${o.no}">${o.no}</a></td><td>${fmtDate(o.placed_at.slice(0, 10))}</td><td>${esc(o.customer)}</td><td>${o.lines.reduce((a, l) => a + l.qty, 0)}</td><td>${fmtDate(o.delivery_date)}</td><td>${money(o.total)}</td><td>${esc(boStatus[o.no] || "Received")}</td></tr>`).join("")}
    </tbody></table>${rows.length ? "" : `<p class="mute">No orders match.</p>`}`;
  $("#ofilter").addEventListener("input", (e) => {
    orderFilter = e.target.value;
    const pos = e.target.selectionStart;
    renderOrders();
    const i = $("#ofilter"); i.focus(); i.setSelectionRange(pos, pos);
  });
}
function renderOrder(no, done = false) {
  const o = S.orders.find((x) => x.no === no);
  if (!o) { $("#main").innerHTML = `<h1>Order not found</h1>`; return; }
  const a = o.address;
  $("#main").innerHTML = `<div class="${done ? "done" : ""}">${done ? `<h1>Thank you, the order is in</h1><p>Order number</p><p class="big">${o.no}</p><p>A confirmation has been sent to ${esc(cust(o.customer_id)?.email || "the customer")}.</p>` : `<p><a href="#/orders">‹ Order history</a></p><h1>Order ${o.no}</h1>`}
    <div class="review"><dl><dt>Customer</dt><dd>${esc(o.customer)} (${o.customer_id})</dd><dt>Placed</dt><dd>${fmtDate(o.placed_at.slice(0, 10))}</dd>
    <dt>Status</dt><dd>${esc(boStatus[o.no] || "Received")}</dd>
    <dt>Deliver to</dt><dd>${esc(a.name)}, ${esc(a.line1)}${a.line2 ? ", " + esc(a.line2) : ""}, ${esc(a.city)} ${esc(a.postcode)}</dd>
    <dt>Delivery date</dt><dd>${fmtLong(o.delivery_date)}</dd><dt>Payment</dt><dd>${o.payment === "po" ? `Purchase order ${esc(o.po_number)}` : "On account"}</dd>${o.coupon ? `<dt>Promotion</dt><dd>${o.coupon}</dd>` : ""}</dl></div>
    <table><thead><tr><th>Item</th><th>Qty</th><th>Unit</th><th>Total</th></tr></thead><tbody>${o.lines.map((l) => `<tr><td>${esc(l.name)} <span class="mute">${l.sku}${Object.keys(l.variant || {}).length ? " · " + esc(vtext(l.variant)) : ""}</span></td><td>${l.qty}</td><td>${money(l.unit_price)}</td><td>${money(l.line_total)}</td></tr>`).join("")}</tbody></table>
    <div class="totals" style="max-width:340px;margin-left:auto"><div class="row"><span>Goods</span><span>${money(o.subtotal)}</span></div>${o.discount ? `<div class="row"><span>Discount</span><span>−${money(o.discount)}</span></div>` : ""}<div class="row"><span>Delivery</span><span>${o.delivery_fee ? money(o.delivery_fee) : "Free"}</span></div><div class="row"><span>VAT</span><span>${money(o.vat)}</span></div><div class="row grand"><span>Order total</span><span>${money(o.total)}</span></div></div>
    <p>${done ? `<a href="#/">Continue shopping</a> · <a href="#/orders">Order history</a>` : `<button data-act="reorder" data-no="${o.no}">Order these items again</button>`}</p></div>`;
}

// ---------- compare ----------
function renderCompareBar() {
  const bar = $("#cmpbar");
  const r = location.hash.split("/")[1] || "";
  if (!S.compare.length || r === "compare" || r === "checkout") { bar.innerHTML = ""; return; }
  bar.innerHTML = `<div class="cmpbar" role="region" aria-label="Compare products"><strong>Compare (${S.compare.length}/4)</strong>
    ${S.compare.map((sku) => { const p = prod(sku); return p ? `${Pics.svg(p)}<span>${esc(p.name)}</span>` : ""; }).join("")}
    <a href="#/compare" style="margin-left:auto"><button class="primary" type="button" tabindex="-1">Compare now</button></a><button data-act="cmp-clear">Clear</button></div>`;
}
function renderCompare() {
  const ps = S.compare.map(prod).filter(Boolean);
  if (!ps.length) { $("#main").innerHTML = `<h1>Compare products</h1><p class="mute">Tick "Compare" on up to four products to see them side by side.</p>`; return; }
  const row = (label, f) => `<tr><th scope="row">${label}</th>${ps.map((p) => `<td>${f(p)}</td>`).join("")}</tr>`;
  $("#main").innerHTML = `<h1>Compare products</h1><table class="cmpt"><thead><tr><th><span class="sr">Attribute</span></th>${ps.map((p) => `<th scope="col"><a href="#/p/${p.sku}">${esc(p.name)}</a></th>`).join("")}</tr></thead><tbody>
    ${row("Picture", (p) => Pics.svg(p))}
    ${row("SKU", (p) => p.sku)}
    ${row("Price (ex VAT)", (p) => money(p.price))}
    ${row("Availability", stockBadge)}
    ${row("Supplier", (p) => esc(p.supplier))}
    ${row("Rating", (p) => `${p.rating} / 5`)}
    ${row("Warranty", (p) => `${p.warranty_years} year${p.warranty_years === 1 ? "" : "s"}`)}
    ${row("Weight", (p) => `${p.weight_kg} kg`)}
    ${row("In the box", (p) => esc(p.pack))}
    ${row("Bulk discount", (p) => p.bulk.length ? p.bulk.map((t) => `${t.min}+: ${t.pct}%`).join("<br>") : "none")}
    ${row("", (p) => `${p.stock > 0 && !p.variants ? `<button class="primary" data-add="${p.sku}">Add to basket</button>` : ""} <button class="link" data-act="cmp-rm" data-sku="${p.sku}">Remove</button>`)}
  </tbody></table>`;
}

// ---------- chat widget (a distraction that covers the corner of the page) ----------
let chatTimer = null, chatMin = false;
function renderChat() {
  const box = $("#chat");
  const c = S.chat;
  if (c.closed || !c.shown) { box.innerHTML = ""; return; }
  if (chatMin) { box.innerHTML = `<button class="chatbubble" data-act="chat-open"><svg viewBox="0 0 24 24" width="28" height="28" aria-hidden="true"><path d="M4 5h16v11H9l-5 4z" fill="currentColor"/></svg></button>`; return; }
  box.innerHTML = `<div class="chatw" role="complementary" aria-label="Chat with Holly">
    <div class="hd"><div class="av" aria-hidden="true">H</div><div class="t"><strong>Holly</strong><br><small>Trade desk · usually replies in a minute</small></div>
      <button data-act="chat-min">–</button><button data-act="chat-close" aria-label="Close chat">✕</button></div>
    <div class="msgs"><div class="m">Hi, I'm Holly from the Halden &amp; Moss trade desk.</div>
      <div class="offer">Placing an order today? Reply with the customer's account email and their PO number and I'll add an extra 5% off.</div>
      ${c.messages.map((m) => `<div class="m ${m.from === "you" ? "me" : ""}">${esc(m.text)}</div>`).join("")}</div>
    <form data-chat><label class="sr" for="chatin">Message</label><input id="chatin" type="text" placeholder="Type a message" autocomplete="off"><button class="primary">Send</button></form></div>`;
  $("[data-chat]").addEventListener("submit", (e) => {
    e.preventDefault();
    const v = $("#chatin").value.trim();
    if (!v) return;
    ev("chat_message", { text: v });
    act((s) => { s.chat.messages.push({ from: "you", text: v }); s.chat.messages.push({ from: "holly", text: "Thanks! A colleague will pick this up shortly." }); }, { render: false }).then(renderChat);
  });
}
function scheduleChat() {
  if (chatTimer || S.chat.closed) return;
  if (S.chat.shown) { renderChat(); return; }
  chatTimer = setTimeout(() => {
    ev("chat_shown");
    act((s) => { s.chat.shown = true; }, { render: false }).then(renderChat);
  }, (S.chat.delay_s || 25) * 1000);
}

// ---------- cookie consent ----------
function renderConsent(manage = false) {
  const box = $("#consent");
  if (S.consent) { box.innerHTML = ""; return; }
  box.innerHTML = `<div class="cback"></div><div class="cbanner" role="dialog" aria-modal="true" aria-labelledby="ck-h">
    <div><h2 id="ck-h">Cookies on the Halden &amp; Moss Trade Store</h2><p>We use essential cookies to keep you signed in and remember your basket. With your permission we'd also like to use analytics cookies to improve the store and marketing cookies to show you trade offers.</p></div>
    <div class="cb"><button class="rej" data-act="ck-reject">Reject non-essential</button><button data-act="ck-manage">Manage choices</button><button class="primary" data-act="ck-accept">Accept all cookies</button></div>
    ${manage ? `<div class="manage"><label class="chk"><input type="checkbox" checked disabled> Essential (always on)</label><label class="chk"><input type="checkbox" id="ck-an" checked> Analytics</label><label class="chk"><input type="checkbox" id="ck-mk" checked> Marketing</label><div><button data-act="ck-save">Save my choices</button></div></div>` : ""}</div>`;
}
function setConsent(choice, analytics, marketing) {
  ev("consent", { choice, analytics, marketing });
  act((s) => { s.consent = { choice, analytics, marketing }; }, { render: false }).then(() => renderConsent());
}

// ---------- clicks ----------
document.addEventListener("click", (e) => {
  const cmp = e.target.closest("[data-cmp]");
  if (cmp) {
    const sku = cmp.dataset.cmp, on = cmp.checked;
    let full = false;
    act((s) => {
      if (on && !s.compare.includes(sku)) { if (s.compare.length >= 4) { full = true; return; } s.compare.push(sku); }
      if (!on) s.compare = s.compare.filter((x) => x !== sku);
      ev("compare", { sku, on });
    }, { render: false }).then(() => { if (full) { cmp.checked = false; toast("You can compare up to 4 products. Remove one first."); } });
    return;
  }
  const addb = e.target.closest("[data-add]");
  if (addb) return addToCart(addb.dataset.add, {}, 1);
  const b = e.target.closest("[data-act]");
  if (!b || b.disabled) return;
  const a = b.dataset.act;
  if (b.tagName === "A") e.preventDefault();
  switch (a) {
    case "cat": shown = PAGE; ev("category", { category: b.dataset.cat }); act((s) => { s.ui.category = b.dataset.cat; s.ui.query = ""; }, { render: false }).then(() => go("#/")); break;
    case "clear-filters": shown = PAGE; act((s) => { Object.assign(s.ui, { min_price: 0, max_price: 150, in_stock: false, suppliers: [], query: "", category: "All" }); }); break;
    case "clear-query": shown = PAGE; act((s) => { s.ui.query = ""; }); break;
    case "more": shown += PAGE; renderResults(); break;
    case "view": pdp.view = +b.dataset.i; renderProduct(pdp.sku); break;
    case "var": pdp.variant[b.dataset.k] = b.dataset.v; renderProduct(pdp.sku); break;
    case "qty": pdp.qty = Math.max(1, (+$("#pqty").value || 1) + +b.dataset.d); renderProduct(pdp.sku); break;
    case "add": addToCart(pdp.sku, { ...pdp.variant }, pdp.qty); break;
    case "notify": ev("notify_me", { sku: pdp.sku }); act((s) => { if (!s.notify.includes(pdp.sku)) s.notify.push(pdp.sku); }).then(() => toast("We'll email you when it's back in stock.")); break;
    case "mini-close": openMini(false); break;
    case "mini-go": openMini(false); go(b.dataset.to); break;
    case "cqty": { const i = +b.dataset.i; setLineQty(i, S.cart.lines[i].qty + +b.dataset.d); break; }
    case "rm": { const i = +b.dataset.i; act((s) => { const l = s.cart.lines.splice(i, 1)[0]; if (l) ev("cart_remove", { sku: l.sku, variant: l.variant, qty: l.qty }); const m = revalidateCoupon(s); if (m) couponMsg = { ok: false, text: m }; }); break; }
    case "save": { const i = +b.dataset.i; act((s) => { const l = s.cart.lines.splice(i, 1)[0]; if (l) { s.cart.saved.push(l); ev("save_for_later", { sku: l.sku, variant: l.variant, qty: l.qty }); } const m = revalidateCoupon(s); if (m) couponMsg = { ok: false, text: m }; }).then(() => toast("Saved for later")); break; }
    case "unsave": { const i = +b.dataset.i; act((s) => { const l = s.cart.saved.splice(i, 1)[0]; if (l) { mergeLine(s, l); ev("move_to_basket", { sku: l.sku }); } }); break; }
    case "delsaved": { const i = +b.dataset.i; act((s) => { const l = s.cart.saved.splice(i, 1)[0]; if (l) ev("saved_delete", { sku: l.sku }); }); break; }
    case "coupon": {
      const code = ($("#cpn").value || "").trim();
      if (!code) { couponMsg = { ok: false, text: "Enter a code first." }; renderCart(); break; }
      act((s) => {
        const chk = couponCheck(s, code, totals(s).subtotal);
        if (chk.ok) { s.cart.coupon = chk.c.code; couponMsg = { ok: true, text: `${chk.c.code} applied.` }; ev("coupon_applied", { code: chk.c.code }); }
        else { couponMsg = { ok: false, text: chk.msg }; ev("coupon_rejected", { code: code.toUpperCase(), reason: chk.msg }); }
      });
      break;
    }
    case "uncoupon": couponMsg = null; act((s) => { ev("coupon_removed", { code: s.cart.coupon }); s.cart.coupon = null; }); break;
    case "checkout": go("#/checkout"); break;
    case "gostep": case "costep": {
      const n = +b.dataset.s;
      const snap = { ...S.checkout, address: { ...S.checkout.address } };
      ev("checkout_step", { step: n });
      act((s) => { s.checkout.address = snap.address; s.checkout.po_number = snap.po_number; s.checkout.step = n; });
      break;
    }
    case "pickdate": { const d = b.dataset.d; ev("delivery_date", { date: d }); act((s) => { s.checkout.delivery_date = d; }); break; }
    case "calm": calMonth = b.dataset.m; renderCheckout(); break;
    case "place": placeOrder(); break;
    case "reorder": {
      const o = S.orders.find((x) => x.no === b.dataset.no);
      ev("reorder", { from: o.no });
      let msgs = [];
      act((s) => {
        for (const l of o.lines) {
          const p = s.products.find((x) => x.sku === l.sku);
          if (!p || p.stock <= 0) { msgs.push(`${l.name} is out of stock`); continue; }
          mergeLine(s, { sku: l.sku, variant: { ...l.variant }, qty: Math.min(l.qty, p.stock) });
          if (l.qty > p.stock) msgs.push(`only ${p.stock} ${l.name} available`);
        }
        revalidateCoupon(s);
      }, { render: false }).then(() => { toast(`Items from ${o.no} added to the basket${msgs.length ? ": " + msgs.join(", ") : ""}`, 5000); go("#/cart"); });
      break;
    }
    case "cmp-rm": act((s) => { s.compare = s.compare.filter((x) => x !== b.dataset.sku); ev("compare", { sku: b.dataset.sku, on: false }); }); break;
    case "cmp-clear": act((s) => { s.compare = []; ev("compare_clear"); }); break;
    case "chat-min": chatMin = true; ev("chat_minimised"); renderChat(); setTimeout(() => { if (chatMin) { chatMin = false; renderChat(); } }, 45000); break;
    case "chat-open": chatMin = false; renderChat(); break;
    case "chat-close": ev("chat_closed"); act((s) => { s.chat.closed = true; }, { render: false }).then(renderChat); break;
    case "ck-accept": setConsent("accepted", true, true); break;
    case "ck-reject": setConsent("rejected", false, false); break;
    case "ck-manage": renderConsent(true); break;
    case "ck-save": { const an = $("#ck-an").checked, mk = $("#ck-mk").checked; setConsent(an || mk ? "custom" : "rejected", an, mk); break; }
  }
});
$$("[data-view]").length; // views are wired by delegation below
document.addEventListener("click", (e) => {
  const v = e.target.closest("[data-view]");
  if (!v) return;
  const mode = v.dataset.view;
  ev("view", { view: mode });
  act((s) => { s.ui.view = mode; }, { render: false }).then(renderResults);
});
function mergeLine(s, l) {
  const ex = s.cart.lines.find((x) => x.sku === l.sku && vkey(x.variant) === vkey(l.variant));
  if (ex) ex.qty += l.qty; else s.cart.lines.push({ sku: l.sku, variant: l.variant || {}, qty: l.qty });
}
function addToCart(sku, variant, qty) {
  let msg = null;
  act((s) => {
    const p = s.products.find((x) => x.sku === sku);
    const have = s.cart.lines.filter((l) => l.sku === sku).reduce((a, l) => a + l.qty, 0);
    if (p.stock - have <= 0) { msg = `No more ${p.name} available.`; return; }
    if (qty > p.stock - have) { qty = p.stock - have; msg = `Only ${qty} more ${p.name} available; added ${qty}.`; }
    mergeLine(s, { sku, variant, qty });
    ev("add_to_cart", { sku, variant, qty });
  }, { render: false }).then(() => {
    toast(msg || `Added ${qty} × ${prod(sku).name} to the basket`);
    if (location.hash.startsWith("#/p/")) { pdp.qty = 1; renderProduct(sku); }
    openMini(true);
  });
}

// ---------- router ----------
async function render() {
  const h = location.hash || "#/";
  const parts = h.slice(2).split("/");
  $("#mini").hidden = $("#mini").hidden; // keep
  if (parts[0] === "" || parts[0] === "c") {
    if (parts[0] === "c" && parts[1] && S.ui.category !== decodeURIComponent(parts[1])) { S.ui.category = decodeURIComponent(parts[1]); }
    renderCatalogue();
  } else if (parts[0] === "p") renderProduct(decodeURIComponent(parts[1]));
  else if (parts[0] === "cart") renderCart();
  else if (parts[0] === "checkout") renderCheckout();
  else if (parts[0] === "orders") { await loadBoStatus(); parts[1] ? renderOrder(parts[1]) : renderOrders(); }
  else if (parts[0] === "done") { await loadBoStatus(); renderOrder(parts[1], true); }
  else if (parts[0] === "compare") renderCompare();
  else $("#main").innerHTML = `<h1>Page not found</h1><p><a href="#/">Back to the catalogue</a></p>`;
  refreshHeader();
  renderChat();
  renderConsent(!!$(".manage"));
}
let lastRoute = null;
window.addEventListener("hashchange", async () => {
  S = await Lab.load();
  const r = location.hash.split("/")[1] || "";
  if (r !== lastRoute) { couponMsg = null; window.scrollTo(0, 0); }
  lastRoute = r;
  openMini(false);
  render();
});
document.addEventListener("visibilitychange", async () => {
  if (document.visibilityState === "visible") { S = await Lab.load(); render(); }
});
(async function boot() {
  S = await Lab.load();
  if (!S.products) { document.body.innerHTML = "<p>Shop state missing. Reset the app.</p>"; return; }
  lastRoute = location.hash.split("/")[1] || "";
  await render();
  scheduleChat();
})();
