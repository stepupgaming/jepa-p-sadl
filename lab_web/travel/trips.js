// Trips: booking wizard, results, hotel map picker, policy check, trips list and detail, hotels page.
"use strict";

const capFor = (city) => C.policy.hotel_caps[city] ?? C.policy.hotel_cap_default;
const fastestRail = (a, b) => { const l = C.trains[`${a}|${b}`]; return l ? Math.min(...l.map((s) => s.dur)) : null; };
const hmDur = (m) => `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
const custName = (id) => C.customers.find((c) => c.id === id)?.name || "";
const stars = (n) => `<span class="stars" aria-label="${n} star">${"★".repeat(n)}</span>`;

function nightsOf(t) { return t.type === "return" && t.depart_date && t.return_date ? D.diff(t.depart_date, t.return_date) : 0; }
function flexiCount(t) { return t.addons.includes("flexicover") ? t.legs.filter((l) => l.mode !== "car").length : 0; }
function tripTotal(t) {
  return round2(t.legs.reduce((a, l) => a + l.price, 0) + flexiCount(t) * C.policy.flexicover_price + (t.hotel ? t.hotel.total : 0));
}
function policyFlags(t) {
  const f = [];
  for (const l of t.legs) {
    if (l.mode === "train") {
      if (l.cls === "First") f.push(`First class rail (${l.from} to ${l.to}) is not permitted`);
      if (l.price > C.policy.rail_single_max) f.push(`Rail fare ${gbp(l.price)} (${l.from} to ${l.to}) is over the ${gbp(C.policy.rail_single_max)} single-journey limit`);
    } else if (l.mode === "flight") {
      const fr = fastestRail(l.from, l.to);
      if (fr !== null && fr <= C.policy.flight_min_rail_minutes) f.push(`Flight ${l.from} to ${l.to} where rail takes under 4 hours (${hmDur(fr)})`);
    } else if (l.mode === "car" && !C.policy.car_classes.includes(l.cls)) f.push(`${l.cls} hire car is above the Economy/Compact limit`);
  }
  if (t.hotel && t.hotel.rate > capFor(t.hotel.city)) f.push(`Hotel rate £${t.hotel.rate} is over the £${capFor(t.hotel.city)} nightly cap for ${t.hotel.city}`);
  return f;
}
function approverChain(withFinance) {
  const steps = C.approvers.map((a) => ({ ...a, status: "waiting", at: null }));
  if (withFinance) steps.splice(2, 0, { ...C.finance_review, status: "waiting", at: null });
  return steps;
}
function services(mode, a, b) { return (mode === "train" ? C.trains : C.flights)[`${a}|${b}`] || []; }
function makeLeg(dir, mode, a, b, date, svc, fare) {
  return { dir, mode, from: a, to: b, date, service_id: svc.id, operator: svc.operator || svc.airline, dep: svc.dep, arr: svc.arr, dur: svc.dur,
    changes: svc.changes, fare_code: fare.code, fare_name: fare.name, cls: fare.cls, price: fare.price };
}
function carLeg(t, car) {
  const days = t.type === "return" ? D.diff(t.depart_date, t.return_date) + 1 : 1;
  const drop = t.type === "oneway" ? 45 : 0;
  return { dir: "car", mode: "car", from: t.origin, to: t.destination, date: t.depart_date, return_date: t.return_date, service_id: `CAR-${t.origin}-${car.cls}`,
    operator: "Northway Car Hire", dep: "", arr: "", dur: null, changes: 0, fare_code: car.cls, fare_name: `${car.cls} hire (${car.model})`, cls: car.cls,
    rate: car.rate, days, drop_fee: drop, price: car.rate * days + drop };
}
function fareRules(mode, fare) {
  if (mode === "flight") return fare.code === "BASIC"
    ? `Basic: one cabin bag (10 kg), no hold luggage. Non-refundable. Changes allowed up to 2 hours before departure for a fee of £${fare.change_fee} per flight, plus any difference in fare.`
    : "Flex: 23 kg hold bag included. Fully refundable until departure. Changes free of charge, plus any difference in fare.";
  return {
    ADV: "Advance Single: valid only on the booked train. Non-refundable. Changes before departure cost a £10 admin fee plus any difference in fare.",
    OFF: "Off-Peak Single: valid on off-peak trains on the day shown. Refundable less a £10 admin fee if unused.",
    ANY: "Anytime Single: valid on any train on the day shown. Refundable less a £10 admin fee if unused.",
    FADV: "First Advance: valid only on the booked train, First class. Non-refundable. Changes cost a £10 admin fee plus any difference in fare.",
  }[fare.code];
}

// ------------------------------------------------------------------ wizard
let W = null; // unsaved new trip (step 1 before the draft exists)
const UI = { sort: { out: "dep", ret: "dep" }, hf: null };
function blankTrip() {
  return { id: null, status: "Draft", purpose: "", customer: null, cost_centre: "OPS-LDS-01", type: "return", origin: S.user.home || "Leeds", destination: null,
    depart_date: null, return_date: null, mode: "train", legs: [], addons: ["flexicover"], hotel: null, no_hotel: false, flags: [], justification: "",
    approvers: [], created_at: TODAY, submitted_at: null, cancel_reason: "", step: 1, total: 0 };
}
const STEP_NAMES = ["Trip details", "Travel", "Hotel", "Review and submit"];

Views.wizard = (id) => {
  let t;
  if (id) {
    t = S.trips.find((x) => x.id === id);
    if (!t) return { html: `<h1>Trip not found</h1>` };
    if (t.status !== "Draft") return { html: `<h1>${t.id} has been submitted</h1><p><a href="#/trips/${t.id}">View the trip</a></p>` };
  } else {
    if (!W) W = blankTrip();
    t = W;
  }
  const step = t.step || 1;
  const head = `<div class="row" style="justify-content:space-between;align-items:center"><h1>${t.id ? `Draft ${t.id}` : "Plan a trip"}</h1>
    ${t.id ? `<button class="iconbtn" id="discard" data-tip="Discard this draft">${ICON.trash}</button>` : ""}</div>
    <ol class="steps">${STEP_NAMES.map((n, i) => `<li class="${i + 1 === step ? "cur" : i + 1 < step ? "done" : ""}" ${i + 1 === step ? 'aria-current="step"' : ""}>${i + 1 < step && t.id ? `<button data-step="${i + 1}">${i + 1}. ${n}</button>` : `${i + 1}. ${n}`}</li>`).join("")}</ol>`;
  const body = [null, step1, step2, step3, step4][step](t);
  return {
    html: head + body.html,
    after() {
      $$("[data-step]").forEach((b) => b.addEventListener("click", () => { t.step = Number(b.dataset.step); persist(); App.render(); }));
      $("#discard")?.addEventListener("click", async () => {
        const r = await dialog({ title: "Discard draft?", body: `<p>Draft ${t.id} (${esc(t.origin)} to ${esc(t.destination)}) will be deleted. This can't be undone.</p>`, ok: "Discard draft", danger: true });
        if (!r.ok) return;
        S.trips = S.trips.filter((x) => x !== t);
        persist(); ev("trip_discarded", { id: t.id });
        toast(`Draft ${t.id} discarded`);
        location.hash = "#/trips";
      });
      body.after();
    },
  };
};

function goStep(t, n) { t.step = n; if (t.id) persist(); App.render(); window.scrollTo(0, 0); }
function saveDraft(t) { if (t.id) persist(); }

function step1(t) {
  const custOpts = C.customers.slice().sort((a, b) => a.name.localeCompare(b.name))
    .map((c) => `<option value="${c.id}" ${t.customer === c.id ? "selected" : ""}>${esc(c.name)} (${esc(c.city)})</option>`).join("");
  return {
    html: `<div class="card">
      <div class="grid2">
        <div class="field"><label for="purpose">Purpose of trip</label><input id="purpose" value="${esc(t.purpose)}" style="width:100%" placeholder="e.g. Quarterly review with customer"></div>
        <div class="field"><label for="customer">Customer (optional)</label><select id="customer" style="width:100%"><option value="">No customer</option>${custOpts}</select></div>
      </div>
      <div class="grid2">
        <div class="field"><label for="cc">Cost centre</label><select id="cc" style="width:100%">${C.cost_centres.map((c) => `<option value="${c.code}" ${t.cost_centre === c.code ? "selected" : ""}>${c.code} ${esc(c.name)}</option>`).join("")}</select></div>
        <div class="field"><span class="muted" style="font-size:12.5px;display:block;margin-bottom:6px">Journey</span>
          <label class="inline"><input type="radio" name="jt" value="return" ${t.type === "return" ? "checked" : ""}> Return</label>
          <label class="inline"><input type="radio" name="jt" value="oneway" ${t.type === "oneway" ? "checked" : ""}> One way</label></div>
      </div>
      <div class="row">${comboField("from", "From", t.origin)}
        <button type="button" class="iconbtn" id="swap" style="margin-bottom:16px">${ICON.swap}</button>
        ${comboField("to", "To", t.destination)}</div>
      <div class="row">${dateField("dep", "Outward date", t.depart_date)}${t.type === "return" ? dateField("ret", "Return date", t.return_date) : ""}</div>
      <div class="err" id="dateerr"></div>
    </div>
    <div class="row" style="justify-content:flex-end"><button class="btn" id="next1">Next: travel options</button></div>`,
    after() {
      const v = () => {
        let e = "";
        if (t.depart_date && t.depart_date < TODAY) e = "The outward date is in the past.";
        else if (t.type === "return" && t.depart_date && t.return_date && t.return_date < t.depart_date) e = "The return date is before the outward date.";
        $("#dateerr").textContent = e;
        const ok = t.purpose.trim().length >= 3 && t.origin && t.destination && t.origin !== t.destination && t.depart_date && !e && (t.type === "oneway" || t.return_date);
        $("#next1").disabled = !ok;
      };
      const changed = (resetLegs) => { if (resetLegs) { t.legs = []; t.hotel = null; t.no_hotel = false; } saveDraft(t); v(); };
      let deb;
      $("#purpose").addEventListener("input", (e) => { t.purpose = e.target.value; v(); clearTimeout(deb); deb = setTimeout(() => saveDraft(t), 400); });
      $("#customer").addEventListener("change", (e) => { t.customer = e.target.value || null; changed(false); });
      $("#cc").addEventListener("change", (e) => { t.cost_centre = e.target.value; changed(false); });
      $$('input[name="jt"]').forEach((r) => r.addEventListener("change", () => { t.type = r.value; if (t.type === "oneway") t.return_date = null; changed(true); App.render(); }));
      bindCombo("from", (val) => { if (t.origin !== val) { t.origin = val; changed(true); } else v(); });
      bindCombo("to", (val) => { if (t.destination !== val) { t.destination = val; changed(true); } else v(); });
      $("#swap").addEventListener("click", () => { [t.origin, t.destination] = [t.destination, t.origin]; changed(true); App.render(); });
      const dateBind = (id, key) => {
        const inp = $("#" + id);
        if (!inp) return;
        inp.addEventListener("change", () => {
          const iso = D.fromInput(inp.value);
          if (!iso && inp.value.trim()) { $("#dateerr").textContent = "Enter dates as DD/MM/YYYY."; t[key] = null; $("#next1").disabled = true; return; }
          t[key] = iso; if (iso) inp.value = D.dmy(iso); changed(true);
        });
      };
      dateBind("dep", "depart_date"); dateBind("ret", "return_date");
      $$("[data-calfor]").forEach((b) => b.addEventListener("click", () => {
        Cal.open(b, {
          mode: t.type === "return" ? "range" : "single", start: t.depart_date, end: t.return_date, min: TODAY,
          onPick(a, z, final) {
            t.depart_date = a; $("#dep").value = D.dmy(a);
            if (t.type === "return") { t.return_date = z; $("#ret").value = D.dmy(z); }
            if (final !== false) changed(true); else v();
          },
        });
      }));
      $("#next1").addEventListener("click", () => {
        if (!t.id) {
          t.id = `TR-${S.next.trip++}`;
          S.trips.push(t);
          W = null;
          ev("trip_created", { id: t.id, origin: t.origin, destination: t.destination, depart: t.depart_date, ret: t.return_date, type: t.type });
        }
        t.step = 2; persist();
        ev("search", { id: t.id, from: t.origin, to: t.destination, date: t.depart_date, ret: t.return_date });
        if (location.hash !== `#/trip/${t.id}/edit`) location.hash = `#/trip/${t.id}/edit`; else App.render();
      });
      v();
    },
  };
}

function sortServices(list, by) {
  const minStd = (s) => Math.min(...s.fares.filter((f) => f.cls !== "First").map((f) => f.price));
  const l = list.slice();
  if (by === "price") l.sort((a, b) => minStd(a) - minStd(b) || a.dep_min - b.dep_min);
  else if (by === "dur") l.sort((a, b) => a.dur - b.dur || a.dep_min - b.dep_min);
  else l.sort((a, b) => a.dep_min - b.dep_min);
  return l;
}

function resultsHtml(t, dir, a, b, date) {
  const list = sortServices(services(t.mode, a, b), UI.sort[dir]);
  const picked = t.legs.find((l) => l.dir === dir);
  const head = `<div class="row" style="justify-content:space-between;align-items:center"><h2>${dir === "out" ? "Outward" : "Return"}: ${esc(a)} to ${esc(b)}, ${D.nice(date)}</h2>
    <div class="field" style="margin:0"><label for="sort-${dir}">Sort by</label><select id="sort-${dir}" data-sort="${dir}">
    <option value="dep" ${UI.sort[dir] === "dep" ? "selected" : ""}>Departure time</option><option value="price" ${UI.sort[dir] === "price" ? "selected" : ""}>Price (lowest first)</option><option value="dur" ${UI.sort[dir] === "dur" ? "selected" : ""}>Journey time (shortest first)</option></select></div></div>`;
  if (!list.length) return head + `<p class="muted">No ${t.mode === "train" ? "rail services" : "flights"} on this route. Try another way to travel.</p>`;
  const rows = list.map((s) => {
    const isPicked = picked && picked.service_id === s.id;
    const arrNext = s.arr_min >= 1440 ? ' <span class="muted">+1 day</span>' : "";
    const fares = (t.mode === "train" ? ["ADV", "OFF", "ANY", "FADV"] : ["BASIC", "FLEX"]).map((code) => {
      const f = s.fares.find((x) => x.code === code);
      if (!f) return code === "ADV" ? `<span class="fare sold">Advance Single: sold out</span>` : "";
      const chk = isPicked && picked.fare_code === code ? "checked" : "";
      return `<label class="fare"><input type="radio" name="fare-${dir}" value="${s.id}|${code}" ${chk}> <span>${esc(f.name)}${t.mode === "train" ? ` <span class="muted">(${f.cls})</span>` : ""}</span> <span class="p">${gbp(f.price)}</span></label>`;
    }).join("");
    const rules = s.fares.map((f) => `<p>${esc(fareRules(t.mode, f))}</p>`).join("");
    return `<li class="res ${isPicked ? "picked" : ""}" data-svc="${s.id}">
      <div><div class="times">${s.dep} &rarr; ${s.arr}${arrNext}</div><div class="sub">${hmDur(s.dur)}, ${s.changes ? `${s.changes} change${s.changes > 1 ? "s" : ""} (${esc(s.via.join(", "))})` : "direct"}</div>
      <div class="sub">${esc(s.operator || `${s.airline} ${s.flight}`)}</div></div>
      <div class="fares">${fares}</div>
      <details class="rules" data-rules="${s.id}"><summary>Fare rules</summary>${rules}</details></li>`;
  }).join("");
  return head + `<ul class="results">${rows}</ul>`;
}

function step2(t) {
  const hasTrain = services("train", t.origin, t.destination).length && (t.type === "oneway" || services("train", t.destination, t.origin).length);
  const hasFlight = services("flight", t.origin, t.destination).length && (t.type === "oneway" || services("flight", t.destination, t.origin).length);
  if (t.mode === "train" && !hasTrain) t.mode = hasFlight ? "flight" : "car";
  let inner;
  if (t.mode === "car") {
    const cars = C.cars[t.origin];
    const picked = t.legs.find((l) => l.mode === "car");
    const days = t.type === "return" ? D.diff(t.depart_date, t.return_date) + 1 : 1;
    inner = `<h2>Car hire from ${esc(t.origin)}, ${days} day${days > 1 ? "s" : ""}${t.type === "oneway" ? `, dropped off in ${esc(t.destination)} (one-way fee £45)` : ""}</h2>
      <p class="muted">Approximately ${C.road_miles[`${t.origin}|${t.destination}`] || "?"} miles each way by road. Fuel not included.</p>
      <ul class="results">${cars.map((c) => `<li class="res ${picked && picked.cls === c.cls ? "picked" : ""}"><div><div class="times">${c.cls}</div><div class="sub">${esc(c.model)}, ${c.seats} seats</div></div>
      <div class="fares"><label class="fare"><input type="radio" name="car" value="${c.cls}" ${picked && picked.cls === c.cls ? "checked" : ""}> <span>${gbp(c.rate)} a day</span> <span class="p">${gbp(c.rate * days + (t.type === "oneway" ? 45 : 0))} total</span></label></div></li>`).join("")}</ul>`;
  } else {
    inner = resultsHtml(t, "out", t.origin, t.destination, t.depart_date) + (t.type === "return" ? resultsHtml(t, "ret", t.destination, t.origin, t.return_date) : "");
    inner += `<div class="card" style="margin-top:12px"><label class="inline"><input type="checkbox" id="flexi" ${t.addons.includes("flexicover") ? "checked" : ""}> Add FlexiCover to each journey (+${gbp(C.policy.flexicover_price)} per journey): change or cancel free of charge</label></div>`;
  }
  return {
    html: `<div class="row" style="justify-content:space-between;align-items:center"><div class="seg" role="group" aria-label="How to travel">
      <button type="button" data-mode="train" aria-pressed="${t.mode === "train"}" ${hasTrain ? "" : "disabled"}>Train</button>
      <button type="button" data-mode="flight" aria-pressed="${t.mode === "flight"}" ${hasFlight ? "" : "disabled"}>Flight</button>
      <button type="button" data-mode="car" aria-pressed="${t.mode === "car"}">Car hire</button></div>
      <div id="runtotal" class="muted"></div></div>
      ${inner}
      <div class="row" style="justify-content:space-between;margin-top:14px"><button class="btn ghost" id="back2">Back</button><button class="btn" id="next2">Next: hotel</button></div>`,
    after() {
      const v = () => {
        const ok = t.mode === "car" ? t.legs.some((l) => l.mode === "car") : t.legs.some((l) => l.dir === "out") && (t.type === "oneway" || t.legs.some((l) => l.dir === "ret"));
        $("#next2").disabled = !ok;
        $("#runtotal").textContent = t.legs.length ? `Travel so far: ${gbp(t.legs.reduce((a, l) => a + l.price, 0) + flexiCount(t) * C.policy.flexicover_price)}` : "";
      };
      $$("[data-mode]").forEach((b) => b.addEventListener("click", () => {
        if (t.mode === b.dataset.mode) return;
        t.mode = b.dataset.mode; t.legs = []; persist(); ev("mode", { id: t.id, mode: t.mode }); App.render();
      }));
      $$("[data-sort]").forEach((s) => s.addEventListener("change", () => { UI.sort[s.dataset.sort] = s.value; ev("sort", { dir: s.dataset.sort, by: s.value }); App.render(); }));
      $$("details[data-rules]").forEach((d) => d.addEventListener("toggle", () => { if (d.open) ev("fare_rules_opened", { service: d.dataset.rules }); }));
      $$('input[name^="fare-"]').forEach((r) => r.addEventListener("change", () => {
        const dir = r.name.slice(5);
        const [sid, code] = r.value.split("|");
        const [a, b, date] = dir === "out" ? [t.origin, t.destination, t.depart_date] : [t.destination, t.origin, t.return_date];
        const svc = services(t.mode, a, b).find((s) => s.id === sid);
        const fare = svc.fares.find((f) => f.code === code);
        t.legs = t.legs.filter((l) => l.dir !== dir).concat([makeLeg(dir, t.mode, a, b, date, svc, fare)]);
        t.legs.sort((x, y) => (x.dir === "out" ? -1 : 1));
        persist(); ev("fare_selected", { id: t.id, dir, service: sid, fare: code, price: fare.price });
        $$(`li.res`).forEach((li) => { if (li.querySelector(`input[name="fare-${dir}"]`)) li.classList.toggle("picked", li.dataset.svc === sid); });
        v();
      }));
      $$('input[name="car"]').forEach((r) => r.addEventListener("change", () => {
        const car = C.cars[t.origin].find((c) => c.cls === r.value);
        t.legs = [carLeg(t, car)]; persist(); ev("fare_selected", { id: t.id, dir: "car", fare: car.cls, price: t.legs[0].price });
        $$("li.res").forEach((li) => li.classList.toggle("picked", li.contains(r)));
        v();
      }));
      $("#flexi")?.addEventListener("change", (e) => {
        t.addons = e.target.checked ? ["flexicover"] : []; persist(); ev("addon", { id: t.id, flexicover: e.target.checked }); v();
      });
      $("#back2").addEventListener("click", () => goStep(t, 1));
      $("#next2").addEventListener("click", () => goStep(t, nightsOf(t) > 0 ? 3 : 4));
      v();
    },
  };
}

// ---------------------------------------------------------------- hotel map + list (wizard and Hotels page)
function hfFor(city) {
  if (!UI.hf || UI.hf.city !== city) UI.hf = { city, max: 250, stars: 0, breakfast: false, near: "centre", within: 0, sort: "price", hl: null };
  return UI.hf;
}
function hotelDist(h, city, near) {
  const m = C.maps[city], p = near === "station" ? m.station : m.centre;
  return Math.hypot(h.pos[0] - p[0], h.pos[1] - p[1]) / 100;
}
function filteredHotels(city) {
  const f = hfFor(city);
  let l = (C.hotels[city] || []).filter((h) => h.rate <= f.max && h.stars >= f.stars && (!f.breakfast || h.breakfast) && (!f.within || hotelDist(h, city, f.near) <= f.within));
  if (f.sort === "price") l.sort((a, b) => a.rate - b.rate);
  else if (f.sort === "stars") l.sort((a, b) => b.stars - a.stars || a.rate - b.rate);
  else l.sort((a, b) => hotelDist(a, city, f.near) - hotelDist(b, city, f.near));
  return l;
}
function mapSvg(city, shown, pickedId) {
  const m = C.maps[city], cap = capFor(city), f = hfFor(city);
  const ids = new Set(shown.map((h) => h.id));
  const sites = C.sites[city] || [];
  let s = `<svg class="map" viewBox="0 0 1000 700" role="img" aria-label="Map of ${esc(city)}">
    <rect width="1000" height="700" fill="#0d1622"/>`;
  for (const [x, y, w, h] of m.parks) s += `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10" fill="#15301f"/>`;
  for (const [x1, y1, x2, y2] of m.roads) s += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#26354b" stroke-width="7"/>`;
  s += `<polyline points="${m.river.map((p) => p.join(",")).join(" ")}" fill="none" stroke="#1b4a72" stroke-width="22" stroke-linecap="round" stroke-linejoin="round"/>`;
  s += `<circle cx="${m.centre[0]}" cy="${m.centre[1]}" r="7" fill="#e2e8f0"/><text x="${m.centre[0] + 12}" y="${m.centre[1] + 22}" fill="#cbd5e1" font-size="17">City centre</text>`;
  s += `<rect x="${m.station[0] - 9}" y="${m.station[1] - 9}" width="18" height="18" fill="#f2b544" rx="3"/><text x="${m.station[0] + 14}" y="${m.station[1] - 8}" fill="#f2b544" font-size="16">Station</text>`;
  for (const st of sites) s += `<rect x="${st.pos[0] - 8}" y="${st.pos[1] - 8}" width="16" height="16" fill="#a78bfa" transform="rotate(45 ${st.pos[0]} ${st.pos[1]})"/><text x="${st.pos[0] + 13}" y="${st.pos[1] + 5}" fill="#d8ccff" font-size="16">${esc(st.name)}</text>`;
  for (const h of C.hotels[city] || []) {
    if (!ids.has(h.id)) continue;
    const big = h.id === pickedId || h.id === f.hl;
    s += `<g class="pin" data-hid="${h.id}" data-tip="${esc(h.name)} - £${h.rate} a night"><circle cx="${h.pos[0]}" cy="${h.pos[1]}" r="${big ? 15 : 11}" fill="${h.rate > cap ? "#ef6461" : "#2ec4b6"}" stroke="${h.id === pickedId ? "#fff" : "#0d1622"}" stroke-width="3"/></g>`;
  }
  s += `<g transform="translate(40 650)"><line x1="0" y1="0" x2="100" y2="0" stroke="#e2e8f0" stroke-width="3"/><line x1="0" y1="-7" x2="0" y2="7" stroke="#e2e8f0" stroke-width="3"/><line x1="100" y1="-7" x2="100" y2="7" stroke="#e2e8f0" stroke-width="3"/><text x="50" y="-12" fill="#e2e8f0" font-size="16" text-anchor="middle">1 km</text></g>
    <g transform="translate(950 60)"><path d="M0 -26 L10 8 L0 2 L-10 8 Z" fill="#e2e8f0"/><text y="28" fill="#e2e8f0" font-size="15" text-anchor="middle">N</text></g></svg>`;
  return s;
}
function hotelPickerHtml(city, { selectable, picked, nights }) {
  const f = hfFor(city);
  const list = filteredHotels(city);
  const items = list.map((h) => `<li data-hid="${h.id}" class="${picked === h.id ? "picked" : ""} ${f.hl === h.id ? "hl" : ""}">
      <div class="row" style="justify-content:space-between;align-items:center"><b>${esc(h.name)}</b>${stars(h.stars)}</div>
      <div class="row" style="justify-content:space-between;align-items:center"><span><span class="${h.rate > capFor(city) ? "over" : "under"}">£${h.rate}</span> a night${nights ? `, £${h.rate * nights} for ${nights} night${nights > 1 ? "s" : ""}` : ""}</span>
      ${selectable ? (picked === h.id ? `<span class="ok">Selected</span>` : `<button class="btn small" data-pick="${h.id}">Select</button>`) : ""}</div>
      <div class="muted" style="font-size:12.5px">${hotelDist(h, city, f.near).toFixed(1)} km from the ${f.near === "station" ? "station" : "city centre"}${h.breakfast ? ", breakfast included" : ""}</div></li>`).join("");
  return `<div class="card"><div class="row">
      <div class="field slider"><label for="hmax" style="margin:0">Max price a night</label><input type="range" id="hmax" min="40" max="250" step="5" value="${f.max}"><output id="hmaxo">£${f.max}</output></div>
      <div class="field"><label for="hstars">Stars</label><select id="hstars">${[0, 2, 3, 4, 5].map((n) => `<option value="${n}" ${f.stars === n ? "selected" : ""}>${n ? n + "+ stars" : "Any"}</option>`).join("")}</select></div>
      <div class="field"><label for="hwithin">Distance</label><select id="hwithin">${[0, 0.5, 1, 2, 3].map((n) => `<option value="${n}" ${f.within === n ? "selected" : ""}>${n ? `Within ${n} km` : "Any distance"}</option>`).join("")}</select></div>
      <div class="field"><label for="hnear">From</label><select id="hnear"><option value="centre" ${f.near === "centre" ? "selected" : ""}>City centre</option><option value="station" ${f.near === "station" ? "selected" : ""}>Station</option></select></div>
      <div class="field"><label for="hsort">Sort by</label><select id="hsort"><option value="price" ${f.sort === "price" ? "selected" : ""}>Price</option><option value="dist" ${f.sort === "dist" ? "selected" : ""}>Distance</option><option value="stars" ${f.sort === "stars" ? "selected" : ""}>Stars</option></select></div>
      <div class="field"><label class="inline" style="margin-top:22px"><input type="checkbox" id="hbf" ${f.breakfast ? "checked" : ""}> Breakfast included</label></div></div></div>
    <div class="hotelwrap"><div>${mapSvg(city, list, picked)}</div>
    <div><p class="muted" style="margin-top:0">${list.length} of ${(C.hotels[city] || []).length} hotels</p><ul class="hlist" id="hlist">${items || '<li class="muted">No hotels match these filters.</li>'}</ul></div></div>`;
}
function bindHotelPicker(city, onPick) {
  const f = hfFor(city);
  const re = () => App.render();
  $("#hmax").addEventListener("input", (e) => { $("#hmaxo").textContent = "£" + e.target.value; });
  $("#hmax").addEventListener("change", (e) => { f.max = Number(e.target.value); re(); });
  $("#hstars").addEventListener("change", (e) => { f.stars = Number(e.target.value); re(); });
  $("#hwithin").addEventListener("change", (e) => { f.within = Number(e.target.value); re(); });
  $("#hnear").addEventListener("change", (e) => { f.near = e.target.value; re(); });
  $("#hsort").addEventListener("change", (e) => { f.sort = e.target.value; re(); });
  $("#hbf").addEventListener("change", (e) => { f.breakfast = e.target.checked; re(); });
  $$(".pin").forEach((p) => p.addEventListener("click", () => {
    f.hl = p.dataset.hid;
    $$("#hlist li").forEach((li) => li.classList.toggle("hl", li.dataset.hid === f.hl));
    $(`#hlist li[data-hid="${f.hl}"]`)?.scrollIntoView({ block: "nearest" });
    $$(".pin circle").forEach((c) => c.setAttribute("r", c.parentNode.dataset.hid === f.hl ? 15 : 11));
  }));
  $$("[data-pick]").forEach((b) => b.addEventListener("click", () => onPick(b.dataset.pick)));
}

function step3(t) {
  const nights = nightsOf(t), city = t.destination;
  return {
    html: `<div class="row" style="justify-content:space-between;align-items:center"><h2 style="margin:0">Hotel in ${esc(city)}: ${nights} night${nights > 1 ? "s" : ""}, ${D.nice(t.depart_date)} to ${D.nice(t.return_date)}</h2>
      <label class="inline"><input type="checkbox" id="nohotel" ${t.no_hotel ? "checked" : ""}> I don't need a hotel</label></div>
      ${t.hotel ? `<p>Selected: <b>${esc(t.hotel.name)}</b>, £${t.hotel.rate} a night, ${gbp(t.hotel.total)} in total.</p>` : ""}
      ${t.no_hotel ? "" : hotelPickerHtml(city, { selectable: true, picked: t.hotel?.hotel_id, nights })}
      <div class="row" style="justify-content:space-between;margin-top:14px"><button class="btn ghost" id="back3">Back</button><button class="btn" id="next3">Next: review</button></div>`,
    after() {
      $("#next3").disabled = !(t.hotel || t.no_hotel);
      $("#nohotel").addEventListener("change", (e) => {
        t.no_hotel = e.target.checked; if (t.no_hotel) t.hotel = null; persist(); ev("no_hotel", { id: t.id, no_hotel: t.no_hotel }); App.render();
      });
      if (!t.no_hotel) bindHotelPicker(city, (hid) => {
        const h = C.hotels[city].find((x) => x.id === hid);
        t.hotel = { hotel_id: h.id, name: h.name, city, stars: h.stars, rate: h.rate, nights, checkin: t.depart_date, checkout: t.return_date, breakfast: h.breakfast, total: h.rate * nights };
        persist(); ev("hotel_selected", { id: t.id, hotel: h.id, rate: h.rate });
        toast(`${h.name} added to your trip`);
        App.render();
      });
      $("#back3").addEventListener("click", () => goStep(t, 2));
      $("#next3").addEventListener("click", () => goStep(t, 4));
    },
  };
}

function legRows(t) {
  return t.legs.map((l) => l.mode === "car"
    ? `<tr><td>Car hire</td><td>${esc(l.fare_name)}, ${l.days} day${l.days > 1 ? "s" : ""} from ${esc(l.from)}${l.drop_fee ? ` (one-way fee ${gbp(l.drop_fee)})` : ""}</td><td>${D.nice(l.date)}</td><td>${gbp(l.price)}</td></tr>`
    : `<tr><td>${l.dir === "out" ? "Outward" : "Return"} ${l.mode}</td><td>${esc(l.from)} ${l.dep} to ${esc(l.to)} ${l.arr}, ${esc(l.operator)}, ${esc(l.fare_name)} (${l.cls})</td><td>${D.nice(l.date)}</td><td>${gbp(l.price)}</td></tr>`).join("")
    + (flexiCount(t) ? `<tr><td>Extras</td><td>FlexiCover x ${flexiCount(t)}</td><td></td><td>${gbp(flexiCount(t) * C.policy.flexicover_price)}</td></tr>` : "")
    + (t.hotel ? `<tr><td>Hotel</td><td>${esc(t.hotel.name)}, ${t.hotel.nights} night${t.hotel.nights > 1 ? "s" : ""} at £${t.hotel.rate}</td><td>${D.nice(t.hotel.checkin)}</td><td>${gbp(t.hotel.total)}</td></tr>` : "")
    + `<tr><td colspan="3"><b>Total</b></td><td><b>${gbp(tripTotal(t))}</b></td></tr>`;
}

function step4(t) {
  t.flags = policyFlags(t);
  t.total = tripTotal(t);
  const preview = approverChain(t.flags.length > 0);
  return {
    html: `<div class="grid2"><div class="card"><h2 style="margin-top:0">Your trip</h2>
      <p>${esc(t.purpose)}${t.customer ? ` for <b>${esc(custName(t.customer))}</b>` : ""}<br><span class="muted">${esc(t.origin)} to ${esc(t.destination)}, ${D.nice(t.depart_date)}${t.return_date ? ` to ${D.nice(t.return_date)}` : " (one way)"}. Cost centre ${t.cost_centre}.</span></p>
      <table class="sumtable"><tbody>${legRows(t)}</tbody></table></div>
      <div class="card"><h2 style="margin-top:0">Policy check</h2>
      ${t.flags.length ? t.flags.map((f) => `<div class="flag">${esc(f)}</div>`).join("") + `<label for="just" style="margin-top:10px">Justification for the exception (at least 20 characters)</label><textarea id="just">${esc(t.justification)}</textarea>` : `<div class="passed">This trip is within policy.</div>`}
      <h2>Approval route</h2>${chainHtml(preview)}</div></div>
      <div class="row" style="justify-content:space-between"><button class="btn ghost" id="back4">Back</button>
      <div class="row"><button class="btn ghost" id="later">Save and finish later</button><button class="btn" id="submit">Submit for approval</button></div></div>`,
    after() {
      persist();
      const v = () => { $("#submit").disabled = !(t.flags.length === 0 || t.justification.trim().length >= 20); };
      let deb;
      $("#just")?.addEventListener("input", (e) => { t.justification = e.target.value; v(); clearTimeout(deb); deb = setTimeout(persist, 400); });
      $("#back4").addEventListener("click", () => goStep(t, nightsOf(t) > 0 ? 3 : 2));
      $("#later").addEventListener("click", () => { persist(); toast(`Draft ${t.id} saved`); location.hash = "#/trips"; });
      $("#submit").addEventListener("click", async () => {
        const r = await dialog({ title: "Submit trip for approval?", body: `<p>${esc(t.origin)} to ${esc(t.destination)}, ${D.nice(t.depart_date)}. Total ${gbp(t.total)}.</p><p class="muted">It goes to ${esc(C.approvers[0].name)} first. You can't edit it after submitting.</p>`, ok: "Submit" });
        if (!r.ok) return;
        t.flags = policyFlags(t); t.total = tripTotal(t);
        t.approvers = approverChain(t.flags.length > 0);
        t.approvers[0].status = "pending";
        t.status = "Submitted"; t.submitted_at = TODAY; t.justification = t.flags.length ? t.justification.trim() : t.justification;
        persist();
        ev("trip_submitted", { id: t.id, total: t.total, flags: t.flags, legs: t.legs.map((l) => l.service_id + "|" + l.fare_code), hotel: t.hotel?.hotel_id || null });
        toast(`Trip ${t.id} sent to ${C.approvers[0].name} for approval`, 4000);
        location.hash = `#/trips/${t.id}`;
      });
      v();
    },
  };
}

// ---------------------------------------------------------------- lists and detail
let tripFilter = "all";
Views.trips = () => {
  const match = (t) => ({
    all: true, upcoming: t.depart_date >= TODAY && !["Cancelled", "Draft"].includes(t.status), drafts: t.status === "Draft",
    awaiting: t.status === "Submitted", past: t.depart_date < TODAY, cancelled: t.status === "Cancelled",
  }[tripFilter]);
  const list = S.trips.filter(match).sort((a, b) => (b.depart_date || "").localeCompare(a.depart_date || ""));
  return {
    html: `<div class="row" style="justify-content:space-between;align-items:center"><h1>My trips</h1><a class="btn" href="#/new" style="text-decoration:none">Plan a trip</a></div>
    <div class="field"><label for="tf">Show</label><select id="tf">${[["all", "All trips"], ["upcoming", "Upcoming"], ["awaiting", "Awaiting approval"], ["drafts", "Drafts"], ["past", "Past"], ["cancelled", "Cancelled"]].map(([v, n]) => `<option value="${v}" ${tripFilter === v ? "selected" : ""}>${n}</option>`).join("")}</select></div>
    <div class="card"><table><thead><tr><th>Ref</th><th>Route</th><th>Dates</th><th>Purpose</th><th>Status</th><th>Approvals</th><th class="right">Total</th></tr></thead><tbody>
    ${list.map((t) => `<tr class="clickable" data-go="${t.status === "Draft" ? `#/trip/${t.id}/edit` : `#/trips/${t.id}`}"><td>${t.id}</td><td>${esc(t.origin)} to ${esc(t.destination || "?")}</td><td>${D.nice(t.depart_date)}${t.return_date && t.return_date !== t.depart_date ? ` to ${D.nice(t.return_date)}` : ""}</td><td>${esc(t.purpose)}</td><td>${chip(t.status)}</td><td>${miniChain(t.approvers)}</td><td class="right">${gbp(t.total)}</td></tr>`).join("") || '<tr><td colspan="7" class="muted">No trips.</td></tr>'}
    </tbody></table></div>`,
    after() { $("#tf").addEventListener("change", (e) => { tripFilter = e.target.value; App.render(); }); },
  };
};

Views.trip = (id) => {
  const t = S.trips.find((x) => x.id === id);
  if (!t) return { html: "<h1>Trip not found</h1>" };
  const canCancel = ["Submitted", "Approved"].includes(t.status) && t.depart_date >= TODAY;
  return {
    html: `<p><a href="#/trips">&larr; My trips</a></p><div class="row" style="justify-content:space-between;align-items:center"><h1>${t.id}: ${esc(t.origin)} to ${esc(t.destination)} ${chip(t.status)}</h1>
      <div class="row">${t.status === "Draft" ? `<a class="btn" href="#/trip/${t.id}/edit" style="text-decoration:none">Continue booking</a>` : ""}${canCancel ? `<button class="btn danger" id="cancel">Cancel trip</button>` : ""}</div></div>
      <div class="grid2"><div class="card"><h2 style="margin-top:0">Details</h2>
      <table><tbody><tr><td class="muted">Purpose</td><td>${esc(t.purpose)}</td></tr><tr><td class="muted">Customer</td><td>${esc(custName(t.customer)) || "-"}</td></tr>
      <tr><td class="muted">Dates</td><td>${D.nice(t.depart_date)}${t.return_date ? ` to ${D.nice(t.return_date)}` : " (one way)"}</td></tr><tr><td class="muted">Cost centre</td><td>${t.cost_centre}</td></tr>
      <tr><td class="muted">Submitted</td><td>${t.submitted_at ? D.nice(t.submitted_at) : "-"}</td></tr>
      ${t.status === "Cancelled" ? `<tr><td class="muted">Cancelled because</td><td>${esc(t.cancel_reason)}</td></tr>` : ""}</tbody></table>
      <h2>Bookings</h2><table class="sumtable"><tbody>${legRows(t)}</tbody></table></div>
      <div class="card"><h2 style="margin-top:0">Approvals</h2>${chainHtml(t.approvers)}
      ${t.flags.length ? `<h2>Policy exceptions</h2>${t.flags.map((f) => `<div class="flag">${esc(f)}</div>`).join("")}<p><span class="muted">Justification:</span> ${esc(t.justification)}</p>` : `<div class="passed" style="margin-top:12px">Within policy</div>`}</div></div>`,
    after() {
      $("#cancel")?.addEventListener("click", async () => {
        const r = await dialog({ title: `Cancel ${t.id}?`, body: `<p>${esc(t.origin)} to ${esc(t.destination)} on ${D.nice(t.depart_date)}. Any tickets will be refunded where the fare allows.</p>`, ok: "Cancel trip", cancel: "Keep trip", danger: true, reason: "Reason for cancelling" });
        if (!r.ok) return;
        t.status = "Cancelled"; t.cancel_reason = r.reason;
        for (const a of t.approvers) if (a.status !== "approved") a.status = "cancelled";
        persist(); ev("trip_cancelled", { id: t.id, reason: r.reason });
        toast(`Trip ${t.id} cancelled`);
        App.render();
      });
    },
  };
};

Views.hotels = (q) => {
  const city = q.get("city") || "Glasgow";
  const withHotels = C.cities.filter((c) => (C.hotels[c.name] || []).length).map((c) => c.name).sort();
  return {
    html: `<h1>Hotels</h1><p class="muted">Company-rate hotels. To book one, plan a trip. Nightly cap for ${esc(city)}: £${capFor(city)}.</p>
      <div class="field"><label for="hcity">City</label><select id="hcity">${withHotels.map((c) => `<option ${c === city ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></div>
      ${hotelPickerHtml(city, { selectable: false, picked: null, nights: 0 })}`,
    after() {
      $("#hcity").addEventListener("change", (e) => { location.hash = `#/hotels?city=${encodeURIComponent(e.target.value)}`; });
      bindHotelPicker(city, () => {});
    },
  };
};
