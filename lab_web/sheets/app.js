/* Gridline: a small spreadsheet for the cua lab. All workbook data lives in the lab server state. */
const E = window.Engine;
const { NROWS, NCOLS, colName, addr, parseAddr, parseRange, rangeStr } = E;
const $ = (s, el = document) => el.querySelector(s);
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "text") el.textContent = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined && k !== false) el.append(k.nodeType ? k : document.createTextNode(k));
  return el;
};

let wb = null;
let sel = { ar: 0, ac: 0, fr: 0, fc: 0 };
let tds = [];
let trs = [];
let editing = null; // { r, c, original }
let clip = null;
let undoStack = [];
let redoStack = [];
let showFormulas = false;
let lastFill = "#e06666";
let saveChain = Promise.resolve();

// ---------- persistence ----------
function persist() {
  $("#saveState").textContent = "Saving…";
  saveChain = saveChain.then(() => Lab.save(wb)).then(() => { $("#saveState").textContent = "All changes saved"; }, () => { $("#saveState").textContent = "Offline - changes not saved"; });
  return saveChain;
}
function log(type, data = {}) { Lab.event(type, { sheet: sheet()?.name, ...data }); }
function snapshot() {
  undoStack.push(JSON.stringify({ sheets: wb.sheets, active: wb.active, nextSheet: wb.nextSheet, nextChart: wb.nextChart }));
  if (undoStack.length > 60) undoStack.shift();
  redoStack = [];
}
function restore(snap) {
  const s = JSON.parse(snap);
  Object.assign(wb, s);
}
function commit(evType, data) {
  E.recalc(wb);
  renderAll();
  persist();
  if (evType) log(evType, data);
}

// ---------- helpers ----------
const sheet = () => wb && wb.sheets.find((s) => s.id === wb.active);
const visibleSheets = () => wb.sheets.filter((s) => !s.hidden);
const cellAt = (sh, r, c) => sh.cells[addr(r, c)];
const selRange = () => ({ r1: Math.min(sel.ar, sel.fr), r2: Math.max(sel.ar, sel.fr), c1: Math.min(sel.ac, sel.fc), c2: Math.max(sel.ac, sel.fc) });
const isFormula = (v) => typeof v === "string" && v.startsWith("=");
const quoteSheet = (name) => (/^[A-Za-z_][A-Za-z0-9_.]*$/.test(name) ? name : `'${name.replace(/'/g, "''")}'`);

function fmtNumber(n, f) {
  if (typeof n !== "number") return String(n);
  if (f === "currency") {
    const s = Math.abs(n).toLocaleString("en-GB", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    return (n < 0 ? "-£" : "£") + s;
  }
  if (f === "percent") return `${(n * 100).toLocaleString("en-GB", { minimumFractionDigits: 1, maximumFractionDigits: 1 })}%`;
  if (f === "number") return n.toLocaleString("en-GB", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (Number.isInteger(n)) return String(n);
  return String(Math.round(n * 1e6) / 1e6);
}
function display(cell) {
  if (!cell) return "";
  if (showFormulas && isFormula(cell.v)) return cell.v;
  const v = cell.c !== undefined ? cell.c : cell.v;
  if (v === null || v === undefined) return "";
  if (typeof v === "boolean") return v ? "TRUE" : "FALSE";
  if (typeof v === "number") return fmtNumber(v, cell.f);
  return String(v);
}
function rawOf(cell) {
  if (!cell || cell.v === undefined || cell.v === null) return "";
  if (typeof cell.v === "number") {
    if (cell.f === "percent") return `${Math.round(cell.v * 1e8) / 1e6}%`;
    return String(cell.v);
  }
  if (typeof cell.v === "boolean") return cell.v ? "TRUE" : "FALSE";
  return cell.v;
}
function toast(msg, ms = 3500) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, ms);
}

function setRaw(sh, r, c, raw) {
  const a = addr(r, c);
  const cell = sh.cells[a] || {};
  const text = raw === null || raw === undefined ? "" : String(raw);
  if (text.trim() === "") {
    delete cell.v; delete cell.c; delete cell.err;
    if (cell.f || cell.bg || cell.b) sh.cells[a] = cell; else delete sh.cells[a];
    return;
  }
  if (text.startsWith("=")) {
    cell.v = text.replace(/^=\s*/, "=");
  } else {
    const p = E.parseInput(text);
    cell.v = p.value;
    if (p.fmt && !cell.f) cell.f = p.fmt;
  }
  sh.cells[a] = cell;
}

// ---------- grid rendering ----------
function buildGrid() {
  const grid = $("#grid");
  grid.textContent = "";
  const colgroup = h("colgroup", {}, h("col", { style: "width:46px" }));
  for (let c = 0; c < NCOLS; c++) colgroup.append(h("col", { style: `width:${c === 0 ? 190 : 104}px` }));
  grid.append(colgroup);
  grid.style.width = `${46 + 190 + 104 * (NCOLS - 1)}px`;
  const thead = h("thead");
  const hr = h("tr", {}, h("th", { class: "corner rh", text: "" }));
  for (let c = 0; c < NCOLS; c++) hr.append(h("th", { "data-col": c, text: colName(c) }));
  thead.append(hr);
  grid.append(thead);
  const tbody = h("tbody");
  tds = [];
  trs = [];
  for (let r = 0; r < NROWS; r++) {
    const tr = h("tr", {}, h("th", { class: "rh", "data-row": r, text: String(r + 1) }));
    const row = [];
    for (let c = 0; c < NCOLS; c++) {
      const td = h("td", { "data-r": r, "data-c": c });
      row.push(td);
      tr.append(td);
    }
    tds.push(row);
    trs.push(tr);
    tbody.append(tr);
  }
  grid.append(tbody);
}

function hiddenRows(sh) {
  const out = new Set();
  const f = sh.filter;
  if (!f) return out;
  const g = parseRange(f.range);
  if (!g) return out;
  for (let r = g.r1 + 1; r <= g.r2; r++) {
    for (const [col, allowed] of Object.entries(f.crit || {})) {
      const c = E.colIndex(col);
      const val = display(cellAt(sh, r, c));
      if (!allowed.includes(val)) { out.add(r); break; }
    }
  }
  return out;
}

function renderAll() {
  const sh = sheet();
  $("#docTitle").textContent = wb.title;
  document.title = `Gridline - ${wb.title}`;
  const hid = hiddenRows(sh);
  const fg = sh.filter ? parseRange(sh.filter.range) : null;
  for (let r = 0; r < NROWS; r++) {
    trs[r].classList.toggle("frozen", r < (sh.frozenRows || 0));
    trs[r].classList.toggle("hidden-row", hid.has(r));
    for (let c = 0; c < NCOLS; c++) {
      const td = tds[r][c];
      const cell = cellAt(sh, r, c);
      const txt = display(cell);
      td.textContent = txt;
      const v = cell ? (cell.c !== undefined ? cell.c : cell.v) : null;
      td.className = "";
      if (typeof v === "number" && !(showFormulas && isFormula(cell?.v))) td.classList.add("num");
      if (cell?.err) td.classList.add("err");
      if (cell?.b) td.classList.add("b");
      if (typeof v === "string" && v && c < NCOLS - 1 && !cellAt(sh, r, c + 1)?.v && !cellAt(sh, r, c + 1)?.bg) td.classList.add("spill");
      td.style.background = cell?.bg || "";
      if (fg && r === fg.r1 && c >= fg.c1 && c <= fg.c2) {
        const col = colName(c);
        const on = sh.filter.crit && sh.filter.crit[col];
        const head = txt || col;
        td.prepend(h("button", { class: `fbtn${on ? " active" : ""}`, "aria-label": `Filter ${head}`, "data-fcol": c, text: "▾" }));
      }
    }
  }
  renderSelection();
  renderTabs();
  renderCharts();
}

function renderSelection() {
  const g = selRange();
  for (const el of document.querySelectorAll(".grid td.in-sel, .grid td.active, .grid th.hl")) el.classList.remove("in-sel", "active", "hl");
  const multi = g.r1 !== g.r2 || g.c1 !== g.c2;
  for (let r = g.r1; r <= g.r2; r++) for (let c = g.c1; c <= g.c2; c++) if (multi) tds[r][c].classList.add("in-sel");
  tds[sel.fr][sel.fc].classList.add("active");
  for (let c = g.c1; c <= g.c2; c++) $(`#grid thead th[data-col="${c}"]`).classList.add("hl");
  for (let r = g.r1; r <= g.r2; r++) trs[r].firstChild.classList.add("hl");
  $("#nameBox").value = multi ? rangeStr(g) : addr(sel.fr, sel.fc);
  if (document.activeElement !== $("#formulaBar")) $("#formulaBar").value = rawOf(cellAt(sheet(), sel.fr, sel.fc));
  // status: sum / avg / count of numbers in selection
  let sum = 0, n = 0, cnt = 0;
  for (let r = g.r1; r <= g.r2; r++) for (let c = g.c1; c <= g.c2; c++) {
    const cell = cellAt(sheet(), r, c);
    const v = cell ? cell.c : undefined;
    if (v !== undefined && v !== "") cnt++;
    if (typeof v === "number") { sum += v; n++; }
  }
  $("#selInfo").textContent = multi && n ? `Sum: ${fmtNumber(Math.round(sum * 100) / 100, "number")}   Average: ${fmtNumber(Math.round((sum / n) * 100) / 100, "number")}   Count: ${cnt}` : "";
}

function scrollToCell(r, c) {
  const wrap = $("#gridWrap");
  const td = tds[r][c];
  const top = td.offsetTop, left = td.offsetLeft;
  const headH = 24 + ((sheet().frozenRows || 0) ? 23 : 0), rowHW = 46;
  if (top - headH < wrap.scrollTop) wrap.scrollTop = top - headH;
  else if (top + td.offsetHeight > wrap.scrollTop + wrap.clientHeight) wrap.scrollTop = top + td.offsetHeight - wrap.clientHeight + 2;
  if (left - rowHW < wrap.scrollLeft) wrap.scrollLeft = left - rowHW;
  else if (left + td.offsetWidth > wrap.scrollLeft + wrap.clientWidth) wrap.scrollLeft = left + td.offsetWidth - wrap.clientWidth + 2;
}

function select(r, c, extend = false) {
  r = Math.max(0, Math.min(NROWS - 1, r));
  c = Math.max(0, Math.min(NCOLS - 1, c));
  if (extend) { sel.fr = r; sel.fc = c; } else sel = { ar: r, ac: c, fr: r, fc: c };
  renderSelection();
  scrollToCell(r, c);
}

// ---------- tabs ----------
function renderTabs() {
  const tabs = $("#tabs");
  tabs.textContent = "";
  for (const sh of visibleSheets()) {
    const b = h("button", { class: "tab", role: "tab", "aria-selected": sh.id === wb.active ? "true" : "false", "data-id": sh.id, text: sh.name });
    b.addEventListener("click", () => activateSheet(sh.id));
    b.addEventListener("dblclick", () => startRenameTab(sh, b));
    b.addEventListener("contextmenu", (e) => { e.preventDefault(); activateSheet(sh.id); openMenu(tabMenu(sh), e.clientX, e.clientY - 150); });
    tabs.append(b);
  }
}
function activateSheet(id) {
  if (editing) commitEdit();
  wb.active = id;
  sel = { ar: 0, ac: 0, fr: 0, fc: 0 };
  renderAll();
  $("#gridWrap").scrollTo(0, 0);
  persist();
}
function startRenameTab(sh, btn) {
  const inp = h("input", { type: "text", value: sh.name, "aria-label": "Sheet name" });
  btn.textContent = "";
  btn.append(inp);
  inp.focus();
  inp.select();
  let done = false;
  const finish = (ok) => {
    if (done) return;
    done = true;
    const name = inp.value.trim();
    if (ok && name && name !== sh.name) renameSheet(sh, name);
    else renderTabs();
  };
  inp.addEventListener("keydown", (e) => { e.stopPropagation(); if (e.key === "Enter") finish(true); if (e.key === "Escape") finish(false); });
  inp.addEventListener("blur", () => finish(true));
  inp.addEventListener("click", (e) => e.stopPropagation());
}
function renameSheet(sh, name) {
  if (wb.sheets.some((s) => s !== sh && s.name.toLowerCase() === name.toLowerCase())) { toast(`A sheet called "${name}" already exists`); renderTabs(); return; }
  snapshot();
  const old = sh.name;
  for (const s of wb.sheets) {
    for (const cell of Object.values(s.cells)) {
      if (!isFormula(cell.v)) continue;
      cell.v = renameRefs(cell.v, old, name);
    }
    for (const ch of s.charts || []) ch.range = renameRefs(`=${ch.range}`, old, name).slice(1);
  }
  sh.name = name;
  commit("sheet_rename", { from: old, to: name });
}
function renameRefs(formula, oldName, newName) {
  const src = formula.slice(1);
  let toks;
  try { toks = E.tokenize(src); } catch { return formula; }
  let out = "", last = 0;
  for (const tk of toks) {
    if (tk.t !== "ref" || !tk.v.sheet || tk.v.sheet.toLowerCase() !== oldName.toLowerCase()) continue;
    const t = src.slice(tk.s, tk.e);
    const bang = t.lastIndexOf("!");
    out += src.slice(last, tk.s) + quoteSheet(newName) + t.slice(bang);
    last = tk.e;
  }
  return `=${out}${src.slice(last)}`;
}
function addSheet(name) {
  snapshot();
  let n = wb.nextSheet || wb.sheets.length + 1;
  let nm = name;
  if (!nm) { do { nm = `Sheet${n}`; n++; } while (wb.sheets.some((s) => s.name === nm)); }
  const sh = { id: `s${wb.nextSheet}`, name: nm, cells: {}, frozenRows: 0, filter: null, charts: [], hidden: false };
  wb.nextSheet = (wb.nextSheet || 0) + 1;
  wb.sheets.push(sh);
  wb.active = sh.id;
  sel = { ar: 0, ac: 0, fr: 0, fc: 0 };
  commit("sheet_add", { name: nm });
}
function tabMenu(sh) {
  return [
    { label: "Rename…", run: () => { const b = $(`.tab[data-id="${sh.id}"]`); startRenameTab(sh, b); } },
    { label: "Duplicate", run: () => {
      snapshot();
      const copy = JSON.parse(JSON.stringify(sh));
      copy.id = `s${wb.nextSheet++}`;
      let nm = `Copy of ${sh.name}`;
      while (wb.sheets.some((s) => s.name === nm)) nm += " (2)";
      copy.name = nm;
      copy.charts = (copy.charts || []).map((c) => ({ ...c, id: `ch${wb.nextChart++}` }));
      wb.sheets.splice(wb.sheets.indexOf(sh) + 1, 0, copy);
      wb.active = copy.id;
      commit("sheet_duplicate", { from: sh.name, name: nm });
    } },
    { label: "Delete", disabled: visibleSheets().length <= 1, run: () => confirmBox(`Delete the sheet "${sh.name}"? Formulas that point at it will show #REF!.`, "Delete", () => {
      snapshot();
      const old = sh.name;
      wb.sheets = wb.sheets.filter((s) => s !== sh);
      for (const s of wb.sheets) for (const cell of Object.values(s.cells)) if (isFormula(cell.v)) {
        cell.v = E.rewrite(cell.v, (ref) => (ref.sheet && ref.sheet.toLowerCase() === old.toLowerCase() ? null : undefined));
      }
      wb.active = visibleSheets()[0].id;
      commit("sheet_delete", { name: old });
    }) },
    { sep: true },
    { label: "Move left", run: () => moveSheet(sh, -1) },
    { label: "Move right", run: () => moveSheet(sh, 1) },
  ];
}
function moveSheet(sh, d) {
  const vis = visibleSheets();
  const i = vis.indexOf(sh), j = i + d;
  if (j < 0 || j >= vis.length) return;
  snapshot();
  const other = vis[j];
  const a = wb.sheets.indexOf(sh), b = wb.sheets.indexOf(other);
  wb.sheets[a] = other; wb.sheets[b] = sh;
  commit("sheet_move", { name: sh.name });
}

// ---------- editing ----------
function startEdit(initial = null) {
  const sh = sheet();
  const r = sel.fr, c = sel.fc;
  const td = tds[r][c];
  const ed = $("#cellEditor");
  const cell = cellAt(sh, r, c);
  editing = { r, c, original: rawOf(cell) };
  ed.hidden = false;
  ed.style.left = `${td.offsetLeft}px`;
  ed.style.top = `${td.offsetTop}px`;
  ed.style.minWidth = `${td.offsetWidth}px`;
  ed.style.height = `${td.offsetHeight + 1}px`;
  ed.value = initial !== null ? initial : editing.original;
  ed.focus();
  const n = ed.value.length;
  ed.setSelectionRange(n, n);
  $("#formulaBar").value = ed.value;
}
function commitEdit(move = null) {
  if (!editing) return;
  const ed = $("#cellEditor");
  const val = ed.value;
  const { r, c, original } = editing;
  editing = null;
  ed.hidden = true;
  if (val !== original) {
    snapshot();
    setRaw(sheet(), r, c, val);
    commit("edit", { cell: addr(r, c), raw: val });
  }
  if (move === "down") select(r + 1, c);
  else if (move === "right") select(r, c + 1);
  else if (move === "left") select(r, c - 1);
  else if (move === "up") select(r - 1, c);
  else renderSelection();
  $("#gridWrap").focus({ preventScroll: true });
}
function cancelEdit() {
  if (!editing) return;
  editing = null;
  $("#cellEditor").hidden = true;
  renderSelection();
  $("#gridWrap").focus({ preventScroll: true });
}

function clearSelection() {
  const g = selRange(), sh = sheet();
  let any = false;
  for (let r = g.r1; r <= g.r2; r++) for (let c = g.c1; c <= g.c2; c++) if (cellAt(sh, r, c)?.v !== undefined) any = true;
  if (!any) return;
  snapshot();
  for (let r = g.r1; r <= g.r2; r++) for (let c = g.c1; c <= g.c2; c++) setRaw(sh, r, c, "");
  commit("clear", { range: rangeStr(g) });
}

// ---------- clipboard ----------
function copySel(cut = false) {
  const g = selRange(), sh = sheet();
  const rows = [];
  const text = [];
  for (let r = g.r1; r <= g.r2; r++) {
    const row = [], trow = [];
    for (let c = g.c1; c <= g.c2; c++) {
      const cell = cellAt(sh, r, c);
      row.push(cell ? JSON.parse(JSON.stringify(cell)) : null);
      trow.push(display(cell));
    }
    rows.push(row);
    text.push(trow.join("\t"));
  }
  clip = { rows, r: g.r1, c: g.c1, sheet: sh.id, cut, text: text.join("\n"), range: rangeStr(g) };
  try { navigator.clipboard?.writeText(clip.text).catch(() => {}); } catch { /* clipboard may be unavailable */ }
  toast(`${cut ? "Cut" : "Copied"} ${rangeStr(g)}`);
  log(cut ? "cut" : "copy", { range: rangeStr(g) });
}
function pasteInternal(valuesOnly = false) {
  if (!clip) { toast("Nothing to paste: copy some cells first"); return; }
  const sh = sheet();
  const r0 = sel.fr === sel.ar && sel.fc === sel.ac ? sel.fr : selRange().r1;
  const c0 = sel.fr === sel.ar && sel.fc === sel.ac ? sel.fc : selRange().c1;
  snapshot();
  const src = wb.sheets.find((s) => s.id === clip.sheet);
  if (clip.cut && src) {
    clip.rows.forEach((row, i) => row.forEach((_, j) => { delete src.cells[addr(clip.r + i, clip.c + j)]; }));
  }
  clip.rows.forEach((row, i) => row.forEach((cell, j) => {
    const r = r0 + i, c = c0 + j;
    if (r >= NROWS || c >= NCOLS) return;
    const a = addr(r, c);
    if (!cell) { delete sh.cells[a]; return; }
    const copy = JSON.parse(JSON.stringify(cell));
    if (valuesOnly) {
      if (isFormula(copy.v)) copy.v = copy.err ? copy.c : copy.c;
    } else if (isFormula(copy.v) && !clip.cut) {
      copy.v = E.shiftFormula(copy.v, r - (clip.r + i), c - (clip.c + j));
    }
    sh.cells[a] = copy;
  }));
  const dest = rangeStr({ r1: r0, c1: c0, r2: Math.min(NROWS - 1, r0 + clip.rows.length - 1), c2: Math.min(NCOLS - 1, c0 + clip.rows[0].length - 1) });
  const nr = clip.rows.length, nc = clip.rows[0].length;
  if (clip.cut) clip = null;
  sel = { ar: r0, ac: c0, fr: Math.min(NROWS - 1, r0 + nr - 1), fc: Math.min(NCOLS - 1, c0 + nc - 1) };
  commit("paste", { range: dest, valuesOnly });
}
function pasteText(text) {
  const rows = text.replace(/\r/g, "").replace(/\n$/, "").split("\n").map((l) => l.split("\t"));
  const sh = sheet();
  snapshot();
  rows.forEach((row, i) => row.forEach((v, j) => {
    const r = sel.fr + i, c = sel.fc + j;
    if (r < NROWS && c < NCOLS) setRaw(sh, r, c, v);
  }));
  commit("paste", { range: rangeStr({ r1: sel.fr, c1: sel.fc, r2: Math.min(NROWS - 1, sel.fr + rows.length - 1), c2: Math.min(NCOLS - 1, sel.fc + rows[0].length - 1) }), external: true });
}

// ---------- formatting ----------
function applyToSel(fn, evType, data) {
  const g = selRange(), sh = sheet();
  snapshot();
  for (let r = g.r1; r <= g.r2; r++) for (let c = g.c1; c <= g.c2; c++) {
    const a = addr(r, c);
    const cell = sh.cells[a] || {};
    fn(cell);
    if (Object.keys(cell).length) sh.cells[a] = cell; else delete sh.cells[a];
  }
  commit(evType, { range: rangeStr(g), ...data });
}
const setFormat = (f) => applyToSel((cell) => { if (f) cell.f = f; else delete cell.f; }, "format", { format: f || "auto" });
const setFill = (color) => applyToSel((cell) => { if (color) cell.bg = color; else delete cell.bg; }, "fill", { color: color || null });
function toggleBold() {
  const cur = cellAt(sheet(), sel.fr, sel.fc);
  const on = !cur?.b;
  applyToSel((cell) => { if (on) cell.b = true; else delete cell.b; }, "bold", { on });
}
const clearFormatting = () => applyToSel((cell) => { delete cell.f; delete cell.bg; delete cell.b; }, "format", { format: "clear" });

// ---------- structure ----------
function shiftCells(sh, axis, at, n) {
  const moved = {};
  for (const [a, cell] of Object.entries(sh.cells)) {
    const p = parseAddr(a);
    if (!p) continue;
    let { r, c } = p;
    const k = axis === "r" ? r : c;
    if (n < 0 && k >= at && k < at - n) continue; // deleted
    if (k >= at) { if (axis === "r") r += n; else c += n; }
    if (r < 0 || c < 0 || r >= NROWS || c >= NCOLS) continue;
    moved[addr(r, c)] = cell;
  }
  sh.cells = moved;
}
function adjustRangeStr(range, target, host, axis, at, n) {
  const m = /^(?:'([^']+)'|([A-Za-z_][\w.]*))!(.*)$/.exec(range);
  const refSheet = m ? wb.sheets.find((s) => s.name.toLowerCase() === (m[1] || m[2]).toLowerCase()) : host;
  if (refSheet !== target) return range;
  const res = E.rewrite(`=${range}`, (ref) => E.adjustRef(ref, axis, at, n));
  return res.includes("#REF!") ? null : res.slice(1);
}
function structural(axis, at, n, evType) {
  const sh = sheet();
  snapshot();
  E.adjustForStructure(wb, sh, axis, at, n);
  for (const s of wb.sheets) {
    s.charts = (s.charts || []).filter((ch) => {
      const nr = adjustRangeStr(ch.range, sh, s, axis, at, n);
      if (nr === null) return false;
      ch.range = nr;
      return true;
    });
  }
  if (sh.filter) {
    const nr = adjustRangeStr(sh.filter.range, sh, sh, axis, at, n);
    if (nr === null) sh.filter = null; else sh.filter.range = nr;
    if (sh.filter && axis === "c") {
      const crit = {};
      for (const [col, vals] of Object.entries(sh.filter.crit || {})) {
        const ci = E.colIndex(col);
        if (n < 0 && ci >= at && ci < at - n) continue;
        crit[colName(ci >= at ? ci + n : ci)] = vals;
      }
      sh.filter.crit = crit;
    }
  }
  shiftCells(sh, axis, at, n);
  const label = axis === "r" ? `row ${at + 1}` : `column ${colName(at)}`;
  commit(evType, { at: axis === "r" ? at + 1 : colName(at), count: Math.abs(n), label });
}
const insertRows = (below) => { const g = selRange(); structural("r", below ? g.r2 + 1 : g.r1, g.r2 - g.r1 + 1, "insert_row"); if (!below) select(g.r1 + (g.r2 - g.r1 + 1), sel.fc); };
const deleteRows = () => { const g = selRange(); structural("r", g.r1, -(g.r2 - g.r1 + 1), "delete_row"); select(g.r1, sel.fc); };
const insertCols = (right) => { const g = selRange(); structural("c", right ? g.c2 + 1 : g.c1, g.c2 - g.c1 + 1, "insert_col"); };
const deleteCols = () => { const g = selRange(); structural("c", g.c1, -(g.c2 - g.c1 + 1), "delete_col"); select(sel.fr, g.c1); };

// ---------- sort ----------
function currentRegion(r, c) {
  const sh = sheet();
  const has = (rr, cc) => rr >= 0 && cc >= 0 && rr < NROWS && cc < NCOLS && cellAt(sh, rr, cc)?.v !== undefined && cellAt(sh, rr, cc)?.v !== "";
  let g = { r1: r, r2: r, c1: c, c2: c };
  let grew = true;
  while (grew) {
    grew = false;
    const tryRow = (rr) => { for (let cc = g.c1 - 1; cc <= g.c2 + 1; cc++) if (has(rr, cc)) return true; return false; };
    const tryCol = (cc) => { for (let rr = g.r1 - 1; rr <= g.r2 + 1; rr++) if (has(rr, cc)) return true; return false; };
    if (g.r1 > 0 && tryRow(g.r1 - 1)) { g.r1--; grew = true; }
    if (g.r2 < NROWS - 1 && tryRow(g.r2 + 1)) { g.r2++; grew = true; }
    if (g.c1 > 0 && tryCol(g.c1 - 1)) { g.c1--; grew = true; }
    if (g.c2 < NCOLS - 1 && tryCol(g.c2 + 1)) { g.c2++; grew = true; }
  }
  return g;
}
function sortRange(g, col, desc, hasHeader) {
  const sh = sheet();
  const start = hasHeader ? g.r1 + 1 : g.r1;
  if (start > g.r2) return;
  snapshot();
  const rows = [];
  for (let r = start; r <= g.r2; r++) {
    const cells = [];
    for (let c = g.c1; c <= g.c2; c++) cells.push(cellAt(sh, r, c) || null);
    const k = cellAt(sh, r, col);
    rows.push({ r, cells, key: k ? (k.c !== undefined ? k.c : k.v) : "" });
  }
  const rank = (v) => (typeof v === "number" ? 0 : v === "" || v === null || v === undefined ? 2 : 1);
  rows.sort((a, b) => {
    const ra = rank(a.key), rb = rank(b.key);
    if (ra !== rb) return ra - rb; // empties last regardless of direction
    if (ra === 2) return a.r - b.r;
    let d = ra === 0 ? a.key - b.key : String(a.key).localeCompare(String(b.key), "en", { sensitivity: "base", numeric: true });
    if (desc) d = -d;
    return d || a.r - b.r;
  });
  rows.forEach((row, i) => {
    const dest = start + i;
    row.cells.forEach((cell, j) => {
      const a = addr(dest, g.c1 + j);
      if (!cell) { delete sh.cells[a]; return; }
      const copy = { ...cell };
      if (isFormula(copy.v)) copy.v = E.shiftFormula(copy.v, dest - row.r, 0);
      sh.cells[a] = copy;
    });
  });
  commit("sort", { range: rangeStr(g), by: colName(col), order: desc ? "desc" : "asc", header: hasHeader });
  toast(`Sorted ${rangeStr({ r1: start, r2: g.r2, c1: g.c1, c2: g.c2 })} by column ${colName(col)} (${desc ? "Z → A" : "A → Z"})`);
}
function quickSort(desc) {
  let g = selRange();
  let header = false;
  if (g.r1 === g.r2 && g.c1 === g.c2) {
    g = currentRegion(sel.fr, sel.fc);
    const first = cellAt(sheet(), g.r1, g.c1);
    header = !!first?.b;
  }
  if (g.r1 === g.r2) { toast("Select the rows you want to sort first"); return; }
  sortRange(g, sel.fc, desc, header);
}
function sortDialog() {
  let g = selRange();
  if (g.r1 === g.r2 && g.c1 === g.c2) g = currentRegion(sel.fr, sel.fc);
  const rangeIn = h("input", { type: "text", id: "sortRange", value: rangeStr(g) });
  const header = h("input", { type: "checkbox", id: "sortHeader" });
  if (cellAt(sheet(), g.r1, g.c1)?.b) header.checked = true;
  const colSel = h("select", { id: "sortCol" });
  const asc = h("input", { type: "radio", name: "ord", id: "ordAsc", checked: true });
  const desc = h("input", { type: "radio", name: "ord", id: "ordDesc" });
  const go = h("button", { class: "btn primary", text: "Sort" });
  const fillCols = () => {
    const gg = parseRange(rangeIn.value);
    colSel.textContent = "";
    go.disabled = !gg || gg.r1 === gg.r2;
    if (!gg) return;
    for (let c = gg.c1; c <= gg.c2; c++) {
      const head = header.checked ? display(cellAt(sheet(), gg.r1, c)) : "";
      colSel.append(h("option", { value: c, text: head ? `Column ${colName(c)} - ${head}` : `Column ${colName(c)}` }));
    }
    if (sel.fc >= gg.c1 && sel.fc <= gg.c2) colSel.value = String(sel.fc);
  };
  rangeIn.addEventListener("input", fillCols);
  header.addEventListener("change", fillCols);
  fillCols();
  const m = modal("Sort range", [
    h("label", { for: "sortRange", text: "Range" }), rangeIn,
    h("label", { class: "inline" }, header, "Data has header row"),
    h("label", { for: "sortCol", text: "Sort by" }), colSel,
    h("fieldset", {}, h("legend", { text: "Order" }), h("label", { class: "inline" }, asc, "A → Z (smallest first)"), h("label", { class: "inline" }, desc, "Z → A (largest first)")),
  ], [h("button", { class: "btn", text: "Cancel", onclick: () => m.close() }), go]);
  go.addEventListener("click", () => {
    const gg = parseRange(rangeIn.value);
    if (!gg) return;
    m.close();
    sortRange(gg, Number(colSel.value), desc.checked, header.checked);
  });
}

// ---------- filter ----------
function toggleFilter() {
  const sh = sheet();
  if (sh.filter) {
    snapshot();
    sh.filter = null;
    commit("filter", { action: "remove" });
    toast("Filter removed");
    return;
  }
  let g = selRange();
  if (g.r1 === g.r2) g = currentRegion(sel.fr, sel.fc);
  snapshot();
  sh.filter = { range: rangeStr(g), crit: {} };
  commit("filter", { action: "create", range: rangeStr(g) });
  toast(`Filter created on ${rangeStr(g)}`);
}
function openFilterPop(c, x, y) {
  const sh = sheet();
  const g = parseRange(sh.filter.range);
  const col = colName(c);
  const values = [];
  for (let r = g.r1 + 1; r <= g.r2; r++) { const d = display(cellAt(sh, r, c)); if (!values.includes(d)) values.push(d); }
  values.sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
  const allowed = sh.filter.crit[col];
  const pop = $("#filterPop");
  pop.textContent = "";
  const boxes = values.map((v) => {
    const cb = h("input", { type: "checkbox", value: v });
    cb.checked = !allowed || allowed.includes(v);
    return h("label", {}, cb, ` ${v === "" ? "(Blanks)" : v}`);
  });
  pop.append(
    h("strong", { text: `Filter by ${display(cellAt(sh, g.r1, c)) || col}` }),
    h("div", {}, h("button", { class: "btn", text: "Select all", onclick: () => boxes.forEach((l) => { l.firstChild.checked = true; }) }), " ",
      h("button", { class: "btn", text: "Clear", onclick: () => boxes.forEach((l) => { l.firstChild.checked = false; }) })),
    h("div", { class: "vals" }, boxes),
    h("div", { class: "btns" },
      h("button", { class: "btn", text: "Cancel", onclick: () => { pop.hidden = true; } }),
      h("button", { class: "btn primary", text: "OK", onclick: () => {
        const chosen = boxes.filter((l) => l.firstChild.checked).map((l) => l.firstChild.value);
        snapshot();
        if (chosen.length === values.length) delete sh.filter.crit[col]; else sh.filter.crit[col] = chosen;
        pop.hidden = true;
        commit("filter", { action: "set", column: col, values: chosen.length === values.length ? "all" : chosen });
      } })),
  );
  pop.hidden = false;
  pop.style.left = `${Math.min(x, innerWidth - 260)}px`;
  pop.style.top = `${Math.min(y, innerHeight - 360)}px`;
}

// ---------- find & replace ----------
function findDialog() {
  const find = h("input", { type: "text", id: "frFind", "aria-label": "Find" });
  const repl = h("input", { type: "text", id: "frRepl", "aria-label": "Replace with" });
  const mcase = h("input", { type: "checkbox", id: "frCase" });
  const whole = h("input", { type: "checkbox", id: "frWhole" });
  const all = h("input", { type: "checkbox", id: "frAll" });
  const status = h("div", { class: "status", role: "status" });
  const nextB = h("button", { class: "btn", text: "Find next", disabled: true });
  const oneB = h("button", { class: "btn", text: "Replace", disabled: true });
  const allB = h("button", { class: "btn primary", text: "Replace all", disabled: true });
  const update = () => { const ok = find.value.length > 0; nextB.disabled = !ok; oneB.disabled = !ok; allB.disabled = !ok; };
  find.addEventListener("input", update);
  const sheetsToSearch = () => (all.checked ? wb.sheets.filter((s) => !s.hidden) : [sheet()]);
  const matches = (cell) => {
    if (!cell || cell.v === undefined || isFormula(cell.v)) return false;
    const s = String(rawOf(cell)), q = find.value;
    if (whole.checked) return mcase.checked ? s === q : s.toLowerCase() === q.toLowerCase();
    return mcase.checked ? s.includes(q) : s.toLowerCase().includes(q.toLowerCase());
  };
  const replaceIn = (cell) => {
    const s = String(rawOf(cell));
    let out;
    if (whole.checked) out = repl.value;
    else {
      const re = new RegExp(find.value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), mcase.checked ? "g" : "gi");
      out = s.replace(re, () => repl.value);
    }
    const p = E.parseInput(out);
    cell.v = p.value;
  };
  const allHits = () => {
    const hits = [];
    for (const sh of sheetsToSearch()) {
      const keys = Object.keys(sh.cells).map((a) => ({ a, p: parseAddr(a) })).filter((x) => x.p).sort((x, y) => x.p.r - y.p.r || x.p.c - y.p.c);
      for (const { a, p } of keys) if (matches(sh.cells[a])) hits.push({ sh, a, p });
    }
    return hits;
  };
  nextB.addEventListener("click", () => {
    const hits = allHits();
    if (!hits.length) { status.textContent = "No matches found"; return; }
    const cur = sheet();
    let idx = hits.findIndex((x) => x.sh === cur && (x.p.r > sel.fr || (x.p.r === sel.fr && x.p.c > sel.fc)));
    if (idx < 0) idx = 0;
    const hit = hits[idx];
    if (hit.sh !== cur) { wb.active = hit.sh.id; renderAll(); }
    select(hit.p.r, hit.p.c);
    status.textContent = `Match ${idx + 1} of ${hits.length} (${hit.sh.name}!${hit.a})`;
  });
  oneB.addEventListener("click", () => {
    const cell = cellAt(sheet(), sel.fr, sel.fc);
    if (!matches(cell)) { nextB.click(); return; }
    snapshot();
    replaceIn(cell);
    commit("replace", { cell: addr(sel.fr, sel.fc), find: find.value, replace: repl.value });
    status.textContent = "Replaced 1 cell";
    nextB.click();
  });
  allB.addEventListener("click", () => {
    const hits = allHits();
    if (!hits.length) { status.textContent = "No matches found"; return; }
    snapshot();
    for (const x of hits) replaceIn(x.sh.cells[x.a]);
    commit("replace_all", { find: find.value, replace: repl.value, count: hits.length, allSheets: all.checked });
    status.textContent = `Replaced ${hits.length} cell${hits.length === 1 ? "" : "s"}`;
  });
  const m = modal("Find and replace", [
    h("label", { for: "frFind", text: "Find" }), find,
    h("label", { for: "frRepl", text: "Replace with" }), repl,
    h("label", { class: "inline" }, mcase, "Match case"),
    h("label", { class: "inline" }, whole, "Match entire cell contents"),
    h("label", { class: "inline" }, all, "Search all sheets"),
    status,
  ], [nextB, oneB, allB, h("button", { class: "btn", text: "Done", onclick: () => m.close() })]);
  find.focus();
}

// ---------- charts ----------
const PALETTE = ["#4fc3a1", "#f2b950", "#7aa2f7", "#e0707a", "#b892e8", "#6cc5e0"];
function resolveRange(range, host) {
  const m = /^(?:'([^']+)'|([A-Za-z_][\w.]*))!(.*)$/.exec(range.trim());
  const sh = m ? wb.sheets.find((s) => s.name.toLowerCase() === (m[1] || m[2]).toLowerCase()) : host;
  const g = parseRange(m ? m[3] : range);
  return sh && g ? { sh, g } : null;
}
function chartData(ch, host) {
  const res = resolveRange(ch.range, host);
  if (!res) return null;
  const { sh, g } = res;
  const val = (r, c) => { const cell = cellAt(sh, r, c); return cell ? cell.c : ""; };
  const isText = (v) => typeof v !== "number";
  let firstColText = g.c2 > g.c1;
  for (let r = g.r1; r <= g.r2 && firstColText; r++) if (!isText(val(r, g.c1))) firstColText = false;
  const dc1 = firstColText ? g.c1 + 1 : g.c1;
  let firstRowText = g.r2 > g.r1;
  let anyText = false;
  for (let c = dc1; c <= g.c2 && firstRowText; c++) { const v = val(g.r1, c); if (!isText(v)) firstRowText = false; if (v !== "") anyText = true; }
  firstRowText = firstRowText && anyText;
  const labels = [];
  for (let c = dc1; c <= g.c2; c++) {
    if (firstRowText) labels.push(String(val(g.r1, c)));
    else { const top = val(0, c); labels.push(typeof top === "string" && top && g.r1 > 0 ? top : colName(c)); }
  }
  const series = [];
  for (let r = firstRowText ? g.r1 + 1 : g.r1; r <= g.r2; r++) {
    const vals = [];
    for (let c = dc1; c <= g.c2; c++) { const v = val(r, c); vals.push(typeof v === "number" ? v : 0); }
    series.push({ name: firstColText ? String(val(r, g.c1)) : `Row ${r + 1}`, vals });
  }
  return { labels, series };
}
function niceMax(v) {
  if (v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
function drawChart(canvas, ch, host) {
  const dpr = window.devicePixelRatio || 1;
  const W = ch.w, H = ch.h - 30;
  canvas.width = W * dpr; canvas.height = H * dpr;
  canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.fillStyle = "#161c19"; ctx.fillRect(0, 0, W, H);
  const data = chartData(ch, host);
  ctx.font = "12px Segoe UI";
  if (!data || !data.series.length) { ctx.fillStyle = "#e08080"; ctx.fillText("No data in range", 20, 30); return; }
  ctx.fillStyle = "#cfe0d6"; ctx.font = "600 13px Segoe UI";
  ctx.fillText(ch.title || "", 14, 18);
  const L = 62, R = 14, T = 34, B = data.series.length > 1 ? 56 : 40;
  const pw = W - L - R, ph = H - T - B;
  const all = data.series.flatMap((s) => s.vals);
  const mx = niceMax(Math.max(0, ...all)), mn = Math.min(0, ...all) < 0 ? -niceMax(-Math.min(...all)) : 0;
  const y = (v) => T + ph - ((v - mn) / (mx - mn)) * ph;
  ctx.font = "11px Segoe UI"; ctx.strokeStyle = "#2c3832"; ctx.fillStyle = "#8fa198"; ctx.textAlign = "right";
  for (let i = 0; i <= 5; i++) {
    const v = mn + ((mx - mn) * i) / 5;
    const yy = Math.round(y(v)) + 0.5;
    ctx.beginPath(); ctx.moveTo(L, yy); ctx.lineTo(L + pw, yy); ctx.stroke();
    ctx.fillText(Math.abs(v) >= 1000 ? `${Math.round(v / 100) / 10}k` : String(Math.round(v * 10) / 10), L - 6, yy + 4);
  }
  const n = data.labels.length;
  const slot = pw / n;
  ctx.textAlign = "center";
  data.labels.forEach((lb, i) => { ctx.fillStyle = "#8fa198"; ctx.fillText(lb.length > 12 ? `${lb.slice(0, 11)}…` : lb, L + slot * i + slot / 2, T + ph + 16); });
  if (ch.type === "line") {
    data.series.forEach((s, si) => {
      ctx.strokeStyle = PALETTE[si % PALETTE.length]; ctx.lineWidth = 2.2; ctx.beginPath();
      s.vals.forEach((v, i) => { const xx = L + slot * i + slot / 2; if (i) ctx.lineTo(xx, y(v)); else ctx.moveTo(xx, y(v)); });
      ctx.stroke();
      ctx.fillStyle = PALETTE[si % PALETTE.length];
      s.vals.forEach((v, i) => { ctx.beginPath(); ctx.arc(L + slot * i + slot / 2, y(v), 3, 0, 7); ctx.fill(); });
    });
  } else {
    const bw = (slot * 0.7) / data.series.length;
    data.series.forEach((s, si) => {
      ctx.fillStyle = PALETTE[si % PALETTE.length];
      s.vals.forEach((v, i) => {
        const xx = L + slot * i + slot * 0.15 + bw * si;
        const y0 = y(0), y1 = y(v);
        ctx.fillRect(xx, Math.min(y0, y1), bw - 1, Math.abs(y1 - y0));
      });
    });
  }
  ctx.strokeStyle = "#55665d"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(L, T); ctx.lineTo(L, T + ph); ctx.lineTo(L + pw, T + ph); ctx.stroke();
  if (data.series.length > 1) {
    let lx = L;
    ctx.textAlign = "left";
    data.series.forEach((s, si) => {
      ctx.fillStyle = PALETTE[si % PALETTE.length]; ctx.fillRect(lx, H - 18, 10, 10);
      ctx.fillStyle = "#cfe0d6"; ctx.fillText(s.name, lx + 14, H - 9);
      lx += ctx.measureText(s.name).width + 34;
    });
  }
}
function renderCharts() {
  const layer = $("#chartLayer");
  layer.textContent = "";
  const sh = sheet();
  for (const ch of sh.charts || []) {
    const canvas = h("canvas");
    const box = h("div", { class: "chart", style: `left:${ch.x}px;top:${ch.y}px;width:${ch.w}px;height:${ch.h}px`, "data-id": ch.id },
      h("header", {}, h("span", { text: " " }), h("button", { "aria-label": "Remove chart", title: "Remove chart", text: "×", onclick: () => removeChart(ch.id) })),
      canvas);
    layer.append(box);
    drawChart(canvas, ch, sh);
    const head = box.querySelector("header");
    head.addEventListener("mousedown", (e) => {
      if (e.target.tagName === "BUTTON") return;
      e.preventDefault();
      const sx = e.clientX, sy = e.clientY, ox = ch.x, oy = ch.y;
      const mv = (ev) => { ch.x = Math.max(0, ox + ev.clientX - sx); ch.y = Math.max(0, oy + ev.clientY - sy); box.style.left = `${ch.x}px`; box.style.top = `${ch.y}px`; };
      const up = () => { removeEventListener("mousemove", mv); removeEventListener("mouseup", up); persist(); };
      addEventListener("mousemove", mv);
      addEventListener("mouseup", up);
    });
  }
}
function removeChart(id) {
  snapshot();
  const sh = sheet();
  sh.charts = sh.charts.filter((c) => c.id !== id);
  commit("chart_remove", { id });
}
function chartDialog() {
  const g = selRange();
  const rangeIn = h("input", { type: "text", id: "chRange", value: g.r1 === g.r2 && g.c1 === g.c2 ? "" : rangeStr(g) });
  const typeSel = h("select", { id: "chType" }, h("option", { value: "column", text: "Column chart" }), h("option", { value: "line", text: "Line chart" }));
  const title = h("input", { type: "text", id: "chTitle" });
  const status = h("div", { class: "status", role: "status" });
  const ok = h("button", { class: "btn primary", text: "Insert" });
  const validate = () => {
    const res = rangeIn.value.trim() ? resolveRange(rangeIn.value, sheet()) : null;
    let nums = 0;
    if (res) for (let r = res.g.r1; r <= res.g.r2; r++) for (let c = res.g.c1; c <= res.g.c2; c++) if (typeof cellAt(res.sh, r, c)?.c === "number") nums++;
    ok.disabled = !res || nums === 0;
    status.textContent = !rangeIn.value.trim() ? "Enter a data range, e.g. B2:M2" : !res ? "That is not a valid range" : nums === 0 ? "The range has no numbers" : `${nums} numbers will be plotted`;
  };
  rangeIn.addEventListener("input", validate);
  validate();
  const m = modal("Insert chart", [
    h("label", { for: "chRange", text: "Data range" }), rangeIn,
    h("label", { for: "chType", text: "Chart type" }), typeSel,
    h("label", { for: "chTitle", text: "Chart title" }), title,
    status,
  ], [h("button", { class: "btn", text: "Cancel", onclick: () => m.close() }), ok]);
  ok.addEventListener("click", () => {
    const sh = sheet();
    snapshot();
    const wrap = $("#gridWrap");
    const ch = { id: `ch${wb.nextChart++}`, title: title.value.trim(), type: typeSel.value, range: rangeIn.value.trim(), x: wrap.scrollLeft + 80, y: wrap.scrollTop + 60, w: 560, h: 320 };
    sh.charts = sh.charts || [];
    sh.charts.push(ch);
    m.close();
    commit("chart_add", { id: ch.id, type: ch.type, range: ch.range, title: ch.title });
    toast("Chart inserted");
  });
  rangeIn.focus();
}

// ---------- modals / menus ----------
function modal(title, body, buttons) {
  const back = h("div", { class: "modal-back" });
  const dlg = h("div", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": title }, h("h2", { text: title }), body, h("div", { class: "btns" }, buttons));
  back.append(dlg);
  $("#modalRoot").append(back);
  const close = () => { back.remove(); $("#gridWrap").focus({ preventScroll: true }); };
  back.addEventListener("keydown", (e) => { e.stopPropagation(); if (e.key === "Escape") close(); });
  return { close, el: dlg };
}
function confirmBox(text, okLabel, fn) {
  const m = modal("Are you sure?", [h("p", { text })], [
    h("button", { class: "btn", text: "Cancel", onclick: () => m.close() }),
    h("button", { class: "btn primary", text: okLabel, onclick: () => { m.close(); fn(); } }),
  ]);
}
function promptBox(title, label, value, fn) {
  const inp = h("input", { type: "text", id: "pbIn", value });
  const ok = h("button", { class: "btn primary", text: "OK" });
  const m = modal(title, [h("label", { for: "pbIn", text: label }), inp], [h("button", { class: "btn", text: "Cancel", onclick: () => m.close() }), ok]);
  const go = () => { const v = inp.value.trim(); if (!v) return; m.close(); fn(v); };
  ok.addEventListener("click", go);
  inp.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
  inp.focus(); inp.select();
}

const MENUS = {
  file: () => [
    { label: "Rename workbook…", run: () => promptBox("Rename workbook", "Workbook name", wb.title, (v) => { snapshot(); wb.title = v; commit("rename_workbook", { title: v }); }) },
    { label: "Keyboard shortcuts", run: () => modal("Keyboard shortcuts", [h("p", { text: "Arrows move, Shift+arrows extend the selection, Enter or F2 edits, Delete clears, Ctrl+C / Ctrl+X / Ctrl+V copy, cut and paste, Ctrl+Z / Ctrl+Y undo and redo, Ctrl+B bold, Ctrl+H find and replace." })], [h("button", { class: "btn primary", text: "Close", onclick: (e) => e.target.closest(".modal-back").remove() })]) },
  ],
  edit: () => [
    { label: "Undo", kbd: "Ctrl+Z", disabled: !undoStack.length, run: undo },
    { label: "Redo", kbd: "Ctrl+Y", disabled: !redoStack.length, run: redo },
    { sep: true },
    { label: "Cut", kbd: "Ctrl+X", run: () => copySel(true) },
    { label: "Copy", kbd: "Ctrl+C", run: () => copySel(false) },
    { label: "Paste", kbd: "Ctrl+V", run: () => pasteInternal(false) },
    { label: "Paste values only", kbd: "Ctrl+Shift+V", run: () => pasteInternal(true) },
    { sep: true },
    { label: "Clear contents", kbd: "Delete", run: clearSelection },
    { label: "Delete row", run: deleteRows },
    { label: "Delete column", run: deleteCols },
    { sep: true },
    { label: "Find and replace…", kbd: "Ctrl+H", run: findDialog },
  ],
  view: () => [
    { label: sheet().frozenRows ? "Unfreeze rows" : "Freeze top row", run: () => { snapshot(); const sh = sheet(); sh.frozenRows = sh.frozenRows ? 0 : 1; commit("freeze", { rows: sh.frozenRows }); } },
    { label: showFormulas ? "Hide formulas" : "Show formulas", run: () => { showFormulas = !showFormulas; renderAll(); } },
  ],
  insert: () => [
    { label: "Row above", run: () => insertRows(false) },
    { label: "Row below", run: () => insertRows(true) },
    { label: "Column left", run: () => insertCols(false) },
    { label: "Column right", run: () => insertCols(true) },
    { sep: true },
    { label: "Chart…", run: chartDialog },
    { sep: true },
    { label: "New sheet", run: () => addSheet() },
  ],
  format: () => [
    { label: "Currency (£)", run: () => setFormat("currency") },
    { label: "Percent", run: () => setFormat("percent") },
    { label: "Number (2 decimals)", run: () => setFormat("number") },
    { label: "Automatic", run: () => setFormat(null) },
    { sep: true },
    { label: "Bold", kbd: "Ctrl+B", run: toggleBold },
    { label: "Fill colour…", run: () => { const r = $("#tbFill").getBoundingClientRect(); openFill(r.left, r.bottom + 4); } },
    { label: "Clear formatting", run: clearFormatting },
  ],
  data: () => [
    { label: "Sort range A → Z", run: () => quickSort(false) },
    { label: "Sort range Z → A", run: () => quickSort(true) },
    { label: "Sort range…", run: sortDialog },
    { sep: true },
    { label: sheet().filter ? "Remove filter" : "Create a filter", run: toggleFilter },
  ],
};
const gridMenu = () => [
  { label: "Cut", kbd: "Ctrl+X", run: () => copySel(true) },
  { label: "Copy", kbd: "Ctrl+C", run: () => copySel(false) },
  { label: "Paste", kbd: "Ctrl+V", run: () => pasteInternal(false) },
  { sep: true },
  { label: "Insert row above", run: () => insertRows(false) },
  { label: "Insert row below", run: () => insertRows(true) },
  { label: "Delete row", run: deleteRows },
  { label: "Insert column left", run: () => insertCols(false) },
  { label: "Delete column", run: deleteCols },
  { sep: true },
  { label: "Clear contents", run: clearSelection },
  { label: "Sort range A → Z", run: () => quickSort(false) },
  { label: "Sort range Z → A", run: () => quickSort(true) },
];

function openMenu(items, x, y, btn = null) {
  const pop = $("#menuPop");
  pop.textContent = "";
  for (const it of items) {
    if (it.sep) { pop.append(h("hr")); continue; }
    const b = h("button", { role: "menuitem", "aria-disabled": it.disabled ? "true" : null, tabindex: "-1" }, h("span", { text: it.label }), it.kbd ? h("span", { class: "kbd", text: it.kbd }) : null);
    b.addEventListener("click", () => { if (it.disabled) return; closeMenus(); it.run(); });
    pop.append(b);
  }
  pop.hidden = false;
  pop.style.left = `${Math.max(4, Math.min(x, innerWidth - 250))}px`;
  pop.style.top = `${Math.max(4, Math.min(y, innerHeight - pop.offsetHeight - 6))}px`;
  document.querySelectorAll(".menu-btn.open").forEach((b) => b.classList.remove("open"));
  if (btn) { btn.classList.add("open"); btn.setAttribute("aria-expanded", "true"); }
  pop.querySelector("[role=menuitem]")?.focus();
}
function closeMenus() {
  $("#menuPop").hidden = true;
  $("#fillPop").hidden = true;
  document.querySelectorAll(".menu-btn.open").forEach((b) => { b.classList.remove("open"); b.setAttribute("aria-expanded", "false"); });
}
const SWATCHES = ["#e06666", "#cc0000", "#f6b26b", "#e69138", "#ffd966", "#bf9000", "#93c47d", "#38761d", "#76a5af", "#3d85c6", "#8e7cc3", "#674ea7", "#c27ba0", "#999999", "#434343", "#2b3a33", "#1f3b57", "#ffffff"];
function openFill(x, y) {
  const pop = $("#fillPop");
  pop.textContent = "";
  for (const c of SWATCHES) {
    pop.append(h("button", { class: "sw", style: `background:${c}`, "aria-label": c, onclick: () => { lastFill = c; $("#fillSwatch").setAttribute("fill", c); pop.hidden = true; setFill(c); } }));
  }
  const custom = h("input", { type: "color", value: lastFill, "aria-label": "Custom colour" });
  custom.addEventListener("change", () => { lastFill = custom.value; pop.hidden = true; setFill(custom.value); });
  pop.append(h("div", { class: "row" }, h("button", { text: "No fill", onclick: () => { pop.hidden = true; setFill(null); } }), custom));
  pop.hidden = false;
  pop.style.left = `${x}px`;
  pop.style.top = `${y}px`;
}

function undo() {
  if (!undoStack.length) return;
  redoStack.push(JSON.stringify({ sheets: wb.sheets, active: wb.active, nextSheet: wb.nextSheet, nextChart: wb.nextChart }));
  restore(undoStack.pop());
  commit("undo");
}
function redo() {
  if (!redoStack.length) return;
  undoStack.push(JSON.stringify({ sheets: wb.sheets, active: wb.active, nextSheet: wb.nextSheet, nextChart: wb.nextChart }));
  restore(redoStack.pop());
  commit("redo");
}

// ---------- events ----------
function bind() {
  const wrap = $("#gridWrap");
  let dragging = false;
  wrap.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    const fb = e.target.closest(".fbtn");
    if (fb) { e.preventDefault(); const r = fb.getBoundingClientRect(); openFilterPop(Number(fb.dataset.fcol), r.left, r.bottom + 2); return; }
    const td = e.target.closest("td");
    const th = e.target.closest("th");
    if (e.target.closest(".chart") || e.target === $("#cellEditor")) return;
    if (editing) commitEdit();
    closeMenus();
    $("#filterPop").hidden = true;
    if (td) {
      e.preventDefault();
      wrap.focus({ preventScroll: true });
      select(Number(td.dataset.r), Number(td.dataset.c), e.shiftKey);
      dragging = true;
    } else if (th && th.dataset.col !== undefined) {
      e.preventDefault();
      const c = Number(th.dataset.col);
      if (e.shiftKey) { sel.ar = 0; sel.fr = NROWS - 1; sel.fc = c; } else sel = { ar: 0, ac: c, fr: NROWS - 1, fc: c };
      renderSelection();
      wrap.focus({ preventScroll: true });
    } else if (th && th.dataset.row !== undefined) {
      e.preventDefault();
      const r = Number(th.dataset.row);
      if (e.shiftKey) { sel.ac = 0; sel.fc = NCOLS - 1; sel.fr = r; } else sel = { ar: r, ac: 0, fr: r, fc: NCOLS - 1 };
      renderSelection();
      wrap.focus({ preventScroll: true });
    }
  });
  wrap.addEventListener("mouseover", (e) => {
    if (!dragging) return;
    const td = e.target.closest("td");
    if (td) { sel.fr = Number(td.dataset.r); sel.fc = Number(td.dataset.c); renderSelection(); }
  });
  addEventListener("mouseup", () => { dragging = false; });
  wrap.addEventListener("dblclick", (e) => { const td = e.target.closest("td"); if (td) { select(Number(td.dataset.r), Number(td.dataset.c)); startEdit(); } });
  wrap.addEventListener("contextmenu", (e) => {
    const td = e.target.closest("td");
    if (!td) return;
    e.preventDefault();
    const r = Number(td.dataset.r), c = Number(td.dataset.c);
    const g = selRange();
    if (r < g.r1 || r > g.r2 || c < g.c1 || c > g.c2) select(r, c);
    openMenu(gridMenu(), e.clientX, e.clientY);
  });

  wrap.addEventListener("keydown", (e) => {
    if (editing || e.target !== wrap) return;
    const k = e.key, ctrl = e.ctrlKey || e.metaKey;
    const mv = (dr, dc) => {
      e.preventDefault();
      let r = sel.fr + dr, c = sel.fc + dc;
      if (ctrl) {
        const sh = sheet();
        const filled = (rr, cc) => cellAt(sh, rr, cc)?.v !== undefined;
        r = sel.fr; c = sel.fc;
        const start = filled(r, c) && filled(r + dr, c + dc);
        while (r + dr >= 0 && r + dr < NROWS && c + dc >= 0 && c + dc < NCOLS) {
          if (start ? !filled(r + dr, c + dc) : filled(r + dr, c + dc)) { if (!start) { r += dr; c += dc; } break; }
          r += dr; c += dc;
        }
      }
      select(r, c, e.shiftKey);
    };
    if (k === "ArrowUp") return mv(-1, 0);
    if (k === "ArrowDown") return mv(1, 0);
    if (k === "ArrowLeft") return mv(0, -1);
    if (k === "ArrowRight") return mv(0, 1);
    if (k === "PageDown") return mv(20, 0);
    if (k === "PageUp") return mv(-20, 0);
    if (k === "Home") { e.preventDefault(); return select(ctrl ? 0 : sel.fr, 0, e.shiftKey); }
    if (k === "Tab") return mv(0, e.shiftKey ? -1 : 1);
    if (k === "Enter" || k === "F2") { e.preventDefault(); return startEdit(); }
    if (k === "Delete" || k === "Backspace") { e.preventDefault(); return clearSelection(); }
    if (ctrl && k.toLowerCase() === "z") { e.preventDefault(); return undo(); }
    if (ctrl && k.toLowerCase() === "y") { e.preventDefault(); return redo(); }
    if (ctrl && k.toLowerCase() === "b") { e.preventDefault(); return toggleBold(); }
    if (ctrl && (k.toLowerCase() === "h" || k.toLowerCase() === "f")) { e.preventDefault(); return findDialog(); }
    if (ctrl && k.toLowerCase() === "a") { e.preventDefault(); sel = { ar: 0, ac: 0, fr: NROWS - 1, fc: NCOLS - 1 }; return renderSelection(); }
    if (ctrl && e.shiftKey && k.toLowerCase() === "v") { e.preventDefault(); return pasteInternal(true); }
    if (ctrl && k.toLowerCase() === "c") { copySel(false); return; }
    if (ctrl && k.toLowerCase() === "x") { copySel(true); return; }
    if (ctrl && k.toLowerCase() === "v") { pendingPaste = true; setTimeout(() => { if (pendingPaste) { pendingPaste = false; pasteInternal(false); } }, 120); return; }
    if (k.length === 1 && !ctrl && !e.altKey) { e.preventDefault(); startEdit(k); }
  });
  document.addEventListener("copy", (e) => { if (document.activeElement === wrap && clip) { e.clipboardData.setData("text/plain", clip.text); e.preventDefault(); } });
  document.addEventListener("paste", (e) => {
    if (document.activeElement !== wrap) return;
    e.preventDefault();
    pendingPaste = false;
    const text = e.clipboardData.getData("text/plain");
    if (clip && (text === clip.text || !text)) pasteInternal(false);
    else if (text) pasteText(text);
  });

  const ed = $("#cellEditor");
  ed.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); commitEdit("down"); }
    else if (e.key === "Tab") { e.preventDefault(); commitEdit(e.shiftKey ? "left" : "right"); }
    else if (e.key === "Escape") { e.preventDefault(); cancelEdit(); }
  });
  ed.addEventListener("input", () => { $("#formulaBar").value = ed.value; });
  ed.addEventListener("blur", () => { setTimeout(() => { if (editing && document.activeElement !== ed) commitEdit(); }, 0); });

  const fb = $("#formulaBar");
  fb.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      const val = fb.value;
      const cur = rawOf(cellAt(sheet(), sel.fr, sel.fc));
      if (val !== cur) { snapshot(); setRaw(sheet(), sel.fr, sel.fc, val); commit("edit", { cell: addr(sel.fr, sel.fc), raw: val, via: "formula_bar" }); }
      fb.blur();
      select(sel.fr + 1, sel.fc);
      wrap.focus({ preventScroll: true });
    } else if (e.key === "Escape") { fb.value = rawOf(cellAt(sheet(), sel.fr, sel.fc)); wrap.focus(); }
  });
  fb.addEventListener("focus", () => { if (editing) commitEdit(); });

  const nb = $("#nameBox");
  nb.addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    e.preventDefault();
    const g = parseRange(nb.value);
    if (!g) { toast(`"${nb.value}" is not a cell or range`); renderSelection(); return; }
    sel = { ar: g.r1, ac: g.c1, fr: g.r2, fc: g.c2 };
    renderSelection();
    scrollToCell(g.r1, g.c1);
    wrap.focus({ preventScroll: true });
  });
  nb.addEventListener("focus", () => nb.select());

  for (const b of document.querySelectorAll(".menu-btn")) {
    b.addEventListener("click", (e) => {
      e.stopPropagation();
      if (b.classList.contains("open")) { closeMenus(); return; }
      if (editing) commitEdit();
      const r = b.getBoundingClientRect();
      openMenu(MENUS[b.dataset.menu](), r.left, r.bottom + 2, b);
    });
    b.addEventListener("mouseenter", () => { if (document.querySelector(".menu-btn.open") && !b.classList.contains("open")) b.click(); });
  }
  $("#menuPop").addEventListener("keydown", (e) => {
    const items = [...$("#menuPop").querySelectorAll("[role=menuitem]")];
    const i = items.indexOf(document.activeElement);
    if (e.key === "ArrowDown") { e.preventDefault(); items[(i + 1) % items.length].focus(); }
    if (e.key === "ArrowUp") { e.preventDefault(); items[(i - 1 + items.length) % items.length].focus(); }
    if (e.key === "Escape") { closeMenus(); wrap.focus(); }
  });
  document.addEventListener("mousedown", (e) => {
    if (!e.target.closest("#menuPop, .menu-btn, #fillPop, #tbFill")) closeMenus();
    if (!e.target.closest("#filterPop, .fbtn")) $("#filterPop").hidden = true;
  });

  $("#tbUndo").addEventListener("click", undo);
  $("#tbRedo").addEventListener("click", redo);
  $("#tbCurrency").addEventListener("click", () => setFormat("currency"));
  $("#tbPercent").addEventListener("click", () => setFormat("percent"));
  $("#tbNumber").addEventListener("click", () => setFormat("number"));
  $("#tbBold").addEventListener("click", toggleBold);
  $("#tbFill").addEventListener("click", (e) => { e.stopPropagation(); const r = $("#tbFill").getBoundingClientRect(); if ($("#fillPop").hidden) openFill(r.left, r.bottom + 4); else closeMenus(); });
  $("#tbSortAsc").addEventListener("click", () => quickSort(false));
  $("#tbSortDesc").addEventListener("click", () => quickSort(true));
  $("#tbFilter").addEventListener("click", toggleFilter);
  $("#tbChart").addEventListener("click", chartDialog);
  $("#addSheet").addEventListener("click", () => addSheet());
  for (const id of ["tbUndo", "tbRedo", "tbCurrency", "tbPercent", "tbNumber", "tbBold", "tbFill", "tbSortAsc", "tbSortDesc", "tbFilter", "tbChart"]) {
    $(`#${id}`).addEventListener("mousedown", (e) => { if (editing) commitEdit(); e.preventDefault(); });
  }
}
let pendingPaste = false;

async function main() {
  wb = await Lab.load();
  if (!wb || !wb.sheets) {
    document.body.textContent = "This workbook has no data. Reset the sheets app on the lab server.";
    return;
  }
  const before = JSON.stringify(wb);
  E.recalc(wb);
  if (!wb.sheets.some((s) => s.id === wb.active && !s.hidden)) wb.active = visibleSheets()[0].id;
  buildGrid();
  bind();
  renderAll();
  if (JSON.stringify(wb) !== before) persist();
  $("#gridWrap").focus();
}
main();
