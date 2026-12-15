"use strict";
// Wharf Mail: lab webmail client. Every change goes to the server state (Lab.save) at once; actions are logged with Lab.event.

let S = null;
const ui = { route: { kind: "folder", id: "inbox" }, selected: null, checked: new Set(), shown: 30, compose: null,
  openMenu: null, toast: null, undo: null, settingsMsg: {} };
const FOLDERS = [
  { id: "inbox", name: "Inbox", icon: "M3 13h5l2 3h4l2-3h5M5 5h14l2 8v6H3v-6z" },
  { id: "starred", name: "Starred", icon: "M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z" },
  { id: "sent", name: "Sent", icon: "M3 11l18-8-7 18-2-7z" },
  { id: "drafts", name: "Drafts", icon: "M4 20h4L19 9l-4-4L4 16zM14 6l4 4" },
  { id: "archive", name: "Archive", icon: "M3 4h18v4H3zM5 8v12h14V8M10 12h4" },
  { id: "spam", name: "Spam", icon: "M12 3l9 16H3zM12 10v4M12 17v.5" },
  { id: "trash", name: "Trash", icon: "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13" },
];
const MOVE_TARGETS = ["inbox", "archive", "spam", "trash"];
const FOLDER_NAME = Object.fromEntries(FOLDERS.map((f) => [f.id, f.name]));
const UNDO_MS = 8000;
const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const svg = (d, w = 18) => `<svg viewBox="0 0 24 24" width="${w}" height="${w}" aria-hidden="true"><path d="${d}" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
const ICON = {
  reply: "M10 8L4 13l6 5M4 13h11a5 5 0 015 5v1", replyAll: "M8 8l-5 5 5 5M13 8l-5 5 5 5M8 13h8a5 5 0 015 5v1",
  fwd: "M14 8l6 5-6 5M20 13H9a5 5 0 00-5 5v1", flag: "M5 21V4M5 4h11l-2 4 2 4H5", more: "M5 12h.01M12 12h.01M19 12h.01",
  clip: "M16 7l-7.5 7.5a2.1 2.1 0 003 3L19 10a4 4 0 00-6-6l-8 8a6 6 0 008.5 8.5L20 14", label: "M3 12V4h8l10 10-8 8z M7.5 7.5h.01",
  close: "M6 6l12 12M18 6L6 18", min: "M5 12h14", trash: "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13", star: FOLDERS[1].icon,
  move: "M3 7h7l2 2h9v11H3zM12 13h6M15 10l3 3-3 3",
};

// ---------------------------------------------------------------- persistence
let saving = false, dirty = false;
async function persist() {
  if (saving) { dirty = true; return; }
  saving = true;
  try { await Lab.save(S); } finally { saving = false; if (dirty) { dirty = false; persist(); } }
}
function log(type, data = {}) { Lab.event(type, data).catch(() => {}); }
function commit(type, data) { persist(); if (type) log(type, data); render(); }

// ---------------------------------------------------------------- helpers
const byId = (id) => S.messages.find((m) => m.id === id);
const labelById = (id) => S.labels.find((l) => l.id === id);
const pad = (n) => String(n).padStart(2, "0");
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
function nowIso() { const d = new Date(); return `${S.today}T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`; }
function shortDate(iso) {
  const [d, t] = iso.split("T");
  if (d === S.today) return t.slice(0, 5);
  const [y, m, dd] = d.split("-").map(Number);
  if (y === Number(S.today.slice(0, 4))) return `${dd} ${MONTHS[m - 1]}`;
  return `${pad(dd)}/${pad(m)}/${y}`;
}
function longDate(iso) {
  const [d, t] = iso.split("T"); const [y, m, dd] = d.split("-").map(Number);
  const wd = DAYS[new Date(y, m - 1, dd).getDay()];
  return `${wd} ${dd} ${MONTHS[m - 1]} ${y}, ${t.slice(0, 5)}`;
}
function personLabel(p) { return p.name ? `${p.name} <${p.email}>` : p.email; }
function newId(prefix) { S.nextId = (S.nextId || 1) + 1; return `${prefix}-${S.nextId}-${Date.now().toString(36).slice(-4)}`; }
const EMAIL_RE = /^[^\s@<>,;]+@[^\s@<>,;]+\.[^\s@<>,;]+$/;

function inView(m) {
  const r = ui.route;
  if (r.kind === "folder") {
    if (r.id === "starred") return m.starred && m.folder !== "trash" && m.folder !== "spam";
    return m.folder === r.id;
  }
  if (r.kind === "label") return m.labels.includes(r.id) && m.folder !== "trash" && m.folder !== "spam";
  if (r.kind === "search") return matchSearch(m, r.q);
  return false;
}
function matchSearch(m, q) {
  const words = []; let inFolder = null; const checks = [];
  for (const tok of (q.match(/(\w+:"[^"]*"|\w+:\S+|"[^"]*"|\S+)/g) || [])) {
    const mm = tok.match(/^(\w+):"?([^"]*)"?$/);
    if (mm) {
      const [, k, v] = mm; const vl = v.toLowerCase();
      if (k === "from") checks.push(() => `${m.from.name} ${m.from.email}`.toLowerCase().includes(vl));
      else if (k === "to") checks.push(() => [...m.to, ...m.cc].some((p) => `${p.name} ${p.email}`.toLowerCase().includes(vl)));
      else if (k === "subject") checks.push(() => m.subject.toLowerCase().includes(vl));
      else if (k === "has" && vl.startsWith("attach")) checks.push(() => m.attachments.length > 0);
      else if (k === "is" && vl === "unread") checks.push(() => !m.read);
      else if (k === "is" && vl === "starred") checks.push(() => m.starred);
      else if (k === "is" && vl === "flagged") checks.push(() => m.flagged);
      else if (k === "in") inFolder = vl;
      else if (k === "label") checks.push(() => m.labels.some((id) => labelById(id)?.name.toLowerCase() === vl));
      else words.push(tok.toLowerCase());
    } else words.push(tok.replace(/"/g, "").toLowerCase());
  }
  if (inFolder) { if (inFolder !== "anywhere" && m.folder !== inFolder) return false; }
  else if (m.folder === "trash" || m.folder === "spam") return false;
  const hay = `${m.from.name} ${m.from.email} ${m.to.map((p) => p.name + " " + p.email).join(" ")} ${m.subject} ${m.body} ${m.attachments.map((a) => a.name).join(" ")}`.toLowerCase();
  return words.every((w) => hay.includes(w)) && checks.every((c) => c());
}
function viewList() { return S.messages.filter(inView).sort((a, b) => (a.date < b.date ? 1 : -1)); }

// ---------------------------------------------------------------- routing
function parseRoute() {
  const h = decodeURIComponent(location.hash.replace(/^#\/?/, ""));
  if (!h) return { kind: "folder", id: "inbox" };
  if (h === "settings") return { kind: "settings" };
  if (h.startsWith("label/")) return { kind: "label", id: h.slice(6) };
  if (h.startsWith("search/")) return { kind: "search", q: h.slice(7) };
  if (FOLDER_NAME[h]) return { kind: "folder", id: h };
  return { kind: "folder", id: "inbox" };
}
window.addEventListener("hashchange", () => {
  ui.route = parseRoute(); ui.checked.clear(); ui.shown = 30; ui.selected = null; ui.openMenu = null;
  if (ui.route.kind === "search") { $("#search-input").value = ui.route.q; log("search", { q: ui.route.q }); }
  render(); $("#list-scroll")?.scrollTo(0, 0);
});

// ---------------------------------------------------------------- rendering
function render() {
  if (ui.route.kind !== "settings") { $("#list-pane").style.display = ""; $("#settings-page")?.remove(); }
  renderSidebar();
  const shell = $(".shell");
  shell.classList.toggle("settings-mode", ui.route.kind === "settings");
  shell.classList.toggle("compact", S.settings.density === "compact");
  if (ui.route.kind === "settings") { renderSettings(); return; }
  renderList(); renderReader();
}

function renderSidebar() {
  const unread = S.messages.filter((m) => m.folder === "inbox" && !m.read).length;
  const counts = { inbox: unread, drafts: S.messages.filter((m) => m.folder === "drafts").length,
    spam: S.messages.filter((m) => m.folder === "spam" && !m.read).length };
  const r = ui.route;
  let h = `<button class="btn primary compose-btn" id="compose-new">${svg(ICON.fwd.replace("M14 8l6 5-6 5M20 13H9a5 5 0 00-5 5v1", "M12 5v14M5 12h14"))} Compose</button>`;
  h += `<ul class="flist" aria-label="Folders">`;
  for (const f of FOLDERS) {
    const c = counts[f.id];
    const active = r.kind === "folder" && r.id === f.id;
    h += `<li><a class="folder${active ? " active" : ""}" href="#/${f.id}" ${MOVE_TARGETS.includes(f.id) ? `data-drop="folder:${f.id}"` : ""} ${active ? 'aria-current="page"' : ""}>${svg(f.icon)}<span>${f.name}</span>${c ? `<span class="count${f.id === "inbox" ? " strong" : ""}"><span class="sr-only">, </span>${c}<span class="sr-only"> ${f.id === "drafts" ? "drafts" : "unread"}</span></span>` : ""}</a></li>`;
  }
  h += `</ul><div class="side-h"><span>Labels</span><a href="#/settings" class="icon-btn" aria-label="Manage labels" title="Manage labels">${svg("M12 5v14M5 12h14", 14)}</a></div><ul class="flist" aria-label="Labels">`;
  for (const l of S.labels) {
    const active = r.kind === "label" && r.id === l.id;
    h += `<li><a class="folder${active ? " active" : ""}" href="#/label/${l.id}" data-drop="label:${l.id}"><span class="dot" style="background:${l.color}"></span><span>${esc(l.name)}</span></a></li>`;
  }
  h += `</ul><div class="storage">1.88 GB of 2 GB used<div class="bar"><span style="width:94%"></span></div></div>`;
  $("#sidebar").innerHTML = h;
}

function rowHtml(m) {
  const who = m.folder === "sent" || m.folder === "drafts" ? `To: ${m.to.map((p) => p.name || p.email).join(", ") || "(no recipients)"}` : (m.from.name || m.from.email);
  const dots = m.labels.map((id) => labelById(id)).filter(Boolean).map((l) => `<span class="dot" style="background:${l.color}"></span>`).join("");
  const snippet = m.body.replace(/\s+/g, " ").slice(0, 90);
  const folderBadge = ui.route.kind !== "folder" ? `<span class="badge">${FOLDER_NAME[m.folder]}</span>` : "";
  const draftTag = m.folder === "drafts" ? `<span class="badge" style="color:#ff9aa0">Draft</span>` : "";
  const cls = ["row", m.read ? "" : "unread", ui.selected === m.id ? "selected" : "", ui.checked.has(m.id) ? "checked" : ""].join(" ");
  return `<li class="${cls}" data-id="${m.id}">
    <input type="checkbox" data-check="${m.id}" ${ui.checked.has(m.id) ? "checked" : ""} aria-label="Select message: ${esc(m.subject || "(no subject)")}">
    <button class="star${m.starred ? " on" : ""}" data-star="${m.id}" aria-label="${m.starred ? "Unstar" : "Star"}" aria-pressed="${m.starred}">${m.starred ? svg(ICON.star).replace('fill="none"', 'fill="currentColor"') : svg(ICON.star)}</button>
    <button class="row-open" data-open="${m.id}" aria-label="${esc(`${m.read ? "" : "Unread, "}${m.folder === "drafts" ? "Draft, " : ""}${who}, ${m.subject || "(no subject)"}, ${shortDate(m.date)}${m.attachments.length ? ", has attachment" : ""}${m.flagged ? ", flagged" : ""}`)}">
      <span class="from">${draftTag} ${esc(who)}</span>
      <span class="when">${m.flagged ? `<span style="color:var(--danger)">${svg(ICON.flag, 14)}</span>` : ""}${m.attachments.length ? svg(ICON.clip, 14) : ""}<span aria-hidden="true">${dots}</span><time>${shortDate(m.date)}</time></span>
      <span class="line2">${folderBadge}<span class="subj">${esc(m.subject || "(no subject)")}</span> <span>- ${esc(snippet)}</span></span>
    </button></li>`;
}

function renderList() {
  const list = viewList();
  const r = ui.route;
  const title = r.kind === "folder" ? FOLDER_NAME[r.id] : r.kind === "label" ? (labelById(r.id)?.name || "Label") : `Search: ${r.q}`;
  const nChecked = [...ui.checked].filter((id) => byId(id)).length;
  const shownList = list.slice(0, ui.shown);
  const allChecked = shownList.length > 0 && shownList.every((m) => ui.checked.has(m.id));
  let tb = `<input type="checkbox" id="check-all" aria-label="Select all shown messages" ${allChecked ? "checked" : ""}>`;
  if (nChecked) {
    tb += `<span class="meta">${nChecked} selected</span>
      <button class="btn" data-bulk="archive">${svg(ICON.move.replace(/.*/, FOLDERS[4].icon), 16)} Archive</button>
      <button class="btn" data-bulk="trash">${svg(ICON.trash, 16)} Delete</button>
      <button class="btn" data-bulk="read">Mark as read</button>
      <button class="btn" data-bulk="unread">Mark as unread</button>
      ${menuButton("bulk-move", "Move to", moveMenu("bulk"))}
      ${menuButton("bulk-label", "Label", labelMenu("bulk", [...ui.checked]))}`;
  } else {
    tb += `<h1>${esc(title)}</h1>`;
    if (r.kind === "folder" && r.id === "spam") tb += `<button class="btn danger" id="empty-spam" ${list.length ? "" : "disabled"}>Empty spam now</button>`;
    if (r.kind === "folder" && r.id === "trash") tb += `<button class="btn danger" id="empty-trash" ${list.length ? "" : "disabled"}>Empty trash</button>`;
  }
  tb += `<span class="spacer"></span><span class="meta">${list.length ? `1-${Math.min(ui.shown, list.length)} of ${list.length}` : ""}</span>`;
  const items = shownList.map(rowHtml).join("");
  const foot = list.length > ui.shown ? `<div class="list-foot" id="load-more">Scroll down to load older messages...</div>` : list.length ? `<div class="list-foot">End of ${esc(title)}</div>` : "";
  const sc = $("#list-scroll");
  const keep = sc ? sc.scrollTop : 0;
  $("#list-pane").innerHTML = `<div class="list-toolbar" role="toolbar" aria-label="List actions">${tb}</div>
    <div class="list-scroll" id="list-scroll">${list.length ? `<ul class="msg-list" aria-label="${esc(title)} messages">${items}</ul>${foot}` : `<div class="empty">${r.kind === "search" ? "No messages matched your search." : "Nothing here."}</div>`}</div>`;
  const nsc = $("#list-scroll"); nsc.scrollTop = keep;
  nsc.addEventListener("scroll", onListScroll);
}
function onListScroll(e) {
  const sc = e.target;
  if (sc.scrollTop + sc.clientHeight > sc.scrollHeight - 60) {
    const total = viewList().length;
    if (ui.shown < total) { ui.shown += 25; renderList(); }
  }
}

function menuButton(key, label, inner, extraCls = "") {
  const open = ui.openMenu === key;
  return `<span class="menu-wrap"><button class="btn ${extraCls}" data-menu="${key}" aria-haspopup="menu" aria-expanded="${open}">${label} ${svg("M6 9l6 6 6-6", 14)}</button>${open ? inner : ""}</span>`;
}
function moveMenu(scope) {
  return `<div class="menu" role="menu" aria-label="Move to">${MOVE_TARGETS.map((f) => `<button role="menuitem" data-moveto="${f}" data-scope="${scope}">${svg(FOLDERS.find((x) => x.id === f).icon, 16)} ${FOLDER_NAME[f]}</button>`).join("")}</div>`;
}
function labelMenu(scope, ids) {
  const msgs = ids.map(byId).filter(Boolean);
  return `<div class="menu" role="menu" aria-label="Labels">${S.labels.map((l) => {
    const on = msgs.length && msgs.every((m) => m.labels.includes(l.id));
    return `<button role="menuitemcheckbox" aria-checked="${on}" data-togglelabel="${l.id}" data-scope="${scope}"><span class="check">${on ? "&#10003;" : ""}</span><span class="dot" style="background:${l.color}"></span> ${esc(l.name)}</button>`;
  }).join("")}<hr><button role="menuitem" data-newlabel="${scope}">Create new label...</button></div>`;
}

function renderReader() {
  const m = ui.selected && byId(ui.selected);
  const el = $("#reader");
  if (!m || !inViewOrSelected(m)) {
    el.innerHTML = `<div class="reader-empty"><div>${svg("M3 6h18v12H3zM3 7l9 6 9-6", 48)}<p>Select a message to read it.</p></div></div>`;
    return;
  }
  const flagBtn = `<button class="icon-btn" data-act="flag" ${m.flagged ? 'style="color:var(--danger)"' : ""}>${m.flagged ? svg(ICON.flag).replace('fill="none"', 'fill="currentColor"') : svg(ICON.flag)}</button>`;
  const more = `<div class="menu right" role="menu" aria-label="More actions">
      <button role="menuitem" data-act="unread">Mark as unread</button>
      <button role="menuitem" data-act="phishing">Report phishing</button>
      <button role="menuitem" data-act="print">Print</button>
      ${m.folder === "trash" ? `<button role="menuitem" data-act="forever">Delete forever</button>` : ""}</div>`;
  let tb = `<button class="btn" data-act="reply">${svg(ICON.reply, 16)} Reply</button>
    <button class="btn" data-act="replyall">${svg(ICON.replyAll, 16)} Reply all</button>
    <button class="btn" data-act="forward">${svg(ICON.fwd, 16)} Forward</button><span class="sep"></span>`;
  if (m.folder !== "archive") tb += `<button class="btn" data-act="archive">Archive</button>`;
  if (m.folder === "trash" || m.folder === "archive" || m.folder === "spam") tb += `<button class="btn" data-act="inbox">Move to Inbox</button>`;
  if (m.folder !== "trash") tb += `<button class="btn" data-act="delete">${svg(ICON.trash, 16)} Delete</button>`;
  if (m.folder !== "spam") tb += `<button class="btn" data-act="spam">Report spam</button>`;
  tb += menuButton("r-move", "Move to", moveMenu("reader")) + menuButton("r-label", "Label", labelMenu("reader", [m.id]));
  tb += flagBtn + `<span class="menu-wrap"><button class="icon-btn" data-menu="r-more" aria-label="More actions" aria-haspopup="menu" aria-expanded="${ui.openMenu === "r-more"}">${svg(ICON.more)}</button>${ui.openMenu === "r-more" ? more : ""}</span>`;

  const chips = m.labels.map(labelById).filter(Boolean).map((l) => `<span class="lchip"><span class="dot" style="background:${l.color}"></span>${esc(l.name)}<button data-rmlabel="${l.id}" aria-label="Remove label ${esc(l.name)}">&times;</button></span>`).join("");
  const earlier = S.messages.filter((x) => x.threadId === m.threadId && x.id !== m.id && x.date < m.date && x.folder !== "drafts" && x.folder !== "trash").sort((a, b) => (a.date < b.date ? -1 : 1));
  const earlierHtml = earlier.length ? `<div class="earlier">${earlier.map((x) => `<details><summary>${esc(x.from.name || x.from.email)} - ${esc(longDate(x.date))}</summary><pre>${esc(x.body)}</pre></details>`).join("")}</div>` : "";
  let body = esc(m.body).replace(/\[\[(.+?)\]\]/g, (_, t) => `<a href="#" class="ext-link" data-phish="${m.id}">${t}</a>`);
  const atts = m.attachments.length ? `<div class="atts" aria-label="Attachments">${m.attachments.map((a) => `<button class="att" data-att="${esc(a.name)}">${svg(ICON.clip, 16)} ${esc(a.name)} <small>${esc(a.size)}</small></button>`).join("")}</div>` : "";
  const flagBanner = m.flagged ? `<div class="flag-banner">${svg(ICON.flag, 14)} Flagged for follow-up</div>` : "";
  const spamBanner = m.folder === "spam" ? `<div class="spam-banner">This message is in Spam. ${m.reported === "phishing" ? "You reported it as phishing." : ""}</div>` : "";
  el.innerHTML = `<div class="reader-toolbar" role="toolbar" aria-label="Message actions">${tb}</div>
    <article class="reader-body" aria-label="Message">
      ${spamBanner}${flagBanner}
      <h1>${esc(m.subject || "(no subject)")}</h1>
      ${chips ? `<div class="chips">${chips}</div>` : ""}
      <div class="hdr"><span class="k">From</span><span>${esc(personLabel(m.from))}</span><span class="k">${esc(longDate(m.date))}</span>
        <span class="k">To</span><span>${esc(m.to.map(personLabel).join(", ") || "-")}</span><span></span>
        ${m.cc.length ? `<span class="k">Cc</span><span>${esc(m.cc.map(personLabel).join(", "))}</span><span></span>` : ""}
        ${m.answered ? `<span class="k"></span><span style="color:var(--accent)">You replied to this message.</span><span></span>` : ""}</div>
      ${earlierHtml}
      <div class="body">${body}</div>${atts}
    </article>`;
}
function inViewOrSelected(m) { return m.id === ui.selected; }

// ---------------------------------------------------------------- actions
function selectMessage(id) {
  const m = byId(id); if (!m) return;
  if (m.folder === "drafts") { openCompose({ draft: m }); return; }
  ui.selected = id; ui.openMenu = null;
  if (!m.read) { m.read = true; persist(); log("read", { id }); }
  log("open", { id });
  render();
}
function moveIds(ids, folder, how = "move") {
  const prev = ids.map((id) => [id, byId(id)?.folder]).filter(([, f]) => f);
  if (!prev.length) return;
  for (const [id] of prev) byId(id).folder = folder;
  if (ui.selected && ids.includes(ui.selected) && ui.route.kind === "folder" && ui.route.id !== folder) ui.selected = null;
  ids.forEach((id) => ui.checked.delete(id));
  persist();
  log(how === "drag" ? "drag_move" : folder === "archive" ? "archive" : folder === "trash" ? "delete" : folder === "spam" ? "spam" : "move", { ids, to: folder, from: prev.map((p) => p[1]) });
  const n = prev.length;
  const what = n === 1 ? "Conversation" : `${n} conversations`;
  const msg = folder === "trash" ? `${what} moved to Trash.` : folder === "archive" ? `${what} archived.` : folder === "spam" ? `${what} marked as spam.` : `${what} moved to ${FOLDER_NAME[folder]}.`;
  showToast(msg, () => {
    for (const [id, f] of prev) { const m = byId(id); if (m) m.folder = f; }
    persist(); log("undo", { action: folder, ids }); render();
  });
  render();
}
function setRead(ids, val) {
  ids.forEach((id) => { const m = byId(id); if (m) m.read = val; });
  if (!val && ids.includes(ui.selected)) ui.selected = null;
  commit(val ? "read" : "unread", { ids });
}
function toggleLabel(ids, lid) {
  const msgs = ids.map(byId).filter(Boolean);
  const allOn = msgs.every((m) => m.labels.includes(lid));
  msgs.forEach((m) => { m.labels = allOn ? m.labels.filter((x) => x !== lid) : [...new Set([...m.labels, lid])]; });
  commit(allOn ? "label_remove" : "label_add", { ids, label: lid, name: labelById(lid)?.name });
}

function showToast(text, onUndo) {
  clearTimeout(ui.toastTimer);
  ui.undo = onUndo || null;
  const root = $("#toast-root");
  root.innerHTML = `<div class="toast" role="status"><span>${esc(text)}</span>${onUndo ? `<button id="toast-undo">Undo</button>` : ""}</div>`;
  ui.toastTimer = setTimeout(() => { root.innerHTML = ""; ui.undo = null; }, onUndo ? UNDO_MS : 4000);
}
function doUndo() { if (ui.undo) { const f = ui.undo; ui.undo = null; $("#toast-root").innerHTML = ""; clearTimeout(ui.toastTimer); f(); } }

// ---------------------------------------------------------------- modals
function modal(html, onMount) {
  const root = $("#modal-root");
  root.innerHTML = `<div class="modal-back"><div class="modal" role="dialog" aria-modal="true">${html}</div></div>`;
  const first = root.querySelector("[autofocus]") || root.querySelector("input,button");
  first?.focus();
  onMount?.(root);
}
function closeModal() { $("#modal-root").innerHTML = ""; }
function confirmBox(title, text, okLabel, onOk, danger = false, cancelLabel = "Cancel") {
  modal(`<h2>${esc(title)}</h2><p>${esc(text)}</p><div class="actions"><button class="btn" id="cb-cancel">${esc(cancelLabel)}</button><button class="btn ${danger ? "danger" : "primary"}" id="cb-ok">${esc(okLabel)}</button></div>`, (r) => {
    r.querySelector("#cb-cancel").onclick = () => { closeModal(); };
    r.querySelector("#cb-ok").onclick = () => { closeModal(); onOk(); };
  });
}
function newLabelDialog(applyTo) {
  modal(`<h2>New label</h2><label class="lbl" for="nl-name">Label name</label><input type="text" id="nl-name" style="width:100%" autofocus>
    <p class="hint" id="nl-hint" style="font-size:12px;color:var(--muted)"></p>
    <div class="actions"><button class="btn" id="nl-cancel">Cancel</button><button class="btn primary" id="nl-ok" disabled>Create</button></div>`, (r) => {
    const inp = r.querySelector("#nl-name"), ok = r.querySelector("#nl-ok"), hint = r.querySelector("#nl-hint");
    inp.oninput = () => { const v = inp.value.trim(); const dup = S.labels.some((l) => l.name.toLowerCase() === v.toLowerCase()); ok.disabled = !v || dup; hint.textContent = dup ? "A label with that name already exists." : ""; };
    inp.onkeydown = (e) => { if (e.key === "Enter" && !ok.disabled) ok.click(); };
    r.querySelector("#nl-cancel").onclick = closeModal;
    ok.onclick = () => { const l = createLabel(inp.value.trim(), "#6b7a99"); closeModal(); if (applyTo?.length) toggleLabel(applyTo, l.id); else render(); };
  });
}
function createLabel(name, color) {
  const l = { id: `L-${name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}-${(S.nextId = (S.nextId || 1) + 1)}`, name, color };
  S.labels.push(l); persist(); log("label_create", { id: l.id, name });
  return l;
}

// ---------------------------------------------------------------- compose
function sigBlock() { return S.settings.signature ? `\n\n-- \n${S.settings.signature}` : ""; }
function quote(m) { return `\n\nOn ${longDate(m.date)}, ${m.from.name || m.from.email} wrote:\n${m.body.split("\n").map((l) => "> " + l).join("\n")}`; }
function openCompose(opts = {}) {
  if (ui.compose) saveDraftNow();
  const me = S.me.email.toLowerCase();
  let c = { draftId: null, to: [], cc: [], bcc: [], subject: "", body: sigBlock(), attachments: [], inReplyTo: null, threadId: null, kind: "new", showCc: false, error: "", status: "", min: false };
  const m = opts.from;
  if (opts.draft) {
    const d = opts.draft;
    c = { ...c, draftId: d.id, to: [...d.to], cc: [...d.cc], bcc: [...(d.bcc || [])], subject: d.subject, body: d.body, attachments: [...d.attachments], inReplyTo: d.inReplyTo, threadId: d.threadId, kind: d.kind || (d.inReplyTo ? "reply" : "new"), showCc: d.cc.length > 0 };
  } else if (m && (opts.mode === "reply" || opts.mode === "replyall")) {
    const fromMe = m.from.email.toLowerCase() === me;
    c.to = fromMe ? [...m.to] : [m.from];
    if (opts.mode === "replyall") {
      const seen = new Set([me, ...c.to.map((p) => p.email.toLowerCase())]);
      for (const p of [...m.to, ...m.cc]) { const e = p.email.toLowerCase(); if (!seen.has(e)) { seen.add(e); c.cc.push(p); } }
      c.showCc = c.cc.length > 0;
    }
    c.subject = /^re:/i.test(m.subject) ? m.subject : `Re: ${m.subject}`;
    c.body = sigBlock() + quote(m); c.inReplyTo = m.id; c.threadId = m.threadId; c.kind = opts.mode;
  } else if (m && opts.mode === "forward") {
    c.subject = /^fwd?:/i.test(m.subject) ? m.subject : `Fwd: ${m.subject}`;
    c.body = `${sigBlock()}\n\n---------- Forwarded message ----------\nFrom: ${personLabel(m.from)}\nDate: ${longDate(m.date)}\nSubject: ${m.subject}\nTo: ${m.to.map(personLabel).join(", ")}\n\n${m.body}`;
    c.attachments = m.attachments.map((a) => ({ ...a })); c.threadId = m.threadId; c.kind = "forward"; c.forwardOf = m.id;
  }
  ui.compose = c;
  renderCompose();
  const focusSel = c.kind === "new" && !c.to.length ? "#cf-to" : c.kind === "forward" ? "#cf-to" : "#cf-body";
  const f = $(focusSel); f?.focus(); if (f && f.tagName === "TEXTAREA") f.setSelectionRange(0, 0);
  log("compose_open", { kind: c.kind, inReplyTo: c.inReplyTo, draft: c.draftId });
}
function chipHtml(list, field) {
  return list.map((p, i) => `<span class="rchip${EMAIL_RE.test(p.email) ? "" : " bad"}" title="${esc(p.email)}">${esc(p.name || p.email)}<button type="button" data-rmchip="${field}:${i}" aria-label="Remove ${esc(p.name || p.email)}">&times;</button></span>`).join("");
}
function fieldHtml(field, label) {
  const c = ui.compose;
  return `<div class="field" data-field="${field}"><label for="cf-${field}">${label}</label><div class="chipbox">${chipHtml(c[field], field)}<input type="text" id="cf-${field}" data-chipinput="${field}" autocomplete="off" role="combobox" aria-autocomplete="list" aria-expanded="false" aria-label="${label}"></div></div>`;
}
function renderCompose() {
  const c = ui.compose; const root = $("#compose-root");
  if (!c) { root.innerHTML = ""; return; }
  const title = c.subject || (c.kind === "forward" ? "Forward" : c.kind.startsWith("reply") ? "Reply" : "New message");
  root.innerHTML = `<section class="compose${c.min ? " min" : ""}" role="dialog" aria-label="${esc(c.kind === "new" ? "New message" : title)}">
    <div class="compose-head"><span class="t">${esc(title)}</span>
      <button class="icon-btn" id="cf-min" aria-label="${c.min ? "Expand" : "Minimise"}">${svg(ICON.min, 16)}</button>
      <button class="icon-btn" id="cf-close" aria-label="Save draft and close">${svg(ICON.close, 16)}</button></div>
    <div class="compose-main">
      ${fieldHtml("to", "To")}
      ${c.showCc ? fieldHtml("cc", "Cc") + fieldHtml("bcc", "Bcc") : `<div class="field"><span style="width:54px"></span><button class="btn ghost" id="cf-showcc" style="padding:2px 6px">Add Cc/Bcc</button></div>`}
      <div class="field"><label for="cf-subject">Subject</label><input class="plain" type="text" id="cf-subject" value="${esc(c.subject)}"></div>
      <textarea id="cf-body" aria-label="Message body">${esc(c.body)}</textarea>
      ${c.attachments.length ? `<div class="compose-atts" aria-label="Attached files">${c.attachments.map((a, i) => `<span class="rchip">${svg(ICON.clip, 13)} ${esc(a.name)} <button data-rmatt="${i}" aria-label="Remove attachment ${esc(a.name)}">&times;</button></span>`).join("")}</div>` : ""}
      <div id="cf-err">${c.error ? `<div class="err" role="alert">${esc(c.error)}</div>` : ""}</div>
      <div class="compose-foot"><button class="btn primary" id="cf-send">${svg(ICON.fwd.replace("M14 8l6 5-6 5M20 13H9a5 5 0 00-5 5v1", "M3 11l18-8-7 18-2-7z"), 16)} Send</button>
        <button class="btn" id="cf-attach">${svg(ICON.clip, 16)} Attach file</button>
        <span class="status" id="cf-status">${esc(c.status)}</span>
        <button class="icon-btn" id="cf-discard" aria-label="Discard draft" title="Discard draft">${svg(ICON.trash, 18)}</button></div>
    </div></section>`;
}
function syncComposeFields() {
  const c = ui.compose; if (!c) return;
  const s = $("#cf-subject"), b = $("#cf-body");
  if (s) c.subject = s.value; if (b) c.body = b.value;
}
let draftTimer = null;
function scheduleDraft() {
  clearTimeout(draftTimer);
  const st = $("#cf-status"); if (st) st.textContent = "Saving...";
  draftTimer = setTimeout(saveDraftNow, 1000);
}
function saveDraftNow() {
  clearTimeout(draftTimer);
  const c = ui.compose; if (!c) return;
  syncComposeFields();
  const empty = !c.to.length && !c.cc.length && !c.subject.trim() && !c.body.replace(sigBlock(), "").trim() && !c.attachments.length;
  if (empty && !c.draftId) return;
  let d = c.draftId && byId(c.draftId);
  if (!d) {
    d = { id: newId("d"), folder: "drafts", from: S.me, read: true, starred: false, flagged: false, labels: [], answered: false };
    S.messages.push(d); c.draftId = d.id; log("draft_saved", { id: d.id });
  }
  Object.assign(d, { to: [...c.to], cc: [...c.cc], bcc: [...c.bcc], subject: c.subject, body: c.body, attachments: c.attachments.map((a) => ({ ...a })), inReplyTo: c.inReplyTo, threadId: c.threadId || d.id, kind: c.kind, date: nowIso() });
  persist();
  c.status = `Draft saved at ${d.date.slice(11, 16)}`;
  const st = $("#cf-status"); if (st) st.textContent = c.status;
  renderSidebar();
  if (ui.route.kind === "folder" && ui.route.id === "drafts") renderList();
}
function closeCompose() { saveDraftNow(); const id = ui.compose?.draftId; ui.compose = null; renderCompose(); if (id) { log("draft_closed", { id }); showToast("Draft saved."); } render(); }
function discardCompose() {
  confirmBox("Discard draft?", "This draft will be deleted.", "Discard", () => {
    clearTimeout(draftTimer);
    const id = ui.compose?.draftId;
    if (id) S.messages = S.messages.filter((m) => m.id !== id);
    ui.compose = null; renderCompose(); persist(); log("draft_discarded", { id }); showToast("Draft discarded."); render();
  });
}
function commitChipText(field) {
  const inp = $(`#cf-${field}`); if (!inp) return;
  const raw = inp.value.trim().replace(/[,;]+$/, "").trim(); if (!raw) return;
  const c = ui.compose;
  const exact = S.contacts.filter((p) => p.name.toLowerCase() === raw.toLowerCase() || p.email.toLowerCase() === raw.toLowerCase());
  let person;
  if (exact.length === 1) person = { name: exact[0].name, email: exact[0].email };
  else { const mm = raw.match(/^(.*?)<([^>]+)>$/); person = mm ? { name: mm[1].trim(), email: mm[2].trim() } : { name: "", email: raw }; }
  c[field].push(person); inp.value = ""; closeSuggest();
  rerenderComposeKeepFocus(`#cf-${field}`); scheduleDraft();
}
function rerenderComposeKeepFocus(sel) { syncComposeFields(); renderCompose(); const el = $(sel); el?.focus(); }
let sugg = { field: null, items: [], idx: 0 };
function openSuggest(field) {
  const inp = $(`#cf-${field}`); const q = inp.value.trim().toLowerCase();
  closeSuggest();
  if (!q) return;
  const items = S.contacts.filter((p) => `${p.name} ${p.email} ${p.org}`.toLowerCase().includes(q)).slice(0, 8);
  if (!items.length) return;
  sugg = { field, items, idx: 0 };
  const ul = document.createElement("ul");
  ul.className = "suggest"; ul.id = "cf-suggest"; ul.setAttribute("role", "listbox"); ul.setAttribute("aria-label", "Suggested contacts");
  ul.innerHTML = items.map((p, i) => `<li role="option" id="sg-${i}" data-sugg="${i}" aria-selected="${i === 0}">${esc(p.name)} <small>${esc(p.email)} &middot; ${esc(p.org)}</small></li>`).join("");
  inp.closest(".field").appendChild(ul);
  inp.setAttribute("aria-expanded", "true"); inp.setAttribute("aria-controls", "cf-suggest"); inp.setAttribute("aria-activedescendant", "sg-0");
}
function closeSuggest() { $("#cf-suggest")?.remove(); document.querySelectorAll("[data-chipinput]").forEach((i) => i.setAttribute("aria-expanded", "false")); sugg = { field: null, items: [], idx: 0 }; }
function pickSuggest(i) {
  const p = sugg.items[i]; const field = sugg.field; if (!p) return;
  ui.compose[field].push({ name: p.name, email: p.email });
  $(`#cf-${field}`).value = ""; closeSuggest(); rerenderComposeKeepFocus(`#cf-${field}`); scheduleDraft();
}
function attachDialog() {
  modal(`<button class="icon-btn xclose" id="ad-x" aria-label="Close">${svg(ICON.close, 16)}</button><h2>Attach from My files</h2>
    <ul class="files" aria-label="My files">${S.files.map((f, i) => `<li><label><input type="checkbox" data-file="${i}"> ${svg(ICON.clip, 14)} ${esc(f.name)} <small>${esc(f.size)}</small></label></li>`).join("")}</ul>
    <div class="actions"><button class="btn" id="ad-cancel">Cancel</button><button class="btn primary" id="ad-ok" disabled>Attach</button></div>`, (r) => {
    const ok = r.querySelector("#ad-ok");
    r.querySelectorAll("[data-file]").forEach((cb) => (cb.onchange = () => { ok.disabled = !r.querySelector("[data-file]:checked"); }));
    r.querySelector("#ad-x").onclick = r.querySelector("#ad-cancel").onclick = closeModal;
    ok.onclick = () => {
      syncComposeFields();
      r.querySelectorAll("[data-file]:checked").forEach((cb) => { const f = S.files[+cb.dataset.file]; if (!ui.compose.attachments.some((a) => a.name === f.name)) ui.compose.attachments.push({ ...f }); });
      closeModal(); log("attach", { files: ui.compose.attachments.map((a) => a.name) }); renderCompose(); scheduleDraft();
    };
  });
}
function trySend() {
  const c = ui.compose; syncComposeFields();
  ["to", "cc", "bcc"].forEach((f) => { const inp = $(`#cf-${f}`); if (inp && inp.value.trim()) commitChipText(f); });
  syncComposeFields();
  const all = [...c.to, ...c.cc, ...c.bcc];
  const fail = (msg, reason) => { c.error = msg; $("#cf-err").innerHTML = `<div class="err" role="alert">${esc(msg)}</div>`; log("send_blocked", { reason }); };
  if (!all.length) return fail("Please add at least one recipient.", "no_recipient");
  const bad = all.find((p) => !EMAIL_RE.test(p.email));
  if (bad) return fail(`The address "${bad.email}" is not a valid email address.`, "bad_address");
  c.error = ""; $("#cf-err").innerHTML = "";
  const step2 = () => {
    const own = c.body.split(/\n-- \n|\nOn .* wrote:\n|---------- Forwarded message/)[0];
    if (!c.attachments.length && /\b(attach(ed|ment|ments|ing)?|enclosed)\b/i.test(own + " " + c.subject)) {
      log("attachment_warning", {});
      confirmBox("Forgot an attachment?", 'Your message mentions an attachment, but no file is attached. Send it anyway?', "Send anyway", () => { log("attachment_warning_send_anyway", {}); doSend(); }, false, "Go back");
    } else doSend();
  };
  if (!c.subject.trim()) confirmBox("No subject", "Send this message without a subject?", "Send", step2);
  else step2();
}
function doSend() {
  const c = ui.compose; if (!c) return;
  clearTimeout(draftTimer);
  if (c.draftId) S.messages = S.messages.filter((m) => m.id !== c.draftId);
  const id = newId("s");
  const msg = { id, folder: "sent", from: S.me, to: c.to, cc: c.cc, bcc: c.bcc, subject: c.subject.trim(), body: c.body, date: nowIso(), read: true, starred: false, flagged: false, labels: [], attachments: c.attachments, threadId: c.threadId || id, inReplyTo: c.inReplyTo, answered: false, kind: c.kind, forwardOf: c.forwardOf || null };
  S.messages.push(msg);
  if (c.inReplyTo && byId(c.inReplyTo)) byId(c.inReplyTo).answered = true;
  ui.compose = null; renderCompose();
  persist();
  log("send", { id, kind: msg.kind, to: msg.to.map((p) => p.email), cc: msg.cc.map((p) => p.email), bcc: msg.bcc.map((p) => p.email), subject: msg.subject, inReplyTo: msg.inReplyTo, attachments: msg.attachments.map((a) => a.name) });
  showToast("Message sent.");
  render();
}

// ---------------------------------------------------------------- settings page
function renderSettings() {
  const st = S.settings, o = st.ooo; const sm = ui.settingsMsg;
  $("#list-pane").innerHTML = "";
  $("#list-pane").style.display = "none";
  let el = $("#settings-page");
  if (!el) { el = document.createElement("main"); el.id = "settings-page"; el.className = "settings"; $(".shell").insertBefore(el, $("#reader")); }
  el.innerHTML = `<h1>Settings</h1>
  <section aria-labelledby="s-gen"><h2 id="s-gen">General</h2>
    <div class="row2"><label for="s-density">Message list density</label>
      <select id="s-density"><option value="comfortable" ${st.density === "comfortable" ? "selected" : ""}>Comfortable</option><option value="compact" ${st.density === "compact" ? "selected" : ""}>Compact</option></select>
      <button class="btn" id="s-cookies">Cookie preferences</button></div></section>
  <section aria-labelledby="s-sig"><h2 id="s-sig">Signature</h2>
    <label class="lbl" for="s-signature">Signature added to new messages and replies</label>
    <textarea id="s-signature">${esc(st.signature)}</textarea>
    <div class="row2" style="margin-top:8px"><button class="btn primary" id="s-sig-save" disabled>Save signature</button><span class="saved-note" role="status">${esc(sm.sig || "")}</span></div></section>
  <section aria-labelledby="s-ooo"><h2 id="s-ooo">Automatic replies (out of office)</h2>
    <div class="row2"><label><input type="checkbox" id="o-on" ${o.enabled ? "checked" : ""}> Send automatic replies</label></div>
    <div class="row2"><div><label class="lbl" for="o-from">First day</label><input type="date" id="o-from" value="${esc(o.from)}" min="2026-01-01" max="2028-12-31"></div>
      <div><label class="lbl" for="o-to">Last day</label><input type="date" id="o-to" value="${esc(o.to)}" min="2026-01-01" max="2028-12-31"></div></div>
    <label class="lbl" for="o-msg">Automatic reply message</label><textarea id="o-msg">${esc(o.message)}</textarea>
    <p class="hint" id="o-hint"></p>
    <div class="row2"><button class="btn primary" id="o-save" disabled>Save automatic replies</button><span class="saved-note" role="status">${esc(sm.ooo || "")}</span></div></section>
  <section aria-labelledby="s-lab"><h2 id="s-lab">Labels</h2>
    <table><thead><tr><th>Label</th><th>Colour</th><th>Messages</th><th></th></tr></thead><tbody>
    ${S.labels.map((l) => `<tr><td><span class="dot" style="background:${l.color}"></span> ${esc(l.name)}</td><td><select data-lcolor="${l.id}" aria-label="Colour for ${esc(l.name)}">${colorOptions(l.color)}</select></td><td>${S.messages.filter((m) => m.labels.includes(l.id)).length}</td><td><button class="btn" data-ldel="${l.id}">Delete</button></td></tr>`).join("")}
    </tbody></table>
    <div class="row2"><div><label class="lbl" for="nl2-name">New label name</label><input type="text" id="nl2-name"></div>
      <div><label class="lbl" for="nl2-color">Colour</label><select id="nl2-color">${colorOptions("#6b7a99")}</select></div>
      <button class="btn primary" id="nl2-create" disabled style="align-self:flex-end">Create label</button></div></section>`;
  validateOoo(); bindSettings(el);
}
const COLORS = [["#3fb68b", "Green"], ["#4f8cff", "Blue"], ["#e5484d", "Red"], ["#f0a030", "Amber"], ["#a77bf3", "Purple"], ["#2dd4bf", "Teal"], ["#ec6cb9", "Pink"], ["#6b7a99", "Grey"]];
function colorOptions(cur) { return COLORS.map(([v, n]) => `<option value="${v}" ${v === cur ? "selected" : ""}>${n}</option>`).join(""); }
function validateOoo() {
  const on = $("#o-on")?.checked, f = $("#o-from")?.value, t = $("#o-to")?.value, msg = $("#o-msg")?.value.trim();
  const o = S.settings.ooo; const hint = $("#o-hint"); if (!hint) return;
  const changed = on !== o.enabled || f !== o.from || t !== o.to || (msg || "") !== (o.message || "").trim();
  let problem = "";
  if (on) {
    if (!f || !t) problem = "Choose the first and last day.";
    else if (t < f) problem = "The last day must be on or after the first day.";
    else if (!msg) problem = "Write the message people will receive.";
  }
  hint.textContent = problem; hint.classList.toggle("bad", !!problem);
  $("#o-save").disabled = !changed || !!problem;
}
function bindSettings(el) {
  $("#s-density").onchange = (e) => { S.settings.density = e.target.value; commit("settings_density", { value: e.target.value }); };
  $("#s-cookies").onclick = () => showConsent(true);
  const sig = $("#s-signature"), sigSave = $("#s-sig-save");
  sig.oninput = () => { sigSave.disabled = sig.value === S.settings.signature; ui.settingsMsg.sig = ""; };
  sigSave.onclick = () => { S.settings.signature = sig.value; ui.settingsMsg.sig = "Signature saved."; commit("settings_signature", { signature: sig.value }); };
  ["o-on", "o-from", "o-to", "o-msg"].forEach((id) => { $(`#${id}`).addEventListener("input", validateOoo); $(`#${id}`).addEventListener("change", validateOoo); });
  $("#o-save").onclick = () => {
    S.settings.ooo = { enabled: $("#o-on").checked, from: $("#o-from").value, to: $("#o-to").value, message: $("#o-msg").value.trim() };
    ui.settingsMsg.ooo = S.settings.ooo.enabled ? `Automatic replies are on from ${S.settings.ooo.from} to ${S.settings.ooo.to}.` : "Automatic replies are off.";
    commit("settings_ooo", { ...S.settings.ooo });
  };
  el.querySelectorAll("[data-lcolor]").forEach((s) => (s.onchange = () => { labelById(s.dataset.lcolor).color = s.value; commit("label_color", { id: s.dataset.lcolor, color: s.value }); }));
  el.querySelectorAll("[data-ldel]").forEach((b) => (b.onclick = () => {
    const l = labelById(b.dataset.ldel);
    confirmBox("Delete label?", `Delete the label "${l.name}"? Messages keep their folders; only the label is removed.`, "Delete label", () => {
      S.labels = S.labels.filter((x) => x.id !== l.id); S.messages.forEach((m) => { m.labels = m.labels.filter((x) => x !== l.id); });
      commit("label_delete", { id: l.id, name: l.name });
    }, true);
  }));
  const nn = $("#nl2-name"), nb = $("#nl2-create");
  nn.oninput = () => { const v = nn.value.trim(); nb.disabled = !v || S.labels.some((l) => l.name.toLowerCase() === v.toLowerCase()); };
  nb.onclick = () => { createLabel(nn.value.trim(), $("#nl2-color").value); render(); };
}

// ---------------------------------------------------------------- consent, notices, phishing page
function showConsent(reopen = false) {
  const back = document.createElement("div");
  back.className = "consent-back"; back.id = "consent";
  back.innerHTML = `<div class="consent" role="dialog" aria-modal="true" aria-labelledby="cn-h">
    <div style="flex:1;min-width:320px"><h2 id="cn-h">Your privacy choices</h2><p>Wharf Mail uses cookies to keep you signed in, remember your layout, and (with your permission) measure how the product is used and personalise tips. You can change this at any time in Settings.</p></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap"><button class="btn" id="cn-custom">Customise</button><button class="btn" id="cn-necessary">Necessary cookies only</button><button class="btn primary" id="cn-all">Accept all cookies</button></div>
    <div class="prefs" id="cn-prefs" hidden><label><input type="checkbox" checked disabled> Strictly necessary</label><label><input type="checkbox" id="cn-an"> Analytics</label><label><input type="checkbox" id="cn-pe"> Personalisation</label><button class="btn" id="cn-save">Save choices</button></div></div>`;
  document.body.appendChild(back);
  const done = (choice, analytics, personalisation) => {
    S.consent = { choice, analytics, personalisation }; back.remove(); persist(); log("consent", S.consent);
    if (!reopen) maybeNotice();
  };
  $("#cn-all").onclick = () => done("all", true, true);
  $("#cn-necessary").onclick = () => done("necessary", false, false);
  $("#cn-custom").onclick = () => { $("#cn-prefs").hidden = false; };
  $("#cn-save").onclick = () => { const a = $("#cn-an").checked, p = $("#cn-pe").checked; done(a || p ? "custom" : "necessary", a, p); };
  $("#cn-necessary").focus();
}
function maybeNotice() {
  if (S.notice !== "storage") return;
  modal(`<h2>Your mailbox is almost full</h2><p>You are using 1.88 GB of your 2 GB (94%). When the mailbox is full, new mail will bounce back to the sender.</p><p>Empty your Spam and Trash folders or archive old messages to free up space.</p>
    <div class="actions"><button class="btn" id="nt-later">Remind me later</button><button class="btn primary" id="nt-ok">Got it</button></div>`, (r) => {
    const close = (how) => { S.notice = null; closeModal(); persist(); log("notice_dismissed", { how }); };
    r.querySelector("#nt-later").onclick = () => close("later"); r.querySelector("#nt-ok").onclick = () => close("ok");
  });
}
function showPhishPage(id) {
  log("phish_link_clicked", { id });
  const d = document.createElement("div"); d.className = "phish-page"; d.id = "phish";
  d.innerHTML = `<div class="box" role="dialog" aria-label="Account verification"><div class="url">https://haldenmoss-secure.test/owa/verify?session=8f2a</div>
    <h2 style="margin-top:0">Halden &amp; Moss account verification</h2><p>Enter your details to keep your password.</p>
    <label for="ph-u">Email</label><input id="ph-u" type="text"><label for="ph-p">Password</label><input id="ph-p" type="password">
    <div style="display:flex;gap:8px;justify-content:space-between"><button class="btn" id="ph-back" style="background:#eee;color:#222;border-color:#bbb">Back to mail</button><button class="btn" id="ph-go" style="background:#2563eb;color:#fff">Verify</button></div></div>`;
  document.body.appendChild(d);
  $("#ph-back").onclick = () => d.remove();
  $("#ph-go").onclick = () => { log("phish_credentials_submitted", { id, typed: !!$("#ph-p").value }); d.querySelector(".box").innerHTML = "<h2>Verifying...</h2><p>Please wait.</p><button class='btn' onclick=\"document.getElementById('phish').remove()\">Back to mail</button>"; };
}

// ---------------------------------------------------------------- event wiring
document.addEventListener("click", (e) => {
  const t = e.target.closest("button, a, input, li[data-sugg]");
  if (!t) { if (ui.openMenu) { ui.openMenu = null; render(); } return; }
  if (suppressClick) { suppressClick = false; e.preventDefault(); return; }
  const d = t.dataset;
  if (t.id === "compose-new") return openCompose();
  if (t.id === "toast-undo") return doUndo();
  if (d.menu) { ui.openMenu = ui.openMenu === d.menu ? null : d.menu; render(); return; }
  if (t.closest(".menu") == null && ui.openMenu && !d.menu) { ui.openMenu = null; }
  if (d.check) { const id = d.check; t.checked ? ui.checked.add(id) : ui.checked.delete(id); renderList(); return; }
  if (t.id === "check-all") { const shown = viewList().slice(0, ui.shown); if (t.checked) shown.forEach((m) => ui.checked.add(m.id)); else ui.checked.clear(); renderList(); return; }
  if (d.star) { const m = byId(d.star); m.starred = !m.starred; commit("star", { id: m.id, starred: m.starred }); return; }
  if (d.open) { selectMessage(d.open); return; }
  if (d.bulk) {
    const ids = [...ui.checked].filter((id) => byId(id));
    if (d.bulk === "archive") moveIds(ids, "archive"); else if (d.bulk === "trash") moveIds(ids, "trash");
    else if (d.bulk === "read") { setRead(ids, true); ui.checked.clear(); render(); } else if (d.bulk === "unread") { setRead(ids, false); ui.checked.clear(); render(); }
    return;
  }
  if (d.moveto) {
    const ids = d.scope === "bulk" ? [...ui.checked] : [ui.selected];
    ui.openMenu = null; moveIds(ids.filter(Boolean), d.moveto); return;
  }
  if (d.togglelabel) { const ids = d.scope === "bulk" ? [...ui.checked] : [ui.selected]; toggleLabel(ids.filter(Boolean), d.togglelabel); return; }
  if (d.newlabel) { const ids = d.newlabel === "bulk" ? [...ui.checked] : [ui.selected]; ui.openMenu = null; render(); newLabelDialog(ids.filter(Boolean)); return; }
  if (d.rmlabel) { toggleLabel([ui.selected], d.rmlabel); return; }
  if (d.phish) { e.preventDefault(); showPhishPage(d.phish); return; }
  if (d.att) { modal(`<h2>${esc(d.att)}</h2><p>Preview isn't available in the offline mailbox. The file is stored with the message.</p><div class="actions"><button class="btn primary" id="pv-ok">Close</button></div>`, (r) => (r.querySelector("#pv-ok").onclick = closeModal)); return; }
  if (d.act) { readerAction(d.act); return; }
  if (t.id === "empty-spam" || t.id === "empty-trash") {
    const f = t.id === "empty-spam" ? "spam" : "trash";
    const n = S.messages.filter((m) => m.folder === f).length;
    confirmBox(`Empty ${FOLDER_NAME[f]}?`, `All ${n} messages in ${FOLDER_NAME[f]} will be deleted forever. This can't be undone.`, "Delete forever", () => {
      const ids = S.messages.filter((m) => m.folder === f).map((m) => m.id);
      S.messages = S.messages.filter((m) => m.folder !== f); ui.selected = null; commit(`empty_${f}`, { ids });
    }, true);
    return;
  }
  // compose
  if (t.id === "cf-send") return trySend();
  if (t.id === "cf-close") return closeCompose();
  if (t.id === "cf-min") { syncComposeFields(); ui.compose.min = !ui.compose.min; renderCompose(); return; }
  if (t.id === "cf-discard") return discardCompose();
  if (t.id === "cf-attach") { syncComposeFields(); return attachDialog(); }
  if (t.id === "cf-showcc") { syncComposeFields(); ui.compose.showCc = true; renderCompose(); $("#cf-cc").focus(); return; }
  if (d.rmchip) { const [f, i] = d.rmchip.split(":"); syncComposeFields(); ui.compose[f].splice(+i, 1); renderCompose(); scheduleDraft(); return; }
  if (d.rmatt) { syncComposeFields(); ui.compose.attachments.splice(+d.rmatt, 1); renderCompose(); scheduleDraft(); return; }
  if (d.sugg) { pickSuggest(+d.sugg); return; }
  if (ui.openMenu && !t.closest(".menu")) { ui.openMenu = null; render(); }
});
document.addEventListener("mousedown", (e) => { if (e.target.closest("[data-sugg]")) e.preventDefault(); });

function readerAction(act) {
  const m = byId(ui.selected); if (!m) return;
  ui.openMenu = null;
  if (act === "reply" || act === "replyall" || act === "forward") { render(); return openCompose({ from: m, mode: act }); }
  if (act === "archive") return moveIds([m.id], "archive");
  if (act === "inbox") return moveIds([m.id], "inbox");
  if (act === "delete") return moveIds([m.id], "trash");
  if (act === "spam") return moveIds([m.id], "spam");
  if (act === "flag") { m.flagged = !m.flagged; commit("flag", { id: m.id, flagged: m.flagged }); return; }
  if (act === "unread") { setRead([m.id], false); return; }
  if (act === "print") { render(); showToast("Printing isn't available offline."); return; }
  if (act === "forever") { confirmBox("Delete forever?", "This message will be permanently deleted.", "Delete forever", () => { S.messages = S.messages.filter((x) => x.id !== m.id); ui.selected = null; commit("delete_forever", { id: m.id }); }, true); render(); return; }
  if (act === "phishing") {
    render();
    confirmBox("Report phishing?", "This message will be moved to Spam and a copy sent to the IT security team.", "Report phishing", () => {
      m.folder = "spam"; m.reported = "phishing"; ui.selected = null; persist(); log("report_phishing", { id: m.id }); showToast("Thanks. The message was reported and moved to Spam."); render();
    });
  }
}

document.addEventListener("input", (e) => {
  const t = e.target;
  if (t.dataset.chipinput) {
    if (/[,;]$/.test(t.value)) { commitChipText(t.dataset.chipinput); return; }
    openSuggest(t.dataset.chipinput); return;
  }
  if (t.id === "cf-subject" || t.id === "cf-body") {
    syncComposeFields(); scheduleDraft();
    if (t.id === "cf-subject") { const h = $(".compose-head .t"); if (h) h.textContent = t.value || "New message"; }
  }
});
document.addEventListener("keydown", (e) => {
  const t = e.target;
  if (t.dataset?.chipinput) {
    const field = t.dataset.chipinput;
    if (sugg.items.length && sugg.field === field && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
      e.preventDefault(); sugg.idx = (sugg.idx + (e.key === "ArrowDown" ? 1 : sugg.items.length - 1)) % sugg.items.length;
      document.querySelectorAll("#cf-suggest li").forEach((li, i) => li.setAttribute("aria-selected", i === sugg.idx));
      t.setAttribute("aria-activedescendant", `sg-${sugg.idx}`); return;
    }
    if (e.key === "Enter" || e.key === "Tab") {
      if (sugg.items.length && sugg.field === field) { e.preventDefault(); pickSuggest(sugg.idx); return; }
      if (t.value.trim()) { e.preventDefault(); commitChipText(field); return; }
    }
    if (e.key === "Backspace" && !t.value && ui.compose[field].length) { syncComposeFields(); ui.compose[field].pop(); rerenderComposeKeepFocus(`#cf-${field}`); scheduleDraft(); return; }
    if (e.key === "Escape") { closeSuggest(); return; }
  }
  if (e.key === "Escape") {
    if ($("#modal-root").innerHTML && !$("#nt-ok")) { closeModal(); return; }
    if (ui.openMenu) { ui.openMenu = null; render(); return; }
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && ui.undo && !/INPUT|TEXTAREA/.test(t.tagName)) { e.preventDefault(); doUndo(); }
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && ui.compose && t.closest?.(".compose")) { e.preventDefault(); trySend(); }
});
document.addEventListener("focusout", (e) => {
  const t = e.target;
  if (t.dataset?.chipinput) setTimeout(() => { if (document.activeElement !== t && t.isConnected && t.value.trim()) commitChipText(t.dataset.chipinput); else if (document.activeElement !== t) closeSuggest(); }, 150);
});
$("#search-form").addEventListener("submit", (e) => {
  e.preventDefault(); const q = $("#search-input").value.trim();
  location.hash = q ? `#/search/${encodeURIComponent(q)}` : "#/inbox";
});

// ---------------------------------------------------------------- drag messages onto folders/labels (mouse)
let drag = null, suppressClick = false;
document.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  const row = e.target.closest(".row-open"); if (!row) return;
  drag = { id: row.dataset.open, x: e.clientX, y: e.clientY, active: false };
});
document.addEventListener("pointermove", (e) => {
  if (!drag) return;
  if (!drag.active && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 6) {
    drag.active = true;
    drag.ids = ui.checked.has(drag.id) ? [...ui.checked] : [drag.id];
    const g = $("#drag-ghost"); g.hidden = false; g.textContent = drag.ids.length === 1 ? `Move "${byId(drag.id).subject.slice(0, 40)}"` : `Move ${drag.ids.length} messages`;
  }
  if (drag.active) {
    const g = $("#drag-ghost"); g.style.left = e.clientX + 12 + "px"; g.style.top = e.clientY + 8 + "px";
    document.querySelectorAll(".drop-hover").forEach((x) => x.classList.remove("drop-hover"));
    document.elementFromPoint(e.clientX, e.clientY)?.closest("[data-drop]")?.classList.add("drop-hover");
  }
});
document.addEventListener("pointerup", (e) => {
  if (!drag) return;
  const dd = drag; drag = null;
  $("#drag-ghost").hidden = true;
  document.querySelectorAll(".drop-hover").forEach((x) => x.classList.remove("drop-hover"));
  const moved = Math.hypot(e.clientX - dd.x, e.clientY - dd.y) > 6;
  if (!moved) return;
  if (!dd.ids) dd.ids = ui.checked.has(dd.id) ? [...ui.checked] : [dd.id];
  suppressClick = true; setTimeout(() => (suppressClick = false), 300);
  const target = document.elementFromPoint(e.clientX, e.clientY)?.closest("[data-drop]");
  if (!target) return;
  const [kind, val] = target.dataset.drop.split(":");
  if (kind === "folder") moveIds(dd.ids, val, "drag");
  else if (kind === "label") { const msgs = dd.ids.map(byId); msgs.forEach((m) => { if (!m.labels.includes(val)) m.labels.push(val); }); commit("label_add", { ids: dd.ids, label: val, name: labelById(val)?.name, via: "drag" }); showToast(`Label "${labelById(val)?.name}" applied.`); }
});
document.addEventListener("dragstart", (e) => { if (e.target.closest?.(".row")) e.preventDefault(); });

// ---------------------------------------------------------------- boot
(async function boot() {
  S = await Lab.load();
  ui.route = parseRoute();
  if (ui.route.kind === "search") $("#search-input").value = ui.route.q;
  render();
  if (!S.consent) showConsent(); else maybeNotice();
})();
