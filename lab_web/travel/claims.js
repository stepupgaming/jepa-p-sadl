// Expenses: claims list, read-only claim view, receipts gallery. (Claim editing, receipt picker and mileage are NOT built yet.)
"use strict";
Views.claims = () => ({
  html: `<h1>Expense claims</h1><div class="card"><table><thead><tr><th>Ref</th><th>Title</th><th>Created</th><th>Lines</th><th>Status</th><th class="right">Total</th></tr></thead><tbody>
  ${S.claims.map((c) => `<tr class="clickable" data-go="#/claims/${c.id}"><td>${c.id}</td><td>${esc(c.title)}</td><td>${D.nice(c.created)}</td><td>${c.lines.length}</td><td>${chip(c.status)}</td><td class="right">${gbp(c.total)}</td></tr>`).join("")}
  </tbody></table></div>`,
});
Views.claim = (id) => {
  const c = S.claims.find((x) => x.id === id);
  if (!c) return { html: "<h1>Claim not found</h1>" };
  return {
    html: `<p><a href="#/claims">&larr; Expense claims</a></p><h1>${c.id}: ${esc(c.title)} ${chip(c.status)}</h1>
    ${c.comments.map((m) => `<div class="callout"><b>${esc(m.by)}</b>, ${D.nice(m.at)}: ${esc(m.text)}</div>`).join("")}
    <div class="card"><table class="lines"><thead><tr><th>Date</th><th>Category</th><th>Description</th><th class="right">Amount</th><th class="right">VAT</th><th>Receipt</th></tr></thead><tbody>
    ${c.lines.map((l) => `<tr><td>${D.nice(l.date)}</td><td>${esc(l.category)}</td><td>${esc(l.description)}</td><td class="right">${gbp(l.amount)}</td><td class="right">${gbp(l.vat)}</td><td>${l.receipt_id ? `<img class="thumb" alt="Receipt image" src="${S.receipts.find((r) => r.id === l.receipt_id)?.image}">` : esc(l.no_receipt_reason || "none")}</td></tr>`).join("") || '<tr><td colspan="6" class="muted">No lines yet.</td></tr>'}
    </tbody></table><p class="right"><b>Total ${gbp(c.total)}</b></p></div>`,
  };
};
Views.receipts = () => ({
  html: `<h1>Receipts</h1><div class="rgrid">${S.receipts.map((r) => `<button class="rcard" data-big="${r.image}"><img src="${r.image}" alt="Receipt image"><div class="fn">${esc(r.file)}</div><div class="up">Uploaded ${D.nice(r.uploaded)}</div></button>`).join("")}</div>`,
  after() {
    $$("[data-big]").forEach((b) => b.addEventListener("click", () => dialog({ title: "Receipt", body: `<img class="bigimg" src="${b.dataset.big}" alt="Receipt image">`, ok: null, cancel: "Close", wide: true })));
  },
});
Views.mileage = () => ({ html: `<h1>Mileage calculator</h1><p class="muted">Coming soon.</p>` });
