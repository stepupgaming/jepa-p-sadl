// node compute_seed.js [in=seed.raw.json] [out=seed.json]: fills every cell's computed value with engine.js
const fs = require("node:fs");
const path = require("node:path");
const Engine = require("./engine.js");
const inp = path.join(__dirname, process.argv[2] || "seed.raw.json");
const out = path.join(__dirname, process.argv[3] || "seed.json");
const wb = JSON.parse(fs.readFileSync(inp, "utf8"));
Engine.recalc(wb);
fs.writeFileSync(out, JSON.stringify(wb, null, 1));
for (const sh of wb.sheets) {
  const errs = Object.entries(sh.cells).filter(([, c]) => c.err).map(([a, c]) => `${a}=${c.c}`);
  console.log(sh.name, Object.keys(sh.cells).length, "cells", errs.length ? `errors: ${errs.join(" ")}` : "");
}
