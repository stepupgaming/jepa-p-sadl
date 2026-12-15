// Builds seed.raw.json (raw inputs) for the Gridline spreadsheet. compute_seed.js then fills in every
// cell's computed value with engine.js and writes seed.json, the file the app loads:
//
//     node make_seed.ts && node compute_seed.js
//
// With `--out <dir>` it writes <dir>/seed.raw.json instead (compute_seed.js reads and writes beside itself).
// Deterministic: same output every run. A port of make_seed.py: the same random calls in the same order.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { EOL } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { pyRound } from "../../tools/pynum.ts";
import { PyRandom } from "../../tools/pyrandom.ts";

type Cell = { v: unknown } & Record<string, unknown>;
type Sheet = {
  id: string;
  name: string;
  cells: Record<string, Cell>;
  frozenRows: number;
  filter: null;
  charts: Record<string, unknown>[];
  hidden: boolean;
};

const HERE = dirname(fileURLToPath(import.meta.url));
const OUT = outDir(process.argv.slice(2)) ?? HERE;
const WORLD = JSON.parse(readFileSync(join(HERE, "..", "..", "world.json"), "utf8")) as {
  products: { sku: string; name: string; category: string; price: number; stock: number; supplier: string }[];
  employees: { name: string; dept: string }[];
};

function outDir(args: string[]): string | undefined {
  const i = args.indexOf("--out");
  if (i < 0) {
    return;
  }
  const dir = args[i + 1];
  if (!dir) {
    throw new Error("--out needs a folder");
  }
  return resolve(dir);
}

const rnd = new PyRandom(2026);
const COLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** COLS[i], failing loudly past Z. */
function col(i: number): string {
  const c = COLS[i];
  if (c === undefined) {
    throw new Error(`no column ${i}`);
  }
  return c;
}

/** A cell: the value, then the options given that are not None (false is kept). */
function cell(v: unknown, kw: Record<string, unknown> = {}): Cell {
  const d: Cell = { v };
  for (const [k, x] of Object.entries(kw)) {
    if (x !== null && x !== undefined) {
      d[k] = x;
    }
  }
  return d;
}

function sheet(sid: string, name: string, kw: Partial<Sheet> = {}): Sheet {
  return { id: sid, name, cells: {}, frozenRows: 0, filter: null, charts: [], hidden: false, ...kw };
}

const HEAD = "#2b3a33"; // header fill

// ---------- Sales 2026 ----------
const sales = sheet("s1", "Sales 2026");
let c = sales.cells;
["Product", "SKU", "Category", ...MONTHS, "Total"].forEach((h, i) => {
  c[`${col(i)}1`] = cell(h, { b: true, bg: HEAD });
});
const season: Record<string, number[]> = {
  Garden: [0.4, 0.5, 0.9, 1.3, 1.6, 1.7, 1.6, 1.4, 1.0, 0.7, 0.5, 0.4],
  Electrical: [1.3, 1.2, 1.0, 0.9, 0.8, 0.8, 0.8, 0.9, 1.0, 1.2, 1.4, 1.5],
  Paint: [0.6, 0.7, 1.1, 1.4, 1.4, 1.2, 1.1, 1.0, 1.1, 0.9, 0.7, 0.5],
};
WORLD.products.forEach((p, idx) => {
  const r = idx + 2;
  c[`A${r}`] = cell(p.name);
  c[`B${r}`] = cell(p.sku);
  c[`C${r}`] = cell(p.category);
  const base = rnd.randint(18, 70);
  const sea = season[p.category] ?? Array<number>(12).fill(1.0);
  for (let m = 0; m < 12; m++) {
    const units = Math.max(0, pyRound(base * (sea[m] as number) * rnd.uniform(0.75, 1.25)));
    c[`${col(3 + m)}${r}`] = cell(pyRound(units * p.price, 2), { f: "currency" });
  }
  c[`P${r}`] = cell(`=SUM(D${r}:O${r})`, { f: "currency", b: true });
});
const tr = WORLD.products.length + 2; // 32
c[`A${tr}`] = cell("Total", { b: true, bg: HEAD });
for (let m = 0; m < 13; m++) {
  const cl = col(3 + m);
  c[`${cl}${tr}`] = cell(`=SUM(${cl}2:${cl}${tr - 1})`, { f: "currency", b: true, bg: HEAD });
}
c[`A${tr + 2}`] = cell("Figures are net revenue in GBP, excluding VAT. Source: order system export 2026-12-01.");

// ---------- P&L 2026 ----------
const pl = sheet("s2", "P&L 2026");
c = pl.cells;
["Line", ...MONTHS, "Total"].forEach((h, i) => {
  c[`${col(i)}1`] = cell(h, { b: true, bg: HEAD });
});
const rows = ["Revenue", "Cost of goods", "Wages", "Rent", "Utilities", "Marketing", "Total costs", "Net profit"];
rows.forEach((name, i) => {
  c[`A${i + 2}`] = cell(name, { b: name === "Revenue" || name === "Total costs" || name === "Net profit" });
});
const util = [3400, 3300, 2900, 2500, 2100, 1900, 1900, 2000, 2300, 2700, 3100, 3500];
const mkt = [2000, 3500, 6000, 16_500, 9000, 4000, 3000, 11_000, 5000, 4500, 9500, 3000];
const wages = [38_000, 38_000, 38_000, 38_000, 39_500, 39_500, 39_500, 39_500, 39_500, 39_500, 41_000, 41_000];
for (let m = 0; m < 12; m++) {
  const cl = col(1 + m);
  c[`${cl}2`] = cell(`='Sales 2026'!${col(3 + m)}${tr}`, { f: "currency" });
  c[`${cl}3`] = cell(`=${cl}2*0.42`, { f: "currency" });
  c[`${cl}4`] = cell(wages[m], { f: "currency" });
  c[`${cl}5`] = cell(6800, { f: "currency" });
  c[`${cl}6`] = cell(util[m], { f: "currency" });
  c[`${cl}7`] = cell(mkt[m], { f: "currency" });
  c[`${cl}8`] = cell(`=SUM(${cl}3:${cl}7)`, { f: "currency", b: true });
  c[`${cl}9`] = cell(`=${cl}2-${cl}8`, { f: "currency", b: true });
}
// the broken April net profit (column E)
c.E9 = cell("=E2-#REF!", { f: "currency", b: true });
for (let r = 2; r < 10; r++) {
  c[`N${r}`] = cell(`=SUM(B${r}:M${r})`, { f: "currency", b: true });
}
c.A11 = cell("Margin %", { b: true });
for (let m = 0; m < 13; m++) {
  const cl = col(1 + m);
  c[`${cl}11`] = cell(`=IFERROR(${cl}9/${cl}2,0)`, { f: "percent" });
}
c.A13 = cell("Cost of goods is booked at 42% of revenue until the stock audit closes.");

// ---------- Budget 2027 ----------
const bud = sheet("s3", "Budget 2027");
c = bud.cells;
["Department", "Q1", "Q2", "Q3", "Q4", "Growth vs 2026", "Total"].forEach((h, i) => {
  c[`${col(i)}1`] = cell(h, { b: true, bg: HEAD });
});
const depts: [string, number[], number][] = [
  ["Operations", [41_000, 42_500, 43_000, 44_800], 0.031],
  ["Warehouse", [58_200, 60_100, 61_900, 66_400], 0.048],
  ["Sales", [36_500, 38_800, 37_200, 41_500], 0.062],
  ["Marketing", [14_200, 16_800, 15_400, 19_900], 0.12],
  ["Finance", [22_100, 22_100, 22_600, 22_600], 0.015],
  ["HR", [17_300, 17_900, 17_900, 18_400], 0.022],
  ["Engineering", [48_700, 51_200, 53_900, 55_100], 0.087],
  ["Support", [26_400, 26_900, 27_700, 28_300], 0.034],
  ["IT", [19_800, 21_300, 18_900, 24_200], 0.041],
  ["Facilities", [12_600, 12_100, 11_800, 13_900], -0.018],
];
depts.forEach(([d, qs, g], i) => {
  const r = i + 2;
  c[`A${r}`] = cell(d);
  for (let q = 0; q < 4; q++) {
    c[`${col(1 + q)}${r}`] = cell(qs[q], { f: "currency" });
  }
  c[`F${r}`] = cell(g); // deliberately unformatted decimals (task: format as %)
  c[`G${r}`] = cell(`=SUM(B${r}:E${r})`, { f: "currency", b: true });
});
const trB = depts.length + 2; // 12
c[`A${trB}`] = cell("Total", { b: true, bg: HEAD });
for (const cl of "BCDEG") {
  c[`${cl}${trB}`] = cell(`=SUM(${cl}2:${cl}${trB - 1})`, { f: "currency", b: true, bg: HEAD });
}
c.A15 = cell("Notes", { b: true });
c.A16 = cell("Warehouse Q4 includes the Kerrow Industrial racking contract renewal (£4,000).");
c.A17 = cell("Marketing Q2 covers the spring trade show.");
c.A18 = cell("Approved by Dmitri Castillo, Finance Manager, 2026-11-28.");

// ---------- Staff Rota ----------
const rota = sheet("s4", "Staff Rota");
c = rota.cells;
const days = ["Mon 14", "Tue 15", "Wed 16", "Thu 17", "Fri 18", "Sat 19", "Sun 20"];
c.A1 = cell("Warehouse & Support rota, week of 14 Dec 2026", { b: true });
["Name", "Team", ...days].forEach((h, i) => {
  c[`${col(i)}3`] = cell(h, { b: true, bg: HEAD });
});
const staff = WORLD.employees.filter((e) => e.dept === "Warehouse" || e.dept === "Support");
const shifts = ["Early", "Late", "Night", "Off"];
const pattern: Record<string, string[]> = {
  "Vera Yilmaz": ["Early", "Early", "Early", "Late", "Late", "Off", "Off"],
  "Ines Eriksen": ["Late", "Late", "Off", "Early", "Early", "Early", "Off"],
  "Vera Haddad": ["Early", "Early", "Early", "Early", "Early", "Off", "Off"],
  "Milo Ivers": ["Night", "Night", "Off", "Off", "Night", "Night", "Off"],
  "Hugo Haddad": ["Early", "Late", "Late", "Off", "Early", "Off", "Late"],
  "Yusuf Fontaine": ["Early", "Early", "Early", "Early", "Early", "Off", "Off"],
  "Sami Gallo": ["Late", "Off", "Early", "Late", "Late", "Late", "Off"],
  "Xenia Haddad": ["Off", "Early", "Late", "Early", "Off", "Early", "Early"],
};
const SHIFT_BG: Record<string, string> = { Early: "#1f3b57", Late: "#3d2f57", Night: "#1c1c3a" };
staff.forEach((e, i) => {
  const r = i + 4;
  c[`A${r}`] = cell(e.name);
  c[`B${r}`] = cell(e.dept);
  for (let d = 0; d < 7; d++) {
    // Python's pattern.get(name, [rnd.choice(shifts) for _ in range(7)]) builds the fallback (7 draws) every time
    const fallback = Array.from({ length: 7 }, () => rnd.choice(shifts));
    const s = (pattern[e.name] ?? fallback)[d] as string;
    c[`${col(2 + d)}${r}`] = cell(s, { bg: SHIFT_BG[s] });
  }
});
// the shift that needs cover: Ines Eriksen, Thu 17 Early (orange highlight, colour is the only cue)
const inesIndex = staff.findIndex((e) => e.name === "Ines Eriksen");
if (inesIndex < 0) {
  throw new Error("Ines Eriksen is not in the rota");
}
const inesRow = 4 + inesIndex;
c[`F${inesRow}`] = cell("Early", { bg: "#e69138" });
const last = 4 + staff.length;
c[`A${last + 1}`] = cell(
  "Key: highlighted orange = needs cover (sickness). Early 06:00-14:00, Late 14:00-22:00, Night 22:00-06:00."
);
c[`A${last + 2}`] = cell("Shifts per person", { b: true });
for (let i = 0; i < staff.length; i++) {
  const r = i + 4;
  c[`J${r}`] = cell(`=COUNTIF(C${r}:I${r},"<>Off")`);
}
c.J3 = cell("Shifts", { b: true, bg: HEAD });

// ---------- Products ----------
const prod = sheet("s5", "Products");
c = prod.cells;
["SKU", "Name", "Category", "Price", "Stock", "Supplier", "Stock value"].forEach((h, i) => {
  c[`${col(i)}1`] = cell(h, { b: true, bg: HEAD });
});
WORLD.products.forEach((p, i) => {
  const r = i + 2;
  c[`A${r}`] = cell(p.sku);
  c[`B${r}`] = cell(p.name);
  c[`C${r}`] = cell(p.category);
  c[`D${r}`] = cell(p.price, { f: "currency" });
  c[`E${r}`] = cell(p.stock);
  c[`F${r}`] = cell(p.supplier);
  c[`G${r}`] = cell(`=D${r}*E${r}`, { f: "currency" });
});
const n = WORLD.products.length + 2;
c[`F${n}`] = cell("Total stock value", { b: true });
c[`G${n}`] = cell(`=SUM(G2:G${n - 1})`, { f: "currency", b: true });

// ---------- Dashboard + hidden data ----------
const dash = sheet("s6", "Dashboard");
dash.cells.A1 = cell("Returns & orders dashboard (updated weekly)", { b: true });
dash.cells.A2 = cell("Data source: returns desk and web shop. Ask Yusuf Fontaine for the raw export.");
dash.charts = [
  {
    id: "ch1",
    title: "Returns by region, Nov 2026",
    type: "column",
    range: "'data_returns'!A1:G2",
    x: 20,
    y: 80,
    w: 560,
    h: 320,
  },
  {
    id: "ch2",
    title: "Web orders per month, 2026",
    type: "line",
    range: "'data_orders'!A1:M2",
    x: 600,
    y: 80,
    w: 600,
    h: 320,
  },
];
const dr = sheet("s7", "data_returns", { hidden: true });
const regions = ["North East", "Yorkshire", "Midlands", "Wales", "Scotland", "South West"];
const vals = [41, 67, 38, 22, 88, 53]; // Scotland highest; Wales lowest
dr.cells.A1 = cell("Region");
dr.cells.A2 = cell("Returns");
regions.forEach((g, i) => {
  dr.cells[`${col(1 + i)}1`] = cell(g);
  dr.cells[`${col(1 + i)}2`] = cell(vals[i]);
});
const dOrders = sheet("s8", "data_orders", { hidden: true });
const orders = [310, 295, 342, 388, 402, 377, 365, 351, 420, 515, 468, 433]; // peak in October
dOrders.cells.A1 = cell("Month");
dOrders.cells.A2 = cell("Web orders");
MONTHS.forEach((m, i) => {
  dOrders.cells[`${col(1 + i)}1`] = cell(m);
  dOrders.cells[`${col(1 + i)}2`] = cell(orders[i]);
});

const wb = {
  title: "Halden & Moss - 2026 operations workbook",
  owner: "E199",
  active: "s1",
  sheets: [sales, pl, bud, rota, prod, dash, dr, dOrders],
  nextSheet: 9,
  nextChart: 3,
};

/** json.dumps(x, indent=1) (ensure_ascii on), through Path.write_text (os.linesep line ends). */
const dumps = (x: unknown) =>
  JSON.stringify(x, null, 1)
    .replace(/[\u007f-￿]/g, (ch) => `\\u${ch.charCodeAt(0).toString(16).padStart(4, "0")}`)
    .replaceAll("\n", EOL);

mkdirSync(OUT, { recursive: true });
writeFileSync(join(OUT, "seed.raw.json"), dumps(wb), "utf8");
console.log("rows in rota", staff.length, "ines row", inesRow);
