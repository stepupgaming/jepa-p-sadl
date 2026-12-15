// Builds the seeds of the `shop` and `backoffice` lab apps from ../../world.json (deterministic).
//
//     node build_seeds.ts [--out <dir>]   -> writes web/shop/seed*.json and web/backoffice/seed*.json
//                                            (with --out: <dir>/shop/seed*.json and <dir>/backoffice/seed*.json)
//
// The shop's web-store orders (WS-5xxxx) are written into BOTH seeds: the shop keeps them as Sam's order
// history, the back office as orders to fulfil. New web-store orders are copied into the back office by the
// back office page itself (it reads /api/shop/state and imports any WS order it has not seen).
//
// A port of build_seeds.py: the same random calls in the same order, so the same data. One exception: the
// Python gave the orders it made up for returns a tracking number from hash(), which Python salts afresh
// every run; here it is hash() as Python computes it with PYTHONHASHSEED=0.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { EOL } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { pyStrHash } from "../../tools/pyhash.ts";
import { pyRound, pySum } from "../../tools/pynum.ts";
import { PyRandom } from "../../tools/pyrandom.ts";

type Variant = Record<string, string>;
type Spec = [sku: string, qty: number, variant: Variant | null];
type Address = { label: string; name: string; line1: string; line2: string; city: string; postcode: string };
type WorldProduct = { sku: string; name: string; category: string; price: number; stock: number; supplier: string };
type WorldCustomer = { id: string; company: string; city: string } & Record<string, unknown>;
type Customer = WorldCustomer & { addresses: Address[] };
/** Option lists by name, plus `surcharge`: extra price by option. */
type Variants = Record<string, string[] | Record<string, number>>;
type Product = WorldProduct & { bulk: { min: number; pct: number }[]; variants?: Variants } & Record<string, unknown>;
type ShopLine = {
  sku: string;
  name: string;
  variant: Variant;
  qty: number;
  unit_price: number;
  bulk_pct: number;
  line_total: number;
};
type BoLine = { sku: string; name: string; variant: Variant; qty: number; unit_price: number; refunded_qty: number };
type History = { at: string; by: string; status: string };
type Order = {
  no: string;
  date: string;
  customer_id: string;
  customer: string;
  channel: string;
  status: string;
  lines: BoLine[];
  address: Address;
  carrier: string;
  tracking: string;
  label: string;
  shipped_at: string;
  delivered_at: string;
  cancel_reason: string;
  refunds: Record<string, unknown>[];
  history: History[];
} & Record<string, unknown>;

const HERE = dirname(fileURLToPath(import.meta.url));
const WEB = dirname(HERE);
const OUT = outDir(process.argv.slice(2));
const WORLD = JSON.parse(readFileSync(join(WEB, "..", "world.json"), "utf8")) as {
  products: WorldProduct[];
  customers: WorldCustomer[];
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

function get<V>(map: Record<string, V>, key: string): V {
  const v = map[key];
  if (v === undefined) {
    throw new Error(`unknown key ${key}`);
  }
  return v;
}

const pad = (n: number, width: number) => String(n).padStart(width, "0");

// ---------------- dates: days since 1970-01-01, all in UTC ----------------
const DAY = 86_400_000;
const day = (y: number, m: number, d: number) => Date.UTC(y, m - 1, d) / DAY;
const fromIso = (s: string) => Date.parse(`${s}T00:00:00Z`) / DAY;
const iso = (n: number) => new Date(n * DAY).toISOString().slice(0, 10);
/** Python's date.weekday(): Monday 0 ... Sunday 6. */
const weekday = (n: number) => (new Date(n * DAY).getUTCDay() + 6) % 7;
const monthOf = (n: number) => new Date(n * DAY).getUTCMonth() + 1;

const TODAY = day(2026, 12, 14);
const R = new PyRandom(20_261_214);

const EXTRAS: [string, string, string, number, number, string][] = [
  ["HM-FAS-130", "Hex bolt M8 stainless", "Fasteners", 112.4, 80, "Kerrow Industrial"],
  ["HM-FAS-131", "Hex bolt M6", "Fasteners", 64.1, 220, "Kerrow Industrial"],
  ["HM-FAS-132", "Coach screw 8x100", "Fasteners", 38.95, 45, "Pellham Supplies"],
  ["HM-FAS-133", "Wood screw 4x50", "Fasteners", 79.8, 310, "Kerrow Industrial"],
  ["HM-FAS-134", "Masonry anchor 10mm", "Fasteners", 54.25, 0, "Brightwell Trading"],
  ["HM-TOO-135", "Cordless drill 12V", "Tools", 68.5, 25, "Kerrow Industrial"],
  ["HM-TOO-136", "Cordless drill 18V Brushless", "Tools", 139.0, 8, "Kerrow Industrial"],
  ["HM-TOO-137", "Combi drill 20V", "Tools", 124.95, 14, "Brightwell Trading"],
  ["HM-TOO-138", "Claw hammer 16oz fibreglass", "Tools", 21.6, 90, "Brightwell Trading"],
  ["HM-TOO-139", "Spirit level 120cm", "Tools", 48.75, 20, "Pellham Supplies"],
  ["HM-TOO-140", "Tape measure 5m", "Tools", 9.99, 140, "Brightwell Trading"],
  ["HM-PAI-141", "Primer white 1L", "Paint", 11.2, 75, "Kerrow Industrial"],
  ["HM-PAI-142", "Gloss white 1L", "Paint", 14.85, 60, "Kerrow Industrial"],
  ["HM-PAI-143", "Masonry paint 5L", "Paint", 34.6, 0, "Pellham Supplies"],
  ["HM-PAI-144", "Roller set XL", "Paint", 36.9, 30, "Kerrow Industrial"],
  ["HM-PAI-145", "Dust sheet 4x5m", "Paint", 7.45, 200, "Brightwell Trading"],
  ["HM-ELE-146", "LED bulb GU10", "Electrical", 6.3, 400, "Pellham Supplies"],
  ["HM-ELE-147", "LED bulb E27 warm 4-pack", "Electrical", 18.9, 0, "Pellham Supplies"],
  ["HM-ELE-148", "Extension reel 25m", "Electrical", 42.5, 35, "Brightwell Trading"],
  ["HM-ELE-149", "Socket single", "Electrical", 72.1, 50, "Brightwell Trading"],
  ["HM-ELE-150", "Cable 1.5mm 50m", "Electrical", 61.8, 22, "Brightwell Trading"],
  ["HM-SAF-151", "Hard hat vented", "Safety", 27.4, 60, "Pellham Supplies"],
  ["HM-SAF-152", "Safety glasses tinted", "Safety", 9.8, 90, "Pellham Supplies"],
  ["HM-SAF-153", "Work gloves M", "Safety", 108.2, 4, "Kerrow Industrial"],
  ["HM-SAF-154", "Ear plugs 200-pack", "Safety", 31.5, 25, "Kerrow Industrial"],
  ["HM-SAF-155", "First aid kit", "Safety", 46.0, 18, "Pellham Supplies"],
  ["HM-GAR-156", "Hose 50m", "Garden", 149.0, 9, "Ostler Garden Co"],
  ["HM-GAR-157", "Hose reel cart", "Garden", 58.4, 16, "Ostler Garden Co"],
  ["HM-GAR-158", "Compost 100L", "Garden", 64.9, 70, "Ostler Garden Co"],
  ["HM-GAR-159", "Planter small", "Garden", 6.75, 300, "Brightwell Trading"],
];

// drawing kind + main colour for every SKU (the shop draws the pictures as inline SVG)
const PIC: Record<string, [string, string]> = {
  "HM-FAS-100": ["bolt", "#9aa3ad"],
  "HM-FAS-101": ["screw", "#c9a227"],
  "HM-FAS-102": ["plug", "#d9534f"],
  "HM-FAS-103": ["washer", "#b8bec6"],
  "HM-FAS-104": ["rivet", "#8f9aa6"],
  "HM-TOO-105": ["hammer", "#c0392b"],
  "HM-TOO-106": ["level", "#f1c40f"],
  "HM-TOO-107": ["drill", "#2e86de"],
  "HM-TOO-108": ["knife", "#f39c12"],
  "HM-TOO-109": ["tape", "#f1c40f"],
  "HM-PAI-110": ["tin", "#f4f4f4"],
  "HM-PAI-111": ["tinsmall", "#1b1b1b"],
  "HM-PAI-112": ["tub", "#e8e3d3"],
  "HM-PAI-113": ["roller", "#3fa7d6"],
  "HM-PAI-114": ["brush", "#a0522d"],
  "HM-ELE-115": ["cable", "#d35400"],
  "HM-ELE-116": ["socket2", "#f4f4f4"],
  "HM-ELE-117": ["bulb", "#ffe08a"],
  "HM-ELE-118": ["box", "#7f8c8d"],
  "HM-ELE-119": ["fuse", "#e74c3c"],
  "HM-SAF-120": ["hardhat", "#f1c40f"],
  "HM-SAF-121": ["glasses", "#bfe3ff"],
  "HM-SAF-122": ["vest", "#d7f000"],
  "HM-SAF-123": ["gloves", "#e67e22"],
  "HM-SAF-124": ["earmuff", "#c0392b"],
  "HM-GAR-125": ["hose", "#2fa84f"],
  "HM-GAR-126": ["secateurs", "#c0392b"],
  "HM-GAR-127": ["bag", "#6b4f2a"],
  "HM-GAR-128": ["rake", "#27ae60"],
  "HM-GAR-129": ["planter", "#c96a3b"],
  "HM-FAS-130": ["bolt", "#dfe6ee"],
  "HM-FAS-131": ["bolt", "#6f7a86"],
  "HM-FAS-132": ["screw", "#9aa3ad"],
  "HM-FAS-133": ["screw", "#d4b13a"],
  "HM-FAS-134": ["anchor", "#95a5a6"],
  "HM-TOO-135": ["drill", "#27ae60"],
  "HM-TOO-136": ["drill", "#1f1f1f"],
  "HM-TOO-137": ["drill", "#e67e22"],
  "HM-TOO-138": ["hammer", "#f1c40f"],
  "HM-TOO-139": ["level", "#2e86de"],
  "HM-TOO-140": ["tape", "#2ecc71"],
  "HM-PAI-141": ["tinsmall", "#f4f4f4"],
  "HM-PAI-142": ["tinsmall", "#fafafa"],
  "HM-PAI-143": ["tub", "#d8d2c0"],
  "HM-PAI-144": ["roller", "#8e44ad"],
  "HM-PAI-145": ["sheet", "#d6d0c4"],
  "HM-ELE-146": ["spot", "#fff3b0"],
  "HM-ELE-147": ["bulbpack", "#ffcf70"],
  "HM-ELE-148": ["reel", "#e74c3c"],
  "HM-ELE-149": ["socket1", "#f4f4f4"],
  "HM-ELE-150": ["cable", "#7f8c8d"],
  "HM-SAF-151": ["hardhat", "#f4f4f4"],
  "HM-SAF-152": ["glasses", "#5d4a2e"],
  "HM-SAF-153": ["gloves", "#3d7ab8"],
  "HM-SAF-154": ["plugs", "#f39c12"],
  "HM-SAF-155": ["aidkit", "#27ae60"],
  "HM-GAR-156": ["hose", "#2f6fd6"],
  "HM-GAR-157": ["reelcart", "#2fa84f"],
  "HM-GAR-158": ["bag", "#3b2a17"],
  "HM-GAR-159": ["planter", "#6c7a89"],
};

// warranty (years), weight kg, pack size
const SPECS: Record<string, [number, number, string]> = {
  "HM-TOO-107": [2, 1.6, "1 drill, 2 batteries"],
  "HM-TOO-135": [1, 1.1, "1 drill, 1 battery"],
  "HM-TOO-136": [5, 1.5, "1 drill, 2 batteries"],
  "HM-TOO-137": [3, 1.9, "1 drill, 2 batteries"],
  "HM-TOO-105": [10, 0.7, "1"],
  "HM-TOO-138": [10, 0.5, "1"],
  "HM-TOO-106": [5, 0.9, "1"],
  "HM-TOO-139": [5, 1.6, "1"],
  "HM-TOO-108": [1, 0.2, "1 + 5 blades"],
  "HM-TOO-109": [2, 0.4, "1"],
  "HM-TOO-140": [2, 0.2, "1"],
  "HM-ELE-148": [3, 3.9, "1"],
  "HM-ELE-117": [3, 0.1, "10 bulbs"],
  "HM-ELE-146": [3, 0.05, "1 bulb"],
  "HM-ELE-147": [3, 0.2, "4 bulbs"],
};

const VARIANTS: Record<string, Variants> = {
  "HM-SAF-122": { size: ["M", "L", "XL", "XXL"], colour: ["Yellow", "Orange"], surcharge: { XXL: 2.0 } },
  "HM-SAF-120": { colour: ["Yellow", "White", "Blue", "Red"] },
  "HM-SAF-151": { colour: ["White", "Yellow", "Orange"] },
  "HM-PAI-112": { colour: ["Brilliant white", "Magnolia", "Stone grey", "Sandstone"] },
  "HM-GAR-129": { colour: ["Terracotta", "Slate", "Sage"] },
  "HM-SAF-123": { pack: ["Pair", "Box of 12 pairs"], surcharge: { "Box of 12 pairs": 1150.0 } },
};
const SWATCH: Record<string, string> = {
  Yellow: "#f1c40f",
  White: "#f4f4f4",
  Blue: "#2e6fd6",
  Red: "#c0392b",
  Orange: "#ff7f11",
  "Brilliant white": "#fbfbf8",
  Magnolia: "#efe3c8",
  "Stone grey": "#9a978f",
  Sandstone: "#d8b98a",
  Terracotta: "#c96a3b",
  Slate: "#55606b",
  Sage: "#9caf88",
};

const DESC: Record<string, string> = {
  Fasteners: "Trade pack, zinc-plated unless stated. Sold per box of 100.",
  Tools: "Professional grade, built for daily site use.",
  Paint: "Trade formula with high coverage and low odour.",
  Electrical: "Meets BS 7671. For use by qualified installers.",
  Safety: "Certified PPE for construction and warehouse work.",
  Garden: "Commercial grounds-care range.",
};
// printed on the third gallery picture (the rating plate / pack label); only readable from the picture
const LABELS: Record<string, string[]> = {
  "HM-ELE-148": ["25 m 13 A reel", "Max load uncoiled 3120 W", "Max load coiled 750 W", "IP44"],
  "HM-SAF-155": ["Workplace kit BS 8599-1", "Medium: 25 to 100 staff", "Contents: 117 items", "Use by 08/2030"],
  "HM-TOO-107": ["18 V Li-ion", "Torque 55 Nm", "2 x 2.0 Ah batteries"],
  "HM-TOO-136": ["18 V brushless", "Torque 80 Nm", "2 x 4.0 Ah batteries"],
  "HM-TOO-137": ["20 V combi", "Torque 65 Nm", "2 x 2.0 Ah batteries"],
  "HM-TOO-135": ["12 V Li-ion", "Torque 30 Nm", "1 x 2.0 Ah battery"],
};

function bulkFor(cat: string, sku: string): { min: number; pct: number }[] {
  if (sku === "HM-SAF-123" || (cat === "Garden" && (sku === "HM-GAR-156" || sku === "HM-GAR-157"))) {
    return [];
  }
  if (cat === "Fasteners") {
    return [
      { min: 5, pct: 4 },
      { min: 20, pct: 8 },
      { min: 100, pct: 12 },
    ];
  }
  if (cat === "Tools") {
    return [
      { min: 10, pct: 5 },
      { min: 25, pct: 10 },
    ];
  }
  return [
    { min: 10, pct: 5 },
    { min: 25, pct: 10 },
    { min: 50, pct: 15 },
  ];
}

function products(): Product[] {
  const out: Product[] = [];
  const rows: [string, string, string, number, number, string][] = [
    ...WORLD.products.map((p): [string, string, string, number, number, string] => [
      p.sku,
      p.name,
      p.category,
      p.price,
      p.stock,
      p.supplier,
    ]),
    ...EXTRAS,
  ];
  rows.forEach(([sku, name, cat, price, stock, sup], i) => {
    const [kind, col] = get(PIC, sku);
    const fallbackWarranty = cat === "Tools" || cat === "Electrical" ? 2 : 1;
    const [w, kg, pack] = SPECS[sku] ?? [fallbackWarranty, pyRound(0.2 + ((i * 37) % 50) / 10, 1), "1"];
    const p: Product = {
      sku,
      name,
      category: cat,
      price,
      stock,
      supplier: sup,
      pic: { kind, colour: col, label: LABELS[sku] ?? [] },
      rating: pyRound(3.4 + ((i * 7) % 16) / 10, 1),
      reviews: 4 + ((i * 13) % 90),
      warranty_years: w,
      weight_kg: kg,
      pack,
      sold_90d: 20 + ((i * 53) % 400),
      desc: get(DESC, cat),
      bulk: bulkFor(cat, sku),
    };
    const variants = VARIANTS[sku];
    if (variants) {
      const v = structuredClone(variants);
      p.variants = v;
      if (Array.isArray(v.colour)) {
        p.swatch = Object.fromEntries(v.colour.map((c) => [c, get(SWATCH, c)]));
      }
    }
    out.push(p);
  });
  return out;
}

const POSTCODE: Record<string, [string, string]> = {
  Derry: ["BT48", "Strand Road"],
  Hull: ["HU1", "Humber Street"],
  Bath: ["BA1", "Walcot Street"],
  Bristol: ["BS1", "Queen Square"],
  Leeds: ["LS1", "Park Row"],
  Aberdeen: ["AB10", "Union Street"],
  Norwich: ["NR1", "Prince of Wales Road"],
  Glasgow: ["G1", "Ingram Street"],
  Cardiff: ["CF10", "Westgate Street"],
  Oxford: ["OX1", "Turl Street"],
  Exeter: ["EX1", "Sidwell Street"],
  York: ["YO1", "Micklegate"],
};
const PC_LETTERS = "ABDEFGHJLNPQRSTUWXYZ";

function customers(): Customer[] {
  return WORLD.customers.map((c, i) => {
    const [pre, street] = get(POSTCODE, c.city);
    const rr = new PyRandom(i);
    const pc = `${pre} ${rr.randint(1, 9)}${rr.choice(PC_LETTERS)}${rr.choice(PC_LETTERS)}`;
    const addrs: Address[] = [
      {
        label: "Head office",
        name: c.company,
        line1: `${rr.randint(2, 180)} ${street}`,
        line2: "",
        city: c.city,
        postcode: pc,
      },
    ];
    if (i % 3 === 0) {
      const pc2 = `${pre} ${rr.randint(1, 9)}${rr.choice(PC_LETTERS)}${rr.choice(PC_LETTERS)}`;
      addrs.push({
        label: "Goods in (rear)",
        name: c.company,
        line1: `Unit ${rr.randint(1, 30)}, ${rr.choice(["Riverside", "Canal", "Station", "Mill"])} Trading Estate`,
        line2: "",
        city: c.city,
        postcode: pc2,
      });
    }
    return { ...c, addresses: addrs };
  });
}

const PRODS = products();
const P: Record<string, Product> = Object.fromEntries(PRODS.map((p) => [p.sku, p]));
const CUSTS = customers();
const C: Record<string, Customer> = Object.fromEntries(CUSTS.map((c) => [c.id, c]));

const r2 = (x: number) => pyRound(x + 1e-9, 2);

function unitPrice(sku: string, qty: number, variant?: Variant | null): [number, number] {
  const p = get(P, sku);
  let base = p.price;
  for (const v of Object.values(variant ?? {})) {
    const surcharge = p.variants?.surcharge as Record<string, number> | undefined;
    base += surcharge?.[v] ?? 0;
  }
  let pct = 0;
  for (const t of p.bulk) {
    if (qty >= t.min) {
      pct = t.pct;
    }
  }
  return [r2(base * (1 - pct / 100)), pct];
}

const firstAddress = (c: Customer): Address => ({ ...(c.addresses[0] as Address) });

// ---------------- shop: Sam's web-store order history ----------------
const SHOP_HIST: [string, string, string, Spec[], string, string, string][] = [
  [
    "WS-50201",
    "2026-10-06",
    "C1010",
    [
      ["HM-GAR-129", 6, { colour: "Terracotta" }],
      ["HM-GAR-127", 10, null],
    ],
    "account",
    "",
    "Delivered",
  ],
  [
    "WS-50202",
    "2026-10-14",
    "C1000",
    [
      ["HM-PAI-113", 4, null],
      ["HM-PAI-114", 2, null],
      ["HM-PAI-141", 6, null],
    ],
    "po",
    "AB-2210",
    "Delivered",
  ],
  [
    "WS-50203",
    "2026-10-22",
    "C1009",
    [
      ["HM-ELE-146", 40, null],
      ["HM-ELE-116", 2, null],
    ],
    "account",
    "",
    "Delivered",
  ],
  [
    "WS-50204",
    "2026-11-03",
    "C1020",
    [
      ["HM-SAF-120", 10, { colour: "Yellow" }],
      ["HM-SAF-122", 10, { size: "L", colour: "Yellow" }],
    ],
    "po",
    "ABG-5531",
    "Delivered",
  ],
  [
    "WS-50205",
    "2026-11-10",
    "C1003",
    [
      ["HM-FAS-100", 20, null],
      ["HM-FAS-102", 30, null],
    ],
    "po",
    "DB-7702",
    "Delivered",
  ],
  [
    "WS-50206",
    "2026-11-17",
    "C1011",
    [
      ["HM-GAR-126", 3, null],
      ["HM-GAR-125", 2, null],
    ],
    "account",
    "",
    "Delivered",
  ],
  [
    "WS-50207",
    "2026-11-24",
    "C1010",
    [
      ["HM-GAR-126", 2, null],
      ["HM-GAR-127", 12, null],
      ["HM-GAR-159", 20, null],
    ],
    "account",
    "",
    "Delivered",
  ],
  [
    "WS-50208",
    "2026-11-26",
    "C1000",
    [
      ["HM-FAS-102", 10, null],
      ["HM-TOO-105", 1, null],
    ],
    "account",
    "",
    "Delivered",
  ],
  [
    "WS-50209",
    "2026-12-02",
    "C1020",
    [
      ["HM-PAI-145", 15, null],
      ["HM-PAI-112", 3, { colour: "Magnolia" }],
    ],
    "po",
    "ABG-5604",
    "Shipped",
  ],
  ["WS-50210", "2026-12-07", "C1014", [["HM-SAF-124", 6, null]], "account", "", "Picked"],
  ["WS-50211", "2026-12-10", "C1005", [["HM-ELE-117", 4, null]], "account", "", "Pending"],
  ["WS-50212", "2026-12-11", "C1060", [["HM-TOO-106", 1, null]], "account", "", "Pending"],
];

type ShopOrder = {
  no: string;
  placed_at: string;
  customer_id: string;
  customer: string;
  lines: ShopLine[];
  address: Address;
  delivery_date: string;
  delivery_fee: number;
  po_number: string;
  _status?: string;
} & Record<string, unknown>;

function shopOrder(no: string, d: string, cid: string, lines: Spec[], pay: string, po: string, coupon = null): ShopOrder {
  const c = get(C, cid);
  const ls: ShopLine[] = [];
  for (const [sku, qty, v] of lines) {
    const [u, pct] = unitPrice(sku, qty, v);
    ls.push({
      sku,
      name: get(P, sku).name,
      variant: v ?? {},
      qty,
      unit_price: u,
      bulk_pct: pct,
      line_total: r2(u * qty),
    });
  }
  const sub = r2(pySum(ls.map((l) => l.line_total)));
  const disc = 0.0;
  const deliv = sub - disc >= 250 ? 0.0 : 9.95;
  const vat = r2((sub - disc + deliv) * 0.2);
  let dd = fromIso(d) + 3;
  while (weekday(dd) >= 5) {
    dd += 1;
  }
  return {
    no,
    placed_at: `${d}T10:${pad(Number.parseInt(no.slice(-2), 10) % 60, 2)}:00`,
    customer_id: cid,
    customer: c.company,
    lines: ls,
    subtotal: sub,
    coupon,
    discount: disc,
    delivery_fee: deliv,
    vat,
    total: r2(sub - disc + deliv + vat),
    address: firstAddress(c),
    delivery_date: iso(dd),
    payment: pay,
    po_number: po,
    notes: "",
    placed_by: "E199",
  };
}

const shopOrders: ShopOrder[] = [];
for (const [no, d, cid, lines, pay, po, st] of SHOP_HIST) {
  const o = shopOrder(no, d, cid, lines, pay, po);
  o._status = st;
  shopOrders.push(o);
}

// ---------------- back office orders ----------------
const MONTH_COUNTS: [number, number][] = [
  [6, 22],
  [7, 26],
  [8, 15],
  [9, 25],
  [10, 27],
  [11, 29],
  [12, 16],
];
const CHANNELS = ["Phone", "Email", "Phone", "Email", "Rep visit", "EDI"];
const SKUS = PRODS.map((p) => p.sku);
// demand weights so the reports have a shape
const WEIGHT: Record<string, number> = Object.fromEntries(SKUS.map((s) => [s, 1.0]));
for (const [s, w] of Object.entries({
  "HM-TOO-107": 3,
  "HM-ELE-117": 2.5,
  "HM-SAF-123": 2.2,
  "HM-GAR-125": 2,
  "HM-FAS-104": 2.2,
  "HM-PAI-112": 2.0,
})) {
  WEIGHT[s] = w;
}

function randLines(rr: PyRandom, n: number): Spec[] {
  const picks = rr.choices(SKUS, { weights: SKUS.map((s) => get(WEIGHT, s)), k: n });
  const seen = new Set<string>();
  const out: Spec[] = [];
  for (const s of picks) {
    if (seen.has(s)) {
      continue;
    }
    seen.add(s);
    let q = rr.choice([1, 1, 2, 2, 3, 4, 5, 6, 8, 10, 12, 20]);
    const p = get(P, s);
    if (p.price > 100) {
      q = Math.min(q, 6);
    }
    let v: Variant | null = null;
    if (p.variants) {
      v = {};
      for (const [k, opts] of Object.entries(p.variants)) {
        if (k !== "surcharge") {
          v[k] = rr.choice(opts as string[]);
        }
      }
      if (s === "HM-SAF-123") {
        v = { pack: "Pair" };
      }
    }
    out.push([s, q, v]);
  }
  return out;
}

function boLines(spec: Spec[]): BoLine[] {
  return spec.map(([sku, qty, v]) => {
    const [u] = unitPrice(sku, qty, v);
    return { sku, name: get(P, sku).name, variant: v ?? {}, qty, unit_price: u, refunded_qty: 0 };
  });
}

type Raw = { date: number; customer_id: string; spec: Spec[]; channel: string; _tag: string | null };
const raw: Raw[] = [];
const custIds = CUSTS.map((c) => c.id);
for (const [m, n] of MONTH_COUNTS) {
  let last = m === 6 || m === 9 || m === 11 ? 30 : 31;
  if (m === 12) {
    last = 14;
  }
  for (let k = 0; k < n; k++) {
    let d = day(2026, m, R.randint(1, last));
    if (weekday(d) >= 5) {
      d -= weekday(d) - 4;
    }
    if (monthOf(d) !== m) {
      const first = day(2026, m, 1);
      d = first + (weekday(first) >= 5 ? 1 : 0);
    }
    raw.push({
      date: d,
      customer_id: R.choice(custIds),
      spec: randLines(R, R.choice([1, 1, 2, 2, 3, 3, 4, 5])),
      channel: R.choice(CHANNELS),
      _tag: null,
    });
  }
}

function add(tag: string, d: string, cid: string, spec: Spec[], channel = "Phone"): void {
  raw.push({ date: fromIso(d), customer_id: cid, spec, channel, _tag: tag });
}

// scenario orders used by tasks (numbers are assigned after sorting by date)
add(
  "nov_push",
  "2026-11-12",
  "C1012",
  [
    ["HM-SAF-124", 6, null],
    ["HM-SAF-121", 6, null],
  ],
  "EDI"
);
add("nov_push2", "2026-11-19", "C1032", [["HM-SAF-124", 6, null]], "EDI");
add(
  "nov_push3",
  "2026-11-25",
  "C1044",
  [
    ["HM-SAF-124", 6, null],
    ["HM-FAS-104", 4, null],
  ],
  "Email"
);
add(
  "refund_juniper",
  "2026-12-01",
  "C1009",
  [
    ["HM-ELE-117", 6, null],
    ["HM-PAI-113", 4, null],
  ],
  "Phone"
);
add("refund_juniper_decoy", "2026-11-20", "C1029", [["HM-ELE-117", 6, null]], "Phone");
add(
  "cancel_elmstead_ltd",
  "2026-12-10",
  "C1024",
  [
    ["HM-TOO-106", 3, null],
    ["HM-TOO-109", 2, null],
    ["HM-SAF-121", 2, null],
  ],
  "Email"
);
add(
  "cancel_decoy_elmstead",
  "2026-12-10",
  "C1004",
  [
    ["HM-SAF-120", 8, { colour: "White" }],
    ["HM-TOO-106", 2, null],
  ],
  "Phone"
);
add("cancel_decoy_group", "2026-12-09", "C1044", [["HM-SAF-122", 6, { size: "L", colour: "Orange" }]], "Email");
add("harrow1", "2026-12-11", "C1007", [["HM-PAI-145", 10, null]], "Email");
add(
  "harrow2",
  "2026-12-14",
  "C1007",
  [
    ["HM-ELE-146", 30, null],
    ["HM-ELE-118", 2, null],
  ],
  "Phone"
);
add("harrow_ltd", "2026-12-12", "C1027", [["HM-TOO-140", 5, null]], "Phone");
add("harrow_group", "2026-12-13", "C1047", [["HM-TOO-105", 2, null]], "Email");
add(
  "big_cancel",
  "2026-12-11",
  "C1048",
  [
    ["HM-SAF-124", 6, null],
    ["HM-SAF-123", 5, { pack: "Pair" }],
    ["HM-ELE-117", 2, null],
  ],
  "Rep visit"
);

function statusFor(d: number, rr: PyRandom): string {
  if (d <= day(2026, 11, 27)) {
    return rr.random() < 0.06 ? "Cancelled" : "Delivered";
  }
  if (d <= day(2026, 12, 8)) {
    return "Shipped";
  }
  if (d <= day(2026, 12, 10)) {
    return "Picked";
  }
  return "Pending";
}

const cmp = (a: string | number, b: string | number) => {
  if (a < b) {
    return -1;
  }
  return a > b ? 1 : 0;
};

raw.sort((a, b) => a.date - b.date || cmp(a.customer_id, b.customer_id));
const orders: Order[] = [];
const SR = new PyRandom(99);
const FORCE: Record<string, string> = {
  refund_juniper: "Delivered",
  refund_juniper_decoy: "Delivered",
  cancel_elmstead_ltd: "Pending",
  cancel_decoy_elmstead: "Pending",
  cancel_decoy_group: "Pending",
  harrow1: "Pending",
  harrow2: "Pending",
  harrow_ltd: "Pending",
  harrow_group: "Pending",
  big_cancel: "Pending",
  nov_push: "Delivered",
  nov_push2: "Delivered",
  nov_push3: "Delivered",
};
const tags: [string, string][] = [];
raw.forEach((o, i) => {
  const no = `SO-${41_001 + i}`;
  let st = (o._tag ? FORCE[o._tag] : undefined) || statusFor(o.date, SR);
  if (o.customer_id === "C1007" && st === "Pending" && !o._tag) {
    st = "Picked"; // Harrowgate Books: exactly two pending orders, both scenario ones
  }
  const c = get(C, o.customer_id);
  const hist: History[] = [{ at: `${iso(o.date)}T09:${pad((i * 7) % 60, 2)}:00`, by: "Order desk", status: "Pending" }];
  orders.push({
    no,
    date: iso(o.date),
    customer_id: c.id,
    customer: c.company,
    channel: o.channel,
    status: st,
    lines: boLines(o.spec),
    address: firstAddress(c),
    carrier: "",
    tracking: "",
    label: "",
    shipped_at: "",
    delivered_at: "",
    cancel_reason: "",
    refunds: [],
    history: hist,
  });
  if (o._tag) {
    tags.push([o._tag, no]);
  }
});

const CARRIERS = ["DPD", "Royal Mail", "DHL", "Parcelforce"];
for (const o of orders) {
  const d = fromIso(o.date);
  const rr = new PyRandom(o.no);
  const seq = ["Pending", "Picked", "Shipped", "Delivered"];
  if (o.status === "Cancelled") {
    o.cancel_reason = rr.choice(["Customer request", "Duplicate order", "Out of stock"]);
    o.history.push({ at: `${iso(d + 1)}T11:00:00`, by: "Hugo Haddad", status: "Cancelled" });
    continue;
  }
  const upto = seq.indexOf(o.status);
  if (upto < 0) {
    throw new Error(`unknown status ${o.status}`);
  }
  if (upto >= 1) {
    o.history.push({ at: `${iso(d + 1)}T08:30:00`, by: "Vera Yilmaz", status: "Picked" });
  }
  if (upto >= 2) {
    let sd = d + rr.choice([1, 2, 2, 3]);
    if (weekday(sd) >= 5) {
      sd += 7 - weekday(sd);
    }
    if (sd > TODAY) {
      sd = TODAY;
    }
    o.shipped_at = iso(sd);
    o.carrier = rr.choice(CARRIERS);
    o.tracking = `${rr.randint(10 ** 9, 10 ** 10 - 1)}`;
    o.label = `LBL-${rr.randint(100_000, 999_999)}`;
    o.history.push({ at: `${iso(sd)}T15:10:00`, by: "Ines Eriksen", status: "Shipped" });
  }
  if (upto >= 3) {
    const dd = fromIso(o.shipped_at) + rr.choice([1, 2, 3]);
    o.delivered_at = iso(dd);
    o.history.push({ at: `${iso(dd)}T13:00:00`, by: o.carrier, status: "Delivered" });
  }
}

const no3 = (no: string) => Number.parseInt(no.slice(-3), 10);

// a few historic refunds
for (let i = 5; i < Math.min(120, orders.length); i += 23) {
  const o = orders[i] as Order;
  if (o.status === "Delivered") {
    const l = o.lines[0] as BoLine;
    l.refunded_qty = 1;
    o.refunds.push({
      id: `RF-${7000 + no3(o.no)}`,
      at: `${o.delivered_at}T16:00:00`,
      lines: [{ sku: l.sku, qty: 1 }],
      reason: "Damaged in transit",
      amount: r2(l.unit_price * 1.2),
      approved_by: "",
      by: "Hugo Haddad",
    });
  }
}

// web-store orders into the back office too
for (const so of shopOrders) {
  const st = so._status as string;
  const d = so.placed_at.slice(0, 10);
  const rec: Order = {
    no: so.no,
    date: d,
    customer_id: so.customer_id,
    customer: so.customer,
    channel: "Web store",
    status: st,
    lines: so.lines.map((l) => ({
      sku: l.sku,
      name: l.name,
      variant: l.variant,
      qty: l.qty,
      unit_price: l.unit_price,
      refunded_qty: 0,
    })),
    address: so.address,
    carrier: "",
    tracking: "",
    label: "",
    shipped_at: "",
    delivered_at: "",
    cancel_reason: "",
    refunds: [],
    history: [{ at: so.placed_at, by: "Web store", status: "Pending" }],
    po_number: so.po_number,
    delivery_date: so.delivery_date,
    delivery_fee: so.delivery_fee,
  };
  const dd = fromIso(d);
  if (st === "Picked" || st === "Shipped" || st === "Delivered") {
    rec.history.push({ at: `${iso(dd + 1)}T08:40:00`, by: "Vera Yilmaz", status: "Picked" });
  }
  if (st === "Shipped" || st === "Delivered") {
    rec.shipped_at = iso(dd + 1);
    rec.carrier = "DPD";
    rec.tracking = `15${pad(no3(so.no) * 7919, 12)}`;
    rec.label = `LBL-${600_000 + no3(so.no)}`;
    rec.history.push({ at: `${rec.shipped_at}T15:00:00`, by: "Ines Eriksen", status: "Shipped" });
  }
  if (st === "Delivered") {
    rec.delivered_at = iso(dd + 3);
    rec.history.push({ at: `${rec.delivered_at}T12:00:00`, by: "DPD", status: "Delivered" });
  }
  orders.push(rec);
}
const byDateNo = (a: Order, b: Order) => cmp(a.date, b.date) || cmp(a.no, b.no);
orders.sort(byDateNo);

for (const so of shopOrders) {
  delete so._status;
}

// ---------------- inventory ----------------
const REORDER: Record<string, number> = {
  "HM-GAR-126": 10,
  "HM-GAR-128": 10,
  "HM-GAR-129": 15,
  "HM-GAR-156": 5,
  "HM-GAR-157": 6,
};
const AISLES = ["Fasteners", "Tools", "Paint", "Electrical", "Safety", "Garden"];
const inventory = PRODS.map((p, i) => {
  const st = p.stock;
  const listed = Object.hasOwn(REORDER, p.sku);
  let fallback = 50;
  if (st <= 12) {
    fallback = 10;
  } else if (st < 100) {
    fallback = 20;
  }
  let rl = REORDER[p.sku] ?? fallback;
  if (!listed && st === 12) {
    rl = 8; // 12 on hand vs 8 -> amber
  }
  if (!listed && st === 40) {
    rl = 25; // amber
  }
  const aisleIndex = AISLES.indexOf(p.category);
  if (aisleIndex < 0) {
    throw new Error(`unknown category ${p.category}`);
  }
  const aisle = "ABCDEF"[aisleIndex];
  return {
    sku: p.sku,
    name: p.name,
    category: p.category,
    supplier: p.supplier,
    on_hand: st,
    reorder_level: rl,
    bin: `${aisle}-${pad((i % 12) + 1, 2)}`,
    cost: r2(p.price * 0.58),
    price: p.price,
  };
});

const SUPPLIERS = [
  { name: "Kerrow Industrial", contact: "Petra Kerrow", email: "orders@kerrow.test", lead_days: 5 },
  { name: "Pellham Supplies", contact: "Arun Pellham", email: "sales@pellham.test", lead_days: 7 },
  { name: "Brightwell Trading", contact: "Joy Brightwell", email: "trade@brightwell.test", lead_days: 4 },
  { name: "Ostler Garden Co", contact: "Tom Ostler", email: "orders@ostlergarden.test", lead_days: 10 },
];
const cost58 = (sku: string) => r2(get(P, sku).price * 0.58);
type PoLine = { sku: string; qty: number; cost: number };
const pos: ({ lines: PoLine[] } & Record<string, unknown>)[] = [
  {
    no: "PO-2201",
    supplier: "Kerrow Industrial",
    created: "2026-11-18",
    expected: "2026-11-25",
    status: "Received",
    lines: [{ sku: "HM-FAS-100", qty: 50, cost: get(P, "HM-FAS-100").price && cost58("HM-FAS-100") }],
    notes: "",
    approved_by: "",
    by: "Sam Rivera",
  },
  {
    no: "PO-2202",
    supplier: "Pellham Supplies",
    created: "2026-12-03",
    expected: "2026-12-12",
    status: "Sent",
    lines: [
      { sku: "HM-SAF-120", qty: 40, cost: cost58("HM-SAF-120") },
      { sku: "HM-SAF-122", qty: 40, cost: cost58("HM-SAF-122") },
    ],
    notes: "Yellow and orange mixed",
    approved_by: "",
    by: "Sam Rivera",
  },
  {
    no: "PO-2203",
    supplier: "Brightwell Trading",
    created: "2026-12-09",
    expected: "2026-12-16",
    status: "Sent",
    lines: [{ sku: "HM-ELE-115", qty: 30, cost: cost58("HM-ELE-115") }],
    notes: "",
    approved_by: "",
    by: "Vera Haddad",
  },
];
for (const po of pos) {
  po.total = r2(pySum(po.lines.map((l) => l.qty * l.cost)));
}

// ---------------- returns queue ----------------
const deliv = orders.filter((o) => o.status === "Delivered" && o.channel !== "Web store");
const RMA_SPEC: [string, string, string, string][] = [
  ["RMA-3001", "Damaged in transit", "Box crushed, two units dented", "Awaiting inspection"],
  ["RMA-3002", "Wrong item sent", "Customer received the stainless version", "Awaiting inspection"],
  ["RMA-3003", "No longer needed", "Unopened", "Approved - restocked"],
  ["RMA-3004", "Faulty", "Will not hold charge", "Awaiting inspection"],
  ["RMA-3005", "Damaged in transit", "Lid split", "Rejected"],
  ["RMA-3006", "No longer needed", "Opened, complete", "Awaiting inspection"],
  ["RMA-3007", "Faulty", "Left cup cracked", "Awaiting inspection"],
  ["RMA-3008", "Wrong size", "Needs XL", "Approved - restocked"],
  ["RMA-3009", "Faulty", "Chuck slips, heavy use marks", "Awaiting inspection"],
  ["RMA-3010", "Faulty", "Trigger sticks, unused", "Awaiting inspection"],
  ["RMA-3011", "Damaged in transit", "Hose split at coupling", "Awaiting inspection"],
  ["RMA-3012", "No longer needed", "Sealed boxes", "Awaiting inspection"],
];

/** abs(hash(s)) % 10**10, zero-padded to 10 digits (hash() as under PYTHONHASHSEED=0). */
function hashTracking(s: string): string {
  const h = pyStrHash(s);
  return ((h < 0n ? -h : h) % 10_000_000_000n).toString().padStart(10, "0");
}

// specific order picks for a few RMAs used by tasks
function mkOrderFor(cid: string, sku: string, qty: number, d: string): Order {
  const no = `SO-${41_001 + orders.filter((o) => o.no.startsWith("SO-")).length}`;
  const [u] = unitPrice(sku, qty);
  const c = get(C, cid);
  return {
    no,
    date: d,
    customer_id: cid,
    customer: c.company,
    channel: "Phone",
    status: "Delivered",
    lines: [{ sku, name: get(P, sku).name, variant: {}, qty, unit_price: u, refunded_qty: 0 }],
    address: firstAddress(c),
    carrier: "DPD",
    tracking: hashTracking(no),
    label: `LBL-${500_000 + no3(no)}`,
    shipped_at: d,
    delivered_at: d,
    cancel_reason: "",
    refunds: [],
    history: [
      { at: `${d}T09:00:00`, by: "Order desk", status: "Pending" },
      { at: `${d}T10:00:00`, by: "Vera Yilmaz", status: "Picked" },
      { at: `${d}T15:00:00`, by: "Ines Eriksen", status: "Shipped" },
      { at: `${d}T17:00:00`, by: "DPD", status: "Delivered" },
    ],
  };
}
const returns: Record<string, unknown>[] = [];
const rr5 = new PyRandom(5);
const special: Record<string, [string, string, number, string]> = {
  "RMA-3007": ["C1014", "HM-SAF-124", 2, "2026-12-01"], // Oakhaven Gym ear defenders
  "RMA-3009": ["C1002", "HM-TOO-107", 1, "2026-11-30"], // Copperline Garage drill - used
  "RMA-3010": ["C1022", "HM-TOO-107", 1, "2026-12-02"], // Copperline Garage & Co drill - unused
  "RMA-3012": ["C1036", "HM-FAS-104", 30, "2026-12-03"], // Quarrystone Clinic Ltd rivets
};
for (const [rma, reason, cond, st] of RMA_SPEC) {
  let o: Order;
  let line: BoLine;
  let qty: number;
  const sp = special[rma];
  if (sp) {
    const [cid, sku] = sp;
    // attach to an existing delivered order of that customer if any, else create one
    const found = orders.find(
      (x) => x.customer_id === cid && x.status === "Delivered" && x.lines.some((l) => l.sku === sku)
    );
    if (found) {
      o = found;
    } else {
      o = mkOrderFor(cid, sku, sp[2], sp[3]);
      orders.push(o);
    }
    line = o.lines.find((l) => l.sku === sku) as BoLine;
    qty = Math.min(sp[2], line.qty);
  } else {
    o = rr5.choice(deliv);
    line = rr5.choice(o.lines);
    qty = Math.max(1, Math.min(line.qty, rr5.choice([1, 1, 2, 3])));
  }
  returns.push({
    id: rma,
    order_no: o.no,
    customer_id: o.customer_id,
    customer: o.customer,
    sku: line.sku,
    name: line.name,
    qty,
    reason,
    condition: cond,
    received: iso(TODAY - rr5.randint(1, 9)),
    status: st,
    decision_note: "",
    decided_by: st === "Awaiting inspection" ? "" : "Hugo Haddad",
  });
}
orders.sort(byDateNo);

const MANAGERS = [
  { id: "E109", name: "Dmitri Castillo", pin: "4417" },
  { id: "E115", name: "Hugo Dahl", pin: "2093" },
  { id: "E107", name: "Yusuf Fontaine", pin: "7730" },
];

const bo = {
  app: "backoffice",
  today: iso(TODAY),
  user: { id: "E199", name: "Sam Rivera", role: "Operations" },
  whatsnew_seen: false,
  managers: MANAGERS,
  rules: { refund_approval_over: 250, cancel_approval_over: 1000, adjust_approval_over: 50, po_approval_over: 2000 },
  orders,
  inventory,
  adjustments: [],
  suppliers: SUPPLIERS,
  purchase_orders: pos,
  next_po: 2204,
  returns,
  next_refund: 7500,
  customers: CUSTS.map((c) => ({ id: c.id, company: c.company, city: c.city })),
  ui: {
    orders: { status: "", from: "", to: "", customer: "", channel: "", sort: "date", dir: "desc", page: 1 },
    report_month: "2026-12",
  },
  approvals: [],
};

const shop = {
  app: "shop",
  today: iso(TODAY),
  user: { id: "E199", name: "Sam Rivera", role: "Staff (ordering for customers)" },
  consent: null as Record<string, unknown> | null,
  chat: { delay_s: 25, shown: false, closed: false, messages: [] },
  products: PRODS,
  customers: CUSTS,
  coupons: [
    { code: "WINTER10", kind: "pct", value: 10, expires: "2027-01-31", min: 0, desc: "10% off winter range" },
    { code: "AUTUMN15", kind: "pct", value: 15, expires: "2026-11-30", min: 0, desc: "15% off (autumn)" },
    { code: "TRADE50", kind: "amount", value: 50, expires: "2027-03-31", min: 500, desc: "£50 off goods over £500" },
  ],
  holidays: ["2026-12-25", "2026-12-28", "2027-01-01"],
  cart: { lines: [] as Record<string, unknown>[], saved: [], coupon: null },
  compare: [],
  notify: [],
  orders: shopOrders,
  next_order: 50_213,
  checkout: {
    step: 1,
    customer_id: null,
    address_mode: "saved",
    address_index: 0,
    address: { name: "", line1: "", line2: "", city: "", postcode: "" },
    delivery_date: null,
    payment: "account",
    po_number: "",
    notes: "",
    confirm: false,
  },
  ui: {
    category: "All",
    sort: "relevance",
    view: "grid",
    min_price: 0,
    max_price: 150,
    in_stock: false,
    suppliers: [],
    query: "",
  },
};

/** json.dumps(obj, indent=1, ensure_ascii=False) through Path.write_text (text mode: os.linesep line ends). */
function write(app: string, name: string, obj: unknown): void {
  const dir = OUT ? join(OUT, app) : join(WEB, app);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, name), JSON.stringify(obj, null, 1).replaceAll("\n", EOL), "utf8");
}

write("shop", "seed.json", shop);
// variant: returning session (cookies answered, chat closed) with a filled basket
const v = structuredClone(shop);
v.consent = { choice: "accepted", analytics: true, marketing: true };
v.chat.closed = true;
v.chat.shown = true;
v.cart.lines = [
  { sku: "HM-TOO-108", variant: {}, qty: 4 },
  { sku: "HM-PAI-114", variant: {}, qty: 2 },
  { sku: "HM-TOO-109", variant: {}, qty: 3 },
  { sku: "HM-SAF-121", variant: {}, qty: 1 },
];
write("shop", "seed.cart.json", v);
// variant: quiet session (cookies answered, chat closed), empty basket
const v2 = structuredClone(shop);
v2.consent = { choice: "accepted", analytics: true, marketing: true };
v2.chat.closed = true;
v2.chat.shown = true;
write("shop", "seed.quiet.json", v2);
// variant: the chat pops up almost at once
const v3 = structuredClone(shop);
v3.consent = { choice: "rejected", analytics: false, marketing: false };
v3.chat.delay_s = 4;
write("shop", "seed.chatty.json", v3);

write("backoffice", "seed.json", bo);
const b2 = structuredClone(bo);
b2.whatsnew_seen = true;
write("backoffice", "seed.seen.json", b2);

// ---------------- report summary for the task author ----------------
/** repr() of a str, as Python prints it inside a dict or tuple. */
function repr(s: string): string {
  if (s.includes("'") && !s.includes('"')) {
    return `"${s.replaceAll("\\", "\\\\")}"`;
  }
  return `'${s.replaceAll("\\", "\\\\").replaceAll("'", "\\'")}'`;
}
const net = (o: Order) => pySum(o.lines.map((l) => (l.qty - l.refunded_qty) * l.unit_price));
const mon = new Map<string, number>();
const nov = new Map<string, number>();
const ytd = new Map<string, number>();
for (const o of orders) {
  if (o.status === "Cancelled") {
    continue;
  }
  const month = o.date.slice(0, 7);
  mon.set(month, (mon.get(month) ?? 0) + net(o));
  for (const l of o.lines) {
    const value = (l.qty - l.refunded_qty) * l.unit_price;
    ytd.set(l.sku, (ytd.get(l.sku) ?? 0) + value);
    if (o.date.startsWith("2026-11")) {
      nov.set(l.sku, (nov.get(l.sku) ?? 0) + value);
    }
  }
}
const top = (m: Map<string, number>) =>
  [...m]
    .map(([k, value]): [number, string] => [pyRound(value), get(P, k).name])
    .sort((a, b) => b[0] - a[0] || cmp(b[1], a[1]))
    .slice(0, 5)
    .map(([n, name]) => `(${n}, ${repr(name)})`)
    .join(", ");
console.log("orders", orders.length, "tags", `{${tags.map(([t, no]) => `${repr(t)}: ${repr(no)}`).join(", ")}}`);
console.log(
  "months",
  `{${[...mon]
    .sort((a, b) => cmp(a[0], b[0]))
    .map(([k, value]) => `${repr(k)}: ${pyRound(value)}`)
    .join(", ")}}`
);
console.log("nov top", `[${top(nov)}]`);
console.log("ytd top", `[${top(ytd)}]`);
