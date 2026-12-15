// Builds seed.json and seed.<variant>.json for the ops app from ../../world.json.
//
//     node gen_seed.ts [--out <dir>]
//
// Everything here is fixed (no randomness) so tasks.py can rely on exact facts.
// A port of gen_seed.py: the files come out byte for byte the same.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { EOL } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

type Json = Record<string, unknown>;
type Customer = { id: string; company: string; contact: string; city: string };
type Employee = { id: string; name: string };
type Product = { sku: string; name: string };

const HERE = dirname(fileURLToPath(import.meta.url));
const OUT = outDir(process.argv.slice(2)) ?? HERE;
const WORLD = JSON.parse(readFileSync(join(HERE, "..", "..", "world.json"), "utf8")) as {
  customers: Customer[];
  employees: Employee[];
  products: Product[];
};
const CUST = new Map(WORLD.customers.map((c) => [c.id, c]));
const EMP = new Map(WORLD.employees.map((e) => [e.id, e]));
const PROD = WORLD.products;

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

function get<K, V>(map: Map<K, V>, key: K): V {
  const v = map.get(key);
  if (v === undefined) {
    throw new Error(`unknown key ${String(key)}`);
  }
  return v;
}

const pad = (n: number, width: number) => String(n).padStart(width, "0");

/** Python's round(x) to an int: halves go to the even neighbour. */
function pyRound(x: number): number {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff > 0.5) {
    return f + 1;
  }
  if (diff < 0.5) {
    return f;
  }
  return f % 2 === 0 ? f : f + 1;
}

/** A Python float: json.dumps writes a whole one as `-3.0`, where JSON.stringify writes `-3`. */
class PyFloat {
  readonly v: number;
  constructor(v: number) {
    this.v = v;
  }
  toJSON(): string {
    const text = Number.isInteger(this.v) && Math.abs(this.v) < 1e16 ? `${this.v}.0` : String(this.v);
    return `\u0000float:${text}`;
  }
}
const FLOAT_MARK = /"\\u0000float:([^"]*)"/g;

/** copy.deepcopy for this data: arrays and plain objects are copied, PyFloats (immutable) are shared. */
function deepCopy<T>(x: T): T {
  if (Array.isArray(x)) {
    return x.map((v) => deepCopy(v)) as T;
  }
  if (x && typeof x === "object" && !(x instanceof PyFloat)) {
    return Object.fromEntries(Object.entries(x).map(([k, v]) => [k, deepCopy(v)])) as T;
  }
  return x;
}

/** json.dumps(x, indent=1) (ensure_ascii on). */
function dumps(x: unknown): string {
  return JSON.stringify(x, null, 1)
    .replace(FLOAT_MARK, "$1")
    .replace(/[\u007f-\uffff]/g, (ch) => `\\u${ch.charCodeAt(0).toString(16).padStart(4, "0")}`);
}

// lon, lat
const PLACES: Record<string, [number, number]> = {
  Leeds: [-1.55, 53.8],
  York: [-1.08, 53.96],
  Hull: [-0.33, 53.74],
  Goole: [-0.88, 53.7],
  Otley: [-1.69, 53.9],
  Bristol: [-2.59, 51.45],
  Bath: [-2.36, 51.38],
  Exeter: [-3.53, 50.72],
  Oxford: [-1.26, 51.75],
  Swindon: [-1.78, 51.56],
  Taunton: [-3.1, 51.02],
  Cardiff: [-3.18, 51.48],
  Newport: [-3.0, 51.59],
  Barry: [-3.27, 51.4],
  Pontypridd: [-3.34, 51.6],
  Glasgow: [-4.25, 55.86],
  Paisley: [-4.42, 55.85],
  "East Kilbride": [-4.18, 55.76],
  Cumbernauld: [-3.99, 55.95],
  Ayr: [-4.63, 55.46],
  Cairnryan: [-5.03, 54.97],
  Belfast: [-5.93, 54.6],
  Derry: [-7.32, 55.0],
  Aberdeen: [-2.1, 57.15],
  Stonehaven: [-2.21, 56.96],
  Inverurie: [-2.37, 57.28],
  Ellon: [-2.07, 57.37],
  Norwich: [1.3, 52.63],
  Dereham: [0.94, 52.68],
  "Great Yarmouth": [1.73, 52.61],
  Wymondham: [1.11, 52.57],
  Selby: [-1.07, 53.78],
  Harrogate: [-1.54, 53.99],
};
const place = (name: string): [PyFloat, PyFloat] => {
  const p = PLACES[name];
  if (!p) {
    throw new Error(`unknown place ${name}`);
  }
  return [new PyFloat(p[0]), new PyFloat(p[1])];
};
const CUSTOMER_CITIES = [...new Set(WORLD.customers.map((c) => c.city))].sort((a, b) =>
  a < b ? -1 : Number(a > b)
);

type Depot = {
  id: string;
  name: string;
  city: string;
  at: [PyFloat, PyFloat];
  capacity: number;
  used: number;
  docks: number;
  manager: string;
  hours: string;
  serves: string[];
  hq: boolean;
  note?: string;
  manager_name?: string;
};
const DEPOTS: Depot[] = [
  {
    id: "LDS",
    name: "Leeds Wharf",
    city: "Leeds",
    at: place("Leeds"),
    capacity: 1200,
    used: 846,
    docks: 8,
    manager: "E114",
    hours: "05:00-22:00",
    serves: ["Leeds", "York", "Hull"],
    hq: true,
  },
  {
    id: "LWD",
    name: "Leeds Wharfedale",
    city: "Otley",
    at: place("Otley"),
    capacity: 400,
    used: 371,
    docks: 3,
    manager: "E108",
    hours: "06:00-18:00",
    serves: [],
    hq: false,
    note: "Overflow storage only, no delivery vans",
  },
  {
    id: "BRS",
    name: "Bristol Avonside",
    city: "Bristol",
    at: place("Bristol"),
    capacity: 900,
    used: 828,
    docks: 6,
    manager: "E102",
    hours: "05:00-22:00",
    serves: ["Bristol", "Bath", "Exeter", "Oxford"],
    hq: false,
  },
  {
    id: "CDF",
    name: "Cardiff Bay",
    city: "Cardiff",
    at: place("Cardiff"),
    capacity: 500,
    used: 210,
    docks: 4,
    manager: "E120",
    hours: "06:00-20:00",
    serves: ["Cardiff"],
    hq: false,
  },
  {
    id: "GLA",
    name: "Glasgow Clyde",
    city: "Glasgow",
    at: place("Glasgow"),
    capacity: 700,
    used: 455,
    docks: 5,
    manager: "E101",
    hours: "05:30-21:00",
    serves: ["Glasgow", "Derry"],
    hq: false,
  },
  {
    id: "ABZ",
    name: "Aberdeen Harbour",
    city: "Aberdeen",
    at: place("Aberdeen"),
    capacity: 450,
    used: 300,
    docks: 3,
    manager: "E119",
    hours: "06:00-19:00",
    serves: ["Aberdeen"],
    hq: false,
  },
  {
    id: "NWI",
    name: "Norwich Riverside",
    city: "Norwich",
    at: place("Norwich"),
    capacity: 350,
    used: 190,
    docks: 3,
    manager: "E113",
    hours: "06:00-19:00",
    serves: ["Norwich"],
    hq: false,
  },
];
for (const d of DEPOTS) {
  d.manager_name = get(EMP, d.manager).name;
}
const DEPOT_OF_CITY = new Map<string, string>();
for (const d of DEPOTS) {
  for (const c of d.serves) {
    DEPOT_OF_CITY.set(c, d.id);
  }
}

// callsign, depot, driver, capacity, chilled, status, fuel, route, offset, late_min
type VanRow = [string, string, string, number, boolean, string, number, string[], number, number];
const VANS: VanRow[] = [
  ["HM-03", "LDS", "Callum Reid", 60, false, "On route", 64, ["Leeds", "York", "Hull", "Selby", "Leeds"], 0, 0],
  ["HM-14", "LDS", "Jamie Hart", 60, false, "On route", 51, ["Leeds", "Hull", "Leeds"], 37, 40],
  ["HM-41", "LDS", "Jamie Hartley", 60, false, "Loading", 88, [], 0, 0],
  ["HM-52", "LDS", "Owen Pryce", 60, false, "Broken down", 47, [], 0, 0],
  ["HM-07", "BRS", "Priya Nair", 50, false, "On route", 58, ["Bristol", "Bath", "Swindon", "Bristol"], 11, 0],
  ["HM-11", "BRS", "Tomasz Wolski", 50, true, "On route", 70, ["Bristol", "Taunton", "Exeter", "Bristol"], 60, 0],
  ["HM-19", "BRS", "Lewis Kerr", 50, false, "Maintenance", 33, [], 0, 0],
  ["HM-31", "BRS", "Kofi Mensah", 40, true, "On route", 66, ["Bristol", "Swindon", "Oxford", "Bristol"], 90, 0],
  ["HM-33", "BRS", "Hannah Lowe", 40, true, "Loading", 92, [], 0, 0],
  ["HM-36", "BRS", "Gareth Owens", 50, false, "At depot", 81, [], 0, 0],
  [
    "HM-38",
    "CDF",
    "Dev Mistry",
    45,
    false,
    "On route",
    49,
    ["Cardiff", "Newport", "Pontypridd", "Barry", "Cardiff"],
    25,
    0,
  ],
  [
    "HM-22",
    "GLA",
    "Aileen Fraser",
    55,
    false,
    "On route",
    12,
    ["Glasgow", "Ayr", "Cairnryan", "Belfast", "Derry", "Belfast", "Cairnryan", "Glasgow"],
    70,
    0,
  ],
  ["HM-25", "GLA", "Ewan Baird", 55, false, "On route", 57, ["Glasgow", "Paisley", "East Kilbride", "Glasgow"], 5, 0],
  ["HM-29", "GLA", "Fiona Moffat", 55, false, "Loading", 74, [], 0, 0],
  [
    "HM-44",
    "ABZ",
    "Rosa Quinn",
    45,
    false,
    "On route",
    61,
    ["Aberdeen", "Ellon", "Inverurie", "Stonehaven", "Aberdeen"],
    44,
    0,
  ],
  [
    "HM-47",
    "NWI",
    "Nadia Price",
    45,
    false,
    "On route",
    69,
    ["Norwich", "Great Yarmouth", "Wymondham", "Dereham", "Norwich"],
    18,
    0,
  ],
];
const FLEET_NO = 714;
const vans: Json[] = VANS.map(([cs, dep, drv, cap, chilled, st, fuel, route, off, late], i) => {
  const v: Json = {
    id: cs,
    depot: dep,
    driver: drv,
    capacity: cap,
    chilled,
    status: st,
    fuel,
    route,
    offset: off,
    late_min: late,
    fleet_no: `FL-${pad(FLEET_NO + i * 7, 4)}`,
    period: 160 + (i % 5) * 20,
  };
  if (st === "Broken down") {
    v.at = place("Goole");
    v.note = "Gearbox fault on the M62 near Goole, recovery requested 09:52";
  }
  return v;
});

const STREETS = [
  "Unit 4, Riverside Trading Estate",
  "12 Station Road",
  "Unit 9, Northfield Park",
  "3 Market Street",
  "Unit 21, Eastgate Business Park",
  "48 Mill Lane",
  "7 Harbour Road",
  "Unit 2, Kingsway Estate",
  "15 Church Street",
  "Unit 14, Westside Retail Park",
  "29 Victoria Road",
  "Unit 6, Canal Wharf",
];

let deliveries: Json[] = [];
function dl(
  cust: string,
  van: string | null,
  status: string,
  parcels: number,
  window: string,
  opts: { priority?: string; note?: string } = {}
): Json {
  const { priority = "Normal", note = "" } = opts;
  const c = get(CUST, cust);
  const n = deliveries.length;
  const sku = (k: number) => (PROD[k % PROD.length] as Product).sku;
  const d: Json = {
    id: `DL-${5001 + n}`,
    customer: cust,
    company: c.company,
    contact: c.contact,
    city: c.city,
    address: `${STREETS[n % STREETS.length]}, ${c.city}`,
    parcels,
    window,
    priority,
    status,
    van,
    date: "2026-12-14",
    depot: get(DEPOT_OF_CITY, c.city),
    note,
    chilled: note === "Chilled goods",
    items: [sku(n * 7), sku(n * 11 + 3)],
  };
  deliveries.push(d);
  return d;
}

// Leeds Wharf
dl("C1005", "HM-03", "Out for delivery", 12, "10:00-12:00");
dl("C1023", "HM-03", "Out for delivery", 14, "11:00-13:00");
dl("C1001", "HM-03", "Out for delivery", 14, "12:00-14:00");
dl("C1043", "HM-14", "Out for delivery", 15, "09:00-11:00");
dl("C1054", "HM-14", "Out for delivery", 12, "10:00-12:00");
dl("C1060", "HM-14", "Out for delivery", 10, "11:00-13:00");
dl("C1049", "HM-14", "Out for delivery", 8, "13:00-15:00");
dl("C1034", "HM-41", "Scheduled", 8, "13:00-15:00");
dl("C1037", "HM-41", "Scheduled", 6, "14:00-16:00");
dl("C1005", "HM-41", "Scheduled", 5, "15:00-17:00", { note: "Second drop: returns collection" });
dl("C1001", "HM-52", "Delayed", 9, "10:00-12:00", { note: "Van broken down near Goole" });
dl("C1043", "HM-52", "Delayed", 7, "11:00-13:00", { note: "Van broken down near Goole" });
// Bristol Avonside
dl("C1003", "HM-07", "Out for delivery", 12, "09:00-11:00");
dl("C1004", "HM-07", "Out for delivery", 10, "10:00-12:00");
dl("C1020", "HM-07", "Out for delivery", 14, "11:00-13:00");
dl("C1044", "HM-07", "Out for delivery", 10, "13:00-15:00");
dl("C1025", "HM-11", "Out for delivery", 14, "12:00-14:00", { note: "Chilled goods" });
dl("C1010", "HM-11", "Out for delivery", 16, "10:00-12:00", { note: "Chilled goods" });
dl("C1011", "HM-11", "Out for delivery", 14, "11:00-13:00", { note: "Chilled goods" });
dl("C1016", "HM-31", "Out for delivery", 10, "11:00-13:00", { note: "Chilled goods" });
dl("C1028", "HM-31", "Out for delivery", 12, "12:00-14:00", { note: "Chilled goods" });
dl("C1029", "HM-31", "Out for delivery", 8, "14:00-16:00", { note: "Chilled goods" });
dl("C1031", "HM-33", "Scheduled", 10, "14:00-16:00", { note: "Chilled goods" });
dl("C1017", "HM-36", "Scheduled", 8, "13:00-15:00");
dl("C1035", "HM-36", "Scheduled", 12, "14:00-16:00");
// Cardiff, Glasgow, Aberdeen, Norwich
dl("C1015", "HM-38", "Out for delivery", 9, "10:00-12:00");
dl("C1022", "HM-38", "Out for delivery", 11, "12:00-14:00");
dl("C1058", "HM-22", "Out for delivery", 8, "13:00-15:00");
dl("C1000", "HM-22", "Out for delivery", 10, "14:00-16:00");
dl("C1013", "HM-22", "Out for delivery", 9, "15:00-17:00");
dl("C1047", "HM-25", "Out for delivery", 7, "10:00-12:00");
dl("C1012", "HM-25", "Out for delivery", 15, "11:00-13:00");
dl("C1030", "HM-29", "Scheduled", 12, "13:00-15:00");
dl("C1039", "HM-29", "Scheduled", 10, "14:00-16:00");
dl("C1038", "HM-44", "Out for delivery", 6, "10:00-12:00");
dl("C1027", "HM-44", "Scheduled", 9, "13:00-15:00");
dl("C1006", "HM-44", "Out for delivery", 11, "11:00-13:00");
dl("C1007", "HM-47", "Scheduled", 8, "13:00-15:00");
dl("C1033", "HM-47", "Scheduled", 12, "14:00-16:00");
// Delivered this morning
for (const [cust, van] of [
  ["C1040", "HM-44"],
  ["C1041", "HM-44"],
  ["C1053", "HM-07"],
  ["C1051", "HM-36"],
  ["C1050", "HM-38"],
  ["C1009", "HM-25"],
  ["C1014", "HM-22"],
  ["C1046", "HM-07"],
  ["C1036", "HM-11"],
  ["C1057", "HM-07"],
  ["C1024", "HM-44"],
  ["C1026", "HM-22"],
] as const) {
  dl(cust, van, "Delivered", 4 + ((deliveries.length * 5) % 9), "07:00-09:00");
}
// Failed
dl("C1019", "HM-38", "Failed", 6, "08:00-10:00", { note: "Customer closed" });
dl("C1059", "HM-22", "Failed", 5, "08:00-10:00", { note: "Access refused at gate" });
dl("C1045", "HM-07", "Failed", 7, "08:00-10:00", { note: "Nobody available to sign" });
// Unassigned
dl("C1018", null, "Unassigned", 6, "14:00-16:00", {
  priority: "Urgent",
  note: "Hotel kitchen refit, must arrive today",
});
dl("C1002", null, "Unassigned", 4, "13:00-15:00");
dl("C1009", null, "Unassigned", 9, "15:00-17:00");
dl("C1037", null, "Unassigned", 7, "15:00-17:00");
dl("C1050", null, "Unassigned", 5, "14:00-16:00");

// Warehouse floor plan (Leeds Wharf): aisles A-F, 12 bins each. Fill levels are fixed.
const FILLS: [string, number[]][] = [
  ["A", [55, 62, 48, 71, 66, 59, 44, 52, 68, 61, 57, 63]],
  ["B", [33, 41, 72, 58, 64, 37, 49, 69, 55, 46, 61, 52]],
  ["C", [64, 71, 58, 66, 52, 77, 61, 97, 68, 55, 74, 60]],
  ["D", [42, 57, 36, 61, 4, 48, 66, 53, 39, 70, 45, 58]],
  ["E", [83, 79, 86, 81, 92, 84, 88, 80, 77, 85, 82, 87]],
  ["F", [62, 94, 71, 55, 66, 74, 58, 69, 91, 63, 98, 72]],
];
const bins: Json[] = [];
for (const [ai, [aisle, fills]] of FILLS.entries()) {
  for (const [j, f] of fills.entries()) {
    const p = PROD[(ai * 12 + j * 5) % PROD.length] as Product;
    const capUnits = 200 + ((ai * 3 + j) % 4) * 100;
    let zone = "Bulk";
    if (aisle === "F") {
      zone = "Cold store";
    } else if ("AB".includes(aisle)) {
      zone = "Fast pick";
    }
    bins.push({
      id: `${aisle}-${pad(j + 1, 2)}`,
      aisle,
      fill: f,
      sku: p.sku,
      product: p.name,
      capacity_units: capUnits,
      qty: pyRound((capUnits * f) / 100),
      last_count: `2026-${(ai + j) % 3 ? 11 : 12}-${pad(((ai * 5 + j * 3) % 27) + 1, 2)}`,
      zone,
      count_request: null,
    });
  }
}

const ALERTS: Json[] = [
  {
    id: "AL-301",
    appear_tick: 0,
    severity: "warning",
    title: "Van HM-22 fuel below 15%",
    detail: "Aileen Fraser reports 12% fuel on the Cairnryan ferry run.",
  },
  {
    id: "AL-302",
    appear_tick: 0,
    severity: "info",
    title: "Leeds Wharf dock door 3 sensor offline",
    detail: "Door can still be operated manually. Facilities ticket raised.",
  },
  {
    id: "AL-303",
    appear_tick: 0,
    severity: "critical",
    title: "Chiller fault in cold store aisle F",
    detail: "Compressor 2 tripped at 09:41. Aisle F reading 6.1 C and rising slowly.",
  },
  {
    id: "AL-304",
    appear_tick: 0,
    severity: "warning",
    title: "Scanner gun SG-12 battery low",
    detail: "Goods-in scanner at Bristol Avonside below 10%.",
  },
  {
    id: "AL-305",
    appear_tick: 10,
    severity: "warning",
    title: "Van HM-14 running 40 min late",
    detail: "Hull route held up by roadworks on the A63.",
  },
  {
    id: "AL-306",
    appear_tick: 20,
    severity: "critical",
    title: "Temperature high in chilled van HM-31",
    detail: "Load compartment at 8.4 C (limit 5 C). Van is on the Oxford route.",
  },
  {
    id: "AL-307",
    appear_tick: 40,
    severity: "warning",
    title: "Delivery DL-5053 failed",
    detail: "Thornbury Cafe Group, Derry: access refused at gate.",
  },
  {
    id: "AL-308",
    appear_tick: 60,
    severity: "info",
    title: "Bristol Avonside at 92% capacity",
    detail: "Consider moving slow stock to Leeds Wharfedale overflow.",
  },
];
for (const a of ALERTS) {
  a.acked = null;
  a.snoozed_until = null;
}

const places: Record<string, PyFloat[]> = {};
for (const k of Object.keys(PLACES)) {
  places[k] = place(k);
}
const base = {
  app: "ops",
  today: "2026-12-14",
  sim_start: "10:30:00",
  started_at: null,
  consent: "essential" as string | null,
  settings: { range: "24h", fullscreen: null },
  places,
  customer_cities: CUSTOMER_CITIES,
  depots: DEPOTS,
  vans,
  deliveries,
  bins,
  alerts: ALERTS,
  snapshots: [],
  messages: [],
  next_cc_ref: 2417,
};

function write(name: string, data: unknown): void {
  mkdirSync(OUT, { recursive: true });
  writeFileSync(join(OUT, name), dumps(data).replaceAll("\n", EOL), "utf8");
  console.log("wrote", name);
}

write("seed.json", base);

// first visit: consent banner not answered yet, charts on default range
const fv = deepCopy(base);
fv.consent = null;
write("seed.firstvisit.json", fv);

// backlog: five more unassigned deliveries and a backlog alert at once
const bl = deepCopy(base);
deliveries = bl.deliveries;
for (const [cust, parcels, window] of [
  ["C1052", 6, "14:00-16:00"],
  ["C1029", 5, "15:00-17:00"],
  ["C1033", 7, "14:00-16:00"],
  ["C1032", 8, "13:00-15:00"],
  ["C1039", 6, "15:00-17:00"],
] as const) {
  dl(cust, null, "Unassigned", parcels, window);
}
const n = deliveries.filter((d) => d.status === "Unassigned").length;
bl.alerts.unshift({
  id: "AL-300",
  appear_tick: 0,
  severity: "warning",
  title: `Dispatch backlog: ${n} deliveries waiting`,
  detail: "Unassigned deliveries for today's afternoon windows. Assign them before 11:00.",
  acked: null,
  snoozed_until: null,
});
write("seed.backlog.json", bl);
