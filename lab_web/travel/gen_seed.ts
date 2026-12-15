// Builds the travel app's data from ../../world.json (seeded, deterministic). A port of gen_seed.py that
// makes the same data.
//
//   node gen_seed.ts [--out <dir>]
//
// Writes: catalog.json (static timetable, fares, hotels, city maps, road miles, policy; fetched by the app),
// seed.json and seed.<variant>.json (the app's starting state), receipts/R*.svg (receipt pictures).
// The true receipt contents live only in RECEIPTS below (and in the pictures), never in the state or catalog.
// The task checks use RECEIPTS / receiptTruth for that truth and read catalog.json for fares and hotels.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { EOL } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { PyRandom } from "../../tools/pyrandom.ts";

const HERE = dirname(fileURLToPath(import.meta.url));

interface Customer {
  id: string;
  company: string;
  city: string;
}
interface Employee {
  id: string;
  name: string;
  email: string;
  dept: string;
  title: string;
}
interface World {
  user: string;
  employees: Employee[];
  customers: Customer[];
}

export const WORLD: World = JSON.parse(readFileSync(resolve(HERE, "..", "..", "world.json"), "utf8"));
export const TODAY = "2026-12-14";

// ---------------------------------------------------------------- Python number semantics

/** Python's round(x, nd) on a float: exact decimal rounding, ties to even. */
export function pyRound(x: number, nd = 0): number {
  if (!Number.isFinite(x)) {
    return x;
  }
  const m = x * 2 ** (nd + 1);
  if (Number.isInteger(m) && Math.abs(m) % 2 === 1) {
    // an exact tie: x * 10^nd = m * 5^nd / 2, with m * 5^nd odd
    const t = Math.abs(m) * 5 ** nd;
    let k = (t - 1) / 2;
    if (k % 2 !== 0) {
      k += 1;
    }
    const v = nd === 0 ? k : Number(`${k}e-${nd}`);
    return x < 0 ? -v : v;
  }
  if (nd === 0) {
    const f = Math.floor(x);
    return x - f < 0.5 ? f : f + 1;
  }
  return Number(x.toFixed(nd));
}

/** Python's f"{x:.Nf}". */
function fixed(x: number, nd: number): string {
  return pyRound(x, nd).toFixed(nd);
}

/** Python's str(float). */
function floatStr(x: number): string {
  if (Number.isInteger(x)) {
    return Object.is(x, -0) ? "-0.0" : `${x}.0`;
  }
  return String(x);
}

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

/** Python's json.dumps (ensure_ascii), with JSON.stringify's layout. */
function pyJson(x: unknown, indent?: number): string {
  const s = indent === undefined ? JSON.stringify(x) : JSON.stringify(x, null, indent);
  return s.replace(/[\u007f-￿]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
}

function radians(d: number): number {
  return d * (Math.PI / 180);
}

function dist(p: readonly number[], q: readonly number[]): number {
  const dx = (p[0] ?? 0) - (q[0] ?? 0);
  const dy = (p[1] ?? 0) - (q[1] ?? 0);
  return Math.sqrt(dx * dx + dy * dy);
}

function range(start: number, stop: number, step = 1): number[] {
  const out: number[] = [];
  for (let v = start; v < stop; v += step) {
    out.push(v);
  }
  return out;
}

function md5hex(s: string): string {
  return createHash("md5").update(s, "utf8").digest("hex");
}

function assert(cond: boolean, msg: string): void {
  if (!cond) {
    throw new Error(`AssertionError: ${msg}`);
  }
}

// ---------------------------------------------------------------- world

type City = [name: string, lat: number, lon: number, network: string, airport: boolean];

// name, lat, lon, network (GB rail / NI rail / none), airport
export const CITIES: City[] = [
  ["Leeds", 53.8, -1.55, "GB", true],
  ["London", 51.51, -0.13, "GB", true],
  ["Manchester", 53.48, -2.24, "GB", true],
  ["Birmingham", 52.48, -1.9, "GB", true],
  ["Bristol", 51.45, -2.59, "GB", true],
  ["Bath", 51.38, -2.36, "GB", false],
  ["Cardiff", 51.48, -3.18, "GB", true],
  ["Exeter", 50.72, -3.53, "GB", true],
  ["Oxford", 51.75, -1.26, "GB", false],
  ["Norwich", 52.63, 1.3, "GB", true],
  ["Hull", 53.74, -0.33, "GB", false],
  ["York", 53.96, -1.08, "GB", false],
  ["Newcastle", 54.98, -1.61, "GB", true],
  ["Edinburgh", 55.95, -3.19, "GB", true],
  ["Glasgow", 55.86, -4.25, "GB", true],
  ["Aberdeen", 57.15, -2.09, "GB", true],
  ["Inverness", 57.48, -4.22, "GB", true],
  ["Sheffield", 53.38, -1.47, "GB", false],
  ["Nottingham", 52.95, -1.15, "GB", false],
  ["Derby", 52.92, -1.48, "GB", false],
  ["Liverpool", 53.41, -2.98, "GB", true],
  ["Southampton", 50.9, -1.4, "GB", true],
  ["Bradford", 53.79, -1.75, "GB", false],
  ["Bradford-on-Avon", 51.35, -2.25, "GB", false],
  ["Newport (South Wales)", 51.59, -3.0, "GB", false],
  ["Newport (Isle of Wight)", 50.7, -1.29, "", false],
  ["Derry", 55.0, -7.31, "NI", true],
  ["Belfast", 54.6, -5.93, "NI", true],
];
export const HUBS = new Set(["Leeds", "London", "Manchester", "Birmingham", "Edinburgh", "Glasgow", "Derry", "Belfast"]);
export const HOTEL_CAPS: Record<string, number> = { London: 180, Edinburgh: 140, Glasgow: 130, Aberdeen: 130 };
export const DEFAULT_CAP = 115;
export const POLICY = {
  rail_class: "Standard",
  rail_single_max: 120,
  flight_min_rail_minutes: 240,
  car_classes: ["Economy", "Compact"],
  hotel_caps: HOTEL_CAPS,
  hotel_cap_default: DEFAULT_CAP,
  flexicover_price: 9.5,
  mileage: { car_first: 0.45, car_after: 0.25, threshold: 10_000, passenger: 0.05, motorcycle: 0.24, bicycle: 0.2 },
};
export const CATEGORIES: [string, number][] = [
  ["Rail travel", 0],
  ["Air travel", 0],
  ["Taxi", 20],
  ["Car hire", 20],
  ["Fuel", 20],
  ["Mileage (own vehicle)", 0],
  ["Parking", 20],
  ["Hotel / accommodation", 20],
  ["Meals - subsistence (own)", 20],
  ["Meals - client entertainment", 20],
  ["Meals - staff entertainment", 20],
  ["Telephone / data", 20],
  ["Stationery", 20],
  ["Other", 0],
];
interface Approver {
  role: string;
  id: string;
  name: string;
  status?: string;
  at?: string | null;
}
export const APPROVERS: Approver[] = [
  { role: "Line manager", id: "E105", name: "Wes Ueda" },
  { role: "Budget holder", id: "E115", name: "Hugo Dahl" },
  { role: "Travel desk", id: "TD", name: "Travel desk (Lena Lindqvist)" },
];
export const FINANCE_REVIEW: Approver = { role: "Finance review", id: "E109", name: "Dmitri Castillo" };

export function rng(key: string): PyRandom {
  return new PyRandom(BigInt(`0x${md5hex(key).slice(0, 12)}`));
}

export function city(name: string): City {
  const c = CITIES.find((x) => x[0] === name);
  if (!c) {
    throw new Error(`StopIteration: ${name}`);
  }
  return c;
}

export function gcKm(a: string, b: string): number {
  const [, la1, lo1] = city(a);
  const [, la2, lo2] = city(b);
  const p1 = radians(la1);
  const p2 = radians(la2);
  const dp = p2 - p1;
  const dl = radians(lo2 - lo1);
  const s1 = Math.sin(dp / 2);
  const s2 = Math.sin(dl / 2);
  const h = s1 * s1 + Math.cos(p1) * Math.cos(p2) * (s2 * s2);
  return 6371 * 2 * Math.asin(Math.sqrt(h));
}

export function hm(m: number): string {
  return `${pad2(Math.floor(m / 60) % 24)}:${pad2(m % 60)}`;
}

function money(pence: number): number {
  return pyRound(pence / 100, 2);
}

export const OPERATORS = [
  "Pennine Rail",
  "Northern Star Trains",
  "Crosslink",
  "Caledonian Rail",
  "Western Lines",
  "Anglia Coast Rail",
];

function opFor(a: string, b: string): string[] {
  const hit = (xs: string[]) => xs.includes(a) || xs.includes(b);
  if (hit(["Glasgow", "Edinburgh", "Aberdeen", "Inverness"])) {
    return ["Caledonian Rail", "Northern Star Trains"];
  }
  if (hit(["Bristol", "Bath", "Cardiff", "Exeter", "Newport (South Wales)", "Bradford-on-Avon", "Southampton", "Oxford"])) {
    return ["Western Lines", "Crosslink"];
  }
  if (hit(["Norwich"])) {
    return ["Anglia Coast Rail", "Crosslink"];
  }
  if (hit(["Derry", "Belfast"])) {
    return ["Ulster Line"];
  }
  return ["Pennine Rail", "Northern Star Trains", "Crosslink"];
}

export interface Fare {
  code: string;
  name: string;
  cls: string;
  price: number;
  change_fee?: number;
  refundable?: boolean;
  bag?: boolean;
}
export interface Service {
  id: string;
  operator?: string;
  airline?: string;
  flight?: string;
  dep: string;
  arr: string;
  dep_min: number;
  arr_min: number;
  dur: number;
  changes: number;
  via: string[];
  fares: Fare[];
}

export function hashKey(a: string, b: string): number {
  return Number.parseInt(md5hex(`${a}|${b}`).slice(0, 8), 16);
}

export function trainsFor(a: string, b: string): Service[] {
  const r = rng(`train:${a}>${b}`);
  const km = gcKm(a, b) * 1.3;
  const base = pyRound((km / 105) * 60) + 12;
  const deps = r.sample(range(6 * 60, 19 * 60 + 31, 5), 6).sort((x, y) => x - y);
  const ops = opFor(a, b);
  const vias = ["York", "Birmingham", "Manchester", "Newcastle", "Edinburgh", "Sheffield", "Bristol"].filter(
    (c) => c !== a && c !== b
  );
  const out: Service[] = [];
  const anyP = pyRound(km * 42 + 1500); // pence
  deps.forEach((d, i) => {
    const ch = km < 260 && r.random() < 0.6 ? 0 : r.choice([0, 1, 1, 2]);
    const dur = base + ch * r.randint(14, 34) + r.randint(-8, 14);
    const adv = r.random() < 0.2 ? null : pyRound(anyP * r.uniform(0.28, 0.66));
    const fares: Fare[] = [];
    if (adv !== null) {
      fares.push({ code: "ADV", name: "Advance Single", cls: "Standard", price: money(adv) });
    }
    fares.push(
      d >= 9 * 60 + 30
        ? { code: "OFF", name: "Off-Peak Single", cls: "Standard", price: money(pyRound(anyP * 0.74)) }
        : { code: "ANY", name: "Anytime Single", cls: "Standard", price: money(anyP) }
    );
    fares.push({ code: "FADV", name: "First Advance", cls: "First", price: money(pyRound((adv || anyP * 0.6) * 1.85)) });
    const id = `T-${(Math.abs(hashKey(a, b)) % 9000) + 1000}-${i + 1}`;
    const operator = ops[i % ops.length] as string;
    let via: string[] = [];
    if (ch === 1) {
      via = [r.choice(vias)];
    } else if (ch === 2) {
      via = r.sample(vias, 2);
    }
    out.push({
      id,
      operator,
      dep: hm(d),
      arr: hm(d + dur),
      dep_min: d,
      arr_min: d + dur,
      dur,
      changes: ch,
      via,
      fares,
    });
  });
  return out;
}

export const AIRLINES: [string, string, number][] = [
  ["Pennine Air", "PN", 35],
  ["Skyway Regional", "SK", 45],
  ["Brigantia Airways", "BG", 40],
];

export function flightsFor(a: string, b: string): Service[] {
  const r = rng(`flight:${a}>${b}`);
  const km = gcKm(a, b);
  const dur = pyRound((km / 640) * 60) + 38;
  const out: Service[] = [];
  const deps = r.sample(range(6 * 60 + 30, 20 * 60, 5), 3).sort((x, y) => x - y);
  deps.forEach((d, i) => {
    const [name, code, fee] = AIRLINES[(i + hashKey(a, b)) % 3] as [string, string, number];
    const basic = pyRound((3900 + km * 11) * r.uniform(0.75, 1.35));
    const id = `F-${code}${r.randint(100, 899)}`;
    const flight = `${code} ${r.randint(100, 899)}`;
    out.push({
      id,
      airline: name,
      flight,
      dep: hm(d),
      arr: hm(d + dur),
      dep_min: d,
      arr_min: d + dur,
      dur,
      changes: 0,
      via: [],
      fares: [
        {
          code: "BASIC",
          name: "Basic",
          cls: "Economy",
          price: money(basic),
          change_fee: fee,
          refundable: false,
          bag: false,
        },
        {
          code: "FLEX",
          name: "Flex",
          cls: "Economy",
          price: money(pyRound(basic * 1.9)),
          change_fee: 0,
          refundable: true,
          bag: true,
        },
      ],
    });
  });
  return out;
}

export function carsFor(c: string) {
  const r = rng(`car:${c}`);
  return [
    { cls: "Economy", model: "Fiat 500 or similar", seats: 4, rate: r.randint(27, 36) },
    { cls: "Compact", model: "VW Golf or similar", seats: 5, rate: r.randint(35, 45) },
    { cls: "Estate", model: "Skoda Octavia Estate or similar", seats: 5, rate: r.randint(48, 59) },
    { cls: "SUV", model: "Volvo XC60 or similar", seats: 5, rate: r.randint(68, 92) },
  ];
}

export const HOTEL_POOL = [
  "Station Lodge",
  "Station Lodge Express",
  "The {C} Grand",
  "Riverside View",
  "Riverside View Hotel & Spa",
  "Corner House Rooms",
  "Northern Rest",
  "Parkway Inn {C}",
  "Cathedral Quarter Hotel",
  "Bridge Street Suites",
  "Market Square Inn",
  "Premier Stay {C}",
  "The Old Mill Hotel",
  "Kingsway Apartments",
];

export function cityMap(c: string) {
  const r = rng(`map:${c}`);
  const y0 = r.randint(380, 560);
  const river = range(-20, 1041, 60).map((x) => {
    const wave = 60 * Math.sin(x / 160 + r.random() * 3);
    return [x, pyRound(y0 + wave + r.randint(-15, 15))];
  });
  const roads: number[][] = [];
  for (let k = 0; k < 7; k++) {
    if (r.random() < 0.5) {
      const y = r.randint(40, 660);
      roads.push([0, y, 1000, y + r.randint(-120, 120)]);
    } else {
      const x = r.randint(40, 960);
      roads.push([x, 0, x + r.randint(-160, 160), 700]);
    }
  }
  const parks: number[][] = [];
  for (let k = 0; k < 3; k++) {
    const px = r.randint(40, 860);
    const py = r.randint(40, 560);
    const pw = r.randint(60, 140);
    const ph = r.randint(40, 110);
    parks.push([px, py, pw, ph]);
  }
  const sx = r.randint(430, 570);
  const sy = r.randint(290, 410);
  return { river, roads, parks, centre: [500, 350], station: [sx, sy] };
}

function farEnough(p: number[], pts: number[][], d = 45): boolean {
  return pts.every((q) => dist(p, q) >= d);
}

export interface Site {
  id: string;
  name: string;
  pos: number[];
}
export interface Hotel {
  id: string;
  name: string;
  stars: number;
  rate: number;
  breakfast: boolean;
  pos: number[];
}

export function hotelsFor(c: string, sites: Site[]): Hotel[] {
  const r = rng(`hotel:${c}`);
  const cap = HOTEL_CAPS[c] ?? DEFAULT_CAP;
  const n = r.randint(6, 9);
  const names = r.sample(HOTEL_POOL, n);
  const out: Hotel[] = [];
  const pts = sites.map((s) => s.pos);
  names.forEach((nm, i) => {
    let p: number[];
    for (;;) {
      const ang = r.random() * 6.283;
      const rad = r.uniform(40, 320);
      p = [pyRound(500 + rad * Math.cos(ang)), pyRound(350 + rad * Math.sin(ang) * 0.85)];
      if (farEnough(p, pts)) {
        break;
      }
    }
    pts.push(p);
    const stars = r.choice([2, 3, 3, 3, 4, 4, 5]);
    const rate = pyRound(cap * (0.45 + 0.17 * stars) * r.uniform(0.82, 1.12));
    out.push({
      id: `H-${c.slice(0, 3).toUpperCase()}-${i + 1}`,
      name: nm.replaceAll("{C}", c),
      stars,
      rate,
      breakfast: r.random() < 0.45,
      pos: p,
    });
  });
  return out;
}

type HotelRow = [string, number, number, boolean, number[]];

function fixedHotels(prefix: string, rows: HotelRow[]): Hotel[] {
  return rows.map(([name, stars, rate, breakfast, pos], i) => ({ id: `H-${prefix}-${i + 1}`, name, stars, rate, breakfast, pos }));
}

export function glasgowHotels(): Hotel[] {
  return fixedHotels("GLA", [
    ["Clydeview Hotel", 3, 96, true, [430, 462]],
    ["Clydeview Hotel & Spa", 4, 142, true, [395, 400]],
    ["Station Lodge", 2, 64, false, [520, 330]],
    ["Station Lodge Express", 2, 71, false, [560, 180]],
    ["Merchant City Rooms", 3, 88, false, [742, 312]],
    ["Merchant City Suites", 4, 109, true, [662, 222]],
    ["The Glasgow Grand", 5, 185, true, [772, 198]],
    ["Parkway Inn Glasgow", 3, 79, false, [880, 560]],
    ["Northern Rest", 2, 69, false, [228, 150]],
  ]);
}

export const GLASGOW_SITES: Record<string, number[]> = {
  C1012: [700, 250],
  C1009: [380, 420],
  C1030: [520, 560],
  C1039: [250, 205],
  C1047: [820, 480],
};

export function aberdeenHotels(): Hotel[] {
  return fixedHotels("ABE", [
    ["The Harbour Hotel", 4, 168, true, [620, 420]],
    ["Harbour Lodge", 2, 74, false, [660, 470]],
    ["Granite City Inn", 3, 92, true, [420, 300]],
    ["Bon Accord Rooms", 3, 81, false, [470, 250]],
    ["The Aberdeen Grand", 5, 210, true, [520, 360]],
    ["Station Lodge", 2, 77, false, [540, 400]],
    ["Union Street Suites", 4, 126, true, [380, 380]],
  ]);
}

export interface Catalog {
  trains: Record<string, Service[]>;
  flights: Record<string, Service[]>;
  hotels: Record<string, Hotel[]>;
  [key: string]: unknown;
}

function assertUniqueMin(services: Service[], prices: (s: Service) => number[], key: string): void {
  const allp = services.flatMap(prices).sort((x, y) => x - y);
  assert(allp.length > 1 && (allp[0] as number) < (allp[1] as number), `${key}: cheapest not unique ${allp.slice(0, 3)}`);
}

export function buildCatalog(): Catalog {
  const names = CITIES.map((c) => c[0]);
  const trains: Record<string, Service[]> = {};
  const flights: Record<string, Service[]> = {};
  for (const a of names) {
    for (const b of names) {
      if (a === b) {
        continue;
      }
      const ca = city(a);
      const cb = city(b);
      if (ca[3] && ca[3] === cb[3] && (HUBS.has(a) || HUBS.has(b))) {
        trains[`${a}|${b}`] = trainsFor(a, b);
      }
      if (ca[4] && cb[4] && gcKm(a, b) > 250) {
        flights[`${a}|${b}`] = flightsFor(a, b);
      }
    }
  }
  // hand-tuned services the long tasks rely on
  const lg = trains["Leeds|Glasgow"] as Service[];
  const spec: [number, number, number, number | null][] = [
    [6 * 60 + 5, 237, 1, 58.2],
    [6 * 60 + 48, 247, 0, 46.9],
    [7 * 60 + 30, 231, 0, 39.8],
    [8 * 60 + 15, 256, 1, null],
    [10 * 60 + 40, 239, 0, 31.5],
    [13 * 60 + 12, 248, 1, 44.0],
    [17 * 60 + 45, 247, 0, 52.1],
  ];
  lg.length = 0;
  spec.forEach(([d, dur, ch, adv], i) => {
    const fares: Fare[] = [];
    if (adv) {
      fares.push({ code: "ADV", name: "Advance Single", cls: "Standard", price: adv });
    }
    fares.push(
      d < 570
        ? { code: "ANY", name: "Anytime Single", cls: "Standard", price: 139.5 }
        : { code: "OFF", name: "Off-Peak Single", cls: "Standard", price: 103.2 }
    );
    fares.push({ code: "FADV", name: "First Advance", cls: "First", price: pyRound((adv || 80) * 1.85, 2) });
    lg.push({
      id: `T-LG-${i + 1}`,
      operator: ["Caledonian Rail", "Northern Star Trains"][i % 2] as string,
      dep: hm(d),
      arr: hm(d + dur),
      dep_min: d,
      arr_min: d + dur,
      dur,
      changes: ch,
      via: ch ? ["York"] : [],
      fares,
    });
  });
  for (const key of ["Glasgow|Leeds", "Leeds|Bristol", "Leeds|Hull", "Leeds|York", "Leeds|London"]) {
    assertUniqueMin(
      trains[key] as Service[],
      (s) => s.fares.filter((f) => f.cls === "Standard").map((f) => f.price),
      key
    );
  }
  const durs = (trains["Leeds|Edinburgh"] as Service[]).map((s) => s.dur).sort((x, y) => x - y);
  assert((durs[0] as number) < (durs[1] as number), "Leeds|Edinburgh fastest must be unique");
  assertUniqueMin(flights["Leeds|Aberdeen"] as Service[], (s) => [(s.fares[0] as Fare).price], "Leeds|Aberdeen flights");

  const custByCity = new Map<string, Customer[]>();
  for (const cu of WORLD.customers) {
    const list = custByCity.get(cu.city) ?? [];
    list.push(cu);
    custByCity.set(cu.city, list);
  }
  const hotels: Record<string, Hotel[]> = {};
  const sites: Record<string, Site[]> = {};
  const maps: Record<string, unknown> = {};
  const cars: Record<string, unknown> = {};
  for (const c of names) {
    maps[c] = cityMap(c);
    cars[c] = carsFor(c);
    const r = rng(`sites:${c}`);
    const ss: Site[] = [];
    for (const cu of custByCity.get(c) ?? []) {
      let pos: number[] | null = null;
      if (c === "Glasgow") {
        pos = GLASGOW_SITES[cu.id] ?? null;
        if (!pos) {
          throw new Error(`KeyError: ${cu.id}`);
        }
      }
      while (pos === null) {
        const p = [r.randint(150, 850), r.randint(110, 600)];
        if (
          farEnough(
            p,
            ss.map((s) => s.pos),
            70
          )
        ) {
          pos = p;
        }
      }
      ss.push({ id: cu.id, name: cu.company, pos });
    }
    sites[c] = ss;
    if (c === "Glasgow") {
      hotels[c] = glasgowHotels();
    } else if (c === "Aberdeen") {
      hotels[c] = aberdeenHotels();
    } else {
      hotels[c] = hotelsFor(c, ss);
    }
  }
  // Glasgow sanity: within 1 km of Millbrook Garage must be clear-cut
  const mb = GLASGOW_SITES.C1012 as number[];
  for (const h of hotels.Glasgow ?? []) {
    const d = dist(h.pos, mb) / 100;
    assert(d <= 0.9 || d >= 1.25, `${h.name} ${d}`);
  }
  const road: Record<string, number> = {};
  names.forEach((a, i) => {
    for (const b of names.slice(i + 1)) {
      const m = pyRound((gcKm(a, b) * 1.22) / 1.609);
      road[`${a}|${b}`] = Math.max(m, 3);
      road[`${b}|${a}`] = Math.max(m, 3);
    }
  });
  return {
    generated_for: TODAY,
    cities: CITIES.map((c) => ({ name: c[0], lat: c[1], lon: c[2], rail: Boolean(c[3]), airport: c[4] })),
    home: "Leeds",
    trains,
    flights,
    cars,
    hotels,
    sites,
    maps,
    road_miles: road,
    policy: POLICY,
    categories: CATEGORIES.map(([n, v]) => ({ name: n, vat: v })),
    approvers: APPROVERS,
    finance_review: FINANCE_REVIEW,
    cost_centres: [
      { code: "OPS-LDS-01", name: "Operations - Leeds" },
      { code: "OPS-LDS-10", name: "Operations - Leeds (Fleet)" },
      { code: "SAL-NTH-02", name: "Sales - North" },
      { code: "SAL-STH-02", name: "Sales - South" },
      { code: "WHS-LDS-04", name: "Warehouse - Leeds" },
    ],
    customers: WORLD.customers.map((cu) => ({ id: cu.id, name: cu.company, city: cu.city })),
  };
}

// ---------------------------------------------------------------- receipts (truth lives only here + in pictures)
// id, file shown, uploaded, kind, merchant, city, date(ISO), time, lines [(text, amount)], total, vat
export type Receipt = [
  id: string,
  file: string,
  uploaded: string,
  kind: string,
  merchant: string,
  city: string,
  date: string,
  time: string,
  lines: [string, number][],
  total: number,
  vat: number | null,
];

export const RECEIPTS: Receipt[] = [
  ["R01", "IMG_4410.jpg", "2026-11-03", "taxi", "FINE CITY TAXIS", "Norwich", "2026-11-02", "18:42", [["Fare: Station to Colegate", 12.3]], 12.3, null],
  ["R02", "IMG_4417.jpg", "2026-11-04", "hotel", "CATHEDRAL QUARTER HOTEL", "Norwich", "2026-11-03", "08:05", [["Room 1 night @ 92.00", 92.0], ["Breakfast", 12.0]], 104.0, 17.33],
  ["R03", "IMG_4520.jpg", "2026-11-15", "rail", "WESTERN LINES", "Leeds", "2026-11-13", "06:31", [["Leeds > Cardiff Central", 0], ["Off-Peak Return, Std", 86.4]], 86.4, null],
  ["R04", "IMG_4523.jpg", "2026-11-15", "parking", "CITYPARK CARDIFF", "Cardiff", "2026-11-14", "17:40", [["Entry 14/11 08:12", 0], ["Exit 14/11 17:40", 0], ["Tariff 9-10 hrs", 11.5]], 11.5, 1.92],
  ["R05", "IMG_4531.jpg", "2026-11-21", "parking", "WELLINGTON PLACE CAR PARK", "Leeds", "2026-11-20", "18:02", [["Tariff up to 6 hrs", 6.0]], 6.0, 1.0],
  ["R06", "IMG_4602.jpg", "2026-12-02", "taxi", "BRISTOL BLUE CABS", "Bristol", "2026-12-01", "10:14", [["Temple Meads > Redcliffe Way", 14.6]], 14.6, null],
  ["R07", "IMG_4605.jpg", "2026-12-02", "food", "CRUST & CRUMB", "Bristol", "2026-12-02", "12:48", [["Chicken & pesto baguette", 5.95], ["Sparkling water", 2.5]], 8.45, 1.41],
  ["R08", "IMG_4608.jpg", "2026-12-03", "food", "THE GLASSHOUSE KITCHEN", "Bristol", "2026-12-02", "20:37", [["Fish of the day", 18.5], ["Side salad", 4.25], ["Lime & soda", 2.6], ["Service", 2.5]], 27.85, 4.64],
  ["R09", "IMG_4611.jpg", "2026-12-04", "hotel", "HARBOURSIDE HOTEL", "Bristol", "2026-12-03", "07:58", [["Arrive 01/12  Depart 03/12", 0], ["Room 2 nights @ 96.00", 192.0], ["Breakfast x2 @ 13.00", 26.0]], 218.0, 36.33],
  ["R10", "IMG_4612.jpg", "2026-12-04", "taxi", "BRISTOL BLUE CABS", "Bristol", "2026-12-03", "16:55", [["Harbourside > Temple Meads", 18.4]], 18.4, null],
  ["R11", "IMG_4650.jpg", "2026-12-09", "food", "OLIVE & VINE", "Leeds", "2026-12-09", "13:52", [["Lunch for 3", 54.2], ["Service", 10.0]], 64.2, 10.7],
  ["R12", "IMG_4655.jpg", "2026-12-10", "fuel", "NORTHWAY FUEL", "York", "2026-12-10", "16:20", [["Unleaded 33.2 L", 52.18]], 52.18, 8.7],
  ["R13", "IMG_4660.jpg", "2026-12-11", "food", "BEAN THERE", "Leeds", "2026-12-11", "08:41", [["Flat white", 3.6]], 3.6, 0.6],
  ["R14", "IMG_4662.jpg", "2026-12-12", "shop", "PAPER & PEN CO", "Leeds", "2026-12-12", "11:20", [["A4 notebooks x3", 11.97], ["Gel pens", 4.02]], 15.99, 2.67],
  ["R15", "IMG_4301.jpg", "2026-10-20", "rail", "PENNINE RAIL", "Leeds", "2026-10-19", "07:02", [["Leeds > London", 0], ["Anytime Return, Std", 142.3]], 142.3, null],
  ["R16", "IMG_4302.jpg", "2026-10-21", "hotel", "PREMIER STAY LONDON", "London", "2026-10-21", "07:40", [["Room 1 night @ 176.00", 176.0]], 176.0, 29.33],
  ["R17", "IMG_4555.jpg", "2026-11-26", "taxi", "HUMBER CARS", "Hull", "2026-11-25", "09:30", [["Paragon > Marina", 9.8]], 9.8, null],
  ["R18", "IMG_4556.jpg", "2026-11-26", "rail", "NORTHERN STAR TRAINS", "Leeds", "2026-11-25", "07:15", [["Leeds > Hull", 0], ["Off-Peak Day Return", 21.4]], 21.4, null],
];
export const BUSY_RECEIPTS: Receipt[] = [
  ["R19", "IMG_4590.jpg", "2026-11-30", "taxi", "BRISTOL BLUE CABS", "Bristol", "2026-11-01", "22:10", [["Clifton > Temple Meads", 16.2]], 16.2, null],
  ["R20", "IMG_4603.jpg", "2026-12-02", "food", "HARBOUR FISH BAR", "Bristol", "2026-12-01", "19:44", [["Cod & chips", 11.5], ["Mushy peas", 2.2], ["Tea", 1.8], ["Cake", 4.0]], 19.5, 3.25],
  ["R21", "IMG_4609.jpg", "2026-12-03", "taxi", "AVON CARS", "Bristol", "2026-12-01", "21:58", [["Harbourside > Redcliffe", 7.9]], 7.9, null],
  ["R22", "IMG_4610.jpg", "2026-12-03", "food", "THE GLASSHOUSE KITCHEN", "Bristol", "2026-12-01", "13:05", [["Soup of the day", 6.5], ["Coffee", 3.1]], 9.6, 1.6],
  ["R23", "IMG_4380.jpg", "2026-10-28", "hotel", "HARBOURSIDE HOTEL", "Bristol", "2026-10-28", "07:30", [["Arrive 27/10  Depart 28/10", 0], ["Room 1 night @ 99.00", 99.0]], 99.0, 16.5],
  ["R24", "IMG_4640.jpg", "2026-12-08", "parking", "QUARRY HILL CAR PARK", "Leeds", "2026-12-08", "17:30", [["Tariff up to 8 hrs", 9.0]], 9.0, 1.5],
  ["R25", "IMG_4645.jpg", "2026-12-08", "taxi", "AIRE VALLEY TAXIS", "Leeds", "2026-12-08", "07:50", [["Headingley > Wharf Lane", 11.7]], 11.7, null],
  ["R26", "IMG_4500.jpg", "2026-11-12", "food", "BEAN THERE", "Leeds", "2026-11-12", "08:30", [["Americano", 2.9]], 2.9, 0.48],
  ["R27", "IMG_4510.jpg", "2026-11-13", "food", "CAFFE CALDO", "Cardiff", "2026-11-13", "12:20", [["Panini", 6.4], ["Latte", 3.3]], 9.7, 1.62],
  ["R28", "IMG_4606.jpg", "2026-12-02", "taxi", "BRISTOL BLUE CABS", "Bristol", "2026-12-02", "09:02", [["Redcliffe Way > Avonmouth", 21.3]], 21.3, null],
  ["R29", "IMG_4613.jpg", "2026-12-04", "rail", "WESTERN LINES", "Bristol", "2026-12-03", "17:22", [["Bristol TM > Leeds", 0], ["Advance Single, Std", 41.6]], 41.6, null],
  ["R30", "IMG_4599.jpg", "2026-12-01", "rail", "WESTERN LINES", "Leeds", "2026-12-01", "06:40", [["Leeds > Bristol TM", 0], ["Advance Single, Std", 38.9]], 38.9, null],
];
export const ALL_RECEIPTS: Map<string, Receipt> = new Map([...RECEIPTS, ...BUSY_RECEIPTS].map((r) => [r[0], r]));

/** The truth about a receipt, which only its picture shows. */
export function receiptTruth(rid: string) {
  const r = ALL_RECEIPTS.get(rid);
  if (!r) {
    throw new Error(`KeyError: ${rid}`);
  }
  return { id: r[0], kind: r[3], merchant: r[4], city: r[5], date: r[6], total: r[9], vat: r[10] };
}

function esc(s: string): string {
  return s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

const RECEIPT_TITLES: Record<string, string> = {
  taxi: "FARE RECEIPT",
  hotel: "GUEST FOLIO",
  rail: "TICKET RECEIPT",
  parking: "PARKING RECEIPT",
  fuel: "SALES RECEIPT",
  food: "ITEMISED BILL",
  shop: "SALES RECEIPT",
};

export function receiptSvg(r: Receipt): string {
  const [rid, , , kind, merchant, cty, date, time, lines, total, vat] = r;
  const g = rng(`rcpt:${rid}`);
  const w = 380;
  const half = Math.floor(w / 2);
  const rows: string[] = [];
  let y = 70;
  rows.push(`<text x="${half}" y="${y}" font-size="23" font-weight="700" text-anchor="middle">${esc(merchant)}</text>`);
  y += 26;
  rows.push(`<text x="${half}" y="${y}" font-size="15" text-anchor="middle">${esc(cty)}</text>`);
  y += 22;
  const title = RECEIPT_TITLES[kind];
  if (title === undefined) {
    throw new Error(`KeyError: ${kind}`);
  }
  rows.push(`<text x="${half}" y="${y}" font-size="14" text-anchor="middle" letter-spacing="2">${title}</text>`);
  y += 18;
  rows.push(`<line x1="24" y1="${y}" x2="${w - 24}" y2="${y}" stroke="#555" stroke-dasharray="4 3"/>`);
  y += 28;
  const d = `${date.slice(8, 10)}/${date.slice(5, 7)}/${date.slice(0, 4)}`;
  rows.push(
    `<text x="28" y="${y}" font-size="17">Date ${d}</text><text x="${w - 28}" y="${y}" font-size="17" text-anchor="end">${time}</text>`
  );
  y += 34;
  for (const [text, amt] of lines) {
    rows.push(`<text x="28" y="${y}" font-size="16">${esc(text)}</text>`);
    if (amt) {
      rows.push(`<text x="${w - 28}" y="${y}" font-size="16" text-anchor="end">${fixed(amt, 2)}</text>`);
    }
    y += 26;
  }
  y += 6;
  rows.push(`<line x1="24" y1="${y}" x2="${w - 24}" y2="${y}" stroke="#555" stroke-dasharray="4 3"/>`);
  y += 36;
  rows.push(
    `<text x="28" y="${y}" font-size="24" font-weight="700">TOTAL</text>` +
      `<text x="${w - 28}" y="${y}" font-size="24" font-weight="700" text-anchor="end">&#163;${fixed(total, 2)}</text>`
  );
  y += 28;
  if (vat) {
    rows.push(
      `<text x="28" y="${y}" font-size="15">incl. VAT 20%</text><text x="${w - 28}" y="${y}" font-size="15" text-anchor="end">&#163;${fixed(vat, 2)}</text>`
    );
    y += 24;
  }
  const pay = g.choice(["Paid: CONTACTLESS", "Paid: CARD", "Paid: CASH", "Paid: ACCOUNT"]);
  rows.push(`<text x="28" y="${y}" font-size="15">${pay}</text>`);
  y += 34;
  rows.push(`<text x="${half}" y="${y}" font-size="14" text-anchor="middle">Thank you</text>`);
  y += 20;
  rows.push(
    `<text x="${half}" y="${y}" font-size="12" text-anchor="middle" fill="#777">Ref ${g.randint(100_000, 999_999)}</text>`
  );
  const h = y + 40;
  const rot = pyRound(g.uniform(-2.2, 2.2), 1);
  const paper = g.choice(["#f6f3ea", "#f2efe6", "#fbfaf5", "#efece2"]);
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-30 -20 ${w + 60} ${h + 40}" width="${w + 60}" height="${h + 40}">` +
    `<rect x="-30" y="-20" width="${w + 60}" height="${h + 40}" fill="#3a3a40"/>` +
    `<g transform="rotate(${floatStr(rot)} ${floatStr(w / 2)} ${floatStr(h / 2)})">` +
    `<rect x="0" y="0" width="${w}" height="${h}" fill="${paper}"/>` +
    `<g font-family="Consolas, Courier New, monospace" fill="#222">${rows.join("")}</g></g></svg>`
  );
}

export function receiptState(r: Receipt) {
  return { id: r[0], file: r[1], uploaded: r[2], image: `receipts/${r[0]}.svg` };
}

// ---------------------------------------------------------------- state

interface Leg {
  dir: string;
  mode: string;
  from: string;
  to: string;
  date: string;
  service_id: string;
  operator: string | undefined;
  dep: string;
  arr: string;
  dur: number;
  changes: number;
  fare_code: string;
  fare_name: string;
  cls: string;
  price: number;
}
interface TripHotel {
  hotel_id: string;
  name: string;
  city: string;
  stars: number;
  rate: number;
  nights: number;
  checkin: string;
  checkout: string;
  breakfast: boolean;
  total: number;
}
interface Trip {
  id: string;
  status: string;
  legs: Leg[];
  addons: unknown[];
  hotel: TripHotel | null;
  approvers: Approver[];
  total?: number;
  step: number;
  [key: string]: unknown;
}

function services(cat: Catalog, mode: string, frm: string, to: string): Service[] {
  const lst = (mode === "train" ? cat.trains : cat.flights)[`${frm}|${to}`];
  if (!lst) {
    throw new Error(`KeyError: ${frm}|${to}`);
  }
  return lst;
}

export function findService(cat: Catalog, mode: string, frm: string, to: string, sid: string): Service {
  const s = services(cat, mode, frm, to).find((x) => x.id === sid);
  if (!s) {
    throw new Error(`StopIteration: ${sid}`);
  }
  return s;
}

export function makeLeg(
  cat: Catalog,
  dirn: string,
  mode: string,
  frm: string,
  to: string,
  date: string,
  idx: number,
  fareCode: string
): Leg {
  const s = services(cat, mode, frm, to)[idx] as Service;
  const f = s.fares.find((x) => x.code === fareCode);
  if (!f) {
    throw new Error(`StopIteration: ${fareCode}`);
  }
  return {
    dir: dirn,
    mode,
    from: frm,
    to,
    date,
    service_id: s.id,
    operator: s.operator || s.airline,
    dep: s.dep,
    arr: s.arr,
    dur: s.dur,
    changes: s.changes,
    fare_code: f.code,
    fare_name: f.name,
    cls: f.cls,
    price: f.price,
  };
}

export function firstFare(
  cat: Catalog,
  mode: string,
  frm: string,
  to: string,
  codes: readonly string[] = ["ADV", "BASIC", "OFF", "ANY"]
): [number, string] {
  const lst = services(cat, mode, frm, to);
  for (const [i, s] of lst.entries()) {
    for (const f of s.fares) {
      if (codes.includes(f.code)) {
        return [i, f.code];
      }
    }
  }
  throw new Error("ValueError");
}

export function makeHotel(
  cat: Catalog,
  c: string,
  hid: string,
  checkin: string,
  checkout: string,
  nights: number
): TripHotel {
  const h = (cat.hotels[c] ?? []).find((x) => x.id === hid);
  if (!h) {
    throw new Error(`StopIteration: ${hid}`);
  }
  return {
    hotel_id: hid,
    name: h.name,
    city: c,
    stars: h.stars,
    rate: h.rate,
    nights,
    checkin,
    checkout,
    breakfast: h.breakfast,
    total: h.rate * nights,
  };
}

type Approval = [status: string, at: string];

export function chain(statuses: readonly Approval[], finance = false): Approver[] {
  const steps: Approver[] = APPROVERS.map((a) => ({ ...a }));
  if (finance) {
    steps.splice(2, 0, { ...FINANCE_REVIEW });
  }
  steps.forEach((s, i) => {
    const a = statuses[i];
    if (a) {
      s.status = a[0];
      s.at = a[1];
    } else {
      s.status = "waiting";
      s.at = null;
    }
  });
  return steps;
}

export function tripTotal(t: Trip): number {
  let tot = 0;
  for (const l of t.legs) {
    tot += l.price;
  }
  tot += t.addons.length * POLICY.flexicover_price * t.legs.filter((l) => l.mode !== "car").length;
  if (t.hotel) {
    tot += t.hotel.total;
  }
  return pyRound(tot, 2);
}

interface TripOpts {
  hotel?: TripHotel | null;
  approvals?: readonly Approval[];
  mode?: string;
  created?: string;
  submitted?: string | null;
  flags?: readonly string[];
  justification?: string;
  cost?: string;
}

export function trip(
  cat: Catalog,
  tid: string,
  status: string,
  purpose: string,
  customer: string | null,
  origin: string,
  dest: string,
  dep: string,
  ret: string | null,
  legsSpec: [string, string, string, string][],
  opts: TripOpts = {}
): Trip {
  const {
    hotel = null,
    approvals = [],
    mode = "train",
    created = "2026-11-20",
    submitted = null,
    flags = [],
    justification = "",
    cost = "OPS-LDS-01",
  } = opts;
  const legs: Leg[] = [];
  for (const [dirn, frm, to, date] of legsSpec) {
    const [i, code] = firstFare(cat, mode, frm, to);
    legs.push(makeLeg(cat, dirn, mode, frm, to, date, i, code));
  }
  const t: Trip = {
    id: tid,
    status,
    purpose,
    customer,
    cost_centre: cost,
    type: ret ? "return" : "oneway",
    origin,
    destination: dest,
    depart_date: dep,
    return_date: ret,
    mode,
    legs,
    addons: [],
    hotel,
    flags: [...flags],
    justification,
    approvers: chain(approvals, flags.length > 0),
    created_at: created,
    submitted_at: submitted,
    cancel_reason: "",
    step: 4,
  };
  t.total = tripTotal(t);
  return t;
}

const VAT_RATES = new Map(CATEGORIES);

export function line(
  lid: string,
  date: string,
  catName: string,
  desc: string,
  amount: number,
  receipt: string | null = null,
  noReason = "",
  mileage: unknown = null
) {
  const vat = VAT_RATES.get(catName);
  if (vat === undefined) {
    throw new Error(`KeyError: ${catName}`);
  }
  return {
    id: lid,
    date,
    category: catName,
    description: desc,
    amount,
    vat: pyRound((amount * vat) / (100 + vat), 2),
    receipt_id: receipt,
    no_receipt_reason: noReason,
    mileage,
  };
}

interface Comment {
  by: string;
  at: string;
  text: string;
}

export function claim(
  cid: string,
  title: string,
  status: string,
  created: string,
  lines: ReturnType<typeof line>[],
  opts: { submitted?: string | null; comments?: Comment[]; trip?: string | null } = {}
) {
  let sum = 0;
  for (const l of lines) {
    sum += l.amount;
  }
  return {
    id: cid,
    title,
    status,
    created,
    submitted_at: opts.submitted ?? null,
    trip_id: opts.trip ?? null,
    lines,
    comments: [...(opts.comments ?? [])],
    total: pyRound(sum, 2),
  };
}

function hotelId(cat: Catalog, c: string, i: number): string {
  return (cat.hotels[c]?.[i] as Hotel).id;
}

export function buildState(cat: Catalog, variant: string | null = null) {
  const u = WORLD.employees.find((e) => e.id === WORLD.user);
  if (!u) {
    throw new Error("StopIteration: user");
  }
  const trips: Trip[] = [
    trip(cat, "TR-2401", "Completed", "Quarterly review with London accounts", null, "Leeds", "London",
      "2026-10-19", "2026-10-21", [["out", "Leeds", "London", "2026-10-19"], ["ret", "London", "Leeds", "2026-10-21"]], {
        hotel: makeHotel(cat, "London", hotelId(cat, "London", 0), "2026-10-19", "2026-10-21", 2),
        approvals: [["approved", "2026-10-02"], ["approved", "2026-10-03"], ["approved", "2026-10-03"]],
        created: "2026-10-01", submitted: "2026-10-01",
      }),
    trip(cat, "TR-2405", "Completed", "Thornbury Cafe delivery review", "C1019", "Leeds", "Cardiff",
      "2026-11-13", "2026-11-14", [["out", "Leeds", "Cardiff", "2026-11-13"], ["ret", "Cardiff", "Leeds", "2026-11-14"]], {
        hotel: makeHotel(cat, "Cardiff", hotelId(cat, "Cardiff", 1), "2026-11-13", "2026-11-14", 1),
        approvals: [["approved", "2026-11-03"], ["approved", "2026-11-04"], ["approved", "2026-11-04"]],
        created: "2026-11-02", submitted: "2026-11-02",
      }),
    trip(cat, "TR-2407", "Completed", "Harrowgate Books account visit", "C1007", "Leeds", "Norwich",
      "2026-11-02", "2026-11-03", [["out", "Leeds", "Norwich", "2026-11-02"], ["ret", "Norwich", "Leeds", "2026-11-03"]], {
        approvals: [["approved", "2026-10-20"], ["approved", "2026-10-21"], ["approved", "2026-10-21"]],
        created: "2026-10-19", submitted: "2026-10-19",
      }),
    trip(cat, "TR-2409", "Completed", "Driftwood Builders and Kestrel Bakery visits", "C1003", "Leeds", "Bristol",
      "2026-12-01", "2026-12-03", [["out", "Leeds", "Bristol", "2026-12-01"], ["ret", "Bristol", "Leeds", "2026-12-03"]], {
        approvals: [["approved", "2026-11-18"], ["approved", "2026-11-19"], ["approved", "2026-11-19"]],
        created: "2026-11-17", submitted: "2026-11-17",
      }),
    trip(cat, "TR-2410", "Approved", "London depot planning workshop", null, "Leeds", "London",
      "2027-01-20", "2027-01-21", [["out", "Leeds", "London", "2027-01-20"], ["ret", "London", "Leeds", "2027-01-21"]], {
        hotel: makeHotel(cat, "London", hotelId(cat, "London", 2), "2027-01-20", "2027-01-21", 1),
        approvals: [["approved", "2026-12-02"], ["approved", "2026-12-03"], ["approved", "2026-12-04"]],
        created: "2026-12-01", submitted: "2026-12-01",
      }),
    trip(cat, "TR-2412", "Submitted", "Greystone Clinic quarterly review", "C1006", "Leeds", "Aberdeen",
      "2027-01-12", "2027-01-14", [["out", "Leeds", "Aberdeen", "2027-01-12"], ["ret", "Aberdeen", "Leeds", "2027-01-14"]], {
        hotel: makeHotel(cat, "Aberdeen", "H-ABE-3", "2027-01-12", "2027-01-14", 2), mode: "flight",
        approvals: [["approved", "2026-12-10"]], created: "2026-12-09", submitted: "2026-12-09",
      }),
    trip(cat, "TR-2414", "Approved", "Birchfield Florist route check", "C1001", "Leeds", "Hull",
      "2026-12-17", "2026-12-17", [["out", "Leeds", "Hull", "2026-12-17"], ["ret", "Hull", "Leeds", "2026-12-17"]], {
        approvals: [["approved", "2026-12-08"], ["approved", "2026-12-08"], ["approved", "2026-12-09"]],
        created: "2026-12-07", submitted: "2026-12-07",
      }),
    trip(cat, "TR-2415", "Submitted", "Oakhaven Gym Ltd contract renewal", "C1054", "Leeds", "Hull",
      "2027-01-21", "2027-01-21", [["out", "Leeds", "Hull", "2027-01-21"], ["ret", "Hull", "Leeds", "2027-01-21"]], {
        approvals: [], created: "2026-12-11", submitted: "2026-12-11",
      }),
  ];
  const t3 = trips[3] as Trip;
  t3.hotel = {
    hotel_id: "EXT",
    name: "Harbourside Hotel",
    city: "Bristol",
    stars: 3,
    rate: 96,
    nights: 2,
    checkin: "2026-12-01",
    checkout: "2026-12-03",
    breakfast: false,
    total: 192,
  };
  t3.total = tripTotal(t3);
  for (const t of trips) {
    if (t.status === "Submitted") {
      const a = t.approvers.find((x) => x.status === "waiting");
      if (a) {
        a.status = "pending";
      }
    }
  }
  const claims = [
    claim("CL-1041", "London quarterly review (Oct)", "Paid", "2026-10-22", [
      line("L1", "2026-10-19", "Rail travel", "Leeds - London return", 142.3, "R15"),
      line("L2", "2026-10-21", "Hotel / accommodation", "Premier Stay London", 176.0, "R16"),
    ], { submitted: "2026-10-22", trip: "TR-2401" }),
    claim("CL-1052", "Norwich visit (Nov)", "Rejected", "2026-11-04", [
      line("L1", "2026-11-02", "Taxi", "Station to Harrowgate Books", 12.3, "R01"),
      line("L2", "2026-11-03", "Hotel / accommodation", "Cathedral Quarter Hotel", 104.0, "R02"),
    ], {
      submitted: "2026-11-04", trip: "TR-2407",
      comments: [{ by: "Hugo Dahl", at: "2026-11-09", text: "Hotel was not on the approved trip. Please raise a trip amendment first." }],
    }),
    claim("CL-1058", "Cardiff visit (Nov)", "Queried", "2026-11-15", [
      line("L1", "2026-11-13", "Rail travel", "Leeds - Cardiff off-peak return", 86.4, "R03"),
      line("L2", "2026-11-14", "Parking", "CityPark Cardiff", 7.5),
    ], {
      submitted: "2026-11-16", trip: "TR-2405",
      comments: [{
        by: "Finance (Ben Abbott)", at: "2026-11-20",
        text: "Line 2 (parking, 14 Nov) has no receipt and the amount does not look right. Please attach the car park receipt, correct the amount to match it and resubmit.",
      }],
    }),
    claim("CL-1060", "Hull visit (Nov)", "Approved", "2026-11-26", [
      line("L1", "2026-11-25", "Rail travel", "Leeds - Hull day return", 21.4, "R18"),
      line("L2", "2026-11-25", "Taxi", "Paragon to the Marina", 9.8, "R17"),
    ], { submitted: "2026-11-26" }),
    claim("CL-1062", "Bristol trip (Dec)", "Draft", "2026-12-04", [], { trip: "TR-2409" }),
    claim("CL-1065", "Misc December", "Draft", "2026-12-12", []),
    claim("CL-1066", "December misc", "Draft", "2026-12-11", [
      line("L1", "2026-12-11", "Meals - subsistence (own)", "Coffee before site visit", 3.6, "R13"),
      line("L2", "2026-12-12", "Stationery", "Notebooks for depot audits", 15.99, "R14"),
    ]),
  ];
  // the Bristol draft is a trap for the three-receipts task only if used; keep it empty but present
  const recs = RECEIPTS.map(receiptState);
  const st = {
    app: "travel",
    user: { id: u.id, name: u.name, email: u.email, dept: u.dept, title: u.title, home: "Leeds" },
    consent: { decided: false, analytics: true, personalisation: true },
    trips,
    claims,
    receipts: recs,
    mileage: { tax_year_start: "2026-04-06", ytd_miles: 9960, vehicle: "Own car (petrol)" },
    next: { trip: 2416, claim: 1067, line: 100 },
    prefs: { seat: "Window", rail_card: "None" },
  };
  if (variant === "busy") {
    const all = [...recs, ...BUSY_RECEIPTS.map(receiptState)];
    // stable sort by upload date, like Python's sorted
    st.receipts = all.sort((x, y) => {
      if (x.uploaded < y.uploaded) {
        return -1;
      }
      return x.uploaded > y.uploaded ? 1 : 0;
    });
    st.consent = { decided: true, analytics: false, personalisation: false };
  }
  if (variant === "overbudget") {
    st.consent = { decided: true, analytics: false, personalisation: false };
    const t = trip(cat, "TR-2416", "Draft", "Greystone Clinic workshop", "C1006", "Leeds", "Aberdeen",
      "2027-01-26", "2027-01-28", [["out", "Leeds", "Aberdeen", "2027-01-26"], ["ret", "Aberdeen", "Leeds", "2027-01-28"]], {
        hotel: makeHotel(cat, "Aberdeen", "H-ABE-1", "2027-01-26", "2027-01-28", 2), mode: "flight",
        approvals: [], created: "2026-12-13", flags: ["Hotel rate £168 is over the £130 nightly cap for Aberdeen"],
      });
    t.approvers = chain([], true);
    t.step = 4;
    st.trips.push(t);
    st.next.trip = 2417;
  }
  return st;
}

/** Python's `write_text` in text mode turns each "\n" into the platform's line ending. */
function writeText(path: string, text: string): void {
  writeFileSync(path, EOL === "\n" ? text : text.replaceAll("\n", EOL), "utf8");
}

function main(): void {
  const args = process.argv.slice(2);
  const at = args.indexOf("--out");
  let out = HERE;
  if (at >= 0) {
    const dir = args[at + 1];
    if (!dir) {
      throw new Error("--out needs a folder");
    }
    out = resolve(dir);
  }
  mkdirSync(out, { recursive: true });
  const cat = buildCatalog();
  writeText(join(out, "catalog.json"), pyJson(cat));
  mkdirSync(join(out, "receipts"), { recursive: true });
  for (const r of [...RECEIPTS, ...BUSY_RECEIPTS]) {
    writeText(join(out, "receipts", `${r[0]}.svg`), receiptSvg(r));
  }
  writeText(join(out, "seed.json"), pyJson(buildState(cat), 1));
  for (const v of ["busy", "overbudget"]) {
    writeText(join(out, `seed.${v}.json`), pyJson(buildState(cat, v), 1));
  }
  // Python measured json.dumps(cat) with ", " and ": " separators
  const compact = pyJson(cat);
  let seps = 0;
  let inString = false;
  for (let i = 0; i < compact.length; i++) {
    const c = compact[i];
    if (inString) {
      if (c === "\\") {
        i++;
      } else if (c === '"') {
        inString = false;
      }
    } else if (c === '"') {
      inString = true;
    } else if (c === "," || c === ":") {
      seps++;
    }
  }
  console.log(
    "catalog",
    Math.floor((compact.length + seps) / 1024),
    "KB;",
    Object.keys(cat.trains).length,
    "rail routes;",
    Object.keys(cat.flights).length,
    "air routes"
  );
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
