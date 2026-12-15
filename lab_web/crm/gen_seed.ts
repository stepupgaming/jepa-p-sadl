// Builds seed.json (+ seed.fresh.json, seed.expiry.json) for the crm app from ../../world.json.
//
//     node gen_seed.ts [--out <dir>]
//
// Deterministic (fixed random seed). Facts that tasks rely on are set explicitly below (search 'TASK').
// A port of gen_seed.py: it makes the same random calls in the same order, so the files come out
// byte for byte the same.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { EOL } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { PyRandom } from "../../tools/pyrandom.ts";

type Json = Record<string, unknown>;
type WorldCustomer = {
  id: string;
  company: string;
  contact: string;
  email: string;
  city: string;
  tier: string;
  since: string;
  account_manager: string;
};
type Employee = { id: string; name: string; dept: string; title: string };

const HERE = dirname(fileURLToPath(import.meta.url));
const OUT = outDir(process.argv.slice(2)) ?? HERE;
const WORLD = JSON.parse(readFileSync(join(HERE, "..", "..", "world.json"), "utf8")) as {
  company: { today: string };
  employees: Employee[];
  customers: WorldCustomer[];
  test_login: { username: string; password: string };
};
const R = new PyRandom(20_261_214);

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

// postcode district, phone prefix, streets
const CITY: Record<string, [string, string, string[]]> = {
  Derry: ["BT48", "028 71", ["Strand Road", "Shipquay Street", "Foyle Street", "Bishop Street"]],
  Hull: ["HU1", "01482", ["Humber Street", "Whitefriargate", "Lowgate", "Posterngate"]],
  Bath: ["BA1", "01225", ["Milsom Street", "Walcot Street", "Gay Street", "Broad Street"]],
  Bristol: ["BS1", "0117", ["Corn Street", "Park Row", "Welsh Back", "King Street"]],
  Leeds: ["LS1", "0113", ["Boar Lane", "Call Lane", "Park Square", "Vicar Lane"]],
  Aberdeen: ["AB10", "01224", ["Union Street", "Holburn Street", "Crown Street", "Bon Accord Street"]],
  Norwich: ["NR1", "01603", ["Prince of Wales Road", "King Street", "Rose Lane", "Ber Street"]],
  Glasgow: ["G1", "0141", ["Ingram Street", "Candleriggs", "Wilson Street", "Albion Street"]],
  Cardiff: ["CF10", "029 20", ["Womanby Street", "Mill Lane", "Westgate Street", "Caroline Street"]],
  Oxford: ["OX1", "01865", ["Cornmarket Street", "St Aldates", "Turl Street", "Pembroke Street"]],
  Exeter: ["EX1", "01392", ["Fore Street", "Gandy Street", "Cathedral Close", "Southernhay"]],
  York: ["YO1", "01904", ["Stonegate", "Petergate", "Fossgate", "Micklegate"]],
};
const INDUSTRY: Record<string, string> = {
  Bakery: "Food & Drink",
  Cafe: "Food & Drink",
  Florist: "Retail",
  Books: "Retail",
  Garage: "Automotive",
  Builders: "Construction",
  Gym: "Leisure",
  Studio: "Creative",
  Clinic: "Healthcare",
  Hotel: "Hospitality",
};
const FIRST = [
  "Alice",
  "Bram",
  "Chloe",
  "Dev",
  "Ellis",
  "Fern",
  "Gus",
  "Hannah",
  "Isla",
  "Jai",
  "Kira",
  "Liam",
  "Maya",
  "Noor",
  "Owen",
  "Pia",
  "Reza",
  "Sofia",
  "Theo",
  "Uma",
  "Viktor",
  "Wren",
  "Yara",
  "Zac",
  "Ruth",
  "Callum",
  "Amara",
  "Declan",
  "Freya",
  "Imran",
];
const LAST = [
  "Ashby",
  "Bell",
  "Crane",
  "Doyle",
  "Evans",
  "Finch",
  "Grant",
  "Hughes",
  "Iqbal",
  "Jones",
  "Kerr",
  "Lowe",
  "Mensah",
  "Nash",
  "Osei",
  "Price",
  "Quigley",
  "Reid",
  "Shah",
  "Turner",
  "Vance",
  "Walsh",
  "Young",
  "Zhou",
];
const ROLES = [
  "Office Manager",
  "Finance Director",
  "Purchasing Lead",
  "Owner",
  "Operations Manager",
  "Site Manager",
  "Accounts Payable",
  "Facilities Coordinator",
];
const SALES = WORLD.employees.filter((e) => e.dept === "Sales").map((e) => e.id); // E100 E106 E112 E118
const DEAL_TITLES = [
  "Spring fit-out",
  "Fasteners restock 2027",
  "Safety kit rollout",
  "Garden range Q2",
  "Paint contract",
  "Electrical refit",
  "Tool library upgrade",
  "Annual supply agreement",
  "Hi-vis replacement",
  "Workshop refurbishment",
  "Seasonal planters",
  "Signage & fixings",
  "Depot shelving",
  "Cordless tool fleet",
  "Winter maintenance pack",
];
const LOST_REASONS = ["Price", "Went with competitor", "No budget", "Timing"];
const NOTE_TEXT = [
  "Prefers invoices at month end.",
  "Asked about bulk discount on fasteners.",
  "Warehouse access is round the back; ring ahead.",
  "New finance contact from January.",
  "Very happy with last delivery, may expand order.",
  "Complained about late delivery in October.",
  "Wants quarterly review meetings.",
  "Ask for PO number on every order.",
  "Interested in the garden range for spring.",
  "Card on file expires soon - remind them.",
];
const CALL_SUBJ = [
  "Order follow-up",
  "Quarterly check-in",
  "Delivery query",
  "Pricing discussion",
  "Invoice question",
  "Product recommendation",
  "Renewal chat",
  "Stock availability",
];
const OUTCOMES = ["Connected", "Left voicemail", "No answer"];
const POSTCODE_LETTERS = "ABDEFGHJLNPQRSTUWXYZ";

const pad2 = (n: number) => String(n).padStart(2, "0");

function iso(d: string, h = 10, m = 0): string {
  return `${d}T${pad2(h)}:${pad2(m)}:00`;
}

const DAY_MS = 86_400_000;
const dayNumber = (isoDate: string) => Date.parse(`${isoDate}T00:00:00Z`) / DAY_MS;

function randDate(lo = "2026-01-05", hi = "2026-12-12"): string {
  const a = dayNumber(lo);
  const b = dayNumber(hi);
  return new Date((a + R.randint(0, b - a)) * DAY_MS).toISOString().slice(0, 10);
}

/** json.dumps(x, indent=1) (ensure_ascii on). */
function dumps(x: unknown): string {
  return JSON.stringify(x, null, 1).replace(
    /[\u007f-￿]/g,
    (ch) => `\\u${ch.charCodeAt(0).toString(16).padStart(4, "0")}`
  );
}

const customers: Json[] = [];
const contacts: Json[] = [];
let deals: Json[] = [];
const notes: Json[] = [];
let acts: Json[] = [];
for (const c of WORLD.customers) {
  const city = CITY[c.city];
  if (!city) {
    throw new Error(`no city data for ${c.city}`);
  }
  const [pc, tel, streets] = city;
  const noun = Object.keys(INDUSTRY).find((k) => c.company.includes(k));
  if (!noun) {
    throw new Error(`no industry for ${c.company}`);
  }
  const phone = tel.includes(" ")
    ? `${tel}${R.randint(10, 99)} ${R.randint(1000, 9999)}`
    : `${tel} ${R.randint(100, 999)} ${R.randint(100, 999)}`;
  const address = `${R.randint(1, 120)} ${R.choice(streets)}`;
  const postcode = `${pc} ${R.randint(1, 9)}${R.choice(POSTCODE_LETTERS)}${R.choice(POSTCODE_LETTERS)}`;
  const cust: Json = {
    id: c.id,
    company: c.company,
    contact: c.contact,
    email: c.email,
    phone,
    address,
    city: c.city,
    postcode,
    tier: c.tier,
    since: c.since,
    account_manager: c.account_manager,
    industry: INDUSTRY[noun],
    health: R.choice(["good", "good", "good", "watch", "risk"]),
    starred: false,
    tags: [],
  };
  customers.push(cust);
  // contacts: primary + 0..2 more
  contacts.push({
    id: `P${contacts.length + 3001}`,
    customer_id: c.id,
    name: c.contact,
    role: R.choice(ROLES),
    email: c.email,
    phone,
    primary: true,
  });
  for (let k = R.randint(0, 2); k > 0; k--) {
    const first = R.choice(FIRST);
    const last = R.choice(LAST);
    const dom = c.email.split("@")[1];
    const id = `P${contacts.length + 3001}`;
    const role = R.choice(ROLES);
    const mobile = `07${R.randint(700, 999)} ${R.randint(100_000, 999_999)}`;
    contacts.push({
      id,
      customer_id: c.id,
      name: `${first} ${last}`,
      role,
      email: `${first.toLowerCase()}.${last.toLowerCase()}@${dom}`,
      phone: mobile,
      primary: false,
    });
  }
  // deals
  for (let k = R.choice([0, 1, 1, 2, 2, 3]); k > 0; k--) {
    const st = R.choice(["Lead", "Lead", "Qualified", "Qualified", "Proposal", "Proposal", "Won", "Lost"]);
    const id = `D-${deals.length + 2001}`;
    const title = R.choice(DEAL_TITLES);
    const value = R.randrange(800, 32_000, 50);
    const owner = R.choice(SALES);
    const closed = st === "Won" || st === "Lost";
    const closeDate = closed ? randDate("2026-06-01", "2026-12-10") : randDate("2026-12-15", "2027-04-30");
    const d: Json = {
      id,
      customer_id: c.id,
      title,
      value,
      stage: st,
      owner,
      close_date: closeDate,
      created: randDate("2026-03-01", "2026-11-30"),
    };
    if (st === "Lost") {
      d.lost_reason = R.choice(LOST_REASONS);
    }
    deals.push(d);
  }
  // notes
  for (let k = R.choice([0, 0, 1, 1, 2]); k > 0; k--) {
    const nd = randDate();
    const id = `N-${notes.length + 5001}`;
    const at = iso(nd, R.randint(8, 17), R.choice([0, 15, 30, 45]));
    notes.push({ id, customer_id: c.id, author: c.account_manager, at, text: R.choice(NOTE_TEXT) });
  }
  // activities
  for (let k = R.randint(1, 5); k > 0; k--) {
    const ad = randDate("2026-06-01", "2026-12-12");
    const typ = R.choice(["call", "call", "email", "meeting"]);
    const id = `A-${acts.length + 7001}`;
    const at = iso(ad, R.randint(8, 17), R.choice([0, 10, 20, 30, 40, 50]));
    const by = R.choice([c.account_manager, ...SALES]);
    const a: Json = { id, customer_id: c.id, type: typ, at, by, subject: R.choice(CALL_SUBJ) };
    if (typ === "call") {
      a.direction = R.choice(["outbound", "inbound"]);
      a.duration_min = R.choice([3, 5, 8, 10, 12, 15, 20, 25]);
      a.outcome = R.choice(OUTCOMES);
      a.contact = c.contact;
      a.notes = "";
      a.follow_up = null;
    } else if (typ === "meeting") {
      a.location = R.choice(["On site", "Video call", "Our Leeds office"]);
    }
    acts.push(a);
  }
}

const C = new Map(customers.map((c) => [c.id as string, c]));
function cust(id: string): Json {
  const c = C.get(id);
  if (!c) {
    throw new Error(`unknown customer ${id}`);
  }
  return c;
}

// ---------------- TASK facts ----------------
// starred customers (icon-only star task targets Kestrel Bakery Ltd C1030 which starts un-starred)
for (const i of ["C1005", "C1012", "C1037"]) {
  cust(i).starred = true;
}
cust("C1030").starred = false;

// health lights: Silver customers in Aberdeen -> red: C1008, C1041 ; others not red. Gold Aberdeen C1024 red as a trap.
for (const [i, h] of [
  ["C1006", "watch"],
  ["C1008", "risk"],
  ["C1041", "risk"],
  ["C1042", "good"],
  ["C1024", "risk"],
  ["C1048", "good"],
]) {
  cust(i as string).health = h;
}

// deals: wipe & set deals of a few customers precisely
type DealSpec = [string, number, string, string, string];
function setDeals(cid: string, specs: DealSpec[]): void {
  deals = deals.filter((d) => d.customer_id !== cid);
  for (const [title, value, stage, owner, close] of specs) {
    const d: Json = {
      id: "",
      customer_id: cid,
      title,
      value,
      stage,
      owner,
      close_date: close,
      created: "2026-09-14",
    };
    if (stage === "Lost") {
      d.lost_reason = "Price";
    }
    deals.push(d);
  }
}

// Aberdeen Gold: C1021 C1024 C1027 C1032 C1040 C1048 -> biggest open deal = Millbrook Garage Group (C1032) 46,800
setDeals("C1032", [
  ["Depot shelving", 46_800, "Proposal", "E106", "2027-02-26"],
  ["Hi-vis replacement", 3200, "Won", "E106", "2026-10-02"],
]);
setDeals("C1048", [
  ["Annual supply agreement", 38_500, "Qualified", "E112", "2027-03-31"],
  ["Electrical refit", 21_400, "Proposal", "E112", "2027-01-29"],
  ["Signage & fixings", 52_000, "Lost", "E112", "2026-11-03"],
  ["Seasonal planters", 2900, "Lead", "E118", "2027-04-10"],
]);
setDeals("C1027", [
  ["Paint contract", 41_200, "Won", "E100", "2026-11-21"],
  ["Tool library upgrade", 12_750, "Lead", "E100", "2027-03-02"],
]);
setDeals("C1024", [["Cordless tool fleet", 29_900, "Proposal", "E118", "2027-01-15"]]);
setDeals("C1021", [["Seasonal planters", 8400, "Qualified", "E112", "2027-02-12"]]);
setDeals("C1040", [["Workshop refurbishment", 33_650, "Qualified", "E100", "2027-03-19"]]);
// Elmstead Gym Group C1044 'Spring fit-out' in Qualified (move to Proposal); trap: Elmstead Gym Ltd C1024 also gets one
setDeals("C1044", [
  ["Spring fit-out", 18_250, "Qualified", "E118", "2027-03-06"],
  ["Safety kit rollout", 4100, "Lead", "E118", "2027-02-02"],
]);
deals.push({
  id: "",
  customer_id: "C1024",
  title: "Spring fit-out",
  value: 9600,
  stage: "Qualified",
  owner: "E106",
  close_date: "2027-03-20",
  created: "2026-10-01",
});
setDeals("C1004", [["Spring fit-out", 7300, "Lead", "E100", "2027-04-01"]]);
// Driftwood Builders duplicate: C1060 has deals + notes that must move to C1003 on merge
setDeals("C1003", [["Annual supply agreement", 14_200, "Proposal", "E112", "2027-01-31"]]);
setDeals("C1060", [["Depot shelving", 6200, "Lead", "E112", "2027-02-20"]]);
// York: C1023 (no open deals), C1034 (has an open deal), C1037 (only Won/Lost deals)
setDeals("C1023", []);
setDeals("C1034", [["Garden range Q2", 5400, "Qualified", "E100", "2027-02-27"]]);
setDeals("C1037", [
  ["Paint contract", 11_800, "Won", "E106", "2026-08-14"],
  ["Electrical refit", 6400, "Lost", "E106", "2026-09-30"],
]);

// renumber deals
for (const [i, d] of deals.entries()) {
  d.id = `D-${2001 + i}`;
}

// Greystone Clinic C1006: last *phone call* 2026-12-09 by Oskar Silva (E106); a later email 2026-12-11.
acts = acts.filter((a) => a.customer_id !== "C1006");
acts.push(
  {
    id: "",
    customer_id: "C1006",
    type: "call",
    at: "2026-11-20T11:30:00",
    by: "E105",
    subject: "Quarterly check-in",
    direction: "outbound",
    duration_min: 12,
    outcome: "Connected",
    contact: "Yusuf Ivers",
    notes: "",
    follow_up: null,
  },
  {
    id: "",
    customer_id: "C1006",
    type: "call",
    at: "2026-12-09T15:40:00",
    by: "E106",
    subject: "Pricing discussion",
    direction: "inbound",
    duration_min: 18,
    outcome: "Connected",
    contact: "Yusuf Ivers",
    notes: "Wants 2027 price list.",
    follow_up: null,
  },
  {
    id: "",
    customer_id: "C1006",
    type: "email",
    at: "2026-12-11T09:05:00",
    by: "E105",
    subject: "2027 price list sent",
  },
  {
    id: "",
    customer_id: "C1006",
    type: "meeting",
    at: "2026-10-02T14:00:00",
    by: "E105",
    subject: "Site visit",
    location: "On site",
  }
);
// Driftwood old account has a note
notes.push({
  id: "",
  customer_id: "C1060",
  author: "E121",
  at: "2025-04-02T10:00:00",
  text: "Old account - orders now placed under the main Driftwood Builders record.",
});
// a stable sort by time, as Python's sort
acts.sort((x, y) => {
  const a = x.at as string;
  const b = y.at as string;
  if (a < b) {
    return -1;
  }
  return a > b ? 1 : 0;
});
for (const [i, a] of acts.entries()) {
  a.id = `A-${7001 + i}`;
}
for (const [i, n] of notes.entries()) {
  n.id = `N-${5001 + i}`;
}
// Juniper Cafe Group etc: make sure no existing note text collides with task texts (they are new sentences).

const state = {
  app: "crm",
  today: WORLD.company.today,
  user: { id: "E199", name: "Sam Rivera", username: WORLD.test_login.username },
  credentials: { username: WORLD.test_login.username, password: WORLD.test_login.password },
  session: { logged_in: true, expire_on: null, return_to: null } as Json,
  consent: { choice: "necessary", analytics: false, marketing: false, at: "2026-11-02T09:00:00" } as Json | null,
  ui: { whats_new_seen: false, columns: ["contact", "city", "tier", "account_manager", "since", "health"] },
  employees: WORLD.employees.map((e) => ({ id: e.id, name: e.name, dept: e.dept, title: e.title })),
  customers,
  contacts,
  deals,
  notes,
  activities: acts,
  revenue: {
    2025: { Q1: 312, Q2: 348, Q3: 387, Q4: 421 },
    2026: { Q1: 356, Q2: 402, Q3: 438, Q4: 297 },
  },
  exports: [],
  merges: [],
  trash: [],
};

function write(name: string, data: unknown): void {
  mkdirSync(OUT, { recursive: true });
  writeFileSync(join(OUT, name), dumps(data).replaceAll("\n", EOL), "utf8");
}

write("seed.json", state);
const fresh = structuredClone(state);
fresh.session = { logged_in: false, expire_on: null, return_to: null };
fresh.consent = null;
write("seed.fresh.json", fresh);
const exp = structuredClone(state);
exp.session = { logged_in: true, expire_on: "first_save", return_to: null };
exp.ui.whats_new_seen = true;
write("seed.expiry.json", exp);
console.log(
  customers.length,
  "customers",
  contacts.length,
  "contacts",
  deals.length,
  "deals",
  notes.length,
  "notes",
  acts.length,
  "activities"
);
