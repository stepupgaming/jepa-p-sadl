// Builds seed.json for the helpdesk app from ../../world.json.
//
//     node gen_seed.ts [--out <dir>]
//
// Deterministic. SLA due times are stored as minutes from an anchor ('sla_due_min'); the app sets ui.sla_anchor to the
// real clock the first time it loads after a reset, so the countdowns are live but their order is fixed.
// Positive SLA offsets are either +95 (T-4077, the one closest to breaching) or >= 420, so the 'Breaching SLA' view
// (overdue or due within 2 h) keeps the same members for hours. Facts that tasks rely on are marked TASK.
//
// A port of gen_seed.py: the same random calls in the same order, so the same data.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { EOL } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { PyRandom } from "../../tools/pyrandom.ts";

type Customer = { id: string; company: string; contact: string; email: string; tier: string; city: string };
type Employee = { id: string; name: string; title: string; dept: string };
type Message = { kind: string; author: string; author_id?: string; at: string; html: string; id?: string };
type Ticket = {
  id: string;
  subject: string;
  customer_id: string;
  requester: { name: string; email: string };
  status: string;
  priority: string;
  assignee: string | null;
  type: string;
  channel: string;
  tags: string[];
  created_at: string;
  updated_at: string;
  sla_due_min: number | null;
  satisfaction: number | null;
  hold_until: string | null;
  merged_into: string | null;
  messages: Message[];
};

const HERE = dirname(fileURLToPath(import.meta.url));
const OUT = outDir(process.argv.slice(2)) ?? HERE;
const WORLD = JSON.parse(readFileSync(join(HERE, "..", "..", "world.json"), "utf8")) as {
  company: { today: string };
  customers: Customer[];
  employees: Employee[];
  products: { name: string }[];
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

function get<V>(map: Map<string, V>, key: string): V {
  const v = map.get(key);
  if (v === undefined) {
    throw new Error(`unknown key ${key}`);
  }
  return v;
}

const R = new PyRandom(4242);
const CUST = new Map(WORLD.customers.map((c) => [c.id, c]));
const PRODUCTS = WORLD.products.map((p) => p.name);
const SUPPORT = WORLD.employees.filter((e) => e.dept === "Support").map((e) => e.id); // E101 E107 E113 E119
const EMP = new Map(WORLD.employees.map((e) => [e.id, e]));
const TAGS = [
  "billing",
  "refund",
  "delivery",
  "damaged-goods",
  "invoice",
  "returns",
  "warranty",
  "stock",
  "account",
  "vip",
  "complaint",
  "urgent-callback",
  "wrong-item",
  "missing-item",
  "installation",
  "quote",
  "trade-portal",
  "vat",
];

const TEMPLATES: [string, string[], string, string][] = [
  [
    "Order {ord} arrived damaged",
    ["damaged-goods", "delivery"],
    "Problem",
    "Hello,<br><br>Our order {ord} came this morning and the {p} box was crushed. Two units are unusable. Can you send replacements?<br><br>Thanks,<br>{name}",
  ],
  [
    "Missing items from order {ord}",
    ["missing-item", "delivery"],
    "Problem",
    "Hi,<br><br>We only received part of order {ord}. The {p} is missing from the delivery. Please advise.<br><br>{name}",
  ],
  [
    "Invoice {inv} shows wrong amount",
    ["billing", "invoice"],
    "Question",
    "Hello,<br><br>Invoice {inv} charges us full price for the {p}, but we agreed the trade discount. Can you reissue it?<br><br>Regards,<br>{name}",
  ],
  [
    "Refund request for {p}",
    ["refund", "returns"],
    "Task",
    "Hi team,<br><br>We would like a refund for the {p} we ordered last week. It is unopened. How do we send it back?<br><br>{name}",
  ],
  [
    "{p} stopped working",
    ["warranty"],
    "Problem",
    "Hello,<br><br>The {p} we bought in October has stopped working. Is it still under warranty?<br><br>Thanks,<br>{name}",
  ],
  [
    "Delivery delayed - order {ord}",
    ["delivery"],
    "Incident",
    "Hi,<br><br>Order {ord} was due yesterday and has not arrived. Our site team is waiting for it. When will it come?<br><br>{name}",
  ],
  [
    "Quote request: {n} x {p}",
    ["quote"],
    "Question",
    "Hello,<br><br>Could you quote us for {n} x {p}, delivered to our usual address?<br><br>Best,<br>{name}",
  ],
  [
    "Wrong item sent in order {ord}",
    ["wrong-item", "returns"],
    "Problem",
    "Hi,<br><br>We ordered {p} but received something else in order {ord}. Please collect it and send the right item.<br><br>{name}",
  ],
  [
    "When will {p} be back in stock?",
    ["stock"],
    "Question",
    "Hello,<br><br>Your site shows the {p} as out of stock. When do you expect more?<br><br>{name}",
  ],
  [
    "Login to trade portal not working",
    ["account", "trade-portal"],
    "Problem",
    "Hi,<br><br>I can't sign in to the trade portal since Monday. It says my account is locked.<br><br>{name}",
  ],
  [
    "Installation help for {p}",
    ["installation"],
    "Question",
    "Hello,<br><br>Do you have fitting instructions for the {p}? The leaflet was missing from the box.<br><br>Thanks,<br>{name}",
  ],
  [
    "VAT invoice needed for order {ord}",
    ["invoice", "vat"],
    "Task",
    "Hi,<br><br>Our accountant needs a full VAT invoice for order {ord}. Could you email one over?<br><br>{name}",
  ],
  [
    "Update billing contact",
    ["account", "billing"],
    "Task",
    "Hello,<br><br>Please send all invoices to our new finance manager from January.<br><br>Regards,<br>{name}",
  ],
];
const AGENT_REPLIES = [
  "Hi {first},<br><br>Thanks for getting in touch. I'm looking into this now and will update you shortly.<br><br>Kind regards,<br>{agent}",
  "Hi {first},<br><br>Could you send us a photo and your order number so we can check this?<br><br>Thanks,<br>{agent}",
  "Hi {first},<br><br>I've passed this to our warehouse team and asked them to prioritise it.<br><br>Best,<br>{agent}",
];
const INTERNAL = [
  "Checked the order history - first time this customer has raised this.",
  "Warehouse says next stock arrives Thursday.",
  "Customer is on trade terms, discount should apply.",
  "Spoke to courier, they have no scan after the depot.",
  "Finance confirmed the invoice was generated before the discount was applied.",
];
const CUSTOMER_FOLLOWUPS = [
  "Any update on this please?",
  "Thanks - photo attached.",
  "We still need this sorted by Friday.",
  "Order number is on the original email.",
];
const STATUS_W: [string, number][] = [
  ["New", 14],
  ["Open", 46],
  ["Pending", 20],
  ["On hold", 8],
  ["Solved", 26],
  ["Closed", 6],
];
const PRIO_W: [string, number][] = [
  ["Low", 20],
  ["Normal", 45],
  ["High", 25],
  ["Urgent", 10],
];
// range(0, 60, 5)
const MINUTES = Array.from({ length: 12 }, (_, i) => i * 5);

function wchoice(w: [string, number][]): string {
  const tot = w.reduce((s, [, x]) => s + x, 0);
  let r = R.uniform(0, tot);
  for (const [v, x] of w) {
    r -= x;
    if (r <= 0) {
      return v;
    }
  }
  return (w.at(-1) as [string, number])[0];
}

/** str.format with named fields only, as the templates use it. */
const format = (template: string, vals: Record<string, string | number>) =>
  template.replace(/\{(\w+)\}/g, (_, k: string) => {
    const v = vals[k];
    if (v === undefined) {
      throw new Error(`no value for {${k}}`);
    }
    return String(v);
  });

const pad2 = (n: number) => String(n).padStart(2, "0");
const ts = (day: string, h: number, m: number) => `${day}T${pad2(h)}:${pad2(m)}:00`;

const DAY = 86_400_000;
const TODAY = Date.UTC(2026, 11, 14);
const isoDay = (ms: number) => new Date(ms).toISOString().slice(0, 10);
const dayMinus = (n: number) => isoDay(TODAY - n * DAY);

const words = (s: string) => s.trim().split(/\s+/);

function personEmail(name: string, cid: string): string {
  const dom = get(CUST, cid).email.split("@")[1];
  const parts = words(name.toLowerCase());
  return `${parts[0]}.${parts.at(-1)}@${dom}`;
}

const tickets: Ticket[] = [];
for (let i = 0; i < 120; i++) {
  const tid = `T-${4001 + i}`;
  const cid = R.choice([...CUST.keys()]);
  const c = get(CUST, cid);
  const [subjT, tags, typ, bodyT] = R.choice(TEMPLATES);
  const p = R.choice(PRODUCTS);
  const vals = {
    ord: `HM-${R.randint(56_000, 61_000)}`,
    inv: `INV-${R.randint(70_000, 79_999)}`,
    p,
    n: R.choice([10, 20, 50, 100]),
    name: c.contact,
  };
  const status = wchoice(STATUS_W);
  const prio = wchoice(PRIO_W);
  const age = R.randint(0, 24);
  const created = ts(dayMinus(age), R.randint(7, 18), R.choice(MINUTES));
  const assignee =
    status === "New" ? R.choice([null, null, null, ...SUPPORT]) : R.choice([...SUPPORT, ...SUPPORT, "E199", null]);
  const t: Ticket = {
    id: tid,
    subject: format(subjT, vals),
    customer_id: cid,
    requester: { name: c.contact, email: personEmail(c.contact, cid) },
    status,
    priority: prio,
    assignee,
    type: typ,
    channel: R.choice(["Email", "Email", "Web form", "Phone", "Chat"]),
    tags: [...tags],
    created_at: created,
    updated_at: created,
    sla_due_min: null,
    satisfaction: null,
    hold_until: null,
    merged_into: null,
    messages: [],
  };
  const first = words(c.contact)[0] as string;
  const msgs: Message[] = [{ kind: "customer", author: c.contact, at: created, html: format(bodyT, vals) }];
  const nExtra = status === "New" ? 0 : R.randint(1, 3);
  for (let k = 0; k < nExtra; k++) {
    const at = ts(dayMinus(Math.max(0, age - k - 1)), R.randint(8, 18), R.choice(MINUTES));
    const ag = assignee ?? R.choice(SUPPORT);
    const agent = get(EMP, ag).name;
    const roll = R.random();
    if (roll < 0.45) {
      msgs.push({
        kind: "public",
        author: agent,
        author_id: ag,
        at,
        html: format(R.choice(AGENT_REPLIES), { first, agent }),
      });
    } else if (roll < 0.7) {
      msgs.push({ kind: "internal", author: agent, author_id: ag, at, html: R.choice(INTERNAL) });
    } else {
      msgs.push({ kind: "customer", author: c.contact, at, html: R.choice(CUSTOMER_FOLLOWUPS) });
    }
  }
  if (status === "Solved" || status === "Closed") {
    const ag = assignee ?? R.choice(SUPPORT);
    const agent = get(EMP, ag).name;
    t.assignee = ag;
    msgs.push({
      kind: "public",
      author: agent,
      author_id: ag,
      at: ts(dayMinus(Math.max(0, age - 2)), 16, 30),
      html: `Hi ${first},<br><br>This should now be sorted. I'm marking the ticket as solved; just reply if anything else comes up.<br><br>${agent}`,
    });
    t.satisfaction = status === "Solved" ? R.choice([null, 3, 4, 4, 5, 5, 5, 2, 1]) : null;
  }
  msgs.sort((a, b) => {
    if (a.at < b.at) {
      return -1;
    }
    return a.at > b.at ? 1 : 0;
  });
  t.messages = msgs;
  t.updated_at = (msgs.at(-1) as Message).at;
  if (status === "New" || status === "Open") {
    const overdue = R.randint(-600, -15);
    const later = R.randint(420, 2880);
    t.sla_due_min = R.choice([overdue, ...Array<number>(6).fill(later)]);
  } else if (status === "Pending" || status === "On hold") {
    t.sla_due_min = R.randint(420, 4000); // paused
  }
  if (status === "On hold") {
    t.hold_until = isoDay(TODAY + R.randint(3, 30) * DAY);
  }
  tickets.push(t);
}

const T = new Map(tickets.map((t) => [t.id, t]));

type SetupOpts = { tags?: string[]; typ?: string; sat?: number | null; created_days?: number; channel?: string };

function setup(
  tid: string,
  cid: string,
  subject: string,
  status: string,
  prio: string,
  assignee: string | null,
  sla: number | null,
  msgs: [string, string][],
  opts: SetupOpts = {}
): void {
  const { tags, typ = "Problem", sat = null, created_days: createdDays = 3, channel = "Email" } = opts;
  const c = get(CUST, cid);
  const created = ts(dayMinus(createdDays), 9, 10);
  const t = get(T, tid);
  Object.assign(t, {
    subject,
    customer_id: cid,
    requester: { name: c.contact, email: personEmail(c.contact, cid) },
    status,
    priority: prio,
    assignee,
    sla_due_min: sla,
    type: typ,
    channel,
    tags: tags && tags.length > 0 ? tags : [],
    satisfaction: sat,
    hold_until: null,
    merged_into: null,
    created_at: created,
  });
  const out: Message[] = msgs.map(([kind, text], k) => {
    const author = kind === "customer" ? c.contact : get(EMP, assignee ?? "E107").name;
    const m: Message = {
      kind,
      author,
      at: ts(dayMinus(Math.max(0, createdDays - k)), 9 + k, 10 + k),
      html: text,
    };
    if (kind !== "customer") {
      m.author_id = assignee ?? "E107";
    }
    return m;
  });
  t.messages = out;
  t.updated_at = (out.at(-1) as Message).at;
}

// Keep the SLA rule (+95 is unique and the minimum positive; nothing else in (0, 420)) for random tickets
for (const t of tickets) {
  if (t.sla_due_min !== null && t.sla_due_min > 0 && t.sla_due_min < 420) {
    t.sla_due_min = 420 + t.sla_due_min;
  }
}

// ---------------- TASK tickets ----------------
setup(
  "T-4010",
  "C1007",
  "Spirit level 60cm arrived bent",
  "Solved",
  "Normal",
  "E101",
  null,
  [
    [
      "customer",
      "Hello,<br><br>The spirit level we received is bent along the edge. Can you replace it?<br><br>Oskar Abbott",
    ],
    [
      "public",
      "Hi Oskar,<br><br>Sorry about that. A replacement is on its way and the courier will collect the bent one.<br><br>Hugo Haddad",
    ],
    ["customer", "The replacement came but the courier never collected the old one. Not great."],
    [
      "public",
      "Hi Oskar,<br><br>Apologies again. I've rebooked the collection for Friday. Marking this as solved.<br><br>Hugo Haddad",
    ],
  ],
  { tags: ["damaged-goods", "returns"], sat: 2, created_days: 9 }
);
setup(
  "T-4017",
  "C1019",
  "Can I change my delivery address?",
  "Open",
  "Normal",
  null,
  1440,
  [
    [
      "customer",
      "Hi,<br><br>We are moving to a new unit next month. Can we change the delivery address on our account?<br><br>Sami Petrov",
    ],
  ],
  { tags: ["account", "delivery"], typ: "Question" }
);
setup(
  "T-4029",
  "C1015",
  "Installation help for Junction box",
  "Open",
  "Low",
  "E199",
  2200,
  [
    [
      "customer",
      "Hello,<br><br>Do you have wiring instructions for the junction box? Our electrician is back in January.<br><br>Oskar Dahl",
    ],
    ["internal", "Customer's electrician is away until the new year - nothing to do before then."],
  ],
  { tags: ["installation"], typ: "Question" }
);
setup(
  "T-4033",
  "C1002",
  "Cordless drill 18V stopped working",
  "Open",
  "Normal",
  "E199",
  980,
  [
    [
      "customer",
      "Hello,<br><br>Our cordless drill 18V stopped charging after three weeks. Can you help?<br><br>Sami Moreau",
    ],
    [
      "public",
      "Hi Sami,<br><br>Sorry to hear that. It is under warranty, so we will send a replacement.<br><br>Sam Rivera",
    ],
    [
      "internal",
      "Replacement approved by Yusuf. Warehouse dispatched it by courier this morning, tracking HM-TRK-55120.",
    ],
  ],
  { tags: ["warranty"] }
);
setup(
  "T-4044",
  "C1045",
  "How do I return unused rollers?",
  "Open",
  "Normal",
  "E101",
  1700,
  [
    [
      "customer",
      "Hi,<br><br>We have six roller sets we did not use. What are our options for returning them?<br><br>Ben Jansen",
    ],
  ],
  { tags: ["returns"], typ: "Question" }
);
setup(
  "T-4050",
  "C1013",
  "When will Wood screw 4x40 be back in stock?",
  "Pending",
  "Normal",
  "E113",
  3000,
  [
    ["customer", "Hello,<br><br>When will the 4x40 wood screws be back? We need 20 boxes.<br><br>Quinn Tanaka"],
    ["public", "Hi Quinn,<br><br>I'm checking with the warehouse and will come back to you.<br><br>Sami Gallo"],
  ],
  { tags: ["stock"], typ: "Question" }
);
setup(
  "T-4058",
  "C1050",
  "Login to trade portal not working",
  "New",
  "Normal",
  null,
  2600,
  [["customer", "Hi,<br><br>I can't sign in to the trade portal. It says my account is locked.<br><br>Lena Jansen"]],
  { tags: ["account", "trade-portal"], created_days: 0 }
);
setup(
  "T-4061",
  "C1033",
  "Charged twice for order HM-58213",
  "Open",
  "High",
  "E107",
  1900,
  [
    [
      "customer",
      "Hello,<br><br>Our card was charged twice for order HM-58213, and one parcel arrived late. Please refund the duplicate payment.<br><br>Greta Varga",
    ],
    ["internal", "Payments confirms a duplicate charge of £412.60."],
  ],
  { tags: ["billing", "delivery"], typ: "Incident" }
);
setup(
  "T-4072",
  "C1018",
  "Complaint about driver conduct",
  "Open",
  "Normal",
  "E107",
  2100,
  [
    [
      "customer",
      "Hello,<br><br>Your driver was rude to our reception staff this morning and left the pallet blocking the fire exit.<br><br>Ines Varga",
    ],
  ],
  { tags: ["complaint", "delivery"], typ: "Incident" }
);
setup(
  "T-4077",
  "C1012",
  "Order HM-60177 not delivered - site waiting",
  "Open",
  "High",
  "E119",
  95,
  [
    [
      "customer",
      "Hello,<br><br>Order HM-60177 was promised for this morning. We have a crew on site waiting for the fixings. Please call me.<br><br>Yusuf Eriksen",
    ],
    ["public", "Hi Yusuf,<br><br>I'm chasing the courier now.<br><br>Xenia Haddad"],
    ["customer", "It is now past midday and still nothing. This is costing us money."],
  ],
  { tags: ["delivery", "urgent-callback"], typ: "Incident", created_days: 1 }
);
setup(
  "T-4078",
  "C1036",
  "Wrong item sent in order HM-59034",
  "Open",
  "Urgent",
  "E119",
  1500,
  [["customer", "We ordered ear defenders but got hard hats. We need the right ones for an inspection on Monday."]],
  { tags: ["wrong-item"] }
);
setup(
  "T-4079",
  "C1053",
  "Refund request for Hose 30m",
  "Pending",
  "High",
  "E119",
  3100,
  [
    ["customer", "Please refund the two hoses we returned last week."],
    ["public", "Hi Ines, we're waiting for the warehouse to confirm receipt."],
  ],
  { tags: ["refund"] }
);
setup(
  "T-4080",
  "C1009",
  "Quote request: 50 x LED bulb E27",
  "Open",
  "Normal",
  "E119",
  2400,
  [["customer", "Could you quote 50 LED bulbs E27 delivered to Glasgow?"]],
  { tags: ["quote"], typ: "Question" }
);
setup(
  "T-4081",
  "C1025",
  "VAT invoice needed for order HM-57001",
  "Open",
  "Low",
  "E119",
  2800,
  [["customer", "Our accountant needs a VAT invoice for order HM-57001."]],
  { tags: ["invoice", "vat"], typ: "Task" }
);
setup(
  "T-4082",
  "C1031",
  "Order HM-56650 arrived damaged",
  "Solved",
  "Urgent",
  "E119",
  null,
  [
    ["customer", "The paint tins leaked all over the pallet."],
    ["public", "Replacement sent, sorry about that."],
  ],
  { tags: ["damaged-goods"], sat: 4 }
);
setup(
  "T-4088",
  "C1046",
  "Delivery delayed - order HM-59920",
  "Open",
  "Normal",
  "E199",
  1100,
  [
    [
      "customer",
      "Hi,<br><br>Order HM-59920 was due on Friday and has not arrived. When will it come?<br><br>Vera Dahl",
    ],
  ],
  { tags: ["delivery"], typ: "Incident" }
);
setup(
  "T-4094",
  "C1050",
  "Invoice INV-77188 shows wrong amount",
  "Open",
  "Normal",
  "E113",
  2000,
  [["customer", "Invoice INV-77188 is missing our trade discount."]],
  { tags: ["billing", "invoice"], typ: "Question" }
);
setup(
  "T-4095",
  "C1010",
  "Invoice INV-77120 shows wrong amount",
  "Open",
  "Normal",
  "E101",
  1600,
  [
    [
      "customer",
      "Hello,<br><br>Invoice INV-77120 charges us for 12 brush packs, but we only ordered 2.<br><br>Priya Abbott",
    ],
  ],
  { tags: ["billing", "invoice"], typ: "Question", created_days: 4 }
);
setup(
  "T-4096",
  "C1010",
  "Re: Invoice INV-77120 wrong amount",
  "New",
  "Normal",
  null,
  2300,
  [
    [
      "customer",
      "Hi again,<br><br>Following up on my email about INV-77120 - we were charged for 12 brush packs instead of 2.<br><br>Priya Abbott",
    ],
  ],
  { tags: ["billing"], typ: "Question", created_days: 1 }
);
const QUOTE_SUBJECTS = [
  "Quote request: 20 x Tape measure 8m",
  "Installation help for Socket double",
  "Refund request for Secateurs",
];
const QUOTE_AGENTS = ["E101", "E113", "E199"];
const QUOTE_TAGS = [["quote"], ["installation"], ["refund"]];
["T-4101", "T-4102", "T-4103"].forEach((tid, k) => {
  setup(
    tid,
    "C1007",
    QUOTE_SUBJECTS[k] as string,
    "Pending",
    "Normal",
    QUOTE_AGENTS[k] as string,
    3200 + k * 10,
    [
      ["customer", "Hello, could you help with this? Oskar Abbott"],
      ["public", "Hi Oskar, could you confirm the order number for us?"],
    ],
    { tags: QUOTE_TAGS[k], typ: "Question", created_days: 12 + k }
  );
});
setup(
  "T-4104",
  "C1027",
  "Quote request: 10 x Rake",
  "Pending",
  "Normal",
  "E101",
  3300,
  [
    ["customer", "Could you quote 10 rakes?"],
    ["public", "Hi Xenia, which handle length would you like?"],
  ],
  { tags: ["quote"], created_days: 11 }
);
setup(
  "T-4105",
  "C1047",
  "Missing items from order HM-58800",
  "Pending",
  "Normal",
  "E113",
  3400,
  [
    ["customer", "The planters were missing from our order."],
    ["public", "Hi Hugo, could you send the delivery note?"],
  ],
  { tags: ["missing-item"], created_days: 10 }
);
setup(
  "T-4106",
  "C1007",
  "Invoice INV-75510 shows wrong amount",
  "Open",
  "Normal",
  "E101",
  1800,
  [["customer", "Invoice INV-75510 has the wrong VAT rate."]],
  { tags: ["billing"], created_days: 2 }
);

// Ensure T-4077 is the only SLA-active ticket with 0 < sla < 420
for (const t of tickets) {
  if (t.id !== "T-4077" && t.sla_due_min !== null && t.sla_due_min > 0 && t.sla_due_min < 420) {
    t.sla_due_min += 420;
  }
}

for (const t of tickets) {
  t.messages.forEach((m, k) => {
    m.id = `${t.id}-m${k + 1}`;
  });
}

const CANNED = [
  {
    id: "delay",
    title: "Delivery delay apology",
    html: "Hi {{first_name}},<br><br>I'm sorry your order is running late. Our warehouse has confirmed it will leave us within two working days, and you will get a tracking link by email as soon as it is on its way.<br><br>Kind regards,<br>{{agent}}<br>Halden &amp; Moss Supply",
  },
  {
    id: "noreply",
    title: "Closing - no response",
    html: "Hi {{first_name}},<br><br>We haven't heard back from you, so we're closing this ticket for now. If you still need help, just reply to this email and it will reopen automatically.<br><br>Best wishes,<br>{{agent}}",
  },
  {
    id: "refund",
    title: "Refund approved",
    html: "Hi {{first_name}},<br><br>Good news: your refund has been approved. It will reach the original payment method within 5 to 7 working days.<br><br>Kind regards,<br>{{agent}}",
  },
  {
    id: "ordernum",
    title: "Ask for order number",
    html: "Hi {{first_name}},<br><br>Could you send us the order number (it starts with HM-) so we can look into this?<br><br>Thanks,<br>{{agent}}",
  },
  {
    id: "returns",
    title: "Return instructions",
    html: "Hi {{first_name}},<br><br>To return items, reply with the order number and quantities and we will email a returns label. Items must be unused and in their original packaging.<br><br>Thanks,<br>{{agent}}",
  },
  {
    id: "stock",
    title: "Stock update",
    html: "Hi {{first_name}},<br><br>That item is back in stock next week. We have reserved your quantity and will dispatch it as soon as it arrives.<br><br>Best,<br>{{agent}}",
  },
  {
    id: "escalate",
    title: "Escalated to specialist",
    html: "Hi {{first_name}},<br><br>I've escalated your ticket to one of our specialists, who will contact you today.<br><br>Kind regards,<br>{{agent}}",
  },
];

const state = {
  app: "helpdesk",
  today: WORLD.company.today,
  me: "E199",
  agents: WORLD.employees
    .filter((e) => e.dept === "Support" || e.id === "E199")
    .map((e) => ({ id: e.id, name: e.name, title: e.title })),
  customers: WORLD.customers.map((c) => ({
    id: c.id,
    company: c.company,
    contact: c.contact,
    email: c.email,
    tier: c.tier,
    city: c.city,
  })),
  tags: TAGS,
  canned: CANNED,
  ui: { composer_mode: "internal", sla_anchor: null },
  tickets,
};

/** json.dumps(x, indent=1) (ensure_ascii on), through Path.write_text (os.linesep line ends). */
const dumps = (x: unknown) =>
  JSON.stringify(x, null, 1)
    .replace(/[\u007f-￿]/g, (ch) => `\\u${ch.charCodeAt(0).toString(16).padStart(4, "0")}`)
    .replaceAll("\n", EOL);

mkdirSync(OUT, { recursive: true });
writeFileSync(join(OUT, "seed.json"), dumps(state), "utf8");

/** Python's repr of a collections.Counter: most common first, ties in first-seen order. */
function counter(values: string[]): string {
  const counts = new Map<string, number>();
  for (const v of values) {
    counts.set(v, (counts.get(v) ?? 0) + 1);
  }
  const items = [...counts].sort((a, b) => b[1] - a[1]);
  return `Counter({${items.map(([k, n]) => `'${k}': ${n}`).join(", ")}})`;
}
console.log(
  tickets.length,
  counter(tickets.map((t) => t.status)),
  counter(tickets.map((t) => t.priority))
);
