// Builds seed.json (and variants) for the mail app from ../../world.json.  node make_seed.ts [--out <dir>]
// Deterministic: the hand-written messages have fixed ids that tasks.py relies on.
// A port of make_seed.py: it makes the same random calls in the same order, so the files come out
// byte for byte the same.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { EOL } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { PyRandom } from "../../tools/pyrandom.ts";

type Person = { name: string; email: string };
type Employee = { id: string; name: string; email: string; dept: string };
type Customer = { id: string; company: string; contact: string; email: string; city: string };
type Product = { sku: string; name: string };
type Message = {
  id: string;
  folder: string;
  from: Person;
  to: Person[];
  cc: Person[];
  bcc: Person[];
  subject: string;
  body: string;
  date: string;
  read: boolean;
  starred: boolean;
  flagged: boolean;
  labels: string[];
  attachments: { name: string; size: string }[];
  threadId: string;
  inReplyTo: string | null;
  answered: boolean;
};

const HERE = dirname(fileURLToPath(import.meta.url));
const OUT = outDir(process.argv.slice(2)) ?? HERE;
const WORLD = JSON.parse(readFileSync(join(HERE, "..", "..", "world.json"), "utf8")) as {
  employees: Employee[];
  customers: Customer[];
  products: Product[];
};
const EMP = new Map(WORLD.employees.map((e) => [e.id, e]));
const CUS = new Map(WORLD.customers.map((c) => [c.id, c]));
const rng = new PyRandom(4242);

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

function getEmp(i: string): Employee {
  const e = EMP.get(i);
  if (!e) {
    throw new Error(`unknown employee ${i}`);
  }
  return e;
}
function getCus(i: string): Customer {
  const c = CUS.get(i);
  if (!c) {
    throw new Error(`unknown customer ${i}`);
  }
  return c;
}
function emp(i: string): Person {
  const e = getEmp(i);
  return { name: e.name, email: e.email };
}
function cus(i: string): Person {
  const c = getCus(i);
  return { name: `${c.contact} (${c.company})`, email: c.email };
}
const SAM = emp("E199");
const ext = (name: string, email: string): Person => ({ name, email });

const SIG = "Sam Rivera\nOperations Manager | Halden & Moss Supply\n14 Wharf Lane, Leeds LS1 4AB | +44 20 7946 0001";
const msgs: Message[] = [];

type AddOpts = {
  read?: boolean;
  cc?: Person[];
  labels?: string[];
  att?: [string, string][];
  starred?: boolean;
  flagged?: boolean;
  thread?: string | null;
  replyTo?: string | null;
  answered?: boolean;
  bcc?: Person[];
};

function add(
  id: string,
  folder: string,
  frm: Person,
  to: Person[],
  subject: string,
  body: string,
  date: string,
  opts: AddOpts = {}
): void {
  const {
    read = true,
    cc = [],
    labels = [],
    att = [],
    starred = false,
    flagged = false,
    thread = null,
    replyTo = null,
    answered = false,
    bcc = [],
  } = opts;
  msgs.push({
    id,
    folder,
    from: frm,
    to: [...to],
    cc: [...cc],
    bcc: [...bcc],
    subject,
    body: body.replace(/^\n+|\n+$/g, ""),
    date,
    read,
    starred,
    flagged,
    labels: [...labels],
    attachments: att.map(([name, size]) => ({ name, size })),
    threadId: thread || id,
    inReplyTo: replyTo,
    answered,
  });
}

// ---------------------------------------------------------------- hand-written, used by tasks
add(
  "m-inv-ironbridge",
  "inbox",
  cus("C1008"),
  [SAM],
  "Invoice INV-20431 - payment query",
  `
Hi Sam,

We have received invoice INV-20431 for £1,284.60 (40 x Hi-vis vest, 12 x Hard hat), delivered to our Aberdeen site on 2 December.

Our goods-in sheet shows the hard hats were two short on delivery. Before I release payment, could you confirm whether a credit note will follow, or whether the invoice has already been settled from our side? Our finance system shows a pending transfer but I can't see a remittance.

The invoice is attached for reference.

Kind regards,
Quinn Dahl
Accounts, Ironbridge Hotel, Aberdeen
`,
  "2026-12-11T10:42:00",
  { read: false, att: [["INV-20431.pdf", "84 KB"]] }
);

add(
  "m-inv-ironbridge-ltd",
  "inbox",
  cus("C1048"),
  [SAM],
  "Invoice INV-20413 - payment query",
  `
Hello Sam,

Quick one on invoice INV-20413 (£642.10, 8 x Ear defenders). Our PO number is missing from the invoice, so our system has put it on hold.

Could you reissue it with PO IH-5521 on it?

Thanks,
Zoe Novak
Ironbridge Hotel Ltd, Aberdeen
`,
  "2026-12-10T15:05:00",
  { read: false, att: [["INV-20413.pdf", "79 KB"]] }
);

add(
  "m-phish",
  "inbox",
  ext("Halden & Moss IT Service Desk", "it-servicedesk@haldenmoss-secure.test"),
  [SAM],
  "ACTION REQUIRED: Your password expires today",
  `
Dear user,

Your Halden & Moss mailbox password EXPIRES TODAY at 17:00. After this time your mailbox will be suspended and incoming mail will be rejected.

To keep your current password, verify your account within 4 hours:

[[Verify my password now]]

Failure to verify will result in permanent loss of email data.

IT Service Desk
Halden & Moss Supply
This is an automated message, do not reply.
`,
  "2026-12-14T07:58:00",
  { read: false }
);

add(
  "m-it-real",
  "inbox",
  emp("E117"),
  [SAM],
  "Reminder: IT will never ask for your password",
  `
Hi all,

A reminder before the holidays: the IT team will never email you a link asking you to confirm or "verify" your password. Password changes only happen through the Windows sign-in screen.

If you get an email like that, use "Report phishing" in the mail menu and then delete it.

Thanks,
Greta Varga
Engineering Lead
`,
  "2026-12-01T09:00:00"
);

add(
  "m-rollout",
  "inbox",
  emp("E105"),
  [SAM],
  "Warehouse system rollout - can we meet Thursday?",
  `
Hi Sam,

We are ready to plan the go-live for the new warehouse management system at the Leeds depot. I'd like an hour with you to go through the cut-over plan and the training schedule for the pickers.

How about Thursday 17 December at 2pm, in Meeting Room 1? Xenia and Greta will join from my team. I've sent a calendar invite.

Cheers,
Wes Ueda
Engineering Manager
`,
  "2026-12-12T16:20:00",
  { read: false, labels: ["L-team"] }
);

// racking thread
add(
  "m-rack-1",
  "archive",
  emp("E114"),
  [SAM],
  "Pallet racking delivery - Leeds depot",
  `
Hi Sam,

Brightwell have confirmed the new pallet racking (bays 14 to 22) ships this week. We need a two-hour slot for the installers and the aisle has to be clear the evening before.

Can you pick a day?

Vera Haddad
Warehouse Lead
`,
  "2026-12-09T08:47:00",
  { cc: [emp("E102"), emp("E120")], thread: "t-racking" }
);
add(
  "m-rack-2",
  "sent",
  SAM,
  [emp("E114")],
  "Re: Pallet racking delivery - Leeds depot",
  `
Hi Vera,

Thanks. Thursday or Friday this week would suit me. Can you check with the installers which they prefer?

${SIG}
`,
  "2026-12-09T11:02:00",
  { cc: [emp("E102"), emp("E120")], thread: "t-racking", replyTo: "m-rack-1" }
);
add(
  "m-rack-3",
  "inbox",
  emp("E114"),
  [SAM],
  "Re: Pallet racking delivery - Leeds depot",
  `
Hi Sam,

The installers can do Thursday at 8am or Friday at 1pm. I've copied Ines as she'll be on shift to sign for the delivery.

Which one works for you? I need to tell them by Tuesday.

Vera

> Thursday or Friday this week would suit me. Can you check with the installers which they prefer?
`,
  "2026-12-11T14:15:00",
  { read: false, cc: [emp("E102"), emp("E120"), emp("E108")], thread: "t-racking", replyTo: "m-rack-2" }
);

add(
  "m-alarm-old",
  "inbox",
  emp("E102"),
  [SAM],
  "Depot alarm code change",
  `
Hi Sam,

From Monday 9 November the alarm code for the Leeds depot side door is 4471. Please don't write it down anywhere public.

Vera Yilmaz
Warehouse
`,
  "2026-11-03T12:10:00"
);
add(
  "m-alarm-new",
  "inbox",
  emp("E102"),
  [SAM],
  "Depot alarm code - updated",
  `
Hi Sam,

Security asked us to rotate the code again after the contractor visit. From Saturday 12 December the alarm code for the Leeds depot side door is 8236.

The old code stops working on Saturday morning.

Vera Yilmaz
Warehouse
`,
  "2026-12-10T17:31:00"
);

add(
  "m-forklift",
  "inbox",
  emp("E110"),
  [SAM],
  "Your forklift licence renewal",
  `
Hi Sam,

Our training records show that your counterbalance forklift certificate (licence FL-20941) expires on 31 January 2027.

You'll need a one-day refresher course before then to keep operating at the depot. The next courses are on 12 and 19 January; reply to this email to book a place.

Best wishes,
Lena Lindqvist
HR Lead
`,
  "2026-09-08T10:00:00"
);

add(
  "m-party",
  "inbox",
  emp("E110"),
  [ext("All staff", "allstaff@haldenmoss.test")],
  "Holiday party - Friday 18 December",
  `
Hello everyone,

The Halden & Moss holiday party is on Friday 18 December from 18:00 at The Corn Exchange, Leeds. Food from 18:30, music until 22:00.

Please accept the calendar invite so we can give the caterers numbers by Wednesday. Partners are welcome; let me know dietary needs.

Lena Lindqvist
HR Lead
`,
  "2026-12-07T09:30:00",
  { labels: ["L-team"] }
);

add(
  "m-saltmarsh",
  "spam",
  cus("C1018"),
  [SAM],
  "Re: Delivery window for 16 December",
  `
Hi Sam,

Thanks for the update. A delivery between 07:00 and 09:00 on Wednesday 16 December is fine for us; please send the driver to the service entrance on Harbour Road, not the main door.

Kind regards,
Ines Varga
Saltmarsh Hotel, Exeter
`,
  "2026-12-12T13:48:00",
  { read: false }
);

add(
  "m-oskar-quote",
  "inbox",
  emp("E106"),
  [SAM],
  "Racking quote from Brightwell",
  `
Hi Sam,

Brightwell's quote for the extra racking is attached: £18,420 for nine bays including installation. That's 6% below last year's price list.

If you're happy I'll raise the PO today. Can you approve?

Oskar Silva
Sales Lead
`,
  "2026-12-08T10:12:00",
  { att: [["Brightwell_racking_quote.pdf", "212 KB"]], thread: "t-quote" }
);
add(
  "d-racking",
  "drafts",
  SAM,
  [emp("E106")],
  "Re: Racking quote from Brightwell",
  `
Hi Oskar,

Thanks for pulling the quote together.
`,
  "2026-12-08T11:40:00",
  { thread: "t-quote", replyTo: "m-oskar-quote" }
);
add(
  "d-lunch",
  "drafts",
  SAM,
  [],
  "Team lunch before Christmas",
  `
Hi all,

How about a team lunch on
`,
  "2026-12-04T15:22:00"
);

add(
  "m-copperline",
  "inbox",
  cus("C1002"),
  [SAM],
  "Order PO-55120 - urgent restock",
  `
Hi Sam,

Please find our order PO-55120 attached:

  20 x Cordless drill 18V (HM-TOO-107)
  10 x Junction box (HM-ELE-118)
  6 x Spirit level 60cm (HM-TOO-106)

We need these on site in Bath by Wednesday if at all possible; two of our bays are down.

Thanks,
Sami Moreau
Copperline Garage
`,
  "2026-12-14T08:31:00",
  { read: false, att: [["PO-55120.pdf", "58 KB"]], labels: ["L-customers"] }
);
add(
  "m-copperline-co",
  "inbox",
  cus("C1022"),
  [SAM],
  "Order PO-55102",
  `
Hello,

Order PO-55102 attached: 50 x Wall plug 6mm, 10 x Rivet 4.8. No rush, standard delivery to Cardiff is fine.

Kaito Dahl
Copperline Garage & Co
`,
  "2026-12-09T09:02:00",
  { att: [["PO-55102.pdf", "41 KB"]], labels: ["L-customers"] }
);

add(
  "m-juniper",
  "inbox",
  cus("C1009"),
  [SAM],
  "Christmas order - confirmation needed",
  `
Hi Sam,

Could you confirm our Christmas order will arrive before we close on 23 December? It's 4 x LED bulb E27 and 2 x Socket double for the new counter.

Merry Christmas to the team!
Elena Lindqvist
Juniper Cafe, Glasgow
`,
  "2026-12-13T19:05:00",
  { read: false, labels: ["L-customers"] }
);

add(
  "m-greystone",
  "inbox",
  cus("C1006"),
  [SAM],
  "Order received - PO-60218",
  `
Hi Sam,

Just confirming we placed PO-60218 this morning: 30 x Safety glasses and 30 x Work gloves L for the Aberdeen clinic.

Regards,
Yusuf Ivers
Greystone Clinic
`,
  "2026-12-12T09:44:00",
  { read: true, labels: ["L-customers"] }
);

add(
  "m-kestrel",
  "inbox",
  cus("C1010"),
  [SAM],
  "Complaint: damaged delivery on 9 December",
  `
Dear Sam,

Two of the five Brush packs delivered on 9 December arrived with the boxes crushed and the brushes bent. Photos are attached.

We'd like a replacement, not a refund. Please let me know when one can be sent.

Priya Abbott
Kestrel Bakery, Bristol
`,
  "2026-12-10T08:20:00",
  {
    read: false,
    att: [
      ["damaged_1.jpg", "1.4 MB"],
      ["damaged_2.jpg", "1.2 MB"],
    ],
    labels: ["L-customers", "L-urgent"],
  }
);
add(
  "m-kestrel-ltd",
  "inbox",
  cus("C1030"),
  [SAM],
  "Delivery note for order KB-883",
  `
Hi,

Could you resend the delivery note for order KB-883? Our copy was lost.

Quinn Castillo
Kestrel Bakery Ltd, Glasgow
`,
  "2026-12-07T11:11:00",
  { labels: ["L-customers"] }
);

add(
  "m-rota",
  "inbox",
  emp("E107"),
  [SAM],
  "Weekend cover rota for January?",
  `
Hi Sam,

Could you send me the updated weekend cover rota for January when it's ready? I need to tell the support team who's on call.

Thanks,
Yusuf Fontaine
Support Manager
`,
  "2026-12-11T12:30:00",
  { read: false }
);

// month-end close
add(
  "m-close-1",
  "inbox",
  emp("E109"),
  [SAM],
  "Month-end close timetable - December",
  `
Hi Sam,

Here's the December close timetable:
  - 21 Dec: final goods-in posted
  - 23 Dec: stock valuation from the warehouse
  - 4 Jan: accruals locked
  - 6 Jan: management accounts out

Please make sure the depot posts everything by the 21st.

Dmitri Castillo
Finance Manager
`,
  "2026-12-02T09:15:00",
  { labels: ["L-finance"], thread: "t-close" }
);
add(
  "m-close-2",
  "inbox",
  emp("E109"),
  [SAM],
  "Re: Month-end close - accruals deadline",
  `
Sam,

One change: accruals are now locked on 5 January, not the 4th, because of the bank holiday. Everything else stands.

Dmitri
`,
  "2026-12-08T14:02:00",
  { labels: ["L-finance"], thread: "t-close" }
);
add(
  "m-close-3",
  "inbox",
  emp("E109"),
  [SAM],
  "Month-end close: final checklist",
  `
Hi Sam,

Attached is the final checklist for the December close. The warehouse items are on page 2.

Dmitri Castillo
Finance Manager
`,
  "2026-12-12T10:05:00",
  { read: false, att: [["Dec_close_checklist.xlsx", "36 KB"]], labels: ["L-finance"] }
);
add(
  "m-dmitri-expenses",
  "inbox",
  emp("E109"),
  [SAM],
  "Expense claims portal down until Wednesday",
  `
Hi all,

The expense claims portal is down for maintenance until Wednesday morning. Keep your receipts and submit them after that.

Dmitri
`,
  "2026-12-14T08:05:00",
  { read: false }
);
add(
  "m-close-ben",
  "inbox",
  emp("E103"),
  [SAM],
  "Month-end close - stock valuation",
  `
Hi Sam,

For the close I need the stock valuation report from the WMS by 23 December. Can someone in the warehouse run it?

Ben Abbott
Finance
`,
  "2026-12-09T16:40:00",
  { labels: ["L-finance"] }
);

// Pellham newsletters
for (const [iss, d] of [
  [48, "2026-11-23"],
  [49, "2026-11-30"],
  [50, "2026-12-07"],
  [51, "2026-12-14"],
] as const) {
  add(
    `m-pellham-news-${iss}`,
    "inbox",
    ext("Pellham Supplies", "news@pellhamsupplies.test"),
    [SAM],
    `Pellham Supplies Weekly - issue ${iss}`,
    `
PELLHAM SUPPLIES WEEKLY - issue ${iss}

This week: winter safety kit offers, new hi-vis lines, and our Christmas opening hours.

- 15% off Hard hats and Hi-vis vests for trade accounts
- Wall plug 6mm back in stock
- Last orders for Christmas delivery: 18 December

You are receiving this because you have a trade account with Pellham Supplies.
Unsubscribe | Manage preferences
`,
    `${d}T06:00:00`,
    { read: iss !== 51 }
  );
}
add(
  "m-pellham-price",
  "inbox",
  ext("Pellham Supplies Orders", "orders@pellhamsupplies.test"),
  [SAM],
  "Pellham Supplies: price changes from 1 January 2027",
  `
Dear Sam Rivera,

Prices for Safety and Paint lines change from 1 January 2027 (average +3.5%). The new trade price list is attached.

Orders placed before 31 December are honoured at current prices.

Pellham Supplies, Trade Accounts
`,
  "2026-12-03T10:00:00",
  { att: [["Pellham_price_list_2027.pdf", "640 KB"]], labels: ["L-suppliers"] }
);

// urgent (red) labelled ones
add(
  "m-cable-out",
  "inbox",
  emp("E108"),
  [SAM],
  "Stock alert: Cable 2.5mm 50m out of stock",
  `
Hi Sam,

We're out of Cable 2.5mm 50m (HM-ELE-115) and have three open orders waiting on it. Brightwell say next delivery is 18 December.

Should I tell the customers or wait?

Ines Eriksen
Warehouse
`,
  "2026-12-13T08:15:00",
  { read: false, labels: ["L-urgent"] }
);
add(
  "m-van",
  "archive",
  emp("E120"),
  [SAM],
  "Van 3 failed its inspection",
  `
Sam,

Van 3 failed the brake test this morning. It's off the road until the garage can fit it in, probably Thursday. I've moved its routes to van 1 and 2.

Milo
`,
  "2026-12-04T07:40:00",
  { labels: ["L-urgent"] }
);
add(
  "m-fuse-out",
  "archive",
  emp("E108"),
  [SAM],
  "Stock alert: Fuse 13A out of stock",
  `
Fuse 13A (HM-ELE-119) is at zero. Kerrow can deliver 400 on Monday.

Ines
`,
  "2026-11-26T09:12:00",
  { labels: ["L-urgent", "L-suppliers"] }
);

// ---------------------------------------------------------------- generated filler
const peopleInt = [
  "E100",
  "E101",
  "E102",
  "E103",
  "E104",
  "E105",
  "E106",
  "E107",
  "E108",
  "E111",
  "E112",
  "E113",
  "E115",
  "E116",
  "E117",
  "E118",
  "E119",
  "E120",
  "E121",
  "E122",
  "E123",
];
const prods = WORLD.products;
const supp: Record<string, string> = {
  "Kerrow Industrial": "dispatch@kerrowindustrial.test",
  "Brightwell Trading": "orders@brightwelltrading.test",
  "Pellham Supplies": "orders@pellhamsupplies.test",
};

const pad2 = (n: number) => String(n).padStart(2, "0");
const RAND_END = Date.UTC(2026, 11, 14, 18, 0);
const NOT_AFTER = Date.UTC(2026, 11, 14, 8, 50);

/** A time lo..hi days and up to 10 hours before 14 Dec 18:00; one later than 08:50 that day moves to the 13th. */
function randDate(loDays: number, hiDays: number): string {
  const days = rng.randint(loDays, hiDays);
  const minutes = rng.randint(0, 600);
  const d = new Date(RAND_END - days * 86_400_000 - minutes * 60_000);
  if (d.getTime() > NOT_AFTER) {
    d.setUTCDate(13);
  }
  return `${d.getUTCFullYear()}-${pad2(d.getUTCMonth() + 1)}-${pad2(d.getUTCDate())}T${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}:00`;
}

const orderCustomers = [
  "C1000",
  "C1001",
  "C1003",
  "C1004",
  "C1005",
  "C1007",
  "C1011",
  "C1012",
  "C1013",
  "C1014",
  "C1015",
  "C1016",
  "C1017",
  "C1019",
  "C1020",
  "C1021",
  "C1023",
  "C1024",
  "C1026",
  "C1027",
  "C1029",
  "C1031",
  "C1033",
  "C1035",
  "C1037",
  "C1040",
  "C1044",
  "C1046",
  "C1049",
  "C1053",
];
let po = 61_000;
for (const [i, cid] of orderCustomers.entries()) {
  const c = getCus(cid);
  po += rng.randint(3, 40);
  const lines = rng.sample(prods, rng.randint(1, 3));
  const bodyLines = lines
    .map((p) => `  ${rng.choice([2, 4, 5, 6, 10, 12, 20, 25, 40])} x ${p.name} (${p.sku})`)
    .join("\n");
  const kind = i % 3;
  let subj: string;
  let body: string;
  let att: [string, string][];
  if (kind === 0) {
    subj = `Order PO-${po}`;
    body = `Hi Sam,\n\nPlease process the following order for ${c.company}, ${c.city}:\n\n${bodyLines}\n\nDelivery to our usual address. Invoice to ${c.email}.\n\nThanks,\n${c.contact}\n${c.company}`;
    att = [[`PO-${po}.pdf`, `${rng.randint(38, 90)} KB`]];
  } else if (kind === 1) {
    subj = `Delivery question - order PO-${po}`;
    body = `Hello Sam,\n\nCould you tell us when order PO-${po} will be delivered? We placed it on ${rng.randint(1, 9)} December and haven't had a dispatch note yet.\n\n${bodyLines}\n\nKind regards,\n${c.contact}\n${c.company}`;
    att = [];
  } else {
    subj = `Quote request: ${(lines[0] as Product).name}`;
    body = `Hi,\n\nCould you send us a quote for the items below? We are planning our January works.\n\n${bodyLines}\n\nMany thanks,\n${c.contact}\n${c.company}, ${c.city}`;
    att = [];
  }
  const folder = i < 21 ? "inbox" : "archive";
  const date = folder === "inbox" ? randDate(1, 70) : randDate(20, 90);
  const read = rng.random() < 0.7;
  const labels = rng.random() < 0.5 ? ["L-customers"] : [];
  add(`m-ord-${pad2(i)}`, folder, cus(cid), [SAM], subj, body, date, { read, att, labels });
}

const internal: [string, string][] = [
  [
    "Fire drill on Wednesday at 11:00",
    "Hi all,\n\nThere will be a fire drill at Wharf Lane on Wednesday at 11:00. Please leave by the nearest exit and meet in the car park opposite.\n\n{n}",
  ],
  [
    "Parking at Wharf Lane over Christmas",
    "Hello,\n\nThe car park at Wharf Lane will be closed from 24 December to 2 January for resurfacing. Please use the NCP on Dock Street; keep your receipts.\n\n{n}",
  ],
  [
    "Leave request approved",
    "Hi Sam,\n\nYour leave request for 29 to 31 December has been approved. Enjoy the break!\n\n{n}",
  ],
  [
    "Lunch and learn: the new returns process",
    "Hi everyone,\n\nThursday's lunch and learn covers the new returns process. Sandwiches provided in Meeting Room 3 from 12:30.\n\n{n}",
  ],
  [
    "Weekly operations report - week 49",
    "Hi Sam,\n\nWeek 49 numbers: 412 orders shipped, 97.6% on time, 3 damaged deliveries, 2 returns. Full report on the shared drive.\n\n{n}",
  ],
  [
    "Weekly operations report - week 50",
    "Hi Sam,\n\nWeek 50 numbers: 438 orders shipped, 96.9% on time, 1 damaged delivery, 5 returns. Full report on the shared drive.\n\n{n}",
  ],
  [
    "New starter on Monday",
    "Hi Sam,\n\nA new warehouse associate starts on Monday 4 January. Could someone show them round the depot at 9?\n\n{n}",
  ],
  ["Printer on floor 2 is fixed", "Hi all,\n\nThe printer next to the kitchen on floor 2 is working again.\n\n{n}"],
  [
    "Secret Santa: names drawn",
    "Hi everyone,\n\nNames are drawn! Check your envelope on your desk. Budget is £15. Gifts under the tree by Friday 18th.\n\n{n}",
  ],
  [
    "Customer feedback summary - November",
    "Hi Sam,\n\nNovember NPS was 47 (up from 41). Most praise for delivery speed; most complaints about packaging.\n\n{n}",
  ],
  [
    "Pick rates after the new layout",
    "Hi Sam,\n\nSince we moved fasteners closer to dispatch, average pick time per line is down from 48s to 41s.\n\n{n}",
  ],
  [
    "Can you cover the 7am briefing Tuesday?",
    "Hi Sam,\n\nI'm at the dentist first thing on Tuesday; could you run the 7am driver briefing?\n\n{n}",
  ],
  [
    "Quarterly safety walk - checklist",
    "Hi Sam,\n\nAttached is the checklist for the quarterly safety walk. Main points: fire doors, racking labels, eye wash stations.\n\n{n}",
  ],
  [
    "Returns backlog cleared",
    "Hi Sam,\n\nThe returns backlog is clear as of this afternoon. 63 items processed this week.\n\n{n}",
  ],
  [
    "Holiday opening hours for customers",
    "Hi Sam,\n\nDraft customer notice for the holiday hours below; can you check it before I send it?\n\nClosed 25 to 28 December and 1 January. Open 9 to 3 on the other days.\n\n{n}",
  ],
  ["Training budget 2027", "Hi Sam,\n\nPlease send your team's training requests for 2027 by 8 January.\n\n{n}"],
  ["Warehouse heating", "Sam,\n\nThe heater in bay 3 is broken again. Engineer booked for Thursday.\n\n{n}"],
  ["Updated org chart", "Hi all,\n\nThe updated org chart is on the intranet. Please check your details.\n\n{n}"],
];
for (const [i, [subj, body]] of internal.entries()) {
  const pid = rng.choice(peopleInt);
  const p = getEmp(pid);
  const folder = i % 3 === 2 ? "archive" : "inbox";
  const att: [string, string][] = subj.includes("checklist") ? [["Safety_walk_checklist.pdf", "120 KB"]] : [];
  const date = randDate(1, 40);
  const read = rng.random() < 0.6;
  const labels = rng.random() < 0.3 ? ["L-team"] : [];
  add(`m-int-${pad2(i)}`, folder, emp(pid), [SAM], subj, body.replaceAll("{n}", `${p.name}\n${p.dept}`), date, {
    read,
    att,
    labels,
  });
}

const supplierMsgs: [string, string, string][] = [
  [
    "Kerrow Industrial",
    "Dispatch note DN-77812",
    "Your order KI-4410 has been dispatched: 400 x Fuse 13A. Expected delivery Monday.",
  ],
  [
    "Brightwell Trading",
    "Backorder update: Cable 2.5mm 50m",
    "Cable 2.5mm 50m remains on backorder. Revised date: 18 December.",
  ],
  [
    "Kerrow Industrial",
    "Your account statement - November",
    "Your November statement is attached. Balance due: £4,812.30 by 31 December.",
  ],
  [
    "Brightwell Trading",
    "Racking installation team confirmed",
    "Our installation team is confirmed for the Leeds depot. Please confirm the slot with your warehouse lead.",
  ],
  [
    "Pellham Supplies",
    "Delivery delayed: order PS-2291",
    "Order PS-2291 (Hi-vis vests) is delayed by two days because of weather.",
  ],
];
for (const [i, [s, subj, body]] of supplierMsgs.entries()) {
  const att: [string, string][] = subj.includes("statement") ? [["Statement_Nov.pdf", "96 KB"]] : [];
  const date = randDate(2, 30);
  const read = rng.random() < 0.5;
  add(
    `m-sup-${pad2(i)}`,
    i < 3 ? "inbox" : "archive",
    ext(s, supp[s] as string),
    [SAM],
    subj,
    `Dear Sam,\n\n${body}\n\nRegards,\n${s}`,
    date,
    { read, att, labels: ["L-suppliers"] }
  );
}

// sent
const sent: [string, string, string][] = [
  ["E102", "Driver rota for next week", `Hi Vera,\n\nRota for next week is on the board. Van 3 is still off the road.\n\n${SIG}`],
  ["E106", "Re: Juniper Cafe account", `Hi Oskar,\n\nYes, please extend their credit terms to 30 days.\n\n${SIG}`],
  [
    "E109",
    "Re: Month-end close timetable - December",
    `Hi Dmitri,\n\nNoted, the depot will post everything by the 21st.\n\n${SIG}`,
  ],
  ["E110", "Re: Leave request", `Thanks Lena!\n\n${SIG}`],
  ["E105", "WMS training dates", `Hi Wes,\n\nThe pickers can do training on 5 and 6 January.\n\n${SIG}`],
  [
    "E108",
    "Re: Stock alert: Fuse 13A out of stock",
    `Thanks Ines, please book the Monday delivery.\n\n${SIG}`,
  ],
  [
    "E117",
    "Laptop for new starter",
    `Hi Greta,\n\nCould IT set up a laptop for the new warehouse associate starting 4 January?\n\n${SIG}`,
  ],
  [
    "E121",
    "Re: Driftwood Builders duplicate account",
    `Hi Yusuf,\n\nPlease merge the old Driftwood account into the new one.\n\n${SIG}`,
  ],
  ["E114", "Racking labels", `Hi Vera,\n\nCan we relabel bays 14 to 22 once the new racking is in?\n\n${SIG}`],
  ["E103", "Stock valuation report", `Hi Ben,\n\nI'll ask Ines to run the valuation report on the 22nd.\n\n${SIG}`],
];
for (const [i, [pid, subj, body]] of sent.entries()) {
  add(`m-sent-${pad2(i)}`, "sent", SAM, [emp(pid)], subj, body, randDate(1, 30));
}
for (const [i, cid] of ["C1000", "C1004", "C1012", "C1019", "C1037"].entries()) {
  const c = getCus(cid);
  const first = c.contact.trim().split(/\s+/)[0];
  add(
    `m-sent-c${i}`,
    "sent",
    SAM,
    [cus(cid)],
    "Your order with Halden & Moss",
    `Dear ${first},\n\nThanks for your order. It will be dispatched within two working days.\n\n${SIG}`,
    randDate(3, 40)
  );
}

// spam
const spam: [Person, string, string][] = [
  [ext("Prize Desk", "winner@luckydraw-uk.test"), "You have WON a £500 gift card", "Click to claim your prize before midnight!"],
  [
    ext("Crypto Growth", "invest@fastcoin-returns.test"),
    "Turn £250 into £9,000 this month",
    "Our AI trading bot guarantees returns.",
  ],
  [
    ext("Parcel Notice", "tracking@parcel-redelivery.test"),
    "Your parcel could not be delivered",
    "Pay a £1.99 redelivery fee to reschedule.",
  ],
  [
    ext("SEO Experts", "hello@rank1-seo.test"),
    "Get halden-moss to page 1 of Google",
    "We noticed your website is not ranking.",
  ],
  [
    ext("Office Supplies Direct", "deals@cheap-toner.test"),
    "Toner at 80% off - today only",
    "Bulk toner cartridges at clearance prices.",
  ],
];
for (const [i, [f, subj, body]] of spam.entries()) {
  add(`m-spam-${i}`, "spam", f, [SAM], subj, body, randDate(0, 10), { read: false });
}

// a few more archive items
for (const [i, [pid, subj]] of (
  [
    ["E111", "Barcode scanner firmware"],
    ["E113", "Ticket 4410 closed"],
    ["E119", "Customer call notes - Larkspur"],
    ["E100", "Price check for Umar's quote"],
    ["E116", "Payroll dates for December"],
    ["E123", "API access for the CRM"],
  ] as const
).entries()) {
  add(
    `m-arc-${i}`,
    "archive",
    emp(pid),
    [SAM],
    subj,
    `Hi Sam,\n\nFollowing up on ${subj.toLowerCase()}. All sorted on our side; nothing more needed from you.\n\n${getEmp(pid).name}`,
    randDate(15, 80)
  );
}

const labels = [
  { id: "L-customers", name: "Customers", color: "#3fb68b" },
  { id: "L-finance", name: "Finance", color: "#4f8cff" },
  { id: "L-urgent", name: "Urgent", color: "#e5484d" },
  { id: "L-suppliers", name: "Suppliers", color: "#f0a030" },
  { id: "L-team", name: "Team", color: "#a77bf3" },
];
const contacts = [
  ...WORLD.employees
    .filter((e) => e.id !== "E199")
    .map((e) => ({ name: e.name, email: e.email, org: `${e.dept}, Halden & Moss` })),
  ...WORLD.customers.map((c) => ({ name: c.contact, email: c.email, org: c.company })),
];
const files = [
  "Saltmarsh_supply_contract_DRAFT.pdf",
  "Saltmarsh_supply_contract_SIGNED.pdf",
  "Saltmarsh_Hotel_Group_contract_SIGNED.pdf",
  "Weekend_rota_January.xlsx",
  "Weekend_rota_December.xlsx",
  "Depot_floor_plan.pdf",
  "Racking_bays_14-22.png",
  "Q1_warehouse_budget.xlsx",
  "Holiday_hours_notice.docx",
].map((name) => ({ name, size: `${rng.randint(30, 900)} KB` }));

// newest first; a stable sort, as Python's sort(reverse=True) is
msgs.sort((a, b) => {
  if (a.date > b.date) {
    return -1;
  }
  return a.date < b.date ? 1 : 0;
});
const seed = {
  today: "2026-12-14",
  me: SAM,
  consent: null,
  notice: null as string | null,
  settings: {
    signature: SIG,
    density: "comfortable",
    ooo: { enabled: false, from: "", to: "", message: "" },
  },
  labels,
  contacts,
  files,
  messages: msgs,
  nextId: 1,
};

/** json.dumps(x, indent=1, ensure_ascii=False), written in text mode like Path.write_text. */
function write(name: string, data: unknown): void {
  mkdirSync(OUT, { recursive: true });
  writeFileSync(join(OUT, name), JSON.stringify(data, null, 1).replaceAll("\n", EOL), "utf8");
}

write("seed.json", seed);
write("seed.storage.json", { ...seed, notice: "storage" });

const byFolder = new Map<string, number>();
for (const m of msgs) {
  byFolder.set(m.folder, (byFolder.get(m.folder) ?? 0) + 1);
}
const counts = [...byFolder.entries()]
  .sort((a, b) => b[1] - a[1])
  .map(([k, v]) => `'${k}': ${v}`)
  .join(", ");
console.log(msgs.length, `Counter({${counts}})`);
