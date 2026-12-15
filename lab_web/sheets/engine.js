// Gridline formula engine: tokenizer, parser, evaluator, reference rewriting.
// Works in the browser (window.Engine) and in node (module.exports) so seeds can be computed offline.
(function (root) {
  const NCOLS = 26;
  const NROWS = 200;
  const ERR = { REF: "#REF!", DIV: "#DIV/0!", VAL: "#VALUE!", NAME: "#NAME?", NA: "#N/A", CIRC: "#CIRC!", ERR: "#ERROR!" };

  const colName = (c) => String.fromCharCode(65 + c);
  const colIndex = (s) => {
    let n = 0;
    for (const ch of s.toUpperCase()) n = n * 26 + (ch.charCodeAt(0) - 64);
    return n - 1;
  };
  const addr = (r, c) => colName(c) + (r + 1);
  const parseAddr = (a) => {
    const m = /^\$?([A-Za-z]{1,2})\$?(\d+)$/.exec(a.trim());
    if (!m) return null;
    const c = colIndex(m[1]);
    const r = Number(m[2]) - 1;
    if (c < 0 || c >= NCOLS || r < 0 || r >= NROWS) return null;
    return { r, c };
  };
  const parseRange = (s) => {
    const t = s.trim().replace(/^'[^']*'!|^[A-Za-z_][\w.]*!/, "");
    const parts = t.split(":");
    const a = parseAddr(parts[0]);
    const b = parts[1] ? parseAddr(parts[1]) : a;
    if (!a || !b) return null;
    return { r1: Math.min(a.r, b.r), c1: Math.min(a.c, b.c), r2: Math.max(a.r, b.r), c2: Math.max(a.c, b.c) };
  };
  const rangeStr = (g) => (g.r1 === g.r2 && g.c1 === g.c2 ? addr(g.r1, g.c1) : `${addr(g.r1, g.c1)}:${addr(g.r2, g.c2)}`);

  const isErr = (v) => v && typeof v === "object" && "e" in v;
  const mkErr = (e) => ({ e });

  // ---------- tokenizer ----------
  const REF_RE = /^(\$?)([A-Za-z]{1,2})(\$?)(\d+)(?![A-Za-z0-9_(])/;
  function tokenize(src) {
    const toks = [];
    let i = 0;
    while (i < src.length) {
      const ch = src[i];
      if (/\s/.test(ch)) { i++; continue; }
      const start = i;
      if (ch === '"') {
        let j = i + 1, s = "";
        while (j < src.length) {
          if (src[j] === '"') { if (src[j + 1] === '"') { s += '"'; j += 2; continue; } break; }
          s += src[j++];
        }
        if (j >= src.length) throw new Error("unterminated string");
        toks.push({ t: "str", v: s, s: start, e: j + 1 });
        i = j + 1; continue;
      }
      if (/[0-9.]/.test(ch) && /^(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?/.test(src.slice(i))) {
        const m = /^(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?/.exec(src.slice(i));
        // a number directly followed by ':' + digits is a row range like 1:3, unsupported -> keep as number
        toks.push({ t: "num", v: Number(m[0]), s: start, e: i + m[0].length });
        i += m[0].length; continue;
      }
      if (ch === "#") {
        const m = /^#(REF!|DIV\/0!|VALUE!|NAME\?|N\/A|CIRC!|ERROR!)/.exec(src.slice(i));
        if (!m) throw new Error("bad error literal");
        toks.push({ t: "err", v: m[0], s: start, e: i + m[0].length });
        i += m[0].length; continue;
      }
      // sheet-qualified or plain reference
      let sheet = null, j = i;
      if (ch === "'") {
        const k = src.indexOf("'!", i + 1);
        if (k < 0) throw new Error("bad sheet name");
        sheet = src.slice(i + 1, k).replace(/''/g, "'");
        j = k + 2;
      } else {
        const m = /^([A-Za-z_][A-Za-z0-9_.]*)!/.exec(src.slice(i));
        if (m) { sheet = m[1]; j = i + m[0].length; }
      }
      const rm = REF_RE.exec(src.slice(j));
      if (rm) {
        const ref = { sheet, a: { ca: !!rm[1], c: colIndex(rm[2]), ra: !!rm[3], r: Number(rm[4]) - 1 } };
        let k = j + rm[0].length;
        if (src[k] === ":") {
          const rm2 = REF_RE.exec(src.slice(k + 1));
          if (rm2) {
            ref.b = { ca: !!rm2[1], c: colIndex(rm2[2]), ra: !!rm2[3], r: Number(rm2[4]) - 1 };
            k = k + 1 + rm2[0].length;
          }
        }
        toks.push({ t: "ref", v: ref, s: start, e: k });
        i = k; continue;
      }
      if (sheet !== null) {
        // Sheet!#REF!
        const m = /^#REF!/.exec(src.slice(j));
        if (m) { toks.push({ t: "err", v: "#REF!", s: start, e: j + 5 }); i = j + 5; continue; }
        throw new Error("bad reference");
      }
      const im = /^[A-Za-z_][A-Za-z0-9_.]*/.exec(src.slice(i));
      if (im) {
        const name = im[0];
        let k = i + name.length;
        while (src[k] === " ") k++;
        if (src[k] === "(") toks.push({ t: "func", v: name.toUpperCase(), s: start, e: i + name.length });
        else toks.push({ t: "ident", v: name.toUpperCase(), s: start, e: i + name.length });
        i += name.length; continue;
      }
      const two = src.slice(i, i + 2);
      if (["<=", ">=", "<>"].includes(two)) { toks.push({ t: "op", v: two, s: start, e: i + 2 }); i += 2; continue; }
      if ("+-*/^&=<>(),:%;".includes(ch)) { toks.push({ t: "op", v: ch === ";" ? "," : ch, s: start, e: i + 1 }); i++; continue; }
      throw new Error(`unexpected '${ch}'`);
    }
    return toks;
  }

  // ---------- parser ----------
  function parse(src) {
    const toks = tokenize(src);
    let p = 0;
    const peek = () => toks[p];
    const isOp = (v) => peek() && peek().t === "op" && peek().v === v;
    const take = () => toks[p++];
    const expect = (v) => { if (!isOp(v)) throw new Error(`expected ${v}`); p++; };
    function primary() {
      const tk = take();
      if (!tk) throw new Error("unexpected end");
      if (tk.t === "num") return { k: "num", v: tk.v };
      if (tk.t === "str") return { k: "str", v: tk.v };
      if (tk.t === "err") return { k: "err", v: tk.v };
      if (tk.t === "ref") return { k: "ref", v: tk.v };
      if (tk.t === "ident") {
        if (tk.v === "TRUE") return { k: "bool", v: true };
        if (tk.v === "FALSE") return { k: "bool", v: false };
        return { k: "err", v: ERR.NAME };
      }
      if (tk.t === "func") {
        expect("(");
        const args = [];
        if (!isOp(")")) {
          for (;;) {
            args.push(expr());
            if (isOp(",")) { p++; continue; }
            break;
          }
        }
        expect(")");
        return { k: "call", f: tk.v, args };
      }
      if (tk.t === "op" && tk.v === "(") { const e = expr(); expect(")"); return e; }
      throw new Error(`unexpected ${tk.v}`);
    }
    function postfix() { let e = primary(); while (isOp("%")) { p++; e = { k: "pct", a: e }; } return e; }
    function unary() {
      if (isOp("-")) { p++; return { k: "neg", a: unary() }; }
      if (isOp("+")) { p++; return unary(); }
      return postfix();
    }
    function power() { let e = unary(); while (isOp("^")) { p++; e = { k: "bin", op: "^", a: e, b: unary() }; } return e; }
    function term() { let e = power(); while (isOp("*") || isOp("/")) { const op = take().v; e = { k: "bin", op, a: e, b: power() }; } return e; }
    function additive() { let e = term(); while (isOp("+") || isOp("-")) { const op = take().v; e = { k: "bin", op, a: e, b: term() }; } return e; }
    function concat() { let e = additive(); while (isOp("&")) { p++; e = { k: "bin", op: "&", a: e, b: additive() }; } return e; }
    function compare() {
      let e = concat();
      while (peek() && peek().t === "op" && ["=", "<>", "<", ">", "<=", ">="].includes(peek().v)) {
        const op = take().v; e = { k: "bin", op, a: e, b: concat() };
      }
      return e;
    }
    function expr() { return compare(); }
    const tree = expr();
    if (p < toks.length) throw new Error("unexpected trailing input");
    return tree;
  }

  // ---------- evaluation ----------
  function toNum(v) {
    if (isErr(v)) return v;
    if (v === null || v === undefined || v === "") return 0;
    if (typeof v === "number") return v;
    if (typeof v === "boolean") return v ? 1 : 0;
    const n = Number(String(v).replace(/[£,\s]/g, ""));
    return Number.isFinite(n) ? n : mkErr(ERR.VAL);
  }
  const toStr = (v) => (v === null || v === undefined ? "" : typeof v === "boolean" ? (v ? "TRUE" : "FALSE") : String(v));
  const flat = (args) => args.flatMap((a) => (Array.isArray(a) ? a.flat() : [a]));

  function criteriaFn(crit) {
    const s = toStr(crit);
    const m = /^(<=|>=|<>|<|>|=)?(.*)$/.exec(s);
    const op = m[1] || "=";
    const rhs = m[2];
    const rn = Number(rhs);
    const numeric = rhs !== "" && Number.isFinite(rn);
    return (v) => {
      if (numeric && typeof v === "number") {
        return { "=": v === rn, "<>": v !== rn, "<": v < rn, ">": v > rn, "<=": v <= rn, ">=": v >= rn }[op];
      }
      const a = toStr(v).toLowerCase(), b = rhs.toLowerCase();
      return op === "<>" ? a !== b : op === "=" ? a === b : false;
    };
  }

  const FUNCS = {
    SUM: (a) => { let s = 0; for (const v of flat(a)) { if (isErr(v)) return v; if (typeof v === "number") s += v; } return s; },
    AVERAGE: (a) => { let s = 0, n = 0; for (const v of flat(a)) { if (isErr(v)) return v; if (typeof v === "number") { s += v; n++; } } return n ? s / n : mkErr(ERR.DIV); },
    MIN: (a) => { const ns = []; for (const v of flat(a)) { if (isErr(v)) return v; if (typeof v === "number") ns.push(v); } return ns.length ? Math.min(...ns) : 0; },
    MAX: (a) => { const ns = []; for (const v of flat(a)) { if (isErr(v)) return v; if (typeof v === "number") ns.push(v); } return ns.length ? Math.max(...ns) : 0; },
    COUNT: (a) => flat(a).filter((v) => typeof v === "number").length,
    COUNTA: (a) => flat(a).filter((v) => v !== null && v !== undefined && v !== "").length,
    ABS: (a) => { const n = toNum(a[0]); return isErr(n) ? n : Math.abs(n); },
    ROUND: (a) => { const n = toNum(a[0]), d = toNum(a[1] ?? 0); if (isErr(n)) return n; if (isErr(d)) return d; const f = 10 ** d; return Math.round(n * f) / f; },
    IF: (a) => { const c = a[0]; if (isErr(c)) return c; const t = typeof c === "string" ? c !== "" : !!toNum(c); return t ? (a[1] ?? true) : (a[2] ?? false); },
    AND: (a) => flat(a).every((v) => !!toNum(v)),
    OR: (a) => flat(a).some((v) => !!toNum(v)),
    CONCAT: (a) => flat(a).map(toStr).join(""),
    LEN: (a) => toStr(a[0]).length,
    UPPER: (a) => toStr(a[0]).toUpperCase(),
    LOWER: (a) => toStr(a[0]).toLowerCase(),
    IFERROR: (a) => (isErr(a[0]) ? (a[1] ?? "") : a[0]),
    SUMIF: (a) => {
      const rng = Array.isArray(a[0]) ? a[0].flat() : [a[0]];
      const sum = a[2] ? (Array.isArray(a[2]) ? a[2].flat() : [a[2]]) : rng;
      const f = criteriaFn(a[1]);
      let s = 0;
      rng.forEach((v, i) => { if (f(v) && typeof sum[i] === "number") s += sum[i]; });
      return s;
    },
    COUNTIF: (a) => { const rng = Array.isArray(a[0]) ? a[0].flat() : [a[0]]; const f = criteriaFn(a[1]); return rng.filter((v) => f(v)).length; },
  };
  // IF / IFERROR must see errors in their arguments without short-circuit
  const LAZY_ERR_OK = new Set(["IF", "IFERROR"]);

  // Workbook: { sheets: [{ id, name, cells: { A1: { v, c, ... } } }] }
  function makeEvaluator(wb) {
    const byName = new Map(wb.sheets.map((s) => [s.name.toLowerCase(), s]));
    const cache = new Map();
    const visiting = new Set();

    function cellValue(sheet, r, c) {
      if (r < 0 || r >= NROWS || c < 0 || c >= NCOLS) return mkErr(ERR.REF);
      const key = `${sheet.id}!${r},${c}`;
      if (cache.has(key)) return cache.get(key);
      const cell = sheet.cells[addr(r, c)];
      if (!cell || cell.v === undefined || cell.v === "") return null;
      let val;
      if (typeof cell.v === "string" && cell.v.startsWith("=")) {
        if (visiting.has(key)) return mkErr(ERR.CIRC);
        visiting.add(key);
        try { val = evalNode(parse(cell.v.slice(1)), sheet); }
        catch { val = mkErr(ERR.ERR); }
        visiting.delete(key);
        if (Array.isArray(val)) val = val.length === 1 && val[0].length === 1 ? val[0][0] : mkErr(ERR.VAL);
        if (val === null) val = 0;
        if (typeof val === "number" && !Number.isFinite(val)) val = mkErr(ERR.DIV);
      } else {
        val = literal(cell.v);
      }
      cache.set(key, val);
      return val;
    }

    function resolveSheet(name, here) {
      if (!name) return here;
      return byName.get(name.toLowerCase()) || null;
    }

    function evalNode(n, sheet) {
      switch (n.k) {
        case "num": case "str": case "bool": return n.v;
        case "err": return mkErr(n.v);
        case "ref": {
          const sh = resolveSheet(n.v.sheet, sheet);
          if (!sh) return mkErr(ERR.REF);
          const a = n.v.a, b = n.v.b;
          if (a.c >= NCOLS || a.r >= NROWS || (b && (b.c >= NCOLS || b.r >= NROWS))) return mkErr(ERR.REF);
          if (!b) return cellValue(sh, a.r, a.c);
          const r1 = Math.min(a.r, b.r), r2 = Math.max(a.r, b.r), c1 = Math.min(a.c, b.c), c2 = Math.max(a.c, b.c);
          const out = [];
          for (let r = r1; r <= r2; r++) { const row = []; for (let c = c1; c <= c2; c++) row.push(cellValue(sh, r, c)); out.push(row); }
          return out;
        }
        case "neg": { const v = toNum(scalar(evalNode(n.a, sheet))); return isErr(v) ? v : -v; }
        case "pct": { const v = toNum(scalar(evalNode(n.a, sheet))); return isErr(v) ? v : v / 100; }
        case "bin": {
          const a = scalar(evalNode(n.a, sheet)), b = scalar(evalNode(n.b, sheet));
          if (isErr(a)) return a;
          if (isErr(b)) return b;
          if (n.op === "&") return toStr(a) + toStr(b);
          if (["=", "<>", "<", ">", "<=", ">="].includes(n.op)) {
            let x = a ?? 0, y = b ?? 0;
            if (typeof x === "string" || typeof y === "string") { x = toStr(x).toLowerCase(); y = toStr(y).toLowerCase(); }
            return { "=": x === y, "<>": x !== y, "<": x < y, ">": x > y, "<=": x <= y, ">=": x >= y }[n.op];
          }
          const x = toNum(a), y = toNum(b);
          if (isErr(x)) return x;
          if (isErr(y)) return y;
          if (n.op === "+") return x + y;
          if (n.op === "-") return x - y;
          if (n.op === "*") return x * y;
          if (n.op === "/") return y === 0 ? mkErr(ERR.DIV) : x / y;
          if (n.op === "^") return x ** y;
          return mkErr(ERR.ERR);
        }
        case "call": {
          const f = FUNCS[n.f];
          if (!f) return mkErr(ERR.NAME);
          const args = n.args.map((x) => evalNode(x, sheet));
          if (!LAZY_ERR_OK.has(n.f)) {
            for (const a of args) if (isErr(a)) return a;
          } else if (n.f === "IF") {
            args[0] = scalar(args[0]);
          }
          const res = f(args.map((a, i) => (n.f === "IF" && i > 0 ? scalar(a) : a)));
          return res;
        }
        default: return mkErr(ERR.ERR);
      }
    }
    const scalar = (v) => (Array.isArray(v) ? (v.length === 1 && v[0].length === 1 ? v[0][0] : mkErr(ERR.VAL)) : v);
    return { cellValue };
  }

  function literal(raw) {
    if (raw === null || raw === undefined) return null;
    if (typeof raw === "number" || typeof raw === "boolean") return raw;
    const s = String(raw).trim();
    if (s === "") return null;
    const p = parseInput(s);
    return p.value;
  }

  // Interprets typed input. Returns { value, fmt } where fmt is a suggested format.
  function parseInput(s) {
    const t = String(s).trim();
    if (/^[-+]?£\s?-?[\d,]*\.?\d+$/.test(t) || /^-£[\d,]*\.?\d+$/.test(t)) {
      const n = Number(t.replace(/[£,\s]/g, ""));
      if (Number.isFinite(n)) return { value: n, fmt: "currency" };
    }
    if (/^[-+]?[\d,]*\.?\d+%$/.test(t)) {
      const n = Number(t.replace(/[,%]/g, ""));
      if (Number.isFinite(n)) return { value: n / 100, fmt: "percent" };
    }
    if (/^[-+]?(\d{1,3}(,\d{3})+|\d+)?(\.\d+)?$/.test(t) && /\d/.test(t)) {
      const n = Number(t.replace(/,/g, ""));
      if (Number.isFinite(n)) return { value: n, fmt: null };
    }
    if (/^(true|false)$/i.test(t)) return { value: /^true$/i.test(t), fmt: null };
    return { value: String(s), fmt: null };
  }

  // Recompute every cell of every sheet; writes cell.c (and cell.err for errors).
  function recalc(wb) {
    const ev = makeEvaluator(wb);
    for (const sh of wb.sheets) {
      for (const [a, cell] of Object.entries(sh.cells)) {
        const pa = parseAddr(a);
        if (!pa) continue;
        const v = ev.cellValue(sh, pa.r, pa.c);
        if (isErr(v)) { cell.c = v.e; cell.err = true; }
        else { cell.c = v === null ? "" : v; delete cell.err; }
        if (typeof cell.c === "number") cell.c = Math.round(cell.c * 1e9) / 1e9;
      }
    }
  }

  // ---------- reference rewriting ----------
  function refText(sheetPart, a, b) {
    const one = (x) => `${x.ca ? "$" : ""}${colName(x.c)}${x.ra ? "$" : ""}${x.r + 1}`;
    return sheetPart + one(a) + (b ? `:${one(b)}` : "");
  }
  function sheetPrefix(src, tk) {
    const t = src.slice(tk.s, tk.e);
    const i = t.lastIndexOf("!");
    return i >= 0 ? t.slice(0, i + 1) : "";
  }
  // fn(ref, tokenSheetName|null) -> {a,b} | null (null => #REF!) | undefined (unchanged)
  function rewrite(formula, fn) {
    if (typeof formula !== "string" || !formula.startsWith("=")) return formula;
    const src = formula.slice(1);
    let toks;
    try { toks = tokenize(src); } catch { return formula; }
    let out = "", last = 0;
    for (const tk of toks) {
      if (tk.t !== "ref") continue;
      const res = fn(tk.v);
      if (res === undefined) continue;
      out += src.slice(last, tk.s);
      const prefix = sheetPrefix(src, tk);
      out += res === null ? `${prefix}#REF!` : refText(prefix, res.a, res.b);
      last = tk.e;
    }
    out += src.slice(last);
    return `=${out}`;
  }

  // Shift relative parts of every reference (copy/paste, fill, sort move).
  function shiftFormula(formula, dr, dc) {
    return rewrite(formula, (ref) => {
      const sh = (x) => ({ ...x, r: x.ra ? x.r : x.r + dr, c: x.ca ? x.c : x.c + dc });
      const a = sh(ref.a), b = ref.b ? sh(ref.b) : undefined;
      const bad = (x) => x && (x.r < 0 || x.c < 0 || x.r >= NROWS || x.c >= NCOLS);
      if (bad(a) || bad(b)) return null;
      return { a, b };
    });
  }

  // Structural change on sheet `target`: axis "r" or "c", at index `at`, count n (>0 insert, <0 delete)
  function adjustForStructure(wb, target, axis, at, n) {
    for (const sh of wb.sheets) {
      for (const cell of Object.values(sh.cells)) {
        if (typeof cell.v !== "string" || !cell.v.startsWith("=")) continue;
        cell.v = rewrite(cell.v, (ref) => {
          const refSheet = ref.sheet ? wb.sheets.find((s) => s.name.toLowerCase() === ref.sheet.toLowerCase()) : sh;
          if (refSheet !== target) return undefined;
          return adjustRef(ref, axis, at, n);
        });
      }
    }
  }
  function adjustRef(ref, axis, at, n) {
    const k = axis;
    const move = (x) => ({ ...x, [k]: x[k] + n });
    if (n > 0) {
      const a = ref.a[k] >= at ? move(ref.a) : ref.a;
      const b = ref.b ? (ref.b[k] >= at ? move(ref.b) : ref.b) : undefined;
      if (a === ref.a && b === ref.b) return undefined;
      return { a, b };
    }
    const cnt = -n, end = at + cnt - 1;
    if (!ref.b) {
      if (ref.a[k] < at) return undefined;
      if (ref.a[k] <= end) return null;
      return { a: move(ref.a) };
    }
    let lo = Math.min(ref.a[k], ref.b[k]), hi = Math.max(ref.a[k], ref.b[k]);
    if (hi < at) return undefined;
    if (lo >= at && hi <= end) return null;
    const newLo = lo < at ? lo : lo <= end ? at : lo - cnt;
    const newHi = hi > end ? hi - cnt : at - 1;
    const aIsLo = ref.a[k] <= ref.b[k];
    const a = { ...ref.a, [k]: aIsLo ? newLo : newHi };
    const b = { ...ref.b, [k]: aIsLo ? newHi : newLo };
    return { a, b };
  }

  const Engine = { NCOLS, NROWS, ERR, colName, colIndex, addr, parseAddr, parseRange, rangeStr, parse, tokenize, parseInput, recalc, rewrite, shiftFormula, adjustForStructure, adjustRef, makeEvaluator, isErr };
  if (typeof module !== "undefined" && module.exports) module.exports = Engine;
  else root.Engine = Engine;
})(typeof window !== "undefined" ? window : globalThis);
