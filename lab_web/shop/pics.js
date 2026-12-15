// Product pictures for the Halden & Moss trade store, drawn as inline SVG (no images, offline).
// Pics.svg(product, view, colourOverride) -> SVG string. view 0 = studio shot, 1 = angled shot, 2 = pack label / rating plate.
// The SVGs are aria-hidden: what they show can only be read from the picture.
const Pics = (() => {
  const dark = (hex, f = 0.65) => {
    const n = parseInt(hex.slice(1), 16);
    const c = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => Math.round(v * f));
    return `rgb(${c.join(",")})`;
  };
  const steel = "#aeb6bf";
  const D = {
    bolt: (c) => `<polygon points="38,22 62,22 70,34 62,46 38,46 30,34" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <rect x="44" y="46" width="12" height="56" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      ${[54, 62, 70, 78, 86, 94].map((y) => `<line x1="44" y1="${y}" x2="56" y2="${y + 4}" stroke="${dark(c)}" stroke-width="2"/>`).join("")}`,
    screw: (c) => `<ellipse cx="50" cy="24" rx="16" ry="6" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <line x1="42" y1="24" x2="58" y2="24" stroke="${dark(c)}" stroke-width="3"/>
      <polygon points="44,28 56,28 53,96 50,104 47,96" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      ${[38, 48, 58, 68, 78, 88].map((y) => `<line x1="42" y1="${y}" x2="58" y2="${y + 6}" stroke="${dark(c)}" stroke-width="2"/>`).join("")}`,
    plug: (c) => `<rect x="40" y="18" width="20" height="10" rx="3" fill="${c}"/>
      <polygon points="42,28 58,28 56,96 44,96" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <line x1="50" y1="34" x2="50" y2="92" stroke="${dark(c)}" stroke-width="3"/>
      ${[44, 58, 72, 86].map((y) => `<line x1="42" y1="${y}" x2="38" y2="${y + 4}" stroke="${c}" stroke-width="3"/><line x1="58" y1="${y}" x2="62" y2="${y + 4}" stroke="${c}" stroke-width="3"/>`).join("")}`,
    washer: (c) => `<circle cx="60" cy="60" r="38" fill="${c}" stroke="${dark(c)}" stroke-width="3"/><circle cx="60" cy="60" r="15" fill="#1c1f24" stroke="${dark(c)}" stroke-width="3"/>`,
    rivet: (c) => `<ellipse cx="60" cy="36" rx="24" ry="10" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <rect x="52" y="40" width="16" height="40" fill="${c}" stroke="${dark(c)}" stroke-width="2"/><rect x="57" y="80" width="6" height="26" fill="${steel}"/>`,
    hammer: (c) => `<rect x="54" y="38" width="12" height="70" rx="4" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <path d="M30 22 h50 v18 h-50 z" fill="${steel}" stroke="#6b7480" stroke-width="2"/><path d="M80 24 q16 4 18 20 q-8 -10 -18 -8 z" fill="${steel}" stroke="#6b7480" stroke-width="2"/>
      <rect x="54" y="84" width="12" height="24" rx="3" fill="#222"/>`,
    level: (c) => `<rect x="10" y="48" width="100" height="24" rx="3" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <rect x="50" y="53" width="20" height="14" rx="6" fill="#bff5a8" stroke="#333"/><circle cx="62" cy="60" r="4" fill="#fff"/>
      <rect x="18" y="54" width="10" height="12" rx="4" fill="#bff5a8" stroke="#333"/><rect x="92" y="54" width="10" height="12" rx="4" fill="#bff5a8" stroke="#333"/>`,
    drill: (c) => `<path d="M22 34 h56 q10 0 10 10 v8 q0 10 -10 10 h-56 z" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <rect x="88" y="42" width="14" height="12" fill="#333"/><rect x="102" y="46" width="14" height="4" fill="${steel}"/>
      <path d="M40 62 h18 l6 30 h-26 z" fill="${c}" stroke="${dark(c)}" stroke-width="2"/><rect x="30" y="90" width="40" height="18" rx="3" fill="#2b2b2b"/>
      <rect x="58" y="64" width="6" height="10" fill="#222"/>`,
    knife: (c) => `<path d="M16 66 l52 -14 h20 v20 h-20 z" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <polygon points="88,52 112,58 88,70" fill="${steel}" stroke="#6b7480" stroke-width="2"/><rect x="40" y="56" width="16" height="6" fill="#222"/>`,
    tape: (c) => `<rect x="22" y="30" width="62" height="62" rx="12" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <circle cx="53" cy="61" r="14" fill="#222"/><rect x="84" y="80" width="26" height="8" fill="#f5f5f0" stroke="#888"/><rect x="108" y="78" width="4" height="12" fill="#555"/>`,
    tin: (c) => `<rect x="28" y="30" width="64" height="74" rx="4" fill="${c}" stroke="#666" stroke-width="2"/>
      <ellipse cx="60" cy="30" rx="32" ry="7" fill="${steel}" stroke="#666" stroke-width="2"/><rect x="34" y="52" width="52" height="30" fill="#e85d2a"/>
      <path d="M30 26 q30 -26 60 0" fill="none" stroke="#555" stroke-width="2"/>`,
    tinsmall: (c) => `<rect x="36" y="46" width="48" height="56" rx="4" fill="${c}" stroke="#777" stroke-width="2"/>
      <ellipse cx="60" cy="46" rx="24" ry="6" fill="${steel}" stroke="#666" stroke-width="2"/><rect x="40" y="62" width="40" height="22" fill="#2a64c4"/>`,
    tub: (c) => `<path d="M24 34 h72 l-6 70 h-60 z" fill="${c}" stroke="#777" stroke-width="2"/><rect x="20" y="28" width="80" height="10" rx="3" fill="#6d6d6d"/>
      <rect x="34" y="56" width="52" height="26" fill="#2f8f5b"/><path d="M28 34 q32 -30 64 0" fill="none" stroke="#444" stroke-width="3"/>`,
    roller: (c) => `<rect x="22" y="26" width="60" height="22" rx="10" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <path d="M82 37 h12 v30 h-34 v12" fill="none" stroke="${steel}" stroke-width="4"/><rect x="54" y="78" width="12" height="32" rx="4" fill="#222"/>
      <rect x="18" y="86" width="28" height="18" fill="#555" transform="skewX(-12)"/>`,
    brush: (c) => `<rect x="50" y="14" width="20" height="46" rx="6" fill="${c}" stroke="${dark(c)}" stroke-width="2"/><rect x="44" y="58" width="32" height="12" fill="${steel}"/>
      <path d="M44 70 h32 l4 36 h-40 z" fill="#2b2b2b"/>`,
    cable: (c) => `${[40, 32, 24, 16].map((r) => `<circle cx="60" cy="60" r="${r}" fill="none" stroke="${c}" stroke-width="7"/>`).join("")}<path d="M100 60 q14 20 4 40" stroke="${c}" stroke-width="7" fill="none"/>`,
    socket2: (c) => `<rect x="14" y="34" width="92" height="52" rx="6" fill="${c}" stroke="#888" stroke-width="2"/>
      ${[38, 82].map((x) => `<rect x="${x - 3}" y="46" width="6" height="12" fill="#333"/><rect x="${x - 12}" y="64" width="8" height="5" fill="#333"/><rect x="${x + 4}" y="64" width="8" height="5" fill="#333"/>`).join("")}<rect x="56" y="40" width="8" height="6" fill="#d33"/>`,
    socket1: (c) => `<rect x="30" y="30" width="60" height="60" rx="6" fill="${c}" stroke="#888" stroke-width="2"/>
      <rect x="57" y="44" width="6" height="12" fill="#333"/><rect x="46" y="64" width="8" height="5" fill="#333"/><rect x="66" y="64" width="8" height="5" fill="#333"/>`,
    bulb: (c) => `<circle cx="60" cy="48" r="28" fill="${c}" stroke="#c9a83a" stroke-width="2"/><rect x="48" y="74" width="24" height="10" fill="#ddd"/>
      <rect x="48" y="84" width="24" height="16" fill="${steel}"/>${[88, 94].map((y) => `<line x1="48" y1="${y}" x2="72" y2="${y + 2}" stroke="#777"/>`).join("")}`,
    spot: (c) => `<path d="M36 28 h48 l-8 40 h-32 z" fill="#e8e8e8" stroke="#999" stroke-width="2"/><ellipse cx="60" cy="28" rx="24" ry="6" fill="${c}"/>
      <rect x="52" y="68" width="16" height="10" fill="${steel}"/><line x1="54" y1="78" x2="54" y2="96" stroke="#777" stroke-width="3"/><line x1="66" y1="78" x2="66" y2="96" stroke="#777" stroke-width="3"/>`,
    bulbpack: (c) => `<rect x="18" y="24" width="84" height="76" rx="4" fill="#f4efe4" stroke="#999" stroke-width="2"/>
      ${[36, 56, 76, 96].map((x) => `<circle cx="${x - 6}" cy="56" r="9" fill="${c}" stroke="#c9a83a"/>`).join("")}<rect x="18" y="80" width="84" height="20" fill="${c}"/>`,
    box: (c) => `<rect x="24" y="30" width="72" height="60" rx="6" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      ${[[24, 44], [96, 44], [24, 76], [96, 76]].map(([x, y]) => `<circle cx="${x}" cy="${y}" r="6" fill="#444"/>`).join("")}<rect x="40" y="44" width="40" height="32" rx="3" fill="${dark(c, 0.85)}"/>`,
    fuse: (c) => `<rect x="34" y="40" width="52" height="40" rx="6" fill="${c}" stroke="${dark(c)}" stroke-width="2"/><rect x="18" y="48" width="16" height="24" fill="${steel}"/>
      <rect x="86" y="48" width="16" height="24" fill="${steel}"/>`,
    hardhat: (c) => `<path d="M24 78 q0 -46 36 -46 q36 0 36 46 z" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <rect x="14" y="76" width="92" height="10" rx="5" fill="${c}" stroke="${dark(c)}" stroke-width="2"/><path d="M60 32 v46" stroke="${dark(c, .8)}" stroke-width="6"/>`,
    glasses: (c) => `<path d="M14 52 h40 q2 24 -18 24 q-20 0 -22 -24 z" fill="${c}" fill-opacity="0.7" stroke="#333" stroke-width="3"/>
      <path d="M66 52 h40 q-2 24 -22 24 q-20 0 -18 -24 z" fill="${c}" fill-opacity="0.7" stroke="#333" stroke-width="3"/><path d="M54 54 q6 -6 12 0" stroke="#333" stroke-width="3" fill="none"/>`,
    vest: (c) => `<path d="M34 18 l12 0 l14 22 l14 -22 l12 0 l8 20 v68 h-68 v-68 z" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <rect x="26" y="70" width="68" height="8" fill="#e6e6e6"/><rect x="26" y="86" width="68" height="8" fill="#e6e6e6"/>`,
    gloves: (c) => `<path d="M34 104 v-40 l-8 -26 q4 -4 8 0 l6 18 v-34 q5 -4 9 0 v28 v-32 q5 -4 9 0 v32 v-28 q5 -4 9 0 v34 q4 -4 8 0 v48 z" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <rect x="32" y="94" width="50" height="12" fill="${dark(c, .75)}"/>`,
    earmuff: (c) => `<path d="M26 66 q0 -50 34 -50 q34 0 34 50" fill="none" stroke="#333" stroke-width="8"/>
      <rect x="14" y="58" width="26" height="40" rx="12" fill="${c}" stroke="${dark(c)}" stroke-width="2"/><rect x="80" y="58" width="26" height="40" rx="12" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>`,
    plugs: (c) => `<rect x="24" y="40" width="72" height="60" rx="6" fill="#ececec" stroke="#999"/>${[38, 54, 70, 86].map((x, i) => `<rect x="${x - 6}" y="${22 + (i % 2) * 6}" width="12" height="22" rx="6" fill="${c}"/>`).join("")}<rect x="24" y="76" width="72" height="14" fill="${c}"/>`,
    aidkit: (c) => `<rect x="18" y="32" width="84" height="64" rx="8" fill="${c}" stroke="${dark(c)}" stroke-width="2"/><rect x="46" y="22" width="28" height="12" rx="4" fill="none" stroke="${dark(c)}" stroke-width="4"/>
      <rect x="54" y="46" width="12" height="36" fill="#fff"/><rect x="42" y="58" width="36" height="12" fill="#fff"/>`,
    hose: (c) => `${[38, 30, 22].map((r) => `<ellipse cx="56" cy="62" rx="${r + 4}" ry="${r}" fill="none" stroke="${c}" stroke-width="8"/>`).join("")}<path d="M96 62 q12 16 6 40" stroke="${c}" stroke-width="8" fill="none"/><rect x="96" y="98" width="14" height="10" fill="#f1c40f"/>`,
    reelcart: (c) => `<circle cx="60" cy="54" r="30" fill="${c}" stroke="${dark(c)}" stroke-width="3"/><circle cx="60" cy="54" r="10" fill="#333"/>
      <path d="M30 54 l-6 46 M90 54 l6 46 M24 26 h72" stroke="#444" stroke-width="5" fill="none"/><circle cx="24" cy="100" r="8" fill="#222"/><circle cx="96" cy="100" r="8" fill="#222"/>`,
    secateurs: (c) => `<path d="M60 56 l-30 46 q-4 6 2 8 l34 -46 z" fill="${c}" stroke="${dark(c)}" stroke-width="2"/><path d="M60 56 l30 46 q4 6 -2 8 l-34 -46 z" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <path d="M58 58 l-14 -40 q12 -4 18 30 z" fill="${steel}" stroke="#666"/><path d="M62 58 l10 -42 q-12 -2 -16 32 z" fill="#d8dde2" stroke="#666"/><circle cx="60" cy="58" r="4" fill="#333"/>`,
    bag: (c) => `<path d="M26 24 h68 l6 82 h-80 z" fill="${c}" stroke="#222" stroke-width="2"/><rect x="34" y="46" width="52" height="30" fill="#7fbf4d"/><path d="M40 60 q10 -14 20 0 q10 -14 20 0" stroke="#2c5e1a" stroke-width="3" fill="none"/>`,
    rake: (c) => `<rect x="57" y="8" width="6" height="78" fill="#b58b56"/><rect x="26" y="84" width="68" height="8" fill="${c}"/>${[30, 40, 50, 60, 70, 80, 90].map((x) => `<rect x="${x - 2}" y="92" width="4" height="18" fill="${c}"/>`).join("")}`,
    planter: (c) => `<path d="M24 40 h72 l-10 64 h-52 z" fill="${c}" stroke="${dark(c)}" stroke-width="2"/><rect x="20" y="34" width="80" height="10" rx="3" fill="${dark(c, .85)}"/>
      <path d="M46 34 q4 -20 14 -24 q10 4 14 24" fill="#3f8f3f"/>`,
    anchor: (c) => `<rect x="44" y="16" width="32" height="10" fill="${c}"/><rect x="50" y="26" width="20" height="74" fill="${c}" stroke="${dark(c)}" stroke-width="2"/>
      <path d="M50 70 l-8 30 h8 M70 70 l8 30 h-8" fill="${dark(c, .8)}"/><line x1="60" y1="26" x2="60" y2="100" stroke="#444" stroke-width="2"/>`,
    sheet: (c) => `<path d="M14 40 l50 -14 l44 18 l-6 54 l-50 10 l-38 -20 z" fill="${c}" stroke="#8a8478" stroke-width="2"/><path d="M14 40 l40 24 l54 -20 M54 64 l2 44" stroke="#8a8478" fill="none"/>`,
    reel: (c) => `<circle cx="60" cy="58" r="38" fill="${c}" stroke="${dark(c)}" stroke-width="3"/><circle cx="60" cy="58" r="26" fill="#ff8a7a" fill-opacity=".35" stroke="#222" stroke-width="4"/>
      <rect x="48" y="46" width="24" height="24" rx="4" fill="#f4f4f4"/><rect x="56" y="52" width="3" height="6" fill="#333"/><rect x="62" y="52" width="3" height="6" fill="#333"/><rect x="40" y="96" width="40" height="10" fill="#333"/>`,
  };
  const BG = ["#20252d", "#2a2f38", "#f2efe6"];
  function svg(p, view = 0, colour) {
    const c = colour || p.pic.colour;
    const draw = D[p.pic.kind] || D.box;
    if (view === 2) {
      const lines = p.pic.label && p.pic.label.length ? p.pic.label : [p.name, p.sku, `Pack: ${p.pack}`];
      return `<svg viewBox="0 0 120 120" aria-hidden="true" focusable="false" xmlns="http://www.w3.org/2000/svg">
        <rect width="120" height="120" fill="${BG[2]}"/><rect x="8" y="10" width="104" height="100" rx="4" fill="#fff" stroke="#333" stroke-width="1.5"/>
        <rect x="8" y="10" width="104" height="16" rx="4" fill="${c}"/><text x="60" y="22" font-size="8" text-anchor="middle" font-family="Segoe UI,Arial" fill="#111" font-weight="700">HALDEN &amp; MOSS</text>
        ${lines.map((t, i) => `<text x="14" y="${42 + i * 16}" font-size="${t.length > 22 ? 6.4 : 7.5}" font-family="Segoe UI,Arial" fill="#111">${t.replace(/&/g, "&amp;")}</text>`).join("")}
        <g transform="translate(78 84) scale(.24)">${draw(c)}</g></svg>`;
    }
    const t = view === 1 ? `transform="translate(120 0) scale(-1 1) rotate(-12 60 60)"` : "";
    return `<svg viewBox="0 0 120 120" aria-hidden="true" focusable="false" xmlns="http://www.w3.org/2000/svg">
      <rect width="120" height="120" fill="${BG[view]}"/><ellipse cx="60" cy="110" rx="40" ry="5" fill="#000" fill-opacity=".35"/><g ${t}>${draw(c)}</g></svg>`;
  }
  return { svg };
})();
