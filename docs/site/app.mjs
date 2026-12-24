// Replays one recorded run of three schedulers and draws the ten-seed results.
const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const FULL = 1000;
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const make = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
const svg = (tag, attrs, text) => { const n = document.createElementNS(NS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); if (text !== undefined) n.textContent = text; return n; };
const COLORS = { "Random": "#9a8f7e", "Best fit": "#2f5d8a", "Dot product": "#7a5aa6", "GPU packing": "#2f6f5e", "Clustering": "#b8546a", "FGD": "#e0912f" };
const CELL = 5, WIDTH = 84;

const [replay, results] = await Promise.all([fetch("replay.json").then((r) => r.json()), fetch("results.json").then((r) => r.json())]);

// Servers with GPUs, grouped by GPU model, laid out as strips of cells that wrap into rows.
const order = replay.nodes.map((n, i) => [n, i]).filter(([n]) => n[0] > 0)
  .sort((a, b) => a[0][1] - b[0][1] || b[0][0] - a[0][0] || a[1] - b[1]).map(([, i]) => i);
const where = new Map();
let x = 0, y = 0;
for (const i of order) {
  const g = replay.nodes[i][0];
  if (x + g > WIDTH) { x = 0; y++; }
  where.set(i, [x, y]);
  x += g + 1;
}
const rows = y + 1;

function stateAt(run, count) {
  const free = replay.nodes.map((n) => new Array(n[0]).fill(FULL));
  let refused = 0;
  for (let a = 0; a < count; a++) {
    const [node, mask] = run[a];
    if (node < 0) { refused++; continue; }
    const s = replay.shapes[replay.arrivals[a]];
    for (let g = 0; g < free[node].length; g++) if (mask >> g & 1) free[node][g] -= s[2] === 1 ? s[3] : FULL;
  }
  return { free, refused };
}

const walls = {};
for (const name of Object.keys(replay.runs)) {
  const box = make("div", "wall");
  const h = make("h3", "", name);
  h.append(make("small", "", ""));
  const canvas = make("canvas");
  canvas.width = WIDTH * CELL; canvas.height = rows * CELL;
  canvas.setAttribute("role", "img");
  const meta = make("div", "meta");
  for (const label of ["GPUs in use", "in slivers", "tasks refused"]) { const d = make("div"); d.append(make("b", "", "–"), label); meta.append(d); }
  box.append(h, canvas, meta);
  $("walls").append(box);
  walls[name] = { canvas, meta, small: h.querySelector("small") };
}
const legend = make("p", "legend");
for (const [c, t] of [["#4a4135", "in use"], ["#e0912f", "a sliver left on a shared card"], ["#d9c49a", "a whole free card"]]) { const s = make("span"); const i = make("i"); i.style.background = c; s.append(i, t); legend.append(s); }
$("walls").after(legend);

// How many arrivals make up a given share of the cluster's GPUs.
const reach = [0];
{ let demand = 0, a = 0;
  for (let p = 1; p <= 130; p++) {
    while (a < replay.arrivals.length) {
      const s = replay.shapes[replay.arrivals[a]], d = s[2] === 1 ? s[3] : s[2] * FULL;
      if (demand + d > p / 100 * replay.capacity) break;
      demand += d; a++;
    }
    reach.push(a);
  } }

// A shared card shades from the colour of use to amber as more of it is left over.
function shade(f) {
  const t = f / FULL, a = [0x4a, 0x41, 0x35], b = [0xf0, 0x9a, 0x2c];
  return "rgb(" + a.map((v, i) => Math.round(v + (b[i] - v) * Math.min(1, 0.35 + t))).join(",") + ")";
}
function draw(p) {
  const count = reach[p];
  $("arrived").textContent = p + "%";
  for (const [name, run] of Object.entries(replay.runs)) {
    const { free, refused } = stateAt(run, count);
    const w = walls[name], ctx = w.canvas.getContext("2d");
    ctx.fillStyle = "#1e1a14"; ctx.fillRect(0, 0, w.canvas.width, w.canvas.height);
    let used = 0, sliver = 0;
    for (const [i, [cx, cy]] of where) {
      free[i].forEach((f, g) => {
        used += FULL - f;
        if (f > 0 && f < FULL) sliver += f;
        ctx.fillStyle = f === FULL ? "#d9c49a" : f === 0 ? "#4a4135" : shade(f);
        ctx.fillRect((cx + g) * CELL, cy * CELL, CELL - 1, CELL - 1);
      });
    }
    const b = w.meta.querySelectorAll("b");
    b[0].textContent = pct(used / replay.capacity); b[1].textContent = pct(sliver / replay.capacity); b[2].textContent = refused.toLocaleString("en");
    w.small.textContent = count.toLocaleString("en") + " tasks";
    w.canvas.setAttribute("aria-label", `${name}: ${pct(used / replay.capacity)} of GPUs in use, ${pct(sliver / replay.capacity)} in slivers, ${refused} tasks refused after ${p}% of capacity was sent in.`);
  }
}
const slider = $("at");
slider.addEventListener("input", () => draw(Number(slider.value)));
let timer = 0;
$("play").addEventListener("click", () => {
  if (timer) { clearInterval(timer); timer = 0; $("play").textContent = "Play"; return; }
  if (Number(slider.value) >= 130) slider.value = 0;
  $("play").textContent = "Pause";
  timer = setInterval(() => {
    slider.value = Number(slider.value) + 1; draw(Number(slider.value));
    if (Number(slider.value) >= 130) { clearInterval(timer); timer = 0; $("play").textContent = "Play"; }
  }, 60);
});
slider.value = 100; draw(100);

// Ten seeds, five mixes.
const MAIN = ["Random", "Best fit", "Dot product", "GPU packing", "Clustering", "FGD"];
function chart(mix) {
  const block = results.mixes[mix], el = $("curve");
  const w = 900, h = 360, pad = { l: 50, r: 120, t: 14, b: 44 }, lo = 0.5, hi = 1.3, top = 0.5;
  el.setAttribute("viewBox", `0 0 ${w} ${h}`); el.replaceChildren();
  const X = (p) => pad.l + (w - pad.l - pad.r) * (p - lo) / (hi - lo), Y = (v) => h - pad.b - (h - pad.t - pad.b) * v / top;
  for (const v of [0, 0.1, 0.2, 0.3, 0.4, 0.5]) {
    el.append(svg("line", { class: "grid", x1: pad.l, x2: w - pad.r, y1: Y(v), y2: Y(v) }));
    el.append(svg("text", { x: pad.l - 8, y: Y(v) + 4, "text-anchor": "end" }, pct(v, 0)));
  }
  for (const p of [0.5, 0.7, 0.9, 1.1, 1.3]) el.append(svg("text", { x: X(p), y: h - pad.b + 18, "text-anchor": "middle" }, pct(p, 0)));
  el.append(svg("text", { x: (pad.l + w - pad.r) / 2, y: h - 6, "text-anchor": "middle" }, "work sent in, as a share of the cluster's GPUs"));
  el.append(svg("text", { x: pad.l, y: pad.t - 2 }, ""));
  el.append(svg("path", { class: "ideal", d: `M${X(lo)} ${Y(0.5)} L${X(1)} ${Y(0)} L${X(hi)} ${Y(0)}` }));
  const pts = results.points, ends = [];
  for (const name of MAIN) {
    const c = block.policies[name].curve;
    const d = "M" + pts.map((p, i) => [p, c[i]]).filter(([p]) => p >= lo - 1e-9).map(([p, v]) => `${X(p).toFixed(1)} ${Y(Math.min(v, top)).toFixed(1)}`).join(" L");
    el.append(svg("path", { class: "line", d, stroke: COLORS[name], "stroke-width": name === "FGD" ? 3.5 : 2 }));
    ends.push([name, Y(c.at(-1))]);
  }
  ends.sort((a, b) => a[1] - b[1]);
  for (let i = 1; i < ends.length; i++) ends[i][1] = Math.max(ends[i][1], ends[i - 1][1] + 15);
  for (const [name, yy] of ends) el.append(svg("text", { class: "label", x: X(hi) + 8, y: yy + 4, fill: COLORS[name] }, name));
  el.setAttribute("aria-label", `${mix} mix: GPUs left idle as work arrives. At 100%, ` + MAIN.map((n) => `${n} ${pct(block.policies[n].unallocated_at_100[0])}`).join(", "));
  const rowsHtml = Object.entries(block.policies);
  const best = Math.min(...MAIN.map((n) => block.policies[n].unallocated_at_100[0]));
  const table = $("table");
  table.replaceChildren();
  const head = make("tr");
  for (const t of ["Scheduler", "Idle at 100%", "95% range", "Idle at 120%", "First task refused at"]) head.append(make("th", "", t));
  table.append(head);
  for (const [name, v] of rowsHtml) {
    const tr = make("tr", v.unallocated_at_100[0] === best ? "best" : "");
    tr.append(make("td", "", name), make("td", "", pct(v.unallocated_at_100[0])), make("td", "", pct(v.unallocated_at_100[1]) + " – " + pct(v.unallocated_at_100[2])),
      make("td", "", pct(v.unallocated_at_120[0])), make("td", "", pct(v.first_refusal_at[0], 0)));
    table.append(tr);
  }
}
const tabs = Object.keys(results.mixes).map((mix) => {
  const b = make("button", "", mix); b.type = "button";
  b.addEventListener("click", () => { for (const t of tabs) t.setAttribute("aria-pressed", String(t === b)); chart(mix); });
  return b;
});
$("tabs").replaceChildren(...tabs);
tabs[0].click();

const d = results.mixes.default.policies, g = results.mixes["GPU model constraints"].policies;
$("h-bf").textContent = pct(d["Best fit"].unallocated_at_100[0]);
$("h-fgd").textContent = pct(d.FGD.unallocated_at_100[0]);
$("h-runs").textContent = (Object.values(results.mixes).reduce((s, m) => s + Object.keys(m.policies).length, 0) * results.seeds).toLocaleString("en");
$("finding").textContent = `FGD weighs every placement against the mix of tasks it expects next. On most mixes it barely matters whether that expectation is right. With GPU model constraints it is everything: told to expect the default mix, FGD leaves ${pct(g["FGD, expects the default mix"].unallocated_at_100[0])} of GPUs idle at full load, no better than best fit at ${pct(g["Best fit"].unallocated_at_100[0])}. Given the true mix it leaves ${pct(g.FGD.unallocated_at_100[0])}, and estimating the mix from only the first 500 arrivals gets ${pct(g["FGD, learns the mix from the first 500 tasks"].unallocated_at_100[0])}. A scheduler can learn what it needs within minutes of starting.`;
const lw = results.learning_window;
if (lw) $("finding").textContent += ` Even ${Object.keys(lw)[0]} arrivals are almost enough (${pct(lw[Object.keys(lw)[0]][0])}, with a wider spread between seeds): FGD needs to know that constrained tasks exist more than how many there are.`;
