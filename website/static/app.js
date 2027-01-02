"use strict";
/* ---------- names, colours, small helpers ---------- */
const METHOD = {
  qea: "QIEA", qiea: "QIEA", random: "Random Search", tpe: "TPE (Bayesian)", grid: "Grid Search",
  qea_halving: "QIEA with halving", random_halving: "Random with halving",
  qea_adaptive: "QIEA, adaptive turn", qea_own: "QIEA, own best" };
// Colours are set in style.css, once for the light theme and once for the dark one.
const COLOUR = Object.fromEntries(Object.keys(METHOD).map(m => [m, `var(--${m === "qiea" ? "qea" : m}-line)`]));
const SOFT = m => `var(--${m === "qiea" ? "qea" : m}, var(--accent-soft))`;
// In plain words: short name, what the data is, what the model has to do.
const ABOUT = {
  "mnist-mlp": ["Digits (MLP)", "Pictures of handwritten digits. The model says which digit it sees."],
  "mnist-cnn": ["Handwritten digits", "Pictures of handwritten digits. The model says which digit it sees."],
  "fashion-cnn": ["Clothes", "Small photos of clothes. The model says which item it sees."],
  "cifar10-cnn": ["Animals and vehicles", "Small colour photos of ten things, such as cats, ships and trucks."],
  "unsw-mlp": ["Network attacks", "Records of network traffic. The model says if each one is normal or an attack."],
  "unsw-lstm": ["Network attacks (LSTM)", "Records of network traffic. The model says if each one is normal or an attack."],
  "mri-cnn": ["Brain scans", "MRI scans in four classes. A benchmark for the search, not a medical tool."],
  "mri-resnet": ["Brain scans (ResNet)", "MRI scans in four classes. A benchmark for the search, not a medical tool."],
  "conceptnet-kg": ["Everyday facts", "Facts such as “a knife is used for cutting”. The model fills in the missing word."],
  "custom-csv": ["Your own data", "The CSV file you uploaded."] };
// What each method does, in one sentence.
const EXPLAIN = {
  qea: "Our method. It starts with open guesses, then leans towards the settings that worked best.",
  random: "Picks settings purely by chance. This is the simple standard to beat.",
  tpe: "Learns from earlier tries to predict which settings look promising.",
  grid: "Tries evenly spaced settings from a fixed list, with no learning.",
  qea_halving: "QIEA, but only the better half of the tries gets longer training.",
  random_halving: "Random Search, but only the better half of the tries gets longer training.",
  qea_adaptive: "QIEA that takes big steps at first and smaller steps later.",
  qea_own: "QIEA where each searcher follows its own best result." };
// What each setting controls inside the model.
const SETTING = {
  learning_rate: "How big a step the model takes each time it learns", batch_size: "How many examples it studies at once",
  optimizer: "The rule it uses to correct its mistakes", dropout: "How much it forgets on purpose, to avoid memorizing",
  weight_decay: "How strongly it is kept simple", depth: "How many layers the model has", width: "How wide each layer is",
  kernel: "How many neighbouring values it looks at together", layers: "How many memory layers it has",
  hidden: "How much it can remember", activation: "How each unit decides to react",
  trained_part: "Which part of the ready-made model is trained", flip: "Whether mirrored pictures are used too",
  model: "The type of knowledge-graph model", dim: "How many numbers describe each word",
  negatives: "How many wrong facts it compares with each true fact", regularization: "How strongly it is kept simple",
  loss: "How its mistakes are measured" };
// Words used on the pages. The same text is shown by the question marks and in the Guide.
const GLOSSARY = {
  "Settings": "Choices made before training, such as how fast the model learns. Experts call them hyperparameters.",
  "Search": "Trying many combinations of settings to find a good one.",
  "Combination": "One full set of settings. One model is trained for each combination.",
  "Practice score": "The score on practice questions, used to pick the best combination. Experts call it the validation score.",
  "Final score": "The score on new questions the model has never seen. This is the fair one to report. Experts call it the test score.",
  "Repeat": "The same search done again with different luck. Repeats show if a result is reliable. Experts call the number a seed.",
  "Round": "QIEA tries a few combinations, learns from them, then starts the next round. Experts call it a generation.",
  "Epoch": "One full pass through the training data. More epochs mean longer training.",
  "Loss": "How wrong the model is. Lower is better.",
  "Accuracy": "How many answers out of 100 are right.",
  "Macro-F1": "A score that treats every class equally, so a rare class counts as much as a common one. 100% is perfect.",
  "MRR": "How close to the top the right answer is ranked. 1 is perfect." };
const MEANING = {
  accuracy: "The score is how many answers out of 100 are right, on data the model has never seen.",
  "macro-F1": "The score treats every class equally, so a rare class counts as much as a common one. 100% is perfect.",
  MRR: "The score shows how close to the top the right answer is ranked. 1 is perfect. These scores are small, so the bars are zoomed in." };
const WORKLOAD = {
  "mnist-mlp": "MNIST, MLP", "mnist-cnn": "MNIST, CNN", "fashion-cnn": "Fashion-MNIST, CNN",
  "cifar10-cnn": "CIFAR-10, CNN", "unsw-mlp": "UNSW-NB15, MLP", "unsw-lstm": "UNSW-NB15, 1D-CNN + LSTM",
  "mri-cnn": "Brain tumor MRI, CNN", "mri-resnet": "Brain tumor MRI, ResNet-18",
  "conceptnet-kg": "ConceptNet, knowledge graph", "custom-csv": "Your own CSV, MLP" };
const DATASET = {
  unsw: ["UNSW-NB15 network attacks", "MLP, normal or attack"],
  mri: ["Brain tumor MRI", "Small CNN, four classes. A benchmark, not a diagnostic tool"] };
const page = document.getElementById("page"), tip = document.getElementById("tip");
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const sd = a => a.length < 2 ? 0 : Math.sqrt(a.reduce((s, x) => s + (x - mean(a)) ** 2, 0) / (a.length - 1));
const pct = x => (100 * x).toFixed(1) + "%";
const score = (x, metric) => x == null ? "Not tested" : metric === "MRR" ? x.toFixed(3) : pct(x);
const time = s => s < 90 ? Math.round(s) + " s" : (s / 60).toFixed(1) + " min";
const words = s => (s = s.replaceAll("_", " "), s[0].toUpperCase() + s.slice(1));
const value = v => typeof v === "number" && !Number.isInteger(v) ? String(+v.toPrecision(3)) : String(v);

// h("p", {class: "x"}, "text", child): text is always inserted as text, never as HTML.
function make(ns, tag, attrs, kids) {
  const e = ns ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat(Infinity).filter(k => k != null));
  return e;
}
const h = (tag, attrs, ...kids) => make(false, tag, attrs, kids);
const s = (tag, attrs, ...kids) => make(true, tag, attrs, kids);
const hover = text => ({
  onpointermove: e => {
    tip.textContent = text; tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = e.clientY + 14 + "px";
  },
  onpointerleave: () => { tip.hidden = true; } });
function info(word, text = GLOSSARY[word]) {
  const show = e => {
    const box = e.currentTarget.getBoundingClientRect();
    tip.textContent = text; tip.hidden = false;
    tip.style.left = Math.max(8, Math.min(box.left, innerWidth - tip.offsetWidth - 8)) + "px";
    tip.style.top = (box.bottom + 8 + tip.offsetHeight > innerHeight ? box.top - tip.offsetHeight - 8 : box.bottom + 8) + "px";
  }, hide = () => { tip.hidden = true; };
  return h("button", { class: "info", type: "button", "aria-label": `${word}: ${text}`,
    onclick: show, onpointerenter: show, onfocus: show, onpointerleave: hide, onblur: hide }, "?");
}
async function get(url, options) {
  const r = await fetch(url, options);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || "The server could not answer. Is server.py still running?");
  return body;
}
function table(heads, rows, marked) {
  return h("div", { class: "scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, heads.map(([t, num]) => h("th", { class: num ? "num" : null, scope: "col" }, t)))),
    h("tbody", {}, rows.map((r, i) => h("tr", { class: marked && marked(i) ? "mark" : null },
      r.map((c, j) => h("td", { class: heads[j][1] ? "num" : null }, c)))))));
}
function ticks(lo, hi, n = 5) {
  const raw = (hi - lo) / n || 0.01, p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map(k => k * p).find(k => k >= raw), out = [];
  for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(10));
  return out;
}

/* ---------- QIEA replay: rebuild the angles from the saved trials ---------- */
// Newer runs save their angles. Older ones are rebuilt with the constants in qubittune/qea.py.
const DELTA = 0.05 * Math.PI, LOW = 0.1 * Math.PI, HIGH = 0.4 * Math.PI;
function replay(run) {
  let theta = run.trials[0].bits.map(() => Math.PI / 4), best = null;
  const steps = [{ theta, best: null }];
  const last = Math.max(...run.trials.map(t => t.generation));
  for (let g = 1; g <= last; g++) {
    let group = run.trials.filter(t => t.generation === g);
    const longest = Math.max(...group.map(t => t.epochs));     // staged: only the long runs count
    group = group.filter(t => t.epochs === longest);
    const top = group.reduce((a, b) => b.validation_accuracy > a.validation_accuracy ? b : a);
    if (!best || top.validation_accuracy > best.validation_accuracy) best = top;
    theta = run.angles ? run.angles[g][0].map((_, i) => mean(run.angles[g].map(person => person[i])))
      : theta.map((a, i) => Math.min(HIGH, Math.max(LOW, a + (best.bits[i] ? DELTA : -DELTA))));
    steps.push({ theta, best });
  }
  return steps;
}
function dial(angle, bit) {
  const R = 38, x = 4 + R * Math.cos(angle), y = 44 - R * Math.sin(angle);
  const p = Math.sin(angle) ** 2;
  return s("svg", { class: "dial", width: 48, height: 64, viewBox: "0 0 48 64", role: "img",
    "aria-label": `Bit ${bit}: ${Math.round(100 * p)}% chance of 1`,
    ...hover(`Bit ${bit}: angle ${Math.round(angle * 180 / Math.PI)}°, ${Math.round(100 * p)}% chance of 1`) },
    s("path", { d: `M4 44V6A${R} ${R} 0 0 1 42 44Z`, fill: "var(--paper)", stroke: "var(--edge)" }),
    s("path", { d: `M4 44L42 44A${R} ${R} 0 0 0 ${x} ${y}Z`, fill: "var(--qea)" }),
    s("line", { x1: 4, y1: 44, x2: x, y2: y, stroke: "var(--qea-line)", "stroke-width": 3, "stroke-linecap": "round" }),
    s("text", { x: 23, y: 60, "text-anchor": "middle", style: "font-size:12px" }, Math.round(100 * p) + "%"));
}
function dialPanel(run, space) {
  const steps = replay(run), dials = h("div", { class: "dials" }), note = h("p", { "aria-live": "polite" });
  const range = h("input", { type: "range", min: 0, max: steps.length - 1, value: steps.length - 1, "aria-label": "Round" });
  let timer = null;
  const play = h("button", { class: "plain", type: "button", onclick: () => {
    clearInterval(timer); range.value = 0; draw();
    timer = setInterval(() => {
      if (!dials.isConnected || +range.value >= steps.length - 1) return clearInterval(timer);
      range.value = +range.value + 1; draw();
    }, 900); } }, "Play from the start");
  function draw() {
    const g = +range.value, { theta, best } = steps[g];
    let i = 0;
    dials.replaceChildren(...space.map(p => h("div", { class: "dial-group" },
      h("div", { class: "dial-name" }, words(p.name)),
      h("div", { class: "dial-row" }, Array.from({ length: p.bits }, () => dial(theta[i], ++i))),
      h("div", { class: "dial-value" }, best ? "Best: " + value(best.config[p.name]) : "Not known yet"))));
    note.textContent = g === 0 ? "Before the search: every dial is in the middle, because nothing is known yet."
      : `Round ${g} of ${steps.length - 1}: best practice score so far ${score(best.validation_accuracy, run.metric)}.`;
  }
  range.addEventListener("input", () => { clearInterval(timer); draw(); });
  draw();
  return h("div", {}, h("div", { class: "controls" }, play, range), note, dials);
}

/* ---------- charts ---------- */
function dotChart(methods, key, label) {
  const W = 520, L = 128, R = 62, row = 40, H = methods.length * row + 52;
  const all = methods.flatMap(m => [...m[key], mean(m[key]) - sd(m[key]), mean(m[key]) + sd(m[key])]), pad = (Math.max(...all) - Math.min(...all)) * 0.05 || 0.01;
  const lo = Math.min(...all) - pad, hi = Math.max(...all) + pad;
  const X = v => L + (v - lo) / (hi - lo) * (W - L - R);
  return s("svg", { viewBox: `0 0 ${W} ${H}`, width: W, role: "img", "aria-label": label },
    ticks(lo, hi, 4).map(t => [
      s("line", { x1: X(t), x2: X(t), y1: 4, y2: H - 46, stroke: "var(--line)" }),
      s("text", { x: X(t), y: H - 28, "text-anchor": "middle" }, pct(t))]),
    s("text", { x: L, y: H - 7 }, label),
    methods.map((m, i) => {
      const y = 22 + i * row, a = mean(m[key]), d = sd(m[key]), c = COLOUR[m.method];
      return s("g", {},
        s("text", { x: 0, y: y + 5, class: "strong" }, METHOD[m.method] || m.method),
        m[key].map((v, k) => s("circle", { cx: X(v), cy: y, r: 5, fill: c, "fill-opacity": 0.25, ...hover(`Run ${k + 1}: ${pct(v)}`) })),
        s("line", { x1: X(a - d), x2: X(a + d), y1: y, y2: y, stroke: c, "stroke-width": 2 }),
        s("circle", { cx: X(a), cy: y, r: 7, fill: c, stroke: "var(--paper)", "stroke-width": 2, ...hover(`Mean ${pct(a)}, spread ± ${pct(d)}`) }),
        s("text", { x: W - 48, y: y + 5, class: "strong" }, pct(a)));
    }));
}
// series: [{name, colour, points: [[x, y], ...]}]
function lineChart(series, format, xLabel, yLabel, limit = Infinity) {
  const W = 760, H = 320, L = 58, B = 46, T = 12, R = 16;
  const all = series.flatMap(l => l.points.map(p => p[1])), xs = series.flatMap(l => l.points.map(p => p[0]));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let lo = Math.min(...all), hi = Math.max(...all);
  const pad = (hi - lo) * 0.08 || 0.02; lo = Math.max(0, lo - pad); hi = Math.min(limit, hi + pad);
  const X = v => L + (x1 === x0 ? 0 : (v - x0) / (x1 - x0)) * (W - L - R), Y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  return h("div", {},
    h("div", { class: "legend" }, series.map(l => h("span", {}, h("i", { style: `background:${l.colour}` }), l.name))),
    s("svg", { viewBox: `0 0 ${W} ${H}`, width: W, role: "img", "aria-label": yLabel },
      ticks(lo, hi).map(t => [s("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), stroke: "var(--line)" }),
        s("text", { x: L - 8, y: Y(t) + 4, "text-anchor": "end" }, format(t))]),
      ticks(x0, x1, 10).filter(Number.isInteger).map(t => s("text", { x: X(t), y: H - 26, "text-anchor": "middle" }, t)),
      s("text", { x: L, y: H - 6 }, xLabel),
      series.map(l => [
        s("polyline", { points: l.points.map(([a, v]) => `${X(a)},${Y(v)}`).join(" "), fill: "none", stroke: l.colour, "stroke-width": 2, "stroke-linejoin": "round" }),
        l.points.map(([a, v]) => s("circle", { cx: X(a), cy: Y(v), r: 9, fill: l.colour, "fill-opacity": 0, ...hover(`${l.name}, ${a}: ${format(v)}`) })),
        s("circle", { cx: X(l.points.at(-1)[0]), cy: Y(l.points.at(-1)[1]), r: 4, fill: l.colour })])));
}
// Best score against epochs spent. With halving, only the longest runs count, as in search.py.
function progress(trials) {
  const longest = Math.max(...trials.map(t => t.epochs)), out = [];
  let spent = 0, best = -Infinity;
  for (const t of trials) {
    spent += t.epochs;
    if (t.epochs === longest) out.push([spent, best = Math.max(best, t.validation_accuracy)]);
  }
  return out;
}
const scoreChart = (series, metric) => lineChart(series, v => score(v, metric), "Training passes used (epochs)", "Best practice score so far", 1);
function lossChart(history) {
  const line = (key, name, colour) => ({ name, colour, points: history.filter(r => r[key] != null).map(r => [r.epoch, r[key]]) });
  return lineChart([line("train_loss", "Training loss", "var(--qea-line)"), line("val_loss", "Validation loss", "var(--random-line)")].filter(l => l.points.length),
    v => v.toFixed(3), "Epoch", "Loss for each epoch");
}
function confusion(matrix, classes) {
  const cell = (v, total, right) => h("td", { class: "num", style: `background:rgba(${right ? "var(--good-rgb)" : "var(--bad-rgb)"},${(0.55 * v / Math.max(1, total)).toFixed(3)})` }, v);
  return h("div", { class: "scroll" }, h("table", { class: "matrix" },
    h("thead", {}, h("tr", {}, h("th", {}, "True answer"), classes.map(c => h("th", { class: "num", scope: "col" }, c)))),
    h("tbody", {}, matrix.map((row, i) => h("tr", {}, h("th", { scope: "row" }, classes[i]), row.map((v, j) => cell(v, row.reduce((a, b) => a + b), i === j)))))));
}

/* ---------- pages ---------- */
// A row of buttons that switches what is shown below it.
function picker(label, options, chosen, show) {
  const buttons = options.map(([key, text]) => h("button", { type: "button", "aria-pressed": String(key === chosen), onclick: () => {
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(options[i][0] === key))); show(key);
  } }, text));
  return h("div", { class: "pick", role: "group", "aria-label": label }, buttons);
}
// For each workload: the tested searches with equal settings that cover the most methods.
function tested(runs, base) {
  const groups = {}, chosen = {};
  for (const r of runs) if (r.test != null)
    (groups[r.workload + JSON.stringify(r.settings)] ??= []).push(r);
  const size = rs => 1000 * new Set(rs.map(r => r.method)).size + rs.length;
  for (const rs of Object.values(groups)) {
    const w = rs[0].workload;
    if (!chosen[w] || size(rs) > size(chosen[w].rs)) chosen[w] = { rs, metric: rs[0].metric, scores: {} };
  }
  for (const c of Object.values(chosen)) for (const r of c.rs) (c.scores[r.method] ??= []).push(r.test);
  if (base.mri && !chosen["mri-cnn"])
    chosen["mri-cnn"] = { rs: [], metric: "macro-F1", scores: Object.fromEntries(base.mri.methods.map(m => [m.method, m.test_f1])) };
  return chosen;
}
function ranking({ scores }) {
  return Object.entries(scores).map(([m, v]) => ({ m, v, a: mean(v) })).sort((x, y) => y.a - x.a);
}
function bars(d) {
  const list = ranking(d), full = d.metric === "MRR" ? list[0].a * 1.1 : 1;
  return h("div", { class: "bars" }, list.map(({ m, v, a }) => [
    h("div", { class: "name" }, METHOD[m], h("small", {}, EXPLAIN[m === "qiea" ? "qea" : m])),
    h("div", { class: "track", ...hover(`${METHOD[m]}, each repeat: ${v.map(x => score(x, d.metric)).join(", ")}`) },
      h("div", { class: "fill", style: `width:${100 * a / full}%;background:${SOFT(m)};border-color:${COLOUR[m]}` })),
    h("div", { class: "amount" }, score(a, d.metric))]));
}
// Names a winner only when the lead is larger than the change between repeats.
function verdict(d) {
  const list = ranking(d), [one, two] = list, repeats = Math.min(...list.map(x => x.v.length));
  if (!two) return ["Only one method so far", "Run another method to compare it."];
  if (repeats < 2) return ["Not enough repeats", "Each method ran only once, so luck could explain the difference."];
  const lead = one.a - two.a, spread = Math.max(...list.map(x => sd(x.v)));
  const points = x => d.metric === "MRR" ? x.toFixed(3) : (100 * x).toFixed(1) + " points";
  if (lead > spread) return [`${METHOD[one.m]} did best`, `It leads by ${points(lead)}. That is more than a score changes when a search is repeated (${points(spread)}).`];
  return ["No clear winner", (Number(points(lead).split(" ")[0]) === 0 ? `${METHOD[one.m]} and ${METHOD[two.m]} scored the same. ` : `${METHOD[one.m]} is ahead by only ${points(lead)}. `) +
    `Repeating the same search can change a score by about ${points(spread)}, so this could be luck.`];
}
async function results() {
  const [runs, base] = await Promise.all([get("/api/runs"), get("/api/baselines")]);
  const data = tested(runs, base), names = Object.keys(ABOUT).filter(w => data[w]);
  const methods = [...new Set(names.flatMap(w => Object.keys(data[w].scores)))].map(m => m === "qiea" ? "qea" : m);
  const order = Object.keys(EXPLAIN).filter(m => methods.includes(m));
  const out = [h("h1", {}, "Overview"),
    h("p", {}, "An AI model needs good settings before it can learn well. This dashboard shows which method is best at finding them. ", h("a", { href: "#/method" }, "New here? Read the guide"))];
  if (!names.length) return [...out, h("section", {}, h("h2", {}, "No results yet"), h("p", {}, "Run your first search to fill this page."), h("a", { class: "button", href: "#/search" }, "Run a search"))];
  const stat = (tint, n, name, text) => h("div", { class: "stat " + tint }, h("b", {}, n), h("span", {}, name), h("small", {}, text));
  out.push(h("div", { class: "stats" },
    stat("t1", names.length, "Datasets", "Different things to learn"),
    stat("t2", order.length, "Methods", "Ways to find settings"),
    stat("t3", runs.length, "Saved searches", "Each one is a full test"),
    stat("t4", runs.reduce((n, r) => n + r.trials, 0).toLocaleString("en"), "Models trained", "One for each combination")));

  const left = h("section"), right = h("section"), line = h("section"), best = h("section");
  let shown;
  const show = async w => {
    shown = w;
    const d = data[w], n = Math.min(...Object.values(d.scores).map(v => v.length)), [title, text] = verdict(d);
    left.replaceChildren(h("h2", {}, `Final scores: ${ABOUT[w][0]}`, info("Final score")), h("p", { class: "quiet" }, ABOUT[w][1] + " A longer bar is better."), bars(d),
      h("p", { class: "quiet", style: "margin-top:1rem" }, MEANING[d.metric] + (n > 1 ? ` Each bar is the average of ${n}${Object.values(d.scores).every(v => v.length === n) ? "" : " or more"} repeats.` : "")));
    right.replaceChildren(h("h2", {}, "What this means"), h("div", { class: "verdict" }, h("strong", {}, title), text));
    line.replaceChildren(h("h2", {}, "How each search improved")); best.replaceChildren(h("h2", {}, "Best settings found"));
    if (!d.rs.length) {
      const note = "These results come from the earlier study, which saved only the final scores.";
      line.append(h("p", { class: "quiet" }, note)); best.append(h("p", { class: "quiet" }, note));
      return;
    }
    const seed = Math.min(...d.rs.map(r => r.seed)), champion = d.rs.reduce((a, b) => b.validation > a.validation ? b : a);
    const [top, ...full] = await Promise.all([champion, ...d.rs.filter(r => r.seed === seed)].map(r => get("/api/runs/" + r.id)));
    if (shown !== w) return;                            // another dataset was picked meanwhile
    line.replaceChildren(h("h2", {}, "How each search improved", info("Practice score")),
      h("p", { class: "quiet" }, `A line goes up when the search finds better settings. Lines that rise early found them faster. This is repeat ${seed}.`),
      scoreChart(full.map(f => ({ name: METHOD[f.run.method], colour: COLOUR[f.run.method], points: progress(f.run.trials) })), d.metric));
    best.replaceChildren(h("h2", {}, "Best settings found", info("Settings")),
      h("p", { class: "quiet" }, `Found by ${METHOD[champion.method]}, with the highest practice score: ${score(champion.validation, d.metric)}.`),
      table([["Setting"], ["Value", 1]], top.space.map(s => [[words(s.name), h("small", {}, SETTING[s.name] || "")], h("b", {}, value(top.run.best_trial.config[s.name]))])),
      h("p", {}, h("a", { href: "#/runs/" + champion.id }, "Open this search")));
  };
  out.push(h("p", { class: "ask" }, "Choose a dataset to see its results"),
    picker("Dataset", names.map(w => [w, ABOUT[w][0]]), names[0], show),
    h("div", { class: "split" }, h("div", {}, left, line), h("div", {}, right, best)));
  await show(names[0]);

  out.push(h("section", {}, h("h2", {}, "All datasets side by side"),
    h("p", { class: "quiet" }, "Average final score of every method. The highest in each row is highlighted, even when the lead is too small to matter."),
    table([["Dataset"], ...order.map(m => [METHOD[m], 1]), ["Result"]], names.map(w => {
      const d = data[w], a = order.map(m => d.scores[m] || d.scores[m === "qea" ? "qiea" : m]).map(v => v ? mean(v) : null), high = Math.max(...a.filter(x => x != null));
      return [ABOUT[w][0], ...a.map(x => x == null ? "Not run" : x === high ? h("span", { class: "top" }, score(x, d.metric)) : score(x, d.metric)), verdict(d)[0]];
    })),
    h("details", {}, h("summary", {}, "Detailed numbers for the report"), comparison(runs)),
    Object.keys(base).length ? h("details", {}, h("summary", {}, "Earlier study: network attacks and brain scans"), Object.entries(base).map(([k, d]) => earlier(k, d))) : null));
  return out;
}
function earlier(key, d) {
  return h("div", { style: "margin-top:1.5rem" }, h("h3", {}, DATASET[key][0]),
    h("p", { class: "quiet" }, `${DATASET[key][1]}. ${d.seeds} repeat runs, 12 configurations per method.`),
    h("div", { class: "two" }, h("div", {}, dotChart(d.methods, "test_f1", "Test macro-F1. Pale dots: each run. Line: mean ± SD")),
      h("div", {}, dotChart(d.methods, "val_f1", "Validation macro-F1, used to choose the settings"))),
    table([["Method"], ["Test F1", 1], ["Test accuracy", 1], ["Validation F1", 1], ["Search time", 1]],
      d.methods.map(m => [METHOD[m.method] || m.method, ...["test_f1", "test_accuracy", "val_f1"].map(k =>
        `${pct(mean(m[k]))} ± ${(100 * sd(m[k])).toFixed(1)}`), time(mean(m.seconds))])));
}
function comparison(runs) {
  if (!runs.length) return h("p", {}, "No saved searches yet. ", h("a", { href: "#/search" }, "Run a search"), " to fill this in.");
  const groups = {};
  for (const r of runs) {
    const t = r.settings, set = `${t.population} × ${t.generations}, ${t.epochs} epoch${t.epochs > 1 ? "s" : ""}` +
      (r.workload === "conceptnet-kg" ? "" : `, ${t.train_samples} rows`);
    (groups[[r.workload, set, t.val_samples, t.final_epochs, r.method].join("|")] ??= { set, rs: [] }).rs.push(r);
  }
  const all = (rs, k) => rs.map(r => r[k]).filter(v => v != null);
  const cell = (v, metric) => !v.length ? "Not tested" : score(mean(v), metric) + (v.length > 1 ? " ± " + (metric === "MRR" ? sd(v).toFixed(3) : (100 * sd(v)).toFixed(1)) : "");
  return h("div", {}, h("p", { class: "quiet" }, "Only searches with the same settings are averaged. Compare methods inside one workload, not across workloads."),
    table([["Workload"], ["Settings"], ["Method"], ["Runs", 1], ["Validation", 1], ["Test", 1], ["Time", 1]],
      Object.values(groups).map(({ set, rs }) => [WORKLOAD[rs[0].workload], set, METHOD[rs[0].method], rs.length,
        cell(all(rs, "validation"), rs[0].metric), cell(all(rs, "test"), rs[0].metric), time(mean(all(rs, "seconds")))])));
}
async function savedRuns(id) {
  const runs = await get("/api/runs");
  if (!runs.length) return [h("h1", {}, "Saved runs"), h("section", {}, comparison(runs))];
  if (!id) {
    const box = h("div"), kinds = [...new Set(runs.map(r => r.workload))];
    const show = w => box.replaceChildren(table([["Dataset"], ["Method"], [["Repeat", info("Repeat")], 1], [["Final score", info("Final score")], 1], ["Time", 1]],
      runs.filter(r => w === "all" || r.workload === w).map(r => [h("a", { href: "#/runs/" + r.id }, ABOUT[r.workload][0]), METHOD[r.method], r.seed,
        score(r.test, r.metric), time(r.seconds)])));
    show("all");
    return [h("h1", {}, "Saved runs"), h("p", {}, "Every finished search is kept here. Click a name to see its charts, its mistakes and the trained model."),
      h("p", { class: "ask" }, "Show only one dataset"),
      picker("Show", [["all", "All"], ...kinds.map(w => [w, ABOUT[w][0]])], "all", show), h("section", {}, box)];
  }
  const { run, space, files } = await get("/api/runs/" + id), m = run.metric || "accuracy", me = runs.find(r => r.id === id);
  const peers = runs.filter(r => r.workload === run.workload && r.seed === run.seed && JSON.stringify(r.settings) === JSON.stringify(me.settings));
  const full = await Promise.all(peers.map(p => get("/api/runs/" + p.id)));
  const lines = full.map(f => ({ name: METHOD[f.run.method], colour: COLOUR[f.run.method], points: progress(f.run.trials) }));
  return [h("p", {}, h("a", { href: "#/runs" }, "All saved runs")),
    h("h1", {}, `${METHOD[run.method]} on ${ABOUT[run.workload][0].toLowerCase()}`),
    h("p", {}, `It tried ${run.evaluations} combinations of settings, and number ${run.best_trial.evaluation} was the best. ` + (me.test == null ? "The winner has not had its final test." : `On the final test the winner scored ${score(me.test, m)} (${m}).`)),
    h("p", { class: "quiet" }, `Practice score (validation): ${score(run.best_trial.validation_accuracy, m)}. Repeat number (seed): ${run.seed}.`),
    h("section", {}, h("h2", {}, "How the search improved", info("Practice score")),
      peers.length > 1 ? h("p", { class: "quiet" }, "A line goes up when better settings are found. The other methods are from the same repeat.") : null,
      scoreChart(lines, m)),
    run.method.startsWith("qea") ? h("div", { class: "panel" }, h("h2", {}, "Watch QIEA learn"), h("p", { class: "quiet" }, "Every dial starts in the middle. After each round it turns towards the choices that worked best."), dialPanel(run, space)) : null,
    run.final_history && run.final_history.length > 1 ? h("section", {}, h("h2", {}, "Training the winner", info("Loss")),
      h("p", { class: "quiet" }, "Lower is better. If the validation line rises while the training line falls, the model is memorizing."), lossChart(run.final_history)) : null,
    run.test_metrics ? h("section", {}, h("h2", {}, "Final test scores"),
      table(Object.keys(run.test_metrics).map(k => [words(k), 1]), [Object.entries(run.test_metrics).map(([k, v]) => score(v, k === "MRR" ? k : ""))])) : null,
    run.confusion ? h("section", {}, h("h2", {}, "Where the model is right and wrong"), h("p", { class: "quiet" }, "Each row is the true answer. Each column is what the model said. Blue is right, red is a mistake, and a stronger colour means more of them."), confusion(run.confusion, run.classes)) : null,
    files.length ? h("section", {}, h("h2", {}, "Download the trained model"), h("div", { class: "controls" }, files.map(k =>
      h("a", { class: "button", href: `/api/models/${id}.${k}` }, k === "pt" ? "PyTorch (.pt)" : "ONNX (.onnx)")))) : null,
    h("section", {}, h("details", {}, h("summary", {}, "Every combination it tried"),
      run.trials.some(t => t.history && t.history.length > 1) ? trialLoss(run) : null,
      table([["No.", 1], ["Score", 1], ["Epochs", 1], ...space.map(p => [words(p.name), typeof run.trials[0].config[p.name] === "number"])],
        run.trials.map(t => [t.evaluation, score(t.validation_accuracy, m), t.epochs, ...space.map(p => value(t.config[p.name]))]),
        i => run.trials[i].evaluation === run.best_trial.evaluation)))];
}
function trialLoss(run) {
  const box = h("div"), able = run.trials.filter(t => t.history && t.history.length > 1);
  const pick = h("select", { style: "max-width:240px", onchange: () => box.replaceChildren(lossChart(able[pick.selectedIndex].history)) },
    able.map(t => h("option", {}, "Configuration " + t.evaluation)));
  box.append(lossChart(able[0].history));
  return h("details", {}, h("summary", {}, "Loss curve for one configuration"), pick, box);
}
function uploadForm() {
  const note = h("p", { role: "status" }), form = h("form", { onsubmit: async e => {
    e.preventDefault(); note.className = ""; note.textContent = "Checking the file.";
    try {
      const r = await get("/api/dataset", { method: "POST", headers: { "X-QubitTune": "1" }, body: new FormData(form) });
      note.textContent = `Saved: ${r.rows} rows, ${r.columns} columns, ${r.classes} classes. Reload this page and choose "Your own data" in step 1.`;
    } catch (x) { note.className = "error"; note.textContent = x.message; }
  } },
    h("div", { class: "more" },
      h("label", {}, "CSV file", h("small", {}, "One row for each example, at least 100 rows, up to 50 MB"), h("input", { type: "file", name: "file", accept: ".csv", required: true })),
      h("label", {}, "Column to predict", h("small", {}, "Its exact name in the first row of the file"), h("input", { type: "text", name: "target", required: true }))),
    h("button", { class: "plain", type: "submit", style: "margin-top:1rem" }, "Use this dataset"), note);
  return h("section", {}, h("h2", {}, "Use your own dataset"), h("p", { class: "quiet" }, "Do you have a table, such as an Excel sheet saved as CSV? Upload it here to find the best settings for it."), form);
}
async function searchPage() {
  const o = await get("/api/options"), L = o.limits, live = h("section", { "aria-live": "off", hidden: true }), error = h("p", { class: "error", role: "alert" }), about = h("p", { class: "quiet" }), total = h("div");
  const num = (name, label, hint, v) => h("label", {}, label, h("small", {}, hint),
    h("input", { type: "number", name, value: v, min: L[name][0], max: L[name][1], required: true }));
  const check = m => h("label", { class: "card" }, h("input", { type: "checkbox", name: "methods", value: m, checked: m === "qea" || m === "random" }), h("span", {}, METHOD[m], h("small", {}, EXPLAIN[m])));
  const size = (v, name, text, on) => h("label", { class: "card" }, h("input", { type: "radio", name: "size", value: v, checked: on, onchange: () => preset() }), h("span", {}, name, h("small", {}, text)));
  const go = h("button", { type: "submit" }, "Start search");
  const form = h("form", { onsubmit: async e => {
    e.preventDefault(); error.textContent = ""; go.disabled = true;
    const f = new FormData(form), body = Object.fromEntries(Object.keys(L).map(k => [k, f.get(k)]));
    Object.assign(body, { workload: f.get("workload"), methods: f.getAll("methods"), seeds: f.get("seeds").trim().split(/[\s,]+/) });
    try { await get("/api/job", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); }
    catch (x) { error.textContent = x.message; go.disabled = false; return; }
    await poll(); live.scrollIntoView({ block: "start" });
  } },
    h("div", { class: "split" }, h("div", {},
      h("section", {}, h("h2", {}, "1. What should the model learn?"), about, h("select", { name: "workload", "aria-label": "Dataset", onchange: () => preset() },
        o.workloads.map(w => h("option", { value: w, selected: w === "mnist-cnn", disabled: !o.ready.includes(w) }, `${ABOUT[w] ? ABOUT[w][0] : w} (${WORKLOAD[w] || w})` + (o.ready.includes(w) ? "" : ", data missing"))))),
      h("section", {}, h("fieldset", {}, h("legend", {}, h("h2", {}, "2. Which methods should compete?")), h("p", { class: "quiet" }, "Tick two or more to compare them."), h("div", { class: "cards" }, o.methods.slice(0, 4).map(check)))),
      h("section", {}, h("fieldset", {}, h("legend", {}, h("h2", {}, "3. How big should the search be?")), h("div", { class: "cards" },
          size("quick", "Quick try", "12 combinations for each method. Good for a demo.", true),
          size("full", "Full comparison", "48 combinations for each method. Slower, but more reliable."))),
        h("details", {}, h("summary", {}, "Advanced options"), h("p", { class: "quiet" }, "You can leave these alone. They are filled in for you."), h("div", { class: "more" },
          num("population", "Combinations in each round", "More tries before learning from them", 4), num("generations", "Rounds", "How many times the search learns and tries again", 3),
          num("epochs", "Training passes", "How long each model trains during the search (epochs)", 1), num("final_epochs", "Final training passes", "How long the winner trains before its final test. 0 skips the test", 2),
          num("train_samples", "Training examples", "More is slower but learns better. Not used for everyday facts", 5000), num("val_samples", "Practice questions", "Used to score each combination. More is steadier", 5000),
          h("label", {}, "Repeats", h("small", {}, "One number for each repeat, such as 1 2 3"), h("input", { type: "text", name: "seeds", value: "1", required: true })),
          h("fieldset", {}, h("legend", {}, "Other versions of the methods"), h("div", { class: "cards" }, o.methods.slice(4).map(check))))))),
      h("div", {}, h("section", { class: "stick" }, h("h2", {}, "Your search"), total, error, go))));
  // An invalid value inside the closed section must be visible, or the button seems dead.
  form.addEventListener("invalid", () => { form.querySelector("details").open = true; }, true);
  function preset() {
    const f = form.elements, full = f.size.value === "full", graph = f.workload.value === "conceptnet-kg";
    f.population.value = 4; f.generations.value = full ? 12 : 3;
    about.textContent = (ABOUT[f.workload.value] || ["", ""])[1];
    f.epochs.value = graph ? (full ? 10 : 2) : 1; f.final_epochs.value = graph ? (full ? 30 : 5) : (full ? 10 : 2);
    count();
  }
  function count() {                                   // how many models this search will train
    const f = new FormData(form), picked = f.getAll("methods"), repeats = f.get("seeds").trim().split(/[\s,]+/).filter(Boolean).length;
    const each = picked.map(m => {
      let n = +f.get("population"), sum = n;
      while (m.endsWith("_halving") && n > 1) sum += n = Math.floor(n / 2);
      return sum * f.get("generations");
    });
    const models = repeats * each.reduce((a, b) => a + b, 0);
    total.replaceChildren(h("div", { class: "big" }, models), h("div", {}, h("b", {}, "models will be trained")),
      h("p", { class: "quiet" }, picked.length ? `${picked.map(m => METHOD[m]).join(", ")}, ${repeats} repeat${repeats === 1 ? "" : "s"}. ` : "Tick at least one method. ",
        "The best one of each method is then trained longer and tested. Everything is saved for you."));
  }
  form.addEventListener("input", count);
  preset();
  let shown = null;
  async function poll() {
    if (!live.isConnected && shown) return;
    let j;
    try { j = await get("/api/job"); } catch (x) { live.hidden = false; live.replaceChildren(h("p", { class: "error" }, x.message)); return; }
    shown = j.state;
    if (j.state === "idle") return;
    live.hidden = false;
    const running = j.state === "running"; go.disabled = running;
    const title = { running: "Search running", finished: "Search finished", stopped: "Search stopped", failed: "Search failed" }[j.state];
    const last = j.series.at(-1), seed = last && last.seed;
    const lines = j.series.filter(x => x.seed === seed && x.trials.length).map(x => ({ name: METHOD[x.method], colour: COLOUR[x.method], points: progress(x.trials) }));
    live.replaceChildren(h("h2", {}, title),
      h("p", {}, `${j.done} of ${j.total} models trained. ` + (running ? "You can close this page; the search keeps going while the server runs."
        : j.state === "finished" ? "The results are saved." : j.state === "failed" ? "The last lines below show why." : "Methods that had finished are saved.")),
      h("div", { class: "bar" }, h("div", { style: `width:${100 * j.done / j.total}%` })),
      ...(running ? [h("button", { class: "plain", type: "button", onclick: () => get("/api/job/stop", { method: "POST" }) }, "Stop search")]
        : j.state === "finished" ? [h("a", { class: "button", href: "#/runs" }, "See saved runs")] : []),
      ...(lines.length ? [h("h3", { style: "margin-top:1.5rem" }, `Best practice score so far, repeat ${seed}`), scoreChart(lines, j.metric)] : []),
      j.state === "failed" ? h("pre", {}, j.log.join("\n")) : h("details", {}, h("summary", {}, "Show the log"), h("pre", {}, j.log.join("\n"))));
    if (running) setTimeout(poll, 1500);
  }
  setTimeout(poll, 0);
  return [h("h1", {}, "Run a search"),
    h("p", {}, "Set up a race between methods in three steps, then press Start. Every method gets the same number of tries, so the race is fair."), live, form, uploadForm()];
}
async function methodPage() {
  let angle = Math.PI / 4;
  const box = h("div"), text = h("p", { "aria-live": "polite" });
  const draw = () => {
    const d = dial(angle, 1); d.setAttribute("width", 192); d.setAttribute("height", 256); box.replaceChildren(d);
    text.textContent = `Angle ${Math.round(angle * 180 / Math.PI)}°. Chance of drawing a 1: sin²(${Math.round(angle * 180 / Math.PI)}°) = ${Math.round(100 * Math.sin(angle) ** 2)}%.`;
  };
  const turn = d => () => { angle = Math.min(HIGH, Math.max(LOW, angle + d)); draw(); };
  draw();
  const list = pairs => h("dl", { class: "words" }, pairs.map(([a, b]) => h("div", {}, h("dt", {}, a), h("dd", {}, b))));
  const q = (await get("/api/runs")).find(r => r.method === "qea" && r.test != null), saved = q && await get("/api/runs/" + q.id);
  return [h("h1", {}, "Guide"), h("p", {}, "What this project does, what each page is for, and what the words mean."),
    h("section", {}, h("h2", {}, "The idea in one minute"), h("ol", { class: "steps" },
      ["An AI model has settings, like the temperature and time of an oven. Bad settings give a bad result.",
        "Nobody knows the best settings in advance, so we try many combinations and train a model with each.",
        "QubitTune compares four methods for choosing what to try next. Ours is QIEA.",
        "The method that reaches a better score with the same number of tries is the better one."].map(x => h("li", {}, x)))),
    h("section", {}, h("h2", {}, "What each page does"), list([
      ["Overview", "Compares the methods on every dataset and shows the best settings found."],
      ["Run a search", "Starts a new race between methods and shows it live."],
      ["Saved runs", "Keeps every finished search. Open one to see its charts or download its model."],
      ["Guide", "This page. You can also press any question mark to see what a word means."]])),
    h("section", {}, h("h2", {}, "How QIEA works"),
      h("p", {}, "A quantum bit can be a mix of 0 and 1 until someone looks at it. QIEA copies that idea with ordinary chance, like a coin that can be made to favour one side. It runs on a normal computer and claims no quantum speed-up."),
      h("div", { class: "two" }, h("div", {}, h("h3", {}, "Turn a dial yourself"), box, text,
        h("div", { class: "controls" }, h("button", { type: "button", onclick: turn(DELTA) }, "Best bit is 1"), h("button", { type: "button", onclick: turn(-DELTA) }, "Best bit is 0")),
        h("p", { class: "quiet" }, "Each step turns the dial by 9°. It stops at 18° and 72°, so a bit can always still change.")),
        h("div", {}, h("h3", {}, "One round, step by step"), h("ol", { class: "steps" },
          ["Every setting is written as bits, which are 0 or 1. Most models use sixteen bits; ResNet uses fourteen.",
            "Each bit has a dial. At the start all dials point to 45°, a 50% chance of 1.",
            "Use the dials to pick several combinations of settings, and train a model with each.",
            "Compare the practice scores and remember the best combination so far.",
            "Turn every dial a little towards that best combination.",
            "Repeat. Later picks look more like the best one, with some chance left to try new things."].map(x => h("li", {}, x)))))),
    saved ? h("section", {}, h("h2", {}, `Watch a real search: ${ABOUT[q.workload][0]}`), h("p", { class: "quiet" }, "Press play to see the dials move from undecided to the best settings."), dialPanel(saved.run, saved.space)) : null,
    h("section", {}, h("h2", {}, "The methods"), list(Object.keys(EXPLAIN).map(m => [METHOD[m], EXPLAIN[m]]))),
    h("section", {}, h("h2", {}, "The settings"), list(Object.entries(SETTING).map(([k, v]) => [words(k), v + "."]))),
    h("section", {}, h("h2", {}, "Words used on this site"), list(Object.entries(GLOSSARY)))];
}

/* ---------- navigation ---------- */
async function route() {
  tip.hidden = true;
  const [, name = "", id] = location.hash.split("/"), here = location.hash;
  const views = { "": results, search: searchPage, runs: savedRuns, method: methodPage };
  for (const a of document.querySelectorAll("nav a"))
    a.getAttribute("href").split("/")[1] === name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  let content;
  try { content = await (views[name] || results)(id && decodeURIComponent(id)); }
  catch (x) { content = [h("h1", {}, "This page could not load"), h("p", { class: "error" }, x.message)]; }
  if (location.hash !== here) return;                 // the person already moved on
  page.replaceChildren(...content.filter(Boolean));
  document.title = page.querySelector("h1").textContent + " | QubitTune";
  scrollTo(0, 0);
}
addEventListener("hashchange", () => route().then(() => page.focus()));
route();

/* ---------- light and dark theme ---------- */
const themeButton = document.getElementById("theme"), root = document.documentElement;
const label = () => { themeButton.textContent = root.dataset.theme === "dark" ? "Light theme" : "Dark theme"; };
themeButton.addEventListener("click", () => {
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch { /* storage is off */ }
  label();
});
label();
