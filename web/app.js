const $ = (s, el = document) => el.querySelector(s);
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const pct = v => (v * 100).toFixed(1) + "%";

// Routing: every page has its own link
function route() {
  const page = location.hash.slice(1) || "home";
  if (page === "main") return;
  document.querySelectorAll("[data-page]").forEach(s => s.hidden = s.dataset.page !== page);
  document.querySelectorAll("nav a").forEach(a =>
    a.hash === "#" + page ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
}
addEventListener("hashchange", route);

// Theme
function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("#theme").setAttribute("aria-pressed", dark);
  try { localStorage.setItem("dark", dark ? "1" : "0"); } catch {}
}
let saved; try { saved = localStorage.getItem("dark"); } catch {}
setTheme(saved ? saved === "1" : matchMedia("(prefers-color-scheme: dark)").matches);
$("#theme").onclick = () => setTheme(document.documentElement.dataset.theme !== "dark");

// Mood tints
const moods = { Calm: "#9fd8e8", Happy: "#ffd873", Surprise: "#ffb1d0", Sad: "#9db4f0", Angry: "#ff9f8f" };
for (const [name, colour] of Object.entries(moods)) {
  const b = el("button", { type: "button", textContent: name });
  b.setAttribute("aria-pressed", "false");
  b.onclick = () => {
    document.querySelectorAll(".moods button").forEach(x => x.setAttribute("aria-pressed", x === b));
    $(".blobs i").style.background = colour;
    $("#mood-note").textContent = name + " tint on. This is just for fun, not a prediction.";
  };
  $(".moods").append(b);
}

async function api(url, options) {
  const res = await fetch(url, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof body.detail === "string" ? body.detail : "Request failed. Check the server terminal.");
  return body;
}

api("/api/health").then(h => $("#status").textContent = h.ready ? "Model ready: " + h.model : "Setup needed: run python -m ml.setup_assets")
  .catch(() => $("#status").textContent = "Server not reachable");

function showImage(box, data) {
  box.append(el("img", { src: data.image, alt: "Your photo with detected faces outlined" }));
  box.append(el("p", {}, el("a", { className: "btn", href: data.image, download: "emocraft.png", textContent: "Download image" })));
  if (!data.faces.length) box.append(el("p", { textContent: "No face found. Try a brighter, front-facing photo." }));
  for (const f of data.faces) {
    const card = el("div", { className: "card" }, el("h3", { textContent: `Face ${f.id}: ${f.label} (${pct(f.confidence)})` }));
    Object.entries(f.scores).sort((a, b) => b[1] - a[1]).forEach(([k, v]) => {
      const bar = el("i"); bar.style.width = pct(v);
      card.append(el("div", { className: "bar" }, el("span", { textContent: k }), el("div", {}, bar), el("span", { textContent: pct(v) })));
    });
    box.append(card);
  }
  box.append(el("p", { textContent: `Processed in ${data.ms.toFixed(0)} ms` }));
}

function timeline(person, rows, duration) {
  const ns = "http://www.w3.org/2000/svg";
  const order = ["happy", "surprise", "neutral", "sad", "fear", "disgust", "angry", "uncertain"];
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 600 180");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Emotion timeline for person ${person}`);
  const add = (tag, attrs, text) => {
    const n = document.createElementNS(ns, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text) n.textContent = text;
    svg.append(n);
  };
  order.forEach((l, i) => add("text", { x: 0, y: 18 + i * 20, "font-size": 12, fill: "currentColor" }, l));
  rows.forEach(r => add("circle", { cx: 80 + 510 * r.t / Math.max(duration, 0.1), cy: 14 + order.indexOf(r.label) * 20, r: 3, fill: "var(--primary)" }));
  add("text", { x: 590, y: 178, "font-size": 11, "text-anchor": "end", fill: "currentColor" }, duration.toFixed(1) + " s");
  return svg;
}

function showVideo(box, data) {
  box.append(el("video", { src: data.video, controls: true }));
  box.append(el("p", {}, el("a", { className: "btn", href: data.video, download: "emocraft.webm", textContent: "Download video" })));
  if (data.truncated) box.append(el("p", { textContent: "Only the first 1800 frames were processed." }));
  if (!data.timeline.length) box.append(el("p", { textContent: "No faces found in this clip." }));
  const people = Map.groupBy ? Map.groupBy(data.timeline, r => r.person)
    : data.timeline.reduce((m, r) => m.set(r.person, [...(m.get(r.person) || []), r]), new Map());
  for (const [id, rows] of people) {
    const counts = {};
    rows.forEach(r => counts[r.label] = (counts[r.label] || 0) + 1);
    const summary = Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${pct(v / rows.length)}`).join(", ");
    box.append(el("div", { className: "card" }, el("h3", { textContent: "Person " + id }), timeline(id, rows, data.frames / data.fps), el("p", { textContent: summary })));
  }
}

document.querySelectorAll("form").forEach(form => {
  const file = $("input[type=file]", form), range = $("input[type=range]", form), drop = $(".drop", form);
  const msg = $(".msg", form), button = $("button", form), box = form.nextElementSibling;
  range.oninput = () => $("output", form).textContent = Math.round(range.value * 100) + "%";
  ["dragover", "dragleave", "drop"].forEach(type => drop.addEventListener(type, e => {
    e.preventDefault();
    drop.classList.toggle("over", type === "dragover");
    if (type === "drop" && e.dataTransfer.files.length) file.files = e.dataTransfer.files;
  }));
  form.onsubmit = async e => {
    e.preventDefault();
    const body = new FormData();
    body.append("file", file.files[0]);
    body.append("threshold", range.value);
    button.disabled = true; box.replaceChildren();
    msg.textContent = "Breathe in… analysing. Videos can take a few minutes.";
    try {
      const data = await api("/api/" + form.dataset.kind, { method: "POST", body });
      (form.dataset.kind === "image" ? showImage : showVideo)(box, data);
      msg.textContent = "Done.";
    } catch (err) { msg.textContent = "Couldn't analyse: " + err.message; }
    finally { button.disabled = false; }
  };
});

route();