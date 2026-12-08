const $ = id => document.getElementById(id);
const audio = $("audio");
const demo = document.documentElement.dataset.mode === "demo";
const job = new URLSearchParams(location.search).get("job");
const route = job ? "/jobs/" + encodeURIComponent(job) : "";
const storageKey = "minute:field-recorder:v1";
const state = {rows: [], edits: new Map(), jobState: "", selected: null, revision: 0,
  dirty: false, duration: 0, lastPlaying: null, lastBin: -1, busy: false};
const fmt = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");

async function json(url, options) {
  const r = await fetch(url, options);
  if (!r.ok) {
    const err = await r.json().catch(() => ({}));
    throw new Error(typeof err.detail === "string" ? err.detail : "Request failed (" + r.status + ")");
  }
  return r.json();
}

function originalSpeaker(row) {
  if (row.speaker) return row.speaker;
  const names = [...new Set(row.words.map(w => w.speaker).filter(Boolean))];
  return names.join(" / ") || "Unassigned";
}

function display(row) {
  const edit = state.edits.get(row.id);
  return {text: edit?.text ?? row.text, speaker: edit?.speaker ?? originalSpeaker(row)};
}

function renderRows() {
  const query = $("search").value.trim().toLocaleLowerCase();
  const items = document.createDocumentFragment();
  let visible = 0;
  for (const row of state.rows) {
    const shown = display(row);
    if (!(shown.text + " " + shown.speaker).toLocaleLowerCase().includes(query)) continue;
    const btn = document.createElement("button");
    btn.className = "row";
    btn.dataset.id = row.id;
    btn.classList.toggle("selected", row.id === state.selected);
    btn.setAttribute("aria-pressed", String(row.id === state.selected));
    for (const [cls, value] of [["time", fmt(row.start)], ["badge", shown.speaker], ["words", shown.text]]) {
      const span = document.createElement("span");
      span.className = cls;
      span.textContent = value;
      btn.append(span);
    }
    btn.addEventListener("click", () => select(row, true));
    items.append(btn);
    visible++;
  }
  $("segments").replaceChildren(items);
  $("count").textContent = query ? visible + " of " + state.rows.length : state.rows.length + " segments";
  if (query && !visible) $("segments").textContent = "No matching segments.";
  state.lastPlaying = null;
  highlight();
}

function populate(row) {
  const shown = display(row);
  state.revision = state.edits.get(row.id)?.revision ?? 0;
  state.dirty = false;
  $("text").value = shown.text;
  $("speaker").value = shown.speaker;
  $("original").textContent = originalSpeaker(row) + " · " + row.text;
  $("interval").textContent = fmt(row.start) + " – " + fmt(row.end);
  $("edit").hidden = false;
  $("hint").hidden = true;
  for (const id of ["text", "speaker", "save", "restore"]) $(id).disabled = state.jobState !== "completed";
}

function select(row, seek) {
  if (state.busy) return;
  if (state.dirty && !window.confirm("Discard the unsaved edit?")) return;
  state.selected = row.id;
  $("feedback").textContent = "";
  populate(row);
  if (seek && Number.isFinite(audio.duration)) audio.currentTime = Math.min(audio.duration, row.start);
  renderRows();
}

function bars() {
  const n = 100;
  const bins = new Float32Array(n);
  for (const row of state.rows) {
    for (const word of row.words.length ? row.words : [row]) {
      const lo = word.start * n / state.duration, hi = word.end * n / state.duration;
      for (let i = Math.max(0, Math.floor(lo)); i < Math.min(n, Math.ceil(hi)); i++) {
        bins[i] += Math.max(0, Math.min(hi, i + 1) - Math.max(lo, i));
      }
    }
  }
  $("bars").replaceChildren(...Array.from(bins, v => {
    const bar = document.createElement("i");
    bar.style.height = (12 + 85 * Math.min(1, v)) + "%";
    return bar;
  }));
  state.lastBin = -1;
  highlight();
}

function highlight() {
  const t = audio.currentTime || 0;
  $("clock").textContent = fmt(t) + " / " + fmt(state.duration);
  $("seek").value = t;
  const bin = state.duration ? Math.floor(t / state.duration * 100) : 0;
  if (bin !== state.lastBin) {
    [...$("bars").children].forEach((b, i) => b.classList.toggle("past", i < bin));
    state.lastBin = bin;
  }
  const current = state.rows.find(r => r.start <= t && t < r.end)?.id;
  if (current === state.lastPlaying) return;
  state.lastPlaying = current;
  for (const btn of $("segments").querySelectorAll(".row")) {
    const active = Number(btn.dataset.id) === current;
    btn.classList.toggle("playing", active);
    if (active) btn.setAttribute("aria-current", "time");
    else btn.removeAttribute("aria-current");
  }
}

function loadEdits(values) {
  state.edits = new Map(values.map(e => [e.segment_id, e]));
}

function refresh() {
  renderRows();
  bars();
  const row = state.rows.find(r => r.id === state.selected);
  if (row && !state.dirty && !state.busy) populate(row);
  $("export").disabled = !state.rows.length;
}

function readLocal() {
  return JSON.parse(localStorage.getItem(storageKey) || "[]");
}

async function save(reset) {
  const row = state.rows.find(r => r.id === state.selected);
  if (!row || state.busy) return;
  const text = $("text").value.trim(), speaker = $("speaker").value.trim();
  if (!reset && !text) { $("feedback").textContent = "Enter transcript text."; return; }
  const update = {revision: state.revision, text: reset || text === row.text ? null : text,
    speaker: reset || !speaker || speaker === originalSpeaker(row) ? null : speaker};
  state.busy = true;
  try {
    if (demo) {
      const write = () => {
        loadEdits(readLocal());
        if ((state.edits.get(row.id)?.revision ?? 0) !== update.revision) throw new Error("This segment changed in another tab. Reselect it before saving.");
        state.edits.set(row.id, {...update, segment_id: row.id, revision: update.revision + 1});
        localStorage.setItem(storageKey, JSON.stringify([...state.edits.values()]));
      };
      if (navigator.locks) await navigator.locks.request(storageKey, write);
      else write();
    } else {
      const result = await json(route + "/segments/" + row.id + "/correction", {
        method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify(update)});
      state.edits.set(row.id, result);
    }
    populate(row);
    renderRows();
    $("feedback").textContent = reset ? "Original restored." : "Edit saved.";
  } catch (error) {
    if (!demo) await json(route + "/corrections").then(loadEdits).catch(() => {});
    $("feedback").textContent = error.message;
  } finally { state.busy = false; }
}

function setAudio(url, duration) {
  state.duration = duration;
  audio.src = url;
  $("seek").max = duration;
  $("bars").title = "Speech density along the recording";
}

function exportTranscript() {
  const rows = state.rows.map(row => ({id: row.id, start: row.start, end: row.end, ...display(row),
    original_text: row.text, original_words: row.words, revision: state.edits.get(row.id)?.revision || 0}));
  const blob = new Blob([JSON.stringify({title: $("title").textContent, segments: rows}, null, 2)], {type:"application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "meeting-transcript.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

async function live() {
  try {
    const info = await json(route);
    const changed = state.jobState !== info.state;
    state.jobState = info.state;
    if (!audio.getAttribute("src")) setAudio(route + "/audio", info.frames / 16000);
    if (changed && info.state === "completed") state.rows = [];
    let cursor = state.rows.at(-1)?.id ?? 0;
    while (true) {
      const page = await json(route + "/segments?limit=200&after=" + cursor);
      state.rows.push(...page);
      if (page.length < 200) break;
      cursor = page.at(-1).id;
    }
    if (info.state === "completed") loadEdits(await json(route + "/corrections"));
    $("status").textContent = info.state === "completed" ? "Transcription complete" :
      info.state + " · " + info.next_window + " windows saved" + (info.error ? " · " + info.error : "");
    $("description").textContent = info.language.toUpperCase() + " · " + info.speakers + " expected speakers";
    const action = $("job-action");
    action.hidden = info.state === "completed";
    action.textContent = ["cancelled", "failed"].includes(info.state) ? "Resume" : "Cancel";
    refresh();
    if (["running", "queued"].includes(info.state)) setTimeout(live, 1000);
  } catch (error) {
    $("status").textContent = error.message + " · Reload to reconnect.";
  }
}

$("job-action").onclick = async () => {
  try {
    const action = ["cancelled", "failed"].includes(state.jobState) ? "resume" : "cancel";
    await json(route + "/" + action, {method:"POST"});
    location.reload();
  } catch (error) { $("status").textContent = error.message; }
};
$("open-upload").onclick = () => $("upload-dialog").showModal();
$("close-upload").onclick = () => $("upload-dialog").close();
$("upload").onsubmit = async event => {
  event.preventDefault();
  const btn = event.submitter;
  btn.disabled = true;
  try {
    const params = new URLSearchParams({language:$("language").value.trim(), speakers:$("speakers").value});
    const job = await json("/jobs?" + params, {method:"POST", headers:{"Content-Type":"audio/wav"}, body:$("file").files[0]});
    location.assign("?job=" + encodeURIComponent(job.id));
  } catch (error) { $("upload-error").textContent = error.message; }
  finally { btn.disabled = false; }
};
$("edit").onsubmit = event => { event.preventDefault(); save(false); };
$("edit").oninput = () => { state.dirty = true; };
$("restore").onclick = () => save(true);
$("export").onclick = exportTranscript;
$("search").oninput = renderRows;
$("seek").oninput = e => { audio.currentTime = Number(e.target.value); };
$("speed").onchange = e => { audio.playbackRate = Number(e.target.value); };
$("play").onclick = async () => {
  try { if (audio.paused) await audio.play(); else audio.pause(); }
  catch (error) { $("status").textContent = error.message; }
};
audio.onplay = () => { $("play").textContent = "Ⅱ"; $("play").setAttribute("aria-label","Pause recording"); };
audio.onpause = () => { $("play").textContent = "▶"; $("play").setAttribute("aria-label","Play recording"); };
audio.ontimeupdate = highlight;
audio.onloadedmetadata = () => { $("play").disabled = $("seek").disabled = false; highlight(); };
audio.onerror = () => { $("status").textContent = "Audio could not be opened."; };
window.addEventListener("beforeunload", event => {
  if (state.dirty) { event.preventDefault(); event.returnValue = true; }
});
if (demo) {
  try {
    const sample = await json("./example.json");
    state.rows = sample.segments;
    state.jobState = "completed";
    loadEdits(readLocal());
    $("title").textContent = sample.title;
    $("description").textContent = sample.description;
    $("credit").hidden = false;
    // A small local blob stays seekable on static servers without byte-range support.
    const recording = await fetch("./sample.wav");
    if (!recording.ok) throw new Error("The demo recording could not be loaded.");
    setAudio(URL.createObjectURL(await recording.blob()), sample.duration);
    $("status").textContent = "Scripted demo · Edits saved in this browser";
    refresh();
  } catch (error) { $("status").textContent = error.message; }
} else {
  $("open-upload").hidden = false;
  if (job) await live();
  else $("status").textContent = "Ready for a recording";
}
