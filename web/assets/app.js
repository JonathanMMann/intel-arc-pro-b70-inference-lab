const state = { records: [], shown: [], selected: [], sort: "platform", direction: 1 };
const $ = (s) => document.querySelector(s);
const fields = ["platform", "family", "scenario", "prompt_tokens", "prefill_tps", "decode_tps", "ttft_s", "evidence_status"];
const fmt = (value, suffix = "") => value === null || value === undefined ? "—" : `${Number.isFinite(value) ? value.toFixed(value < 10 ? 3 : 2).replace(/\.0+$/, "") : value}${suffix}`;
const unique = (key) => [...new Set(state.records.map(r => r[key]).filter(Boolean))].sort();

function options(id, key) {
  const input = $(id); unique(key).forEach(value => input.append(new Option(value, value)));
}

function evidencePill(row) {
  const text = row.comparison_eligible ? "eligible" : row.evidence_status;
  const type = row.comparison_eligible ? "" : row.evidence_status.includes("negative") ? "bad" : "experimental";
  return `<span class="pill ${type}">${text}</span>`;
}

function filtered() {
  const search = $("#search").value.toLowerCase();
  return state.records.filter(r =>
    (!$("#platform").value || r.platform === $("#platform").value) &&
    (!$("#evidence").value || r.evidence_status === $("#evidence").value) &&
    (!$("#scenario").value || r.scenario === $("#scenario").value) &&
    (!$("#eligible").checked || r.comparison_eligible) &&
    (!search || Object.values(r).join(" ").toLowerCase().includes(search))
  ).sort((a,b) => {
    let x = a[state.sort], y = b[state.sort];
    if (x === null || x === undefined) return 1; if (y === null || y === undefined) return -1;
    return typeof x === "number" && typeof y === "number" ? state.direction * (x-y) : state.direction * String(x).localeCompare(String(y));
  });
}

function renderMetrics(rows) {
  const eligible = rows.filter(r => r.comparison_eligible).length;
  const b70 = rows.filter(r => r.platform.includes("B70")).length;
  const raw = rows.filter(r => r.evidence_status.includes("raw")).length;
  $("#metrics").innerHTML = [[rows.length,"visible records"],[b70,"B70 records"],[eligible,"comparison eligible"],[raw,"raw RTX controls"]].map(([n,l]) => `<div class="metric"><strong>${n}</strong><span>${l}</span></div>`).join("");
}

function renderRows() {
  const rows = filtered(); state.shown = rows; renderMetrics(rows); $("#resultCount").textContent = `${rows.length} of ${state.records.length} records`;
  $("#rows").innerHTML = rows.map(row => `<tr data-id="${row.id}">
    <td><input class="pick" data-id="${row.id}" type="checkbox" ${state.selected.includes(row.id) ? "checked" : ""} aria-label="Select ${row.id}"></td>
    <td>${row.platform}<small>${row.backend}</small></td><td>${row.family}<small>${row.quantization || "unknown"}</small></td>
    <td>${row.scenario}<small>${row.completion_tokens ?? "?"} completion tokens</small></td>
    <td class="num">${fmt(row.prompt_tokens)}</td><td class="num">${fmt(row.prefill_tps)}</td><td class="num">${fmt(row.decode_tps)}</td><td class="num">${fmt(row.ttft_s," s")}</td><td>${evidencePill(row)}</td></tr>`).join("");
  document.querySelectorAll(".pick").forEach(box => box.addEventListener("click", event => { event.stopPropagation(); pick(box.dataset.id, box.checked); }));
  document.querySelectorAll("#rows tr").forEach(row => row.addEventListener("click", () => detail(state.records.find(r => r.id === row.dataset.id))));
}

function pick(id, adding) {
  state.selected = adding ? [...state.selected.filter(x => x !== id), id].slice(-2) : state.selected.filter(x => x !== id);
  renderRows(); renderCompare();
}

function renderCompare() {
  const rows = state.selected.map(id => state.records.find(r => r.id === id)); const box = $("#compare");
  if (rows.length < 2) { box.innerHTML = `<span class="kicker">COMPARE</span><h2>Select ${2-rows.length} more row${rows.length ? "" : "s"}</h2><p>Choose up to two records. Comparison eligibility is shown explicitly rather than inferred.</p>`; return; }
  const [a,b] = rows; const delta = (key) => a[key] == null || b[key] == null ? "—" : `${fmt(b[key]-a[key])} (${b[key] >= a[key] ? "B higher" : "A higher"})`;
  box.innerHTML = `<span class="kicker">COMPARE</span><h2>A ↔ B</h2><p>${a.comparison_eligible && b.comparison_eligible ? "Both rows are marked eligible; still check conditions." : "At least one row is not comparison-eligible. Treat this as context, not a cross-GPU conclusion."}</p><dl><dt>A</dt><dd>${a.platform} · ${a.family}</dd><dt>B</dt><dd>${b.platform} · ${b.family}</dd><dt>Prefill delta</dt><dd>${delta("prefill_tps")}</dd><dt>Decode delta</dt><dd>${delta("decode_tps")}</dd><dt>TTFT delta</dt><dd>${delta("ttft_s")}</dd></dl><button class="quiet" id="clearCompare">Clear comparison</button>`;
  $("#clearCompare").addEventListener("click", () => { state.selected=[]; renderRows(); renderCompare(); });
}

function detail(row) {
  const omit = new Set(["id", "note", "source"]); const pairs = Object.entries(row).filter(([key]) => !omit.has(key));
  $("#detailBody").innerHTML = `<span class="kicker">EVIDENCE RECORD</span><h2>${row.platform}<br>${row.family}</h2><p>${row.note || "No additional note."}</p><div class="detail-grid">${pairs.map(([k,v]) => `<div><span>${k.replaceAll("_"," ")}</span>${v === null || v === undefined ? "unknown" : v}</div>`).join("")}</div><div class="detail-source">SOURCE · ${row.source}</div>`;
  $("#detail").showModal();
}

function init(data) {
  state.records = data.records; options("#platform", "platform"); options("#evidence", "evidence_status"); options("#scenario", "scenario");
  const favorite = state.records.find(r => r.id === "b70-qwen38-vllm-p512-g128");
  $("#favoriteMetric").innerHTML = `<span>MEDIAN DECODE</span><strong>${fmt(favorite.decode_tps)} tok/s</strong><span>${fmt(favorite.ttft_s," s")} median TTFT · p512/g128 · no prefix cache</span>`;
  document.querySelectorAll("select,input").forEach(el => el.addEventListener(el.type === "search" ? "input" : "change", renderRows));
  document.querySelectorAll("th[data-sort]").forEach(th => th.addEventListener("click", () => { const next=th.dataset.sort; state.direction = state.sort === next ? -state.direction : 1; state.sort=next; renderRows(); }));
  $("#reset").addEventListener("click", () => { document.querySelectorAll("select").forEach(x=>x.value=""); $("#search").value=""; $("#eligible").checked=false; renderRows(); });
  $("#close").addEventListener("click", () => $("#detail").close()); renderRows(); renderCompare();
}

fetch("data/benchmark-records.json").then(response => { if (!response.ok) throw Error(response.status); return response.json(); }).then(init).catch(error => { document.querySelector("main").innerHTML = `<p class="load-error">Could not load dashboard data (${error}). Serve the repository root with a local web server or use GitHub Pages.</p>`; });
