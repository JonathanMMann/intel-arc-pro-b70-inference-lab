const table = document.querySelector("#records");
const summary = document.querySelector("#summary");

const escapeHTML = value => String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");
const show = value => value === null || value === undefined ? "unknown"
  : typeof value === "number" ? Number(value.toFixed(3)) : escapeHTML(value);
const evidenceLabel = value => value === "owner_measurement"
  ? "my measurement" : value.replaceAll("_", " ");

function renderConcurrency(records) {
  const groups = new Map();
  records.filter(row => row.series).forEach(row => {
    if (!groups.has(row.series.run_id)) groups.set(row.series.run_id, []);
    groups.get(row.series.run_id).push(row);
  });
  const section = document.querySelector("#concurrency-section");
  if (!groups.size) return;
  section.hidden = false;
  const select = document.querySelector("#concurrency-run");
  select.innerHTML = [...groups.entries()].sort(([a], [b]) => b.localeCompare(a))
    .map(([id, rows]) => `<option value="${escapeHTML(id)}">${escapeHTML(rows[0].series.label)}</option>`).join("");
  const figures = [
    ["per-stream", "Per-agent decode speed"],
    ["combined", "Combined output, including prompt wait"],
    ["arrival-throughput", "Existing streams during a new prompt"],
    ["arrival-pauses", "Longest existing-stream pause during arrival"],
    ["arrival-wait", "New request: time to first output"],
  ];
  function render() {
    const id = select.value;
    const rows = groups.get(id);
    const first = rows[0];
    const sweeps = rows.filter(row => row.series.kind === "concurrency_sweep").length;
    const arrivals = rows.filter(row => row.series.kind === "prefill_interference").length;
    document.querySelector("#concurrency-description").textContent =
      `${first.gpu.name} · ${first.model.name} · ${first.backend.version} · ${first.date}. ${sweeps} sweep cells and ${arrivals} arrival conditions. Model revision ${first.model.revision}.`;
    document.querySelector("#concurrency-evidence").innerHTML =
      `<a href="../${escapeHTML(first.provenance.evidence[0])}">Run evidence and settings</a> · <a href="../docs/generated/concurrency.md">Generated charts and full tables</a> · <a href="../data/benchmarks.json">Canonical JSON</a>`;
    document.querySelector("#concurrency-charts").innerHTML = figures.map(([slug, title]) =>
      `<figure><a href="../docs/generated/charts/${encodeURIComponent(id)}-${slug}.svg"><img src="../docs/generated/charts/${encodeURIComponent(id)}-${slug}.svg" alt="${title}" loading="lazy"></a><figcaption>${title}</figcaption></figure>`).join("");
  }
  select.addEventListener("change", render);
  render();
}

fetch("../data/benchmarks.json")
  .then(response => {
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  })
  .then(data => {
    const records = data.records;
    summary.textContent = `${records.length} canonical records · schema ${data.schema_version}`;
    renderConcurrency(records);
    table.innerHTML = records.map(record => `
      <tr>
        <td><a href="../${escapeHTML(record.provenance.evidence[0])}"><code>${escapeHTML(record.id)}</code></a></td>
        <td>${evidenceLabel(record.result_class)}</td>
        <td>${record.status}</td>
        <td>${escapeHTML(record.gpu.name)}</td>
        <td>${escapeHTML(record.model.name)} / ${escapeHTML(record.backend.name)}</td>
        <td>${show(record.workload.prompt_tokens)} / ${show(record.workload.completion_tokens)}</td>
        <td>${show(record.metrics.prefill_tps)}</td>
        <td>${show(record.metrics.decode_tps)}</td>
        <td>${show(record.metrics.aggregate_e2e_output_tps)}</td>
        <td>${show(record.metrics.aggregate_decode_tps)}</td>
        <td>${show(record.metrics.ttft_seconds)}</td>
        <td>${record.comparison_eligible ? "yes" : "no"}</td>
      </tr>`).join("");
  })
  .catch(error => {
    summary.textContent = `Could not load canonical data: ${error.message}`;
  });
