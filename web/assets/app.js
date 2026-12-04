const table = document.querySelector("#records");
const summary = document.querySelector("#summary");

const show = value => value === null || value === undefined ? "unknown" : value;
const evidenceLabel = value => value === "owner_measurement"
  ? "my measurement" : value.replaceAll("_", " ");

fetch("../data/benchmarks.json")
  .then(response => {
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  })
  .then(data => {
    const records = data.records;
    summary.textContent = `${records.length} canonical records · schema ${data.schema_version}`;
    table.innerHTML = records.map(record => `
      <tr>
        <td><code>${record.id}</code></td>
        <td>${evidenceLabel(record.result_class)}</td>
        <td>${record.status}</td>
        <td>${record.gpu.name}</td>
        <td>${record.model.name}</td>
        <td>${show(record.workload.prompt_tokens)} / ${show(record.workload.completion_tokens)}</td>
        <td>${show(record.metrics.prefill_tps)}</td>
        <td>${show(record.metrics.decode_tps)}</td>
        <td>${show(record.metrics.ttft_seconds)}</td>
        <td>${record.comparison_eligible ? "yes" : "no"}</td>
      </tr>`).join("");
  })
  .catch(error => {
    summary.textContent = `Could not load canonical data: ${error.message}`;
  });
