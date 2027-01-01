const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

test("web discovers canonical runs, renders five chart assets and switches runs", async () => {
  const root = path.resolve(__dirname, "../..");
  const data = JSON.parse(fs.readFileSync(path.join(root, "data/benchmarks.json"), "utf8"));
  const original = data.records.find(row => row.series);
  const extra = JSON.parse(JSON.stringify(original));
  extra.id = "extra-test-row";
  extra.series.run_id = "z-test-run";
  extra.series.label = '<test & "label">';
  data.records.push(extra);
  const elements = new Map();
  const document = { querySelector(id) {
    if (!elements.has(id)) elements.set(id, {
      hidden: true, value: "", textContent: "", handlers: {},
      set innerHTML(value) {
        this.html = value;
        if (id === "#concurrency-run") this.value = value.match(/value="([^"]+)"/)[1];
      },
      get innerHTML() { return this.html; },
      addEventListener(event, handler) { this.handlers[event] = handler; },
    });
    return elements.get(id);
  }};
  vm.runInNewContext(fs.readFileSync(path.join(root, "web/assets/app.js"), "utf8"), {
    document, fetch: async url => {
      assert.equal(url, "../data/benchmarks.json");
      return { ok: true, json: async () => data };
    },
  });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(elements.get("#concurrency-section").hidden, false);
  assert.match(elements.get("#concurrency-run").innerHTML, /&lt;test &amp; &quot;label&quot;&gt;/);
  assert.equal((elements.get("#concurrency-charts").innerHTML.match(/<img /g) || []).length, 5);
  assert.match(elements.get("#concurrency-charts").innerHTML, /z-test-run-per-stream.svg/);
  const select = elements.get("#concurrency-run");
  select.value = original.series.run_id;
  select.handlers.change();
  const chartHTML = elements.get("#concurrency-charts").innerHTML;
  assert.ok(chartHTML.includes(`${original.series.run_id}-arrival-pauses.svg`));
  for (const match of chartHTML.matchAll(/src="\.\.\/([^"]+)"/g)) {
    assert.ok(fs.existsSync(path.join(root, match[1])), `missing chart ${match[1]}`);
  }
  assert.equal((elements.get("#records").innerHTML.match(/<tr>/g) || []).length, data.records.length);
  assert.match(elements.get("#concurrency-description").textContent, /28 sweep cells and 13 arrival conditions/);
});
