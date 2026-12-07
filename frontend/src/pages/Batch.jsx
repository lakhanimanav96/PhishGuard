import { useMemo, useState } from "react";
import { predictBatch } from "../services/api.js";

const MAX = 500;

function parseUrls(text) {
  // one URL per line, or a CSV (any cell that looks like a URL)
  const out = [];
  for (const line of text.split(/\r?\n/)) {
    const cells = line.split(",").map((c) => c.trim().replace(/^"|"$/g, ""));
    const hit = cells.find((c) => /^[a-z][a-z0-9+.-]*:\/\//i.test(c)) ?? (cells.length === 1 ? cells[0] : "");
    if (hit && hit.toLowerCase() !== "url") out.push(hit);
  }
  return [...new Set(out)];
}

export default function Batch() {
  const [text, setText] = useState("");
  const [rows, setRows] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("all");

  const urls = useMemo(() => parseUrls(text), [text]);

  async function run() {
    if (!urls.length) { setError("Paste at least one URL, one per line."); return; }
    if (urls.length > MAX) { setError(`Too many URLs (${urls.length}). The limit is ${MAX} per check.`); return; }
    setBusy(true); setError("");
    try { setRows(await predictBatch(urls)); } catch (e) { setError(e.message); } finally { setBusy(false); }
  }

  function onFile(e) {
    const file = e.target.files?.[0];
    if (file) file.text().then(setText);
  }

  function download() {
    const head = "url,verdict,probability,cnn_probability,risk_level\n";
    const body = rows.results.map((r) => [`"${r.url.replaceAll('"', '""')}"`, r.verdict, r.probability.toFixed(4), r.cnn_probability.toFixed(4), r.risk_level].join(",")).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([head + body], { type: "text/csv" }));
    a.download = "phishguard_results.csv"; a.click(); URL.revokeObjectURL(a.href);
  }

  const shown = rows?.results.filter((r) => filter === "all" || r.verdict === filter) ?? [];
  return (
    <section>
      <h1>Check many URLs at once</h1>
      <p className="lede">Paste up to {MAX} URLs, one per line, or load a .txt or .csv file. Duplicates are removed.</p>
      <textarea className="mono" rows={8} value={text} onChange={(e) => setText(e.target.value)} placeholder={"https://www.wikipedia.org\nhttp://185.215.113.117/dobre/processclass.exe"} aria-label="URLs to check" />
      <div className="row">
        <button className="btn" onClick={run} disabled={busy}>{busy ? "Checking…" : urls.length ? `Check ${urls.length} URLs` : "Check URLs"}</button>
        <label className="btn btn-quiet">Load file<input type="file" accept=".txt,.csv" onChange={onFile} hidden /></label>
        <span className="muted small">{urls.length} unique URLs found</span>
      </div>
      {error && <p className="error" role="alert">{error}</p>}

      {rows && (
        <div className="result">
          <p className="summary"><strong>{rows.malicious}</strong> of {rows.count} flagged as malicious.</p>
          <div className="row">
            {["all", "malicious", "legitimate"].map((k) => (
              <button key={k} className={`chip ${filter === k ? "on" : ""}`} onClick={() => setFilter(k)}>{k}</button>
            ))}
            <button className="btn btn-quiet push" onClick={download}>Download CSV</button>
          </div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>URL</th><th>Verdict</th><th className="num">LightGBM</th><th className="num">CNN</th></tr></thead>
              <tbody>
                {shown.map((r) => (
                  <tr key={r.url}>
                    <td className="mono url-cell" title={r.url}>{r.url}</td>
                    <td><span className={`pill ${r.verdict === "malicious" ? "mal" : "leg"}`}>{r.verdict}</span></td>
                    <td className="num mono">{(r.probability * 100).toFixed(1)}%</td>
                    <td className="num mono">{(r.cnn_probability * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
