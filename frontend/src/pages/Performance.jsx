import { useEffect, useState } from "react";
import { getMetrics, getShapImportance } from "../services/api.js";
import IntervalChart from "../components/IntervalChart.jsx";

const fmt = (v, d = 4) => (v == null ? "n/a" : Number(v).toFixed(d));
const PRETTY = { path_length: "Path length", https_flag: "Uses HTTPS", percentage_numeric_chars: "Share of digits", tld_popularity: "Popular TLD", has_ip_address: "Raw IP address", number_of_digits: "Number of digits", dot_count: "Number of dots", token_count: "Number of tokens", subdomain_count: "Subdomains", suspicious_file_extension: "Executable extension" };

export default function Performance() {
  const [m, setM] = useState(null);
  const [shap, setShap] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    getMetrics().then(setM).catch((e) => setError(e.message));
    getShapImportance().then(setShap).catch(() => {});
  }, []);

  if (error) return <p className="error">{error}</p>;
  if (!m) return <p className="muted">Loading results…</p>;

  const base = m.models.find((x) => x.name.startsWith("Baseline"));
  const rows = (view) => m.models.map((x) => ({ name: x.name, value: x[view].f1, lo: x[view].f1_lo, hi: x[view].f1_hi }));
  const sh = shap?.subsets?.["All test URLs"]?.slice(0, 8) ?? [];
  const shMax = sh[0]?.mean_abs_shap || 1;

  return (
    <section>
      <h1>How well does it work?</h1>
      <p className="lede">
        On the full held-out test set every model scores about 99.6% to 99.9% F1, but a depth-1 decision tree already reaches {fmt(base?.full.f1, 3)}.
        For that reason the results are shown with confidence intervals, and with a harder stress set.
      </p>

      <h2>Full test set</h2>
      <p className="small muted">{m.models[0].full.n.toLocaleString()} URLs, grouped by registered domain so no domain appears in both training and test. Malicious is the positive class.</p>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Model</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">F1</th><th className="num">ROC-AUC</th><th className="num">PR-AUC</th><th className="num">False pos.</th><th className="num">False neg.</th></tr></thead>
          <tbody>
            {m.models.map((x) => (
              <tr key={x.name}>
                <td>{x.name}</td>
                <td className="num mono">{fmt(x.full.precision)}</td><td className="num mono">{fmt(x.full.recall)}</td>
                <td className="num mono">{fmt(x.full.f1)}</td><td className="num mono">{fmt(x.full.roc_auc)}</td><td className="num mono">{fmt(x.full.pr_auc)}</td>
                <td className="num mono">{x.full.fp}</td><td className="num mono">{x.full.fn}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h2>Full test set, F1 with 95% intervals</h2>
      <IntervalChart rows={rows("full")} domain={[0.99, 1]} label="Full-set F1" />
      <p className="small muted">Whiskers that overlap mean the data cannot separate those models. No model is clearly better than another on this data.</p>

      <h2>Stress set: URLs where the usual shortcut fails</h2>
      <p className="small muted">
        {m.models[0].shortcut_breakers.n} test URLs: legitimate links that have a path, and malicious ones that look like plain homepages. With so few rows the intervals are wide. Whiskers show the 95% range from resampling whole domains.
      </p>
      <IntervalChart rows={rows("shortcut_breakers")} domain={[0, 1]} label="Stress-set F1" />

      {sh.length > 0 && (
        <>
          <h2>What the LightGBM model relies on</h2>
          <p className="small muted">Average absolute SHAP value over the test set. Path length and HTTPS dominate, which is the shortcut in the data.</p>
          <div className="importance">
            {sh.map((s) => (
              <div className="imp-row" key={s.feature}>
                <span>{PRETTY[s.feature] ?? s.feature}</span>
                <span className="imp-track"><span className="imp-fill" style={{ width: `${(s.mean_abs_shap / shMax) * 100}%` }} /></span>
                <span className="mono">{s.mean_abs_shap.toFixed(2)}</span>
              </div>
            ))}
          </div>
        </>
      )}
    </section>
  );
}
