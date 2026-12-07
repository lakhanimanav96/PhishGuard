import { useState } from "react";
import { predict } from "../services/api.js";
import UrlAnatomy from "../components/UrlAnatomy.jsx";
import ShapBars from "../components/ShapBars.jsx";
import ModelMeter from "../components/ModelMeter.jsx";

const EXAMPLES = [
  { label: "Plain homepage", url: "https://www.wikipedia.org" },
  { label: "Raw IP with executable", url: "http://185.215.113.117/dobre/processclass.exe" },
  { label: "Look-alike login page", url: "https://secure-login.paypa1-verify.com/account/update?session=88213" },
  { label: "Legitimate deep link", url: "https://stackoverflow.com/questions/11227809/why-is-processing-a-sorted-array-faster" },
];

const HEADLINE = { high: "Likely malicious", uncertain: "Uncertain", low: "Likely legitimate" };

export default function Analyze() {
  const [url, setUrl] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [res, setRes] = useState(null);

  async function run(value) {
    const target = (value ?? url).trim();
    if (!target) { setError("Enter a URL to check, for example https://example.com"); return; }
    setBusy(true); setError("");
    try { setRes(await predict(target)); }
    catch (e) { setError(e.message); setRes(null); }
    finally { setBusy(false); }
  }

  return (
    <section>
      <h1>Is this link safe to open?</h1>
      <p className="lede">
        Paste a URL. PhishGuard reads only the characters of the address, never visits the page, and shows which parts of the URL moved its decision.
      </p>

      <div className="search">
        <input
          type="text" inputMode="url" spellCheck="false" autoComplete="off" value={url} placeholder="https://example.com/login"
          onChange={(e) => setUrl(e.target.value)} onKeyDown={(e) => e.key === "Enter" && run()}
          aria-label="URL to check" className="mono"
        />
        <button className="btn" onClick={() => run()} disabled={busy}>{busy ? "Checking…" : "Check URL"}</button>
      </div>
      <div className="examples">
        <span className="muted">Try</span>
        {EXAMPLES.map((e) => (
          <button key={e.url} className="chip" onClick={() => { setUrl(e.url); run(e.url); }}>{e.label}</button>
        ))}
      </div>

      {error && <p className="error" role="alert">{error}</p>}

      {res && (
        <div className="result" aria-live="polite">
          <UrlAnatomy url={res.normalized_url} />

          <div className={`verdict ${res.risk_level}`}>
            <h2>{HEADLINE[res.risk_level]}</h2>
            <p>
              {res.verdict === "malicious"
                ? "The LightGBM model puts this URL on the malicious side."
                : "The LightGBM model puts this URL on the legitimate side."}
              {" "}{res.models.agree ? "The character CNN agrees." : "The character CNN disagrees, so treat this as uncertain."}
            </p>
          </div>

          <div className="two-col">
            <div>
              <h3>Model scores</h3>
              <ModelMeter name="LightGBM (verdict)" p={res.models.lightgbm} />
              <ModelMeter name="Character CNN (second opinion)" p={res.models.cnn} />
            </div>
            <div>
              <h3>What moved the LightGBM score</h3>
              <ShapBars factors={res.explanation?.factors} />
              <p className="small muted">SHAP values in log-odds. Wider bars mean a bigger push.</p>
            </div>
          </div>

          {res.notes.length > 0 && <ul className="notes">{res.notes.map((n) => <li key={n}>{n}</li>)}</ul>}

          <details className="features">
            <summary>Extracted URL features</summary>
            <dl>
              {Object.entries(res.features).map(([k, v]) => (<div key={k}><dt>{k.replaceAll("_", " ")}</dt><dd className="mono">{v}</dd></div>))}
            </dl>
          </details>
        </div>
      )}
    </section>
  );
}
