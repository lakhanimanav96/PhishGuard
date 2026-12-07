import { useEffect, useState } from "react";
import { getModelInfo } from "../services/api.js";

export default function About() {
  const [info, setInfo] = useState(null);
  useEffect(() => { getModelInfo().then(setInfo).catch(() => {}); }, []);
  return (
    <section>
      <h1>How it works, and where it breaks</h1>
      <p className="lede">PhishGuard looks only at the text of a URL. It never opens the link.</p>

      <h2>Two models</h2>
      <p>
        A LightGBM model scores 16 hand-built features such as URL length, digits, subdomains, HTTPS and path length, and gives the verdict.
        SHAP values show which features pushed its score up or down.
        A small character-level convolutional network reads the URL one character at a time and acts as a second opinion.
        When the two disagree, the result is marked uncertain.
        {info && <> The CNN has {info.cnn_parameters.toLocaleString()} parameters and reads up to {info.max_url_chars} characters.</>}
      </p>

      <h2>Limitations</h2>
      <ul className="limits">
        {(info?.limitations ?? []).map((l) => <li key={l}>{l}</li>)}
      </ul>
      <p className="small muted">This is a research and portfolio project. Do not use it as the only protection against phishing.</p>
    </section>
  );
}
