import { useState } from "react";
import Analyze from "./pages/Analyze.jsx";
import Batch from "./pages/Batch.jsx";
import Performance from "./pages/Performance.jsx";
import About from "./pages/About.jsx";

const TABS = [
  ["check", "Check a URL", Analyze],
  ["batch", "Batch check", Batch],
  ["performance", "Model performance", Performance],
  ["about", "About and limits", About],
];

export default function App() {
  const initial = TABS.some(([id]) => id === location.hash.slice(1)) ? location.hash.slice(1) : "check";
  const [tab, setTab] = useState(initial);
  const Page = TABS.find(([id]) => id === tab)[2];
  const go = (id) => { setTab(id); history.replaceState(null, "", `#${id}`); };
  return (
    <>
      <header className="top">
        <a className="brand" href="#check" onClick={() => go("check")}>PhishGuard</a>
        <nav aria-label="Sections">
          {TABS.map(([id, label]) => (
            <button key={id} className={`tab ${tab === id ? "on" : ""}`} aria-current={tab === id ? "page" : undefined} onClick={() => go(id)}>{label}</button>
          ))}
        </nav>
      </header>
      <main><Page /></main>
      <footer className="foot">PhishGuard is a research demo trained on the LegitPhish dataset. Source on GitHub.</footer>
    </>
  );
}
