// Dot-and-whisker chart: point estimate with 95% interval. Overlapping whiskers = no clear winner.
export default function IntervalChart({ rows, domain = [0, 1], label = "F1" }) {
  const [d0, d1] = domain;
  const x = (v) => Math.min(100, Math.max(0, ((v - d0) / (d1 - d0)) * 100));
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => d0 + t * (d1 - d0));
  return (
    <div className="interval" role="img" aria-label={`${label} with 95% confidence intervals per model`}>
      {rows.map((r) => (
        <div className="interval-row" key={r.name}>
          <span className="interval-name">{r.name}</span>
          <div className="interval-plot">
            {r.lo != null && <span className="interval-whisker" style={{ left: `${x(r.lo)}%`, width: `${x(r.hi) - x(r.lo)}%` }} />}
            <span className="interval-dot" style={{ left: `${x(r.value)}%` }} />
          </div>
          <span className="mono interval-val">{r.value.toFixed(3)}</span>
        </div>
      ))}
      <div className="interval-scale">
        <span className="interval-name" />
        <div className="interval-ticks">
          {ticks.map((t) => (<span key={t} style={{ left: `${x(t)}%` }}>{t.toFixed(d1 - d0 < 0.1 ? 3 : 2)}</span>))}
        </div>
        <span className="interval-val" />
      </div>
    </div>
  );
}
