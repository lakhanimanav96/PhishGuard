export default function ModelMeter({ name, p }) {
  const pct = Math.round(p * 1000) / 10;
  return (
    <div className="meter">
      <div className="meter-head">
        <span>{name}</span>
        <strong className="mono">{pct}% malicious</strong>
      </div>
      <div className="meter-track">
        <span className={`meter-fill ${p >= 0.5 ? "mal" : "leg"}`} style={{ width: `${Math.max(pct, 0.8)}%` }} />
        <span className="meter-tick" title="decision threshold 50%" />
      </div>
    </div>
  );
}
