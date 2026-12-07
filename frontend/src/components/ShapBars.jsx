// Diverging bars: left = pushes toward "legitimate", right = pushes toward "malicious".
export default function ShapBars({ factors }) {
  if (!factors?.length) return null;
  const max = Math.max(...factors.map((f) => Math.abs(f.shap)), 1e-9);
  return (
    <div className="shap" role="list">
      <div className="shap-axis">
        <span>toward legitimate</span>
        <span>toward malicious</span>
      </div>
      {factors.map((f) => {
        const w = (Math.abs(f.shap) / max) * 50;
        const mal = f.shap > 0;
        return (
          <div className="shap-row" role="listitem" key={f.feature}>
            <div className="shap-label">
              <span>{f.label}</span>
              <span className="muted mono">{Number.isInteger(f.value) ? f.value : f.value.toFixed(2)}</span>
            </div>
            <div className="shap-track" title={`${f.shap > 0 ? "+" : ""}${f.shap.toFixed(2)} log-odds`}>
              <span className="shap-mid" />
              <span className={`shap-bar ${mal ? "mal" : "leg"}`} style={{ width: `${w}%`, [mal ? "left" : "right"]: "50%" }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}
