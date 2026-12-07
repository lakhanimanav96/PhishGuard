const BASE = import.meta.env.VITE_API_BASE || "";

async function request(path, options) {
  let res;
  try {
    res = await fetch(BASE + path, options);
  } catch {
    throw new Error("Cannot reach the PhishGuard API. Start it with: uvicorn backend.main:app --port 8000");
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (Array.isArray(body.detail)) detail = body.detail.map((d) => d.msg.replace("Value error, ", "")).join(". ");
      else if (body.detail) detail = body.detail;
    } catch { /* keep default message */ }
    throw new Error(detail);
  }
  return res.json();
}

const post = (path, body) =>
  request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const predict = (url) => post("/api/predict", { url, explain: true });
export const predictBatch = (urls) => post("/api/predict/batch", { urls });
export const getMetrics = () => request("/api/metrics");
export const getModelInfo = () => request("/api/model-info");
export const getShapImportance = () => request("/api/shap-importance");
