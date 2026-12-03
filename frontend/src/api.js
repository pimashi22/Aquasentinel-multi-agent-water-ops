const API_BASE = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/$/, "");

async function request(path, { apiKey = "", ...options } = {}) {
  const headers = new Headers(options.headers || {});
  headers.set("Accept", "application/json");
  if (options.body) headers.set("Content-Type", "application/json");
  if (apiKey) headers.set("X-API-Key", apiKey);

  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...options, headers });
  } catch {
    throw new Error("Cannot reach AquaSentinel API. Start FastAPI on port 8010.");
  }

  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || payload.answer || `Request failed (${response.status})`);
  }
  return payload;
}

export const aquaApi = {
  health: () => request("/health"),
  chat: (message, threadId, apiKey) =>
    request("/v1/chat", {
      method: "POST",
      apiKey,
      body: JSON.stringify({ message, thread_id: threadId }),
    }),
  anomalies: (apiKey) => request("/v1/anomalies?limit=50000", { apiKey }),
  incidents: (apiKey) => request("/v1/incidents?limit=500", { apiKey }),
};
