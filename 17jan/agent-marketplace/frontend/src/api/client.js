const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:3001";

async function request(path, options = {}, token) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(options.headers || {}),
    },
    ...options,
  });

  const payload = await response.json();

  if (!response.ok) {
    throw new Error(payload?.error?.message || "Request failed");
  }

  return payload;
}

export function getApiBaseUrl() {
  return API_BASE_URL;
}

export function fetchAgents() {
  return request("/marketplace/agents");
}

export function getDemoToken() {
  return request("/auth/token", {
    method: "POST",
    body: JSON.stringify({
      username: "demo",
      scopes: ["run:agent", "orchestrate", "benchmark:run"],
    }),
  });
}

export function runAgent(agentId, input, token) {
  return request(`/agent/${agentId}/run`, {
    method: "POST",
    body: JSON.stringify({ input }),
  }, token);
}

export function runBenchmark(token) {
  return request("/benchmark/run", {
    method: "POST",
    body: JSON.stringify({ mode: "both" }),
  }, token);
}
