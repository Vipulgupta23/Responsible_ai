import { useEffect, useState } from "react";

import { fetchAgents, getApiBaseUrl, getDemoToken } from "./api/client";
import AgentGrid from "./components/AgentGrid";
import BenchmarkPanel from "./components/BenchmarkPanel";

const apiBaseUrl = getApiBaseUrl();

export default function App() {
  const [agents, setAgents] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [token, setToken] = useState("");
  const [tokenError, setTokenError] = useState("");

  useEffect(() => {
    let mounted = true;

    Promise.allSettled([fetchAgents(), getDemoToken()])
      .then(([agentsResult, tokenResult]) => {
        if (!mounted) {
          return;
        }

        if (agentsResult.status === "fulfilled") {
          setAgents(agentsResult.value.agents || []);
        } else {
          setError(agentsResult.reason?.message || "Failed to load agents");
        }

        if (tokenResult.status === "fulfilled") {
          setToken(tokenResult.value.access_token || "");
        } else {
          setTokenError(tokenResult.reason?.message || "Failed to get demo token");
        }
      })
      .finally(() => {
        if (mounted) {
          setLoading(false);
        }
      });

    return () => {
      mounted = false;
    };
  }, []);

  return (
    <main className="min-h-screen px-4 py-10 sm:px-6 lg:px-8">
      <div className="mx-auto max-w-7xl">
        <section className="mb-10 overflow-hidden rounded-[36px] border border-white/10 bg-mesh p-8 shadow-card">
          <div className="max-w-3xl">
            <p className="mb-4 inline-flex rounded-full border border-coral/40 bg-coral/10 px-4 py-2 text-xs font-semibold uppercase tracking-[0.24em] text-coral">
              Local-first AI agent platform
            </p>
            <h1 className="font-display text-4xl font-bold leading-tight text-mist sm:text-5xl">
              Browse, run, and integrate AI agents from one marketplace.
            </h1>
            <p className="mt-5 max-w-2xl text-base leading-7 text-mist/75">
              Each agent is available directly in the UI and through an API endpoint, powered by your
              local Ollama runtime with {`qwen2.5:1.5b`}. Protected runs use a locally issued demo
              bearer token, and the private Northwind specialists are routed through an A2A
              orchestrator.
            </p>
            <div className="mt-6 flex flex-wrap gap-3 text-sm text-mist/70">
              <span className="rounded-full border border-white/10 px-4 py-2">React + Vite</span>
              <span className="rounded-full border border-white/10 px-4 py-2">Python FastAPI</span>
              <span className="rounded-full border border-white/10 px-4 py-2">JWT auth + A2A</span>
              <span className="rounded-full border border-white/10 px-4 py-2">
                API base: {apiBaseUrl}
              </span>
            </div>
          </div>
        </section>

        {tokenError ? (
          <div className="mb-6 rounded-[24px] border border-coral/[0.35] bg-coral/10 p-4 text-sm text-coral">
            {tokenError}
          </div>
        ) : null}

        <BenchmarkPanel token={token} />

        {loading ? (
          <div className="rounded-[28px] border border-white/10 bg-white/5 p-8 text-center text-mist/70">
            Loading marketplace...
          </div>
        ) : null}

        {!loading && error ? (
          <div className="rounded-[28px] border border-coral/[0.35] bg-coral/10 p-8 text-center text-coral">
            {error}
          </div>
        ) : null}

        {!loading && !error && agents.length === 0 ? (
          <div className="rounded-[28px] border border-white/10 bg-white/5 p-8 text-center text-mist/70">
            No agents available yet.
          </div>
        ) : null}

        {!loading && !error && agents.length > 0 ? (
          <AgentGrid agents={agents} apiBaseUrl={apiBaseUrl} token={token} />
        ) : null}
      </div>
    </main>
  );
}
