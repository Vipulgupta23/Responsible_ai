import { useState } from "react";

import { runBenchmark } from "../api/client";

function formatNumber(value, digits = 2) {
  return Number(value || 0).toFixed(digits);
}

export default function BenchmarkPanel({ token }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleRun() {
    if (!token) {
      setError("Demo token unavailable. The benchmark API is protected.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const payload = await runBenchmark(token);
      setData(payload);
    } catch (runError) {
      setError(runError.message || "Unable to run benchmark");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="mb-10 rounded-[32px] border border-white/10 bg-white/[0.06] p-6 shadow-card">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-3xl">
          <p className="mb-2 text-xs font-semibold uppercase tracking-[0.18em] text-sand">
            A2A Comparison
          </p>
          <h2 className="font-display text-2xl font-semibold text-mist">
            Compare orchestrated A2A flow with the baseline monolith.
          </h2>
          <p className="mt-3 text-sm leading-6 text-mist/70">
            This runs the protected benchmark set and reports average accuracy, latency, and token
            usage for both modes using the same Northwind-backed specialists.
          </p>
        </div>

        <button
          className="rounded-full bg-coral px-5 py-3 text-sm font-semibold text-ink-950 transition hover:bg-sand disabled:cursor-not-allowed disabled:bg-coral/50"
          onClick={handleRun}
          disabled={loading}
        >
          {loading ? "Running benchmark..." : "Run Benchmark"}
        </button>
      </div>

      {error ? (
        <div className="mt-4 rounded-2xl border border-coral/40 bg-coral/10 p-4 text-sm text-coral">
          {error}
        </div>
      ) : null}

      {data?.a2a && data?.baseline ? (
        <div className="mt-6 grid gap-4 lg:grid-cols-3">
          <div className="rounded-2xl border border-white/10 bg-ink-950/[0.45] p-4">
            <p className="text-xs uppercase tracking-[0.16em] text-mist/55">Average Accuracy</p>
            <p className="mt-3 text-lg text-mist">A2A: {formatNumber(data.a2a.average_accuracy)}</p>
            <p className="mt-1 text-sm text-mist/70">
              Baseline: {formatNumber(data.baseline.average_accuracy)}
            </p>
          </div>
          <div className="rounded-2xl border border-white/10 bg-ink-950/[0.45] p-4">
            <p className="text-xs uppercase tracking-[0.16em] text-mist/55">Average Latency (ms)</p>
            <p className="mt-3 text-lg text-mist">A2A: {formatNumber(data.a2a.average_latency_ms)}</p>
            <p className="mt-1 text-sm text-mist/70">
              Baseline: {formatNumber(data.baseline.average_latency_ms)}
            </p>
          </div>
          <div className="rounded-2xl border border-white/10 bg-ink-950/[0.45] p-4">
            <p className="text-xs uppercase tracking-[0.16em] text-mist/55">Average Tokens</p>
            <p className="mt-3 text-lg text-mist">A2A: {formatNumber(data.a2a.average_tokens)}</p>
            <p className="mt-1 text-sm text-mist/70">
              Baseline: {formatNumber(data.baseline.average_tokens)}
            </p>
          </div>
        </div>
      ) : null}
    </section>
  );
}
