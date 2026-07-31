import { useMemo, useState } from "react";

import { runAgent } from "../api/client";
import { buildCurlSnippet, buildFetchSnippet } from "../utils/snippets";

export function useAgentRunner(agent, apiBaseUrl, token) {
  const [input, setInput] = useState(agent.exampleInput || "");
  const [output, setOutput] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const snippets = useMemo(
    () => ({
      curl: buildCurlSnippet(apiBaseUrl, agent.id, input || agent.exampleInput || ""),
      fetch: buildFetchSnippet(apiBaseUrl, agent.id, input || agent.exampleInput || ""),
    }),
    [agent.exampleInput, agent.id, apiBaseUrl, input],
  );

  async function execute() {
    if (!token) {
      setError("Demo token unavailable. Refresh or check the backend auth endpoint.");
      setOutput("");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const response = await runAgent(agent.id, input, token);
      setOutput(response.output);
    } catch (runError) {
      setError(runError.message || "Unable to run agent");
      setOutput("");
    } finally {
      setLoading(false);
    }
  }

  async function copySnippet(kind) {
    await navigator.clipboard.writeText(snippets[kind]);
  }

  return {
    input,
    output,
    error,
    loading,
    setInput,
    execute,
    snippets,
    copySnippet,
  };
}
