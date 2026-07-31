import OutputPanel from "./OutputPanel";
import { useAgentRunner } from "../hooks/useAgentRunner";

function renderPersona(card) {
  if (!card?.persona) {
    return null;
  }

  if (typeof card.persona === "string") {
    return <p>{card.persona}</p>;
  }

  return (
    <div className="space-y-2">
      <p>
        {card.persona.name} | {card.persona.role}
      </p>
      <p>{card.persona.style}</p>
      {card.persona.goals?.length ? (
        <ul className="list-disc space-y-1 pl-5">
          {card.persona.goals.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

export default function AgentCard({ agent, apiBaseUrl, token }) {
  const { input, output, error, loading, setInput, execute, snippets, copySnippet } =
    useAgentRunner(agent, apiBaseUrl, token);

  const card = agent.agentCard || {};

  return (
    <article className="flex h-full flex-col rounded-[28px] border border-white/10 bg-white/[0.08] p-6 shadow-card backdrop-blur">
      <div className="mb-4 flex items-start justify-between gap-3">
        <div>
          <p className="mb-2 inline-flex rounded-full border border-seafoam/30 bg-seafoam/10 px-3 py-1 text-xs font-medium uppercase tracking-[0.18em] text-seafoam">
            {agent.accessMode === "orchestrated" ? "A2A specialist" : agent.outputMode}
          </p>
          <h2 className="font-display text-2xl font-semibold text-mist">{agent.name}</h2>
        </div>
      </div>

      <p className="mb-5 text-sm leading-6 text-mist/72">{agent.description}</p>
      <p className="mb-4 text-xs uppercase tracking-[0.16em] text-mist/55">
        Access: {agent.accessMode} | Auth: bearer token required
      </p>

      <textarea
        className="min-h-36 w-full rounded-2xl border border-white/10 bg-ink-950/[0.55] p-4 text-sm text-mist outline-none transition focus:border-seafoam/[0.6]"
        value={input}
        onChange={(event) => setInput(event.target.value)}
        placeholder={agent.inputPlaceholder}
      />

      <div className="mt-4 flex flex-wrap gap-3">
        <button
          className="rounded-full bg-seafoam px-5 py-3 text-sm font-semibold text-ink-950 transition hover:bg-mist disabled:cursor-not-allowed disabled:bg-seafoam/[0.55]"
          onClick={execute}
          disabled={loading}
        >
          {loading ? "Running..." : "Run Agent"}
        </button>
        <button
          className="rounded-full border border-white/[0.12] px-4 py-3 text-sm text-mist/85 transition hover:border-coral/[0.45] hover:text-coral"
          onClick={() => copySnippet("curl")}
        >
          Copy curl
        </button>
        <button
          className="rounded-full border border-white/[0.12] px-4 py-3 text-sm text-mist/85 transition hover:border-sand/[0.45] hover:text-sand"
          onClick={() => copySnippet("fetch")}
        >
          Copy fetch()
        </button>
      </div>

      <div className="mt-6 flex-1 space-y-4">
        <OutputPanel
          output={output}
          outputMode={agent.outputMode}
          error={error}
          loading={loading}
        />

        <details className="rounded-2xl border border-white/10 bg-white/5 p-4">
          <summary className="cursor-pointer text-sm font-medium text-mist">Agent card</summary>
          <div className="mt-4 space-y-4 text-sm text-mist/80">
            <div>
              <p className="mb-1 text-xs uppercase tracking-[0.16em] text-mist/55">Persona</p>
              {renderPersona(card)}
            </div>
            {card.bestFor?.length ? (
              <div>
                <p className="mb-1 text-xs uppercase tracking-[0.16em] text-mist/55">Best For</p>
                <ul className="list-disc space-y-1 pl-5">
                  {card.bestFor.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            ) : null}
            {card.strengths?.length ? (
              <div>
                <p className="mb-1 text-xs uppercase tracking-[0.16em] text-mist/55">Strengths</p>
                <ul className="list-disc space-y-1 pl-5">
                  {card.strengths.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            ) : null}
            {card.capabilities?.length ? (
              <div>
                <p className="mb-1 text-xs uppercase tracking-[0.16em] text-mist/55">Capabilities</p>
                <ul className="list-disc space-y-1 pl-5">
                  {card.capabilities.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            ) : null}
            {card.tools?.length ? (
              <div>
                <p className="mb-1 text-xs uppercase tracking-[0.16em] text-mist/55">Tools</p>
                <ul className="list-disc space-y-1 pl-5">
                  {card.tools.map((item) => (
                    <li key={item.name || item}>{item.name ? `${item.name}: ${item.description}` : item}</li>
                  ))}
                </ul>
              </div>
            ) : null}
            {card.memory ? (
              <div>
                <p className="mb-1 text-xs uppercase tracking-[0.16em] text-mist/55">Memory</p>
                <p>{card.memory.summary || card.memory.storage}</p>
              </div>
            ) : null}
            {card.context?.length ? (
              <div>
                <p className="mb-1 text-xs uppercase tracking-[0.16em] text-mist/55">Context</p>
                <ul className="list-disc space-y-1 pl-5">
                  {card.context.map((item) => (
                    <li key={item.name}>{item.name}: {item.description}</li>
                  ))}
                </ul>
              </div>
            ) : null}
            {card.knowledge ? (
              <div>
                <p className="mb-1 text-xs uppercase tracking-[0.16em] text-mist/55">Knowledge</p>
                <p className="mb-2">{card.knowledge.database}</p>
                <ul className="list-disc space-y-1 pl-5">
                  {(card.knowledge.table_allowlist || []).map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            ) : null}
            {card.systemPrompt ? (
              <div>
                <p className="mb-1 text-xs uppercase tracking-[0.16em] text-mist/55">System Prompt</p>
                <pre className="overflow-x-auto rounded-2xl bg-ink-950/[0.85] p-4 font-mono text-xs text-mist/75">
                  <code>{card.systemPrompt}</code>
                </pre>
              </div>
            ) : null}
            <div>
              <p className="mb-1 text-xs uppercase tracking-[0.16em] text-mist/55">Raw Card JSON</p>
              <pre className="overflow-x-auto rounded-2xl bg-ink-950/[0.85] p-4 font-mono text-xs text-mist/75">
                <code>{JSON.stringify(card, null, 2)}</code>
              </pre>
            </div>
          </div>
        </details>

        <details className="rounded-2xl border border-white/10 bg-ink-950/[0.35] p-4">
          <summary className="cursor-pointer text-sm font-medium text-mist">API examples</summary>
          <div className="mt-4 space-y-4">
            <div>
              <p className="mb-2 text-xs uppercase tracking-[0.16em] text-mist/55">curl</p>
              <pre className="overflow-x-auto rounded-2xl bg-ink-950/[0.85] p-4 font-mono text-xs text-seafoam">
                <code>{snippets.curl}</code>
              </pre>
            </div>
            <div>
              <p className="mb-2 text-xs uppercase tracking-[0.16em] text-mist/55">fetch</p>
              <pre className="overflow-x-auto rounded-2xl bg-ink-950/[0.85] p-4 font-mono text-xs text-sand">
                <code>{snippets.fetch}</code>
              </pre>
            </div>
          </div>
        </details>
      </div>
    </article>
  );
}
