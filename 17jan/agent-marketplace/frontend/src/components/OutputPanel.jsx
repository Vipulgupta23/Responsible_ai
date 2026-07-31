import CodeBlock from "./CodeBlock";

function extractCodeFence(text) {
  const match = text.match(/```(?:\w+)?\n([\s\S]*?)```/);
  if (!match) {
    return null;
  }

  return {
    code: match[1].trim(),
    explanation: text.replace(match[0], "").trim(),
  };
}

export default function OutputPanel({ output, outputMode, error, loading }) {
  if (loading) {
    return (
      <div className="rounded-2xl border border-white/10 bg-white/5 p-4 text-sm text-mist/70">
        Running agent...
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-2xl border border-coral/40 bg-coral/10 p-4 text-sm text-coral">
        {error}
      </div>
    );
  }

  if (!output) {
    return (
      <div className="rounded-2xl border border-dashed border-white/10 bg-white/5 p-4 text-sm text-mist/50">
        Output will appear here.
      </div>
    );
  }

  if (outputMode === "code") {
    const parsed = extractCodeFence(output);

    if (parsed) {
      return (
        <div className="space-y-4">
          <CodeBlock code={parsed.code} />
          {parsed.explanation ? (
            <div className="rounded-2xl border border-white/10 bg-white/5 p-4 text-sm leading-6 text-mist/85">
              {parsed.explanation}
            </div>
          ) : null}
        </div>
      );
    }
  }

  return (
    <div className="whitespace-pre-wrap rounded-2xl border border-white/10 bg-white/5 p-4 text-sm leading-6 text-mist/85">
      {output}
    </div>
  );
}
