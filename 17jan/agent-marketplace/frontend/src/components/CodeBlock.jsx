export default function CodeBlock({ code }) {
  return (
    <pre className="overflow-x-auto rounded-2xl border border-white/10 bg-ink-950/[0.8] p-4 font-mono text-sm text-seafoam">
      <code>{code}</code>
    </pre>
  );
}
