import AgentCard from "./AgentCard";

export default function AgentGrid({ agents, apiBaseUrl, token }) {
  return (
    <div className="grid gap-6 lg:grid-cols-3">
      {agents.map((agent) => (
        <AgentCard key={agent.id} agent={agent} apiBaseUrl={apiBaseUrl} token={token} />
      ))}
    </div>
  );
}
