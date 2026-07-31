export function buildCurlSnippet(baseUrl, agentId, sampleInput) {
  return `curl -X POST ${baseUrl}/agent/${agentId}/run \\
  -H "Authorization: Bearer YOUR_TOKEN" \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify({ input: sampleInput })}'`;
}

export function buildFetchSnippet(baseUrl, agentId, sampleInput) {
  return `fetch("${baseUrl}/agent/${agentId}/run", {
  method: "POST",
  headers: {
    "Authorization": "Bearer YOUR_TOKEN",
    "Content-Type": "application/json"
  },
  body: JSON.stringify({ input: ${JSON.stringify(sampleInput)} })
}).then((response) => response.json());`;
}
