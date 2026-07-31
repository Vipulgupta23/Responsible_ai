import { describe, expect, it } from "vitest";

import { buildCurlSnippet, buildFetchSnippet } from "./snippets";

describe("snippet helpers", () => {
  it("builds a curl snippet", () => {
    const snippet = buildCurlSnippet(
      "http://localhost:3001",
      "code-assistant",
      "Write a debounce function",
    );

    expect(snippet).toContain("/agent/code-assistant/run");
    expect(snippet).toContain("Write a debounce function");
    expect(snippet).toContain("Authorization: Bearer YOUR_TOKEN");
  });

  it("builds a fetch snippet", () => {
    const snippet = buildFetchSnippet(
      "http://localhost:3001",
      "resume-analyzer",
      "Analyze this resume",
    );

    expect(snippet).toContain('fetch("http://localhost:3001/agent/resume-analyzer/run"');
    expect(snippet).toContain("Analyze this resume");
    expect(snippet).toContain("Authorization");
  });
});
