import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import { fetchAgents, getDemoToken, runAgent } from "./api/client";

vi.mock("./api/client", () => ({
  getApiBaseUrl: () => "http://localhost:3001",
  fetchAgents: vi.fn().mockResolvedValue({
    agents: [
      {
        id: "code-assistant",
        name: "Code Assistant",
        description: "Developer help",
        inputPlaceholder: "Ask code",
        outputMode: "code",
        exampleInput: "Write a function",
        accessMode: "direct",
        agentCard: {
          persona: "Developer-focused engineering copilot",
          systemPrompt: "System prompt",
        },
      },
    ],
  }),
  getDemoToken: vi.fn().mockResolvedValue({
    access_token: "demo-token",
  }),
  runAgent: vi.fn().mockResolvedValue({
    output: "```js\nconst x = 1;\n```",
  }),
  runBenchmark: vi.fn().mockResolvedValue({
    a2a: { average_accuracy: 0.8, average_latency_ms: 300, average_tokens: 500 },
    baseline: { average_accuracy: 0.7, average_latency_ms: 220, average_tokens: 430 },
  }),
}));

describe("App", () => {
  let writeTextMock;

  beforeEach(() => {
    writeTextMock = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: {
        writeText: writeTextMock,
      },
    });
  });

  it("renders the marketplace grid", async () => {
    render(<App />);
    expect(screen.getByText(/loading marketplace/i)).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText("Code Assistant")).toBeInTheDocument();
    });
  });

  it("runs an agent from the card", async () => {
    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("Code Assistant")).toBeInTheDocument();
    });

    const button = screen.getByRole("button", { name: /run agent/i });
    await user.click(button);

    await waitFor(() => {
      expect(screen.getByText(/const x = 1/i)).toBeInTheDocument();
    });
  });

  it("shows a load error if the API fails", async () => {
    fetchAgents.mockRejectedValueOnce(new Error("Backend unavailable"));

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/backend unavailable/i)).toBeInTheDocument();
    });
  });

  it("requests a demo token on load", async () => {
    render(<App />);

    await waitFor(() => {
      expect(getDemoToken).toHaveBeenCalled();
    });
  });
});
