"""Pydantic schemas shared across direct and A2A flows."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class AgentRunRequest(BaseModel):
    input: str = Field(min_length=1)


class TokenRequest(BaseModel):
    username: str
    scopes: List[str] = Field(default_factory=lambda: ["run:agent", "orchestrate", "benchmark:run"])


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class AuthMetadata(BaseModel):
    scheme: str = "bearer-jwt"
    issuer: str
    audience: str
    required_scopes: List[str] = Field(default_factory=list)


class PersonaInfo(BaseModel):
    name: str
    role: str
    style: str
    goals: List[str] = Field(default_factory=list)


class MemoryPolicy(BaseModel):
    storage: str
    summary: str
    max_snippets: int = 5


class ContextSource(BaseModel):
    name: str
    description: str


class KnowledgeScope(BaseModel):
    database: str
    table_allowlist: List[str] = Field(default_factory=list)
    business_rules: List[str] = Field(default_factory=list)


class ToolInfo(BaseModel):
    name: str
    description: str


class A2AAgentCard(BaseModel):
    agent_id: str
    name: str
    description: str
    version: str
    url: str
    visibility: Literal["private", "public"]
    auth: AuthMetadata
    persona: PersonaInfo
    memory: MemoryPolicy
    context: List[ContextSource]
    knowledge: KnowledgeScope
    tools: List[ToolInfo]
    capabilities: List[str] = Field(default_factory=list)
    input_schema: Dict[str, Any] = Field(default_factory=dict)
    output_schema: Dict[str, Any] = Field(default_factory=dict)


class TaskEnvelope(BaseModel):
    task_id: str
    conversation_id: str
    user_query: str
    task_type: str
    context: Dict[str, Any] = Field(default_factory=dict)
    memory_snippets: List[str] = Field(default_factory=list)
    caller: str
    auth_token: Optional[str] = None


class TaskResult(BaseModel):
    task_id: str
    agent_id: str
    status: Literal["ok", "error"]
    answer: str
    structured_data: Dict[str, Any] = Field(default_factory=dict)
    tool_trace: List[Dict[str, Any]] = Field(default_factory=list)
    citations: List[str] = Field(default_factory=list)
    token_usage: Dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0
    error: Optional[str] = None


class OrchestrateRequest(BaseModel):
    query: str
    conversation_id: str = "default-conversation"
    mode: Literal["a2a", "baseline"] = "a2a"
    target_agent_id: Optional[str] = None


class OrchestrateResponse(BaseModel):
    mode: str
    answer: str
    agent_results: List[TaskResult] = Field(default_factory=list)
    token_usage: Dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0


class DirectAgentRunResponse(BaseModel):
    agentId: str
    name: str
    input: str
    output: str
    model: str
    timingMs: int
    accessMode: Literal["direct", "orchestrated"]
    apiExamples: Dict[str, str]
    metadata: Dict[str, Any] = Field(default_factory=dict)


class BenchmarkQuestion(BaseModel):
    id: int
    category: str
    question: str
    expected_answer: str
    keywords: List[str] = Field(default_factory=list)
    numeric_targets: List[float] = Field(default_factory=list)


class BenchmarkRunRequest(BaseModel):
    mode: Literal["a2a", "baseline", "both"] = "both"
    question_file: str = "questions.json"


class BenchmarkRow(BaseModel):
    question_id: int
    mode: str
    category: str
    question: str
    response: str
    accuracy: float
    latency_ms: float
    estimated_tokens: int
    error: Optional[str] = None


class BenchmarkSummary(BaseModel):
    rows: List[BenchmarkRow]
    average_accuracy: float
    average_latency_ms: float
    average_tokens: float


class MarketplaceAgent(BaseModel):
    id: str
    name: str
    description: str
    inputPlaceholder: str
    outputMode: str
    exampleInput: str
    apiPath: str
    accessMode: Literal["direct", "orchestrated"]
    requiresAuth: bool = True
    benchmarkEligible: bool = False
    targetAgentId: Optional[str] = None
    agentCard: Dict[str, Any]


class ErrorResponse(BaseModel):
    error: Dict[str, Any]
