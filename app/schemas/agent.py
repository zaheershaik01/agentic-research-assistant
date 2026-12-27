"""Request and response models for bounded research-agent runs."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class AgentRunRequest(BaseModel):
    """Settings for one agent run; tool access is explicitly limited by the user."""

    goal: str = Field(min_length=8, max_length=4000)
    use_knowledge_base: bool = True
    use_web_search: bool = True
    max_tool_calls: int = Field(default=6, ge=1, le=12)
    top_k: int = Field(default=4, ge=1, le=8)
    retrieval_mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    rerank: bool = True

    @model_validator(mode="after")
    def require_a_tool(self) -> "AgentRunRequest":
        """Require an enabled source so the agent can gather evidence."""
        if not self.use_knowledge_base and not self.use_web_search:
            raise ValueError("Enable local paper search, web search, or both.")
        return self


class AgentToolEvent(BaseModel):
    """A visible record of one attempted function call and its output."""

    name: str
    arguments: dict[str, Any]
    output: str
    source_ids: list[str] = Field(default_factory=list)
    status: Literal["ok", "error", "limit"]


class AgentSource(BaseModel):
    """A source returned by an agent tool and used to validate citation IDs."""

    id: str
    source_type: Literal["uploaded_papers", "web"]
    title: str
    filename: str | None = None
    page: int | None = None
    url: str | None = None
    excerpt: str | None = None
    snippet: str | None = None


class AgentRunResponse(BaseModel):
    """Visible plan, answer, citation check, source map, and tool trace."""

    plan: list[str]
    answer: str
    tool_events: list[AgentToolEvent]
    tool_call_count: int
    stop_reason: Literal["completed", "tool_limit"]
    model: str
    sources: list[AgentSource] = Field(default_factory=list)
    citation_warnings: list[str] = Field(default_factory=list)
