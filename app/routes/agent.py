import logging

from fastapi import APIRouter, HTTPException

from app.schemas.agent import AgentRunRequest, AgentRunResponse
from app.services.llm import LLMConfigurationError, LLMError

router = APIRouter(prefix="/agent", tags=["research agent"])
logger = logging.getLogger(__name__)


@router.post("/run", response_model=AgentRunResponse)
async def run_agent(request: AgentRunRequest) -> AgentRunResponse:
    try:
        from app.services.agent_graph import run_research_agent
    except ModuleNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="The research agent is unavailable right now.",
        ) from exc

    try:
        result = await run_research_agent(request)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=f"Agent model error: {exc}") from exc
    except Exception as exc:
        logger.exception("Agent workflow failed")
        raise HTTPException(
            status_code=500,
            detail="The research agent couldn't complete this request. Please try again.",
        ) from exc

    return AgentRunResponse(
        plan=result["plan"],
        answer=result["answer"],
        tool_events=result.get("tool_events", []),
        tool_call_count=result.get("tool_call_count", 0),
        stop_reason=result.get("stop_reason", "completed"),
        model=result["model"],
        sources=result.get("sources", []),
        citation_warnings=result.get("citation_warnings", []),
    )
