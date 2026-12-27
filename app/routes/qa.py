"""HTTP route: validate a question, call the service layer, return JSON."""

from fastapi import APIRouter, HTTPException

from app.schemas.qa import QuestionRequest, QuestionResponse
from app.services.llm import LLMConfigurationError, LLMError, answer_question

router = APIRouter(tags=["question answering"])


@router.post("/qa", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest) -> QuestionResponse:
    # Keep HTTP-specific error responses here; provider logic stays in the service.
    try:
        answer, model = await answer_question(request.question, request.system_prompt)
    except LLMConfigurationError as exc:
        # A missing local setting is a service configuration problem (503).
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        # Do not expose provider response bodies or secrets to API clients.
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return QuestionResponse(answer=answer, model=model)
