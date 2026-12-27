from fastapi import APIRouter, HTTPException

from app import settings
from app.schemas.qa import QuestionRequest, QuestionResponse
from app.services.conversation import history_messages
from app.services.llm import LLMConfigurationError, LLMError, answer_question

router = APIRouter(tags=["question answering"])


@router.post("/qa", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest) -> QuestionResponse:
    try:
        system_prompt = None if settings.PUBLIC_DEMO else request.system_prompt
        answer, model = await answer_question(request.question, system_prompt, history_messages(request.history))
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return QuestionResponse(answer=answer, model=model)
