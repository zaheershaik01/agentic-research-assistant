from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000, description="Question for the language model")
    system_prompt: str | None = Field(
        default=None,
        max_length=4000,
        description="Optional system instruction; a safe default is used when omitted",
    )


class QuestionResponse(BaseModel):
    answer: str
    model: str
