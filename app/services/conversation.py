from typing import Any

from app.schemas.conversation import ChatTurn

HISTORY_TURNS = 6
HISTORY_CHARS = 1500


def _trim(text: str) -> str:
    text = text.strip()
    return text if len(text) <= HISTORY_CHARS else text[:HISTORY_CHARS].rstrip() + " …"


def recent_turns(history: list[ChatTurn]) -> list[ChatTurn]:
    return history[-HISTORY_TURNS:]


def history_messages(history: list[ChatTurn]) -> list[dict[str, Any]]:
    return [{"role": turn.role, "content": _trim(turn.content)} for turn in recent_turns(history)]


def history_text(history: list[ChatTurn]) -> str:
    lines = [f"{'User' if turn.role == 'user' else 'Assistant'}: {_trim(turn.content)}" for turn in recent_turns(history)]
    return "\n\n".join(lines)


def retrieval_query(question: str, history: list[ChatTurn]) -> str:
    previous = [turn.content.strip() for turn in recent_turns(history) if turn.role == "user"]
    if not previous:
        return question
    return f"{previous[-1][:600]}\n{question}"
