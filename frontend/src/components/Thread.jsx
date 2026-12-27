import { useCallback, useMemo, useState } from "react";
import { History, MessageSquarePlus } from "lucide-react";
import { plural } from "../hooks.js";
import Markdown from "./LazyMarkdown.jsx";
import { Card, Collapsible } from "./ui.jsx";

export function toHistory(messages) {
  return messages.slice(-6).map(({ role, content }) => ({ role, content: String(content).slice(0, 4000) }));
}

export function useThread() {
  const [turns, setTurns] = useState([]);
  const add = useCallback((question, answer) => setTurns((current) => [...current, { question, answer }]), []);
  const reset = useCallback(() => setTurns([]), []);
  const history = useMemo(
    () =>
      toHistory(
        turns.flatMap(({ question, answer }) => [
          { role: "user", content: question },
          { role: "assistant", content: answer },
        ])
      ),
    [turns]
  );
  return { turns, add, reset, history };
}

export default function ThreadCard({ thread, hideLatest }) {
  if (!thread.turns.length) return null;
  const earlier = hideLatest ? thread.turns.slice(0, -1) : thread.turns;
  return (
    <Card className="thread-card">
      <div className="thread-head">
        <History size={15} />
        <span>Conversation · {plural(thread.turns.length, "question")}</span>
        <button type="button" className="link-btn" onClick={thread.reset}>
          <MessageSquarePlus size={13} /> New conversation
        </button>
      </div>
      {earlier.length > 0 && (
        <Collapsible title="Earlier in this conversation" badge={earlier.length}>
          {earlier.map((turn, index) => (
            <div className="thread-turn" key={index}>
              <p className="thread-question">{turn.question}</p>
              <Markdown>{turn.answer}</Markdown>
            </div>
          ))}
        </Collapsible>
      )}
    </Card>
  );
}
