import { useEffect, useRef, useState } from "react";
import { ArrowUp, Bot, Check, Copy, FileSearch, GitCompareArrows, Square, WandSparkles } from "lucide-react";
import { apiRequest } from "../api.js";
import { formatElapsed, useRequest } from "../hooks.js";
import Logo from "../components/Logo.jsx";
import Markdown from "../components/LazyMarkdown.jsx";
import { Alert } from "../components/ui.jsx";

const SHORTCUTS = [
  { label: "Summarize a PDF", icon: WandSparkles, target: "documents:summarize" },
  { label: "Ask my library", icon: FileSearch, target: "documents:ask" },
  { label: "Compare papers", icon: GitCompareArrows, target: "compare" },
  { label: "Research agent", icon: Bot, target: "agent" },
];

function CopyButton({ text }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      className="icon-btn subtle"
      aria-label="Copy answer"
      title="Copy"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        } catch {
          // Clipboard may be blocked outside secure contexts.
        }
      }}
    >
      {copied ? <Check size={14} /> : <Copy size={14} />}
    </button>
  );
}

export default function AskPage({ chats, onNavigate }) {
  const [draft, setDraft] = useState("");
  const [pendingId, setPendingId] = useState(null);
  const { run, cancel, loading, error, setError, elapsed } = useRequest();
  const bottom = useRef(null);
  const textarea = useRef(null);

  const messages = chats.active?.messages ?? [];
  // Only show the typing indicator in the chat that is actually waiting for a reply.
  const waiting = loading && pendingId !== null && pendingId === chats.activeId;
  const empty = messages.length === 0 && !waiting;

  useEffect(() => {
    if (!empty) bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, waiting, empty]);

  useEffect(() => {
    // Grow the composer with its content, up to a comfortable limit.
    const element = textarea.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 220)}px`;
  }, [draft]);

  useEffect(() => {
    // A new or reopened chat starts with no stale error; skip autofocus on touch so no keyboard pops up.
    setError("");
    if (window.matchMedia?.("(pointer: fine)").matches) textarea.current?.focus({ preventScroll: true });
  }, [chats.activeId, setError]);

  const send = async () => {
    const question = draft.trim();
    if (!question || loading) return;
    setDraft("");
    const id = chats.activeId ?? chats.start(question);
    setPendingId(id);
    chats.append(id, { role: "user", content: question });
    const result = await run((signal) => apiRequest("/api/v1/qa", { method: "POST", json: { question }, signal }));
    if (result) chats.append(id, { role: "assistant", content: result.answer ?? "" });
    setPendingId(null);
  };

  const composer = (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        send();
      }}
    >
      <textarea
        ref={textarea}
        rows={1}
        value={draft}
        placeholder={empty ? "What would you like to research?" : "Ask a follow-up…"}
        title="Enter to send · Shift + Enter for a new line"
        enterKeyHint="send"
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            send();
          }
        }}
      />
      {loading ? (
        <button type="button" className="send-btn stop" onClick={cancel} aria-label="Stop">
          <Square size={14} />
        </button>
      ) : (
        <button type="submit" className="send-btn" disabled={!draft.trim()} aria-label="Send">
          <ArrowUp size={18} />
        </button>
      )}
    </form>
  );

  if (empty) {
    return (
      <div className="page chat-page home">
        <div className="home-hero">
          <h1 className="home-title">Agentic Research Assistant</h1>
          <h2 className="home-greeting">Hello, Knowledge Seeker!</h2>
          <p className="home-sub">Ready to Explore, Researcher?</p>
          {composer}
          {error && (
            <Alert tone="error" onClose={() => setError("")}>
              {error}
            </Alert>
          )}
          <div className="shortcuts">
            {SHORTCUTS.map(({ label, icon: Icon, target }) => (
              <button key={target} className="shortcut" onClick={() => onNavigate(target)}>
                <Icon size={15} />
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="page chat-page">
      <div className="chat-thread">
        {messages.map((message, index) => (
          <div key={index} className={`message message-${message.role}`}>
            {message.role === "assistant" && (
              <div className="avatar">
                <Logo size={18} />
              </div>
            )}
            <div className="bubble">
              {message.role === "assistant" ? <Markdown>{message.content}</Markdown> : <p>{message.content}</p>}
              {message.role === "assistant" && (
                <div className="bubble-footer">
                  <CopyButton text={message.content} />
                </div>
              )}
            </div>
          </div>
        ))}

        {waiting && (
          <div className="message message-assistant">
            <div className="avatar thinking">
              <Logo size={18} />
            </div>
            <div className="bubble typing">
              <span className="dots">
                <i />
                <i />
                <i />
              </span>
              <span className="muted">Thinking · {formatElapsed(elapsed)}</span>
            </div>
          </div>
        )}
        {error && (
          <Alert tone="error" onClose={() => setError("")}>
            {error}
          </Alert>
        )}
        <div ref={bottom} />
      </div>
      {composer}
    </div>
  );
}
