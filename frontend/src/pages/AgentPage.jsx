import { useState } from "react";
import {
  Activity,
  BookOpen,
  Bot,
  CheckCircle2,
  CircleAlert,
  ExternalLink,
  Globe,
  ListChecks,
  Rocket,
  Settings2,
  Sparkles,
} from "lucide-react";
import { apiRequest, RETRIEVAL_MODES } from "../api.js";
import { useRequest } from "../hooks.js";
import Markdown from "../components/LazyMarkdown.jsx";
import ThreadCard, { useThread } from "../components/Thread.jsx";
import { Alert, Button, Card, Collapsible, PageHeader, Slider, Toggle, Working } from "../components/ui.jsx";

const EXAMPLE_GOAL =
  "Compare the original Transformer attention mechanism with efficient attention methods. Use indexed " +
  "papers and recent web sources; explain tradeoffs and identify a cited research gap.";

function parseToolOutput(output) {
  try {
    const parsed = JSON.parse(output);
    return Array.isArray(parsed?.results) ? parsed.results : null;
  } catch {
    return null;
  }
}

function SourceCard({ source }) {
  const isWeb = source.source_type === "web";
  const Icon = isWeb ? Globe : BookOpen;
  return (
    <details id={`agent-${source.id}`} className="evidence-item source-card">
      <summary>
        <span className="source-id">{source.id}</span>
        <Icon size={15} />
        <span className="evidence-title">{source.title || source.filename || "Research source"}</span>
        {source.page != null && <span className="tag">p. {source.page}</span>}
      </summary>
      {source.filename && <p className="muted small">{source.filename}</p>}
      {source.excerpt && <p className="excerpt">{source.excerpt}</p>}
      {source.snippet && (
        <>
          <p className="excerpt">{source.snippet}</p>
          <p className="muted small">Web search snippet</p>
        </>
      )}
      {source.url && (
        <a className="source-link" href={source.url} target="_blank" rel="noreferrer">
          <ExternalLink size={13} /> Open source
        </a>
      )}
    </details>
  );
}

const STEP_LABELS = {
  search_local_papers: { label: "Searched your papers", icon: BookOpen },
  web_search: { label: "Searched the web", icon: Globe },
};
const STATUS_LABELS = { ok: "Done", error: "Failed", limit: "Skipped" };

function ActivityTimeline({ events }) {
  if (!events.length) return <p className="muted">No searches were needed.</p>;
  return (
    <ol className="timeline">
      {events.map((event, index) => {
        const results = parseToolOutput(event.output);
        const query = event.arguments?.query;
        const step = STEP_LABELS[event.name] ?? { label: "Research step", icon: Activity };
        const StepIcon = step.icon;
        return (
          <li key={index} className={`timeline-item status-${event.status}`}>
            <span className="timeline-dot">
              {event.status === "ok" ? <CheckCircle2 size={14} /> : <CircleAlert size={14} />}
            </span>
            <div className="timeline-body">
              <div className="timeline-title">
                <StepIcon size={14} />
                <strong>{step.label}</strong>
                <span className={`tag ${event.status === "ok" ? "tag-on" : "tag-warn"}`}>
                  {STATUS_LABELS[event.status] ?? event.status}
                </span>
              </div>
              {query && <p className="timeline-query">“{query}”</p>}
              <p className="muted small">
                {event.status === "limit"
                  ? "Search limit reached"
                  : event.status === "error"
                    ? "This search didn’t complete"
                    : results
                      ? `${results.length} result${results.length === 1 ? "" : "s"}`
                      : "Completed"}
                {event.source_ids?.length > 0 && <> · sources {event.source_ids.join(", ")}</>}
              </p>
            </div>
          </li>
        );
      })}
    </ol>
  );
}

export default function AgentPage() {
  const [goal, setGoal] = useState("");
  const [useLibrary, setUseLibrary] = useState(true);
  const [useWeb, setUseWeb] = useState(true);
  const [maxToolCalls, setMaxToolCalls] = useState(6);
  const [topK, setTopK] = useState(4);
  const [mode, setMode] = useState("hybrid");
  const [rerank, setRerank] = useState(true);
  const [result, setResult] = useState(null);
  const { run, cancel, loading, error, setError, elapsed } = useRequest();
  const thread = useThread();
  const followUp = thread.turns.length > 0;

  const start = async () => {
    const asked = goal.trim();
    if (asked.length < (followUp ? 2 : 8)) {
      setError(followUp ? "Enter a follow-up first." : "Describe the research outcome you want (at least 8 characters).");
      return;
    }
    if (!useLibrary && !useWeb) {
      setError("Choose at least one research source.");
      return;
    }
    setResult(null);
    const payload = await run((signal) =>
      apiRequest("/api/v1/agent/run", {
        method: "POST",
        json: {
          goal: asked,
          use_knowledge_base: useLibrary,
          use_web_search: useWeb,
          max_tool_calls: maxToolCalls,
          top_k: topK,
          retrieval_mode: mode,
          rerank,
          history: thread.history,
        },
        signal,
      })
    );
    if (!payload) return;
    setResult({ ...payload, asked });
    thread.add(asked, payload.answer ?? "");
    setGoal("");
  };

  const sources = result?.sources ?? [];
  const events = result?.tool_events ?? [];

  return (
    <div className="page">
      <PageHeader
        icon={Bot}
        eyebrow="Research agent"
        title="Delegate a research goal"
      />

      <div className="stack">
        <Card className="agent-composer">
          <label className="field-label" htmlFor="agent-goal">
            Research goal
          </label>
          <textarea
            id="agent-goal"
            className="input"
            rows={5}
            value={goal}
            placeholder={followUp ? "Ask a follow-up or refine the research…" : EXAMPLE_GOAL}
            onChange={(e) => setGoal(e.target.value)}
          />
          {!goal && !followUp && (
            <button type="button" className="link-btn" onClick={() => setGoal(EXAMPLE_GOAL)}>
              <Sparkles size={13} /> Use the example goal
            </button>
          )}

          <div className="toggle-grid">
            <Toggle
              icon={BookOpen}
              checked={useLibrary}
              onChange={setUseLibrary}
              label="Indexed papers"
              description="Search your local knowledge base"
            />
            <Toggle
              icon={Globe}
              checked={useWeb}
              onChange={setUseWeb}
              label="Web search"
              description="Pull recent sources from the web"
            />
          </div>

          <Collapsible title="Agent settings" icon={Settings2}>
            <div className="settings-grid">
              <Slider label="Search limit" min={1} max={12} value={maxToolCalls} onChange={setMaxToolCalls} />
              <Slider label="Passages per paper search" min={1} max={8} value={topK} onChange={setTopK} />
              <div className="mode-picker">
                <span className="field-label">Local retrieval</span>
                <div className="mode-options">
                  {RETRIEVAL_MODES.map((option) => (
                    <button
                      type="button"
                      key={option.value}
                      className={mode === option.value ? "active" : ""}
                      onClick={() => setMode(option.value)}
                    >
                      <strong>{option.label}</strong>
                      <small>{option.hint}</small>
                    </button>
                  ))}
                </div>
              </div>
              <Toggle
                icon={Sparkles}
                checked={rerank}
                onChange={setRerank}
                label="Rerank local passages"
                description="Cross-encoder relevance scoring"
              />
            </div>
          </Collapsible>

          <div className="actions">
            <Button variant="primary" icon={Rocket} onClick={start} loading={loading}>
              Plan and research
            </Button>
          </div>
        </Card>

        {loading && <Working label="Planning, searching, and synthesizing…" elapsed={elapsed} onCancel={cancel} />}
        {error && (
          <Alert tone="error" onClose={() => setError("")}>
            {error}
          </Alert>
        )}

        <ThreadCard thread={{ ...thread, reset: () => (thread.reset(), setResult(null)) }} hideLatest={Boolean(result)} />

        {result && (
          <div className="agent-results reveal">
            <Card title={`Plan · ${result.plan.length} steps`} icon={ListChecks}>
              <ol className="plan">
                {result.plan.map((step, index) => (
                  <li key={index}>
                    <span className="plan-num">{index + 1}</span>
                    <span>{step}</span>
                  </li>
                ))}
              </ol>
            </Card>

            <Card className="result-card">
              <div className="result-title">
                <Sparkles size={18} />
                <h2>Research answer</h2>
              </div>
              <p className="thread-question">{result.asked}</p>
              <div className="meta-row">
                <span className="tag">
                  {result.tool_call_count} search{result.tool_call_count === 1 ? "" : "es"}
                </span>
                <span className="tag">{sources.length} sources</span>
              </div>
              {result.stop_reason === "tool_limit" && (
                <Alert tone="warning">Search limit reached. The answer uses evidence gathered so far.</Alert>
              )}
              {result.citation_warnings?.map((warning) => (
                <Alert tone="warning" key={warning}>
                  {warning}
                </Alert>
              ))}
              <Markdown scope="agent" sources={sources}>
                {result.answer}
              </Markdown>
            </Card>

            <div className="split even">
              <Card title="Sources" icon={BookOpen} actions={<span className="badge">{sources.length}</span>}>
                {sources.length === 0 ? (
                  <p className="muted">No sources were collected.</p>
                ) : (
                  <div className="evidence-list">
                    {sources.map((source) => (
                      <SourceCard key={source.id} source={source} />
                    ))}
                  </div>
                )}
              </Card>
              <Card title="Agent activity" icon={Activity} actions={<span className="badge">{events.length} step{events.length === 1 ? "" : "s"}</span>}>
                <ActivityTimeline events={events} />
              </Card>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
