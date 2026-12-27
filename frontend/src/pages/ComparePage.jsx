import { useEffect, useState } from "react";
import { Check, FileText, GitCompareArrows, LibraryBig, Sparkles } from "lucide-react";
import { apiRequest } from "../api.js";
import { plural, useRequest } from "../hooks.js";
import Markdown from "../components/LazyMarkdown.jsx";
import EvidenceList, { RetrievalMeta } from "../components/Evidence.jsx";
import RetrievalSettings, { defaultRetrieval } from "../components/RetrievalSettings.jsx";
import ThreadCard, { useThread } from "../components/Thread.jsx";
import { Alert, Button, Card, EmptyState, PageHeader, Working } from "../components/ui.jsx";

const DEFAULT_QUESTION =
  "Compare the methods, algorithms, experimental settings, and results. " +
  "Identify stated limitations and evidence-based research gaps.";

const PRESETS = [
  { label: "Full comparison", text: DEFAULT_QUESTION },
  { label: "Methods only", text: "Compare the methodologies, model architectures, and algorithms in detail." },
  { label: "Results & metrics", text: "Compare datasets, evaluation metrics, and reported results side by side in a table." },
  { label: "Research gaps", text: "Identify stated limitations, conflicting findings, and open research gaps across the papers." },
];

export default function ComparePage({ library, onAddPapers }) {
  const [selected, setSelected] = useState([]);
  const [question, setQuestion] = useState(DEFAULT_QUESTION);
  const [settings, setSettings] = useState(defaultRetrieval(3));
  const [comparison, setComparison] = useState(null);
  const { run, cancel, loading, error, setError, elapsed } = useRequest();
  const thread = useThread();

  const toggle = (filename) =>
    setSelected((current) =>
      current.includes(filename) ? current.filter((name) => name !== filename) : current.length >= 10 ? current : [...current, filename]
    );

  const available = new Set(library.papers.map((paper) => paper.filename));
  const activeSelection = selected.filter((name) => available.has(name));
  const selectionKey = activeSelection.join("|");
  const resetThread = thread.reset;

  useEffect(() => {
    resetThread();
    setComparison(null);
  }, [selectionKey, resetThread]);

  const compare = async () => {
    if (activeSelection.length < 2) {
      setError("Choose at least two papers.");
      return;
    }
    const asked = question.trim();
    setComparison(null);
    const { top_k, ...rest } = settings;
    const result = await run((signal) =>
      apiRequest("/api/v1/research/compare", {
        method: "POST",
        json: { papers: activeSelection, question: asked, top_k_per_paper: top_k, ...rest, history: thread.history },
        signal,
      })
    );
    if (!result) return;
    setComparison({ ...result, asked });
    thread.add(asked, result.analysis ?? "");
    setQuestion("");
  };

  return (
    <div className="page">
      <PageHeader
        icon={GitCompareArrows}
        eyebrow="Compare"
        title="Compare papers"
      />

      {library.papers.length === 0 ? (
        <Card>
          <EmptyState icon={LibraryBig} title="Your library is empty">
            {onAddPapers ? "Add at least two papers in Documents to compare them." : "No papers are available yet."}
          </EmptyState>
          {onAddPapers && (
            <div className="actions center">
              <Button variant="primary" icon={LibraryBig} onClick={onAddPapers}>
                Add papers
              </Button>
            </div>
          )}
        </Card>
      ) : (
        <div className="stack">
          <Card
            title="Select papers"
            icon={FileText}
            actions={<span className="badge">{activeSelection.length} selected · 2–10</span>}
          >
            <div className="paper-grid">
              {library.papers.map((paper) => {
                const isSelected = selected.includes(paper.filename);
                return (
                  <button
                    type="button"
                    key={paper.filename}
                    className={`paper-tile ${isSelected ? "selected" : ""}`}
                    onClick={() => toggle(paper.filename)}
                    aria-pressed={isSelected}
                  >
                    <span className="check">{isSelected && <Check size={13} />}</span>
                    <span className="paper-text">
                      <strong title={paper.filename}>{paper.filename}</strong>
                      <small>
                        {plural(paper.pages, "page")} · {plural(paper.chunks, "passage")}
                      </small>
                    </span>
                  </button>
                );
              })}
            </div>
          </Card>

          <Card title="What should be compared?" icon={Sparkles}>
            <div className="chips">
              {PRESETS.map((preset) => (
                <button
                  type="button"
                  key={preset.label}
                  className={`chip ${question === preset.text ? "active" : ""}`}
                  onClick={() => setQuestion(preset.text)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
            <textarea
              className="input"
              rows={3}
              value={question}
              placeholder={thread.turns.length ? "Ask a follow-up about these papers…" : undefined}
              onChange={(e) => setQuestion(e.target.value)}
            />
            <RetrievalSettings value={settings} onChange={setSettings} topKMax={5} topKLabel="Passages per paper" />
            <div className="actions">
              <Button
                variant="primary"
                icon={GitCompareArrows}
                onClick={compare}
                loading={loading}
                disabled={activeSelection.length < 2 || !question.trim()}
              >
                Compare {activeSelection.length >= 2 ? `${activeSelection.length} papers` : "selected papers"}
              </Button>
            </div>
          </Card>

          {loading && <Working label="Gathering evidence from each paper and comparing…" elapsed={elapsed} onCancel={cancel} />}
          {error && (
            <Alert tone="error" onClose={() => setError("")}>
              {error}
            </Alert>
          )}

          <ThreadCard thread={{ ...thread, reset: () => (thread.reset(), setComparison(null)) }} hideLatest={Boolean(comparison)} />

          {comparison && (
            <Card className="result-card reveal">
              <div className="result-title">
                <GitCompareArrows size={18} />
                <h2>Comparative analysis</h2>
              </div>
              <p className="thread-question">{comparison.asked}</p>
              <RetrievalMeta mode={comparison.retrieval_mode} reranked={comparison.reranked} />
              <Markdown scope="compare" passages={comparison.citations}>
                {comparison.analysis}
              </Markdown>
              <EvidenceList passages={comparison.citations} scope="compare" title="Evidence used" />
            </Card>
          )}
        </div>
      )}
    </div>
  );
}
