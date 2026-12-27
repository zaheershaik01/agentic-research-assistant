import { useState } from "react";
import {
  BookMarked,
  FileSearch,
  FileStack,
  FileText,
  LibraryBig,
  Lock,
  RefreshCw,
  Search,
  Sparkles,
  WandSparkles,
} from "lucide-react";
import { apiRequest } from "../api.js";
import { plural, useRequest } from "../hooks.js";
import Dropzone from "../components/Dropzone.jsx";
import Markdown from "../components/LazyMarkdown.jsx";
import EvidenceList, { RetrievalMeta } from "../components/Evidence.jsx";
import RetrievalSettings, { defaultRetrieval } from "../components/RetrievalSettings.jsx";
import ThreadCard, { useThread } from "../components/Thread.jsx";
import { Alert, Button, Card, Collapsible, EmptyState, PageHeader, Segmented, Stat, Working } from "../components/ui.jsx";

const TASKS = [
  { value: "summarize", label: "Summarize", icon: WandSparkles },
  { value: "ingest", label: "Add to library", icon: LibraryBig },
  { value: "ask", label: "Ask library", icon: FileSearch },
];

function SummarizePanel({ limits }) {
  const [files, setFiles] = useState([]);
  const [summary, setSummary] = useState(null);
  const { run, cancel, loading, error, setError, elapsed } = useRequest();

  const summarize = async () => {
    const form = new FormData();
    form.append("file", files[0]);
    setSummary(null);
    const result = await run((signal) =>
      apiRequest("/api/v1/documents/summarize", { method: "POST", formData: form, signal })
    );
    if (result) setSummary(result);
  };

  return (
    <div className="stack">
      <Card title="Summarize a PDF" icon={WandSparkles}>
        <Dropzone files={files} onChange={setFiles} maxMb={limits.max_upload_mb} />
        <div className="actions">
          <Button variant="primary" icon={Sparkles} onClick={summarize} disabled={!files.length} loading={loading}>
            Summarize PDF
          </Button>
        </div>
      </Card>

      {loading && <Working label="Reading and summarizing the document…" elapsed={elapsed} onCancel={cancel} />}
      {error && (
        <Alert tone="error" onClose={() => setError("")}>
          {error}
        </Alert>
      )}

      {summary && (
        <Card className="result-card reveal">
          <div className="result-title">
            <FileText size={18} />
            <h2>{summary.filename}</h2>
          </div>
          <div className="stats">
            <Stat label="Pages" value={summary.page_count} />
            <Stat label="Sections" value={summary.chunk_count} />
            <Stat label="Characters" value={summary.extracted_characters?.toLocaleString()} />
          </div>
          <Markdown>{summary.summary}</Markdown>
          <Collapsible title="Extracted text preview" icon={FileText}>
            <pre className="text-preview">{summary.text_preview}</pre>
          </Collapsible>
        </Card>
      )}
    </div>
  );
}

function IngestPanel({ library, limits }) {
  const [files, setFiles] = useState([]);
  const [ingest, setIngest] = useState(null);
  const { run, cancel, loading, error, setError, elapsed } = useRequest();

  const upload = async () => {
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    setIngest(null);
    const result = await run((signal) => apiRequest("/api/v1/rag/ingest", { method: "POST", formData: form, signal }));
    if (result) {
      setIngest(result);
      setFiles([]);
      library.refresh();
    }
  };

  return (
    <div className="stack">
      <Card
        title="Add papers to your library"
        icon={LibraryBig}
        actions={
          limits.private_uploads && (
            <span className="badge" title="Only you can see the papers you upload">
              <Lock size={12} /> Private · kept {limits.upload_ttl_hours}h
            </span>
          )
        }
      >
        <Dropzone
          files={files}
          onChange={setFiles}
          multiple
          maxMb={limits.max_upload_mb}
          maxFiles={limits.max_upload_files}
        />
        <div className="actions">
          <Button variant="primary" icon={LibraryBig} onClick={upload} disabled={!files.length} loading={loading}>
            Index {files.length > 1 ? `${files.length} papers` : "paper"}
          </Button>
        </div>
      </Card>

      {loading && <Working label="Extracting, chunking, and embedding papers…" elapsed={elapsed} onCancel={cancel} />}
      {error && (
        <Alert tone="error" onClose={() => setError("")}>
          {error}
        </Alert>
      )}
      {ingest && (
        <Alert tone="success">
          Added {plural(ingest.files.length, "paper")} · {plural(ingest.total_chunks, "passage")}
          <ul className="inline-list">
            {ingest.files.map((item) => (
              <li key={item.filename}>
                <strong>{item.filename}</strong> · {plural(item.pages, "page")} · {plural(item.chunks, "passage")}
              </li>
            ))}
          </ul>
        </Alert>
      )}
    </div>
  );
}

function AskLibraryPanel() {
  const [question, setQuestion] = useState("");
  const [settings, setSettings] = useState(defaultRetrieval(5));
  const [search, setSearch] = useState(null);
  const [answer, setAnswer] = useState(null);
  const [pending, setPending] = useState("");
  const { run, cancel, loading, error, setError, elapsed } = useRequest();
  const thread = useThread();

  const submit = async (endpoint) => {
    const asked = question.trim();
    if (!asked) {
      setError("Enter a question first.");
      return;
    }
    setPending(endpoint);
    setSearch(null);
    setAnswer(null);
    const result = await run((signal) =>
      apiRequest(`/api/v1/rag/${endpoint}`, {
        method: "POST",
        json: { question: asked, ...settings, history: thread.history },
        signal,
      })
    );
    if (!result) return;
    if (endpoint === "search") {
      setSearch(result);
    } else {
      setAnswer({ ...result, asked });
      thread.add(asked, result.answer ?? "");
      setQuestion("");
    }
  };

  const resetThread = () => {
    thread.reset();
    setAnswer(null);
    setSearch(null);
  };

  return (
    <div className="stack">
      <Card title="Ask your library" icon={FileSearch}>
        <textarea
          className="input"
          rows={4}
          value={question}
          placeholder={
            thread.turns.length
              ? "Ask a follow-up…"
              : "e.g. Which datasets were used to evaluate the proposed method, and what were the headline results?"
          }
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit("ask");
          }}
        />
        <RetrievalSettings value={settings} onChange={setSettings} />
        <div className="actions">
          <Button icon={Search} onClick={() => submit("search")} loading={loading && pending === "search"} disabled={loading}>
            Preview evidence
          </Button>
          <Button
            variant="primary"
            icon={Sparkles}
            onClick={() => submit("ask")}
            loading={loading && pending === "ask"}
            disabled={loading}
          >
            Search and answer
          </Button>
        </div>
      </Card>

      {loading && (
        <Working
          label={pending === "search" ? "Finding evidence…" : "Searching and composing a cited answer…"}
          elapsed={elapsed}
          onCancel={cancel}
        />
      )}
      {error && (
        <Alert tone="error" onClose={() => setError("")}>
          {error}
        </Alert>
      )}

      <ThreadCard thread={{ ...thread, reset: resetThread }} hideLatest={Boolean(answer)} />

      {search && (
        <Card className="result-card reveal">
          <RetrievalMeta mode={search.retrieval_mode} reranked={search.reranked} />
          <EvidenceList passages={search.results} scope="rag-search" title="Retrieved evidence" />
        </Card>
      )}

      {answer && (
        <Card className="result-card reveal">
          <div className="result-title">
            <Sparkles size={18} />
            <h2>Answer</h2>
          </div>
          <p className="thread-question">{answer.asked}</p>
          <RetrievalMeta mode={answer.retrieval_mode} reranked={answer.reranked} />
          <Markdown scope="rag-answer" passages={answer.citations}>
            {answer.answer}
          </Markdown>
          <EvidenceList passages={answer.citations} scope="rag-answer" title="Sources" />
        </Card>
      )}
    </div>
  );
}

function LibraryPanel({ library }) {
  return (
    <Card
      className="library-panel"
      title="Library"
      icon={BookMarked}
      actions={
        <button className="icon-btn" onClick={library.refresh} aria-label="Refresh library" title="Refresh">
          <RefreshCw size={15} className={library.loading ? "spin" : ""} />
        </button>
      }
    >
      {library.error && <p className="field-error">{library.error}</p>}
      {!library.error && library.papers.length === 0 && (
        <EmptyState icon={FileStack} title="No papers yet">
          Index PDFs with “Add to library” to search and compare them.
        </EmptyState>
      )}
      <ul className="paper-list">
        {library.papers.map((paper) => (
          <li key={`${paper.mine ? "mine" : "shared"}:${paper.filename}`}>
            <div className="paper-icon">
              <FileText size={15} />
            </div>
            <div className="paper-text">
              <strong title={paper.filename}>{paper.filename}</strong>
              <small>
                {plural(paper.pages, "page")} · {plural(paper.chunks, "passage")}
              </small>
            </div>
            {paper.mine && <span className="tag tag-on">Yours</span>}
          </li>
        ))}
      </ul>
    </Card>
  );
}

export default function DocumentsPage({ library, task, onTaskChange: setTask, config }) {
  const readOnly = Boolean(config.read_only_library);
  const limits = { max_upload_mb: 25, max_upload_files: 10, ...config };
  const tasks = readOnly ? TASKS.filter((option) => option.value !== "ingest") : TASKS;
  const activeTask = readOnly && task === "ingest" ? "summarize" : task;
  return (
    <div className="page">
      <PageHeader icon={FileStack} eyebrow="Documents" title="Your research documents" />
      <Segmented options={tasks} value={activeTask} onChange={setTask} />
      <div className="split">
        <div>
          <div hidden={activeTask !== "summarize"}>
            <SummarizePanel limits={limits} />
          </div>
          {!readOnly && (
            <div hidden={activeTask !== "ingest"}>
              <IngestPanel library={library} limits={limits} />
            </div>
          )}
          <div hidden={activeTask !== "ask"}>
            <AskLibraryPanel />
          </div>
        </div>
        <LibraryPanel library={library} />
      </div>
    </div>
  );
}
