import { useCallback, useEffect, useState } from "react";
import {
  Bot,
  FileStack,
  GitCompareArrows,
  MessageSquareText,
  Moon,
  SquarePen,
  Sun,
  Trash2,
} from "lucide-react";
import { apiRequest, fetchPapers } from "./api.js";
import { useConversations, usePersistentState } from "./hooks.js";
import Logo from "./components/Logo.jsx";
import AskPage from "./pages/AskPage.jsx";
import DocumentsPage from "./pages/DocumentsPage.jsx";
import ComparePage from "./pages/ComparePage.jsx";
import AgentPage from "./pages/AgentPage.jsx";

const NAV = [
  { id: "ask", label: "Ask", icon: MessageSquareText },
  { id: "documents", label: "Documents", icon: FileStack },
  { id: "compare", label: "Compare", icon: GitCompareArrows },
  { id: "agent", label: "Agent", icon: Bot },
];

function useBackendHealth() {
  const [status, setStatus] = useState("checking");
  useEffect(() => {
    let active = true;
    const check = async () => {
      try {
        await apiRequest("/health");
        if (active) setStatus("online");
      } catch {
        if (active) setStatus("offline");
      }
    };
    check();
    const interval = setInterval(check, 15000);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);
  return status;
}

function useTheme() {
  const prefersDark = () => window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? true;
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || (prefersDark() ? "dark" : "light"));
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    // Tint the mobile browser bar to match the chosen theme, not just the system one.
    document.querySelectorAll('meta[name="theme-color"]').forEach((meta) => {
      meta.content = theme === "dark" ? "#0a0b14" : "#f6f6fb";
      meta.removeAttribute("media");
    });
    try {
      localStorage.setItem("fieldnote-theme", theme);
    } catch {
      // Theme still applies for this visit.
    }
  }, [theme]);
  return [theme, () => setTheme(theme === "dark" ? "light" : "dark")];
}

export default function App() {
  const [page, setPage] = usePersistentState("fieldnote-page", "ask");
  const [documentTask, setDocumentTask] = useState("summarize");
  const [theme, toggleTheme] = useTheme();
  const health = useBackendHealth();
  const chats = useConversations();

  // The paper library is shared by Documents (after indexing) and Compare.
  const [papers, setPapers] = useState([]);
  const [papersError, setPapersError] = useState("");
  const [papersLoading, setPapersLoading] = useState(false);
  const refreshPapers = useCallback(async () => {
    setPapersLoading(true);
    try {
      const payload = await fetchPapers();
      setPapers(Array.isArray(payload.papers) ? payload.papers : []);
      setPapersError("");
    } catch (error) {
      setPapersError(error.message);
    } finally {
      setPapersLoading(false);
    }
  }, []);

  useEffect(() => {
    if (health === "online") refreshPapers();
  }, [health, refreshPapers]);

  // Deployment features (for example a read-only public library) come from the backend.
  const [config, setConfig] = useState({});
  useEffect(() => {
    if (health !== "online") return;
    apiRequest("/api/v1/config")
      .then(setConfig)
      .catch(() => {});
  }, [health]);
  const readOnlyLibrary = Boolean(config.read_only_library);

  const library = { papers, error: papersError, loading: papersLoading, refresh: refreshPapers };
  const totalChunks = papers.reduce((sum, paper) => sum + (paper.chunks || 0), 0);

  const newChat = () => {
    chats.open(null);
    setPage("ask");
  };

  // Home-screen shortcuts jump straight into a feature, including a specific Documents task.
  const go = (target) => {
    const [nextPage, task] = target.split(":");
    if (task) setDocumentTask(task);
    setPage(nextPage);
  };

  return (
    <div className="app">
      <div className="aurora" aria-hidden="true">
        <span />
        <span />
        <span />
      </div>

      <aside className="sidebar">
        <button className="brand" onClick={newChat} aria-label="Agentic Research Assistant home">
          <Logo size={30} />
          <strong className="brand-title">Agentic Research Assistant</strong>
        </button>

        <button className="new-chat" onClick={newChat}>
          <SquarePen size={17} />
          <span>New chat</span>
        </button>

        <nav className="nav">
          {NAV.map(({ id, label, icon: Icon }) => (
            <button key={id} className={`nav-item ${page === id ? "active" : ""}`} onClick={() => setPage(id)}>
              <span className="nav-icon">
                <Icon size={18} />
              </span>
              <span className="nav-text">
                <strong>{label}</strong>
              </span>
            </button>
          ))}
        </nav>

        <div className="recents">
          {chats.conversations.length > 0 && <span className="recents-label">Recents</span>}
          <ul>
            {chats.conversations.map((chat) => (
              <li key={chat.id} className={page === "ask" && chat.id === chats.activeId ? "active" : ""}>
                <button
                  className="recent-open"
                  title={chat.title}
                  onClick={() => {
                    chats.open(chat.id);
                    setPage("ask");
                  }}
                >
                  {chat.title}
                </button>
                <button
                  className="recent-delete"
                  aria-label={`Delete chat: ${chat.title}`}
                  title="Delete chat"
                  onClick={() => chats.remove(chat.id)}
                >
                  <Trash2 size={14} />
                </button>
              </li>
            ))}
          </ul>
        </div>

        <div className="sidebar-footer">
          <div className="library-card">
            <span className="field-label">Knowledge base</span>
            <div className="library-stats">
              <div>
                <strong>{papers.length}</strong>
                <small>papers</small>
              </div>
              <div>
                <strong>{totalChunks}</strong>
                <small>passages</small>
              </div>
            </div>
          </div>
          <div className="footer-actions">
            {/* Compact bars have no room for the sidebar's New chat button. */}
            <button className="theme-btn compact-only" onClick={newChat} aria-label="New chat" title="New chat">
              <SquarePen size={17} />
            </button>
            <button className="theme-btn" onClick={toggleTheme} aria-label="Toggle color theme" title="Toggle theme">
              {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
              <span>{theme === "dark" ? "Light mode" : "Dark mode"}</span>
            </button>
          </div>
        </div>
      </aside>

      <main className="main">
        {health === "offline" && (
          <div className="offline-banner" role="alert">
            Can’t reach the research service. Reconnecting…
          </div>
        )}
        {/* Pages stay mounted so results and in-flight requests survive navigation. */}
        <div hidden={page !== "ask"}>
          <AskPage chats={chats} onNavigate={go} />
        </div>
        <div hidden={page !== "documents"}>
          <DocumentsPage
            library={library}
            task={documentTask}
            onTaskChange={setDocumentTask}
            config={config}
          />
        </div>
        <div hidden={page !== "compare"}>
          <ComparePage library={library} onAddPapers={readOnlyLibrary ? null : () => go("documents:ingest")} />
        </div>
        <div hidden={page !== "agent"}>
          <AgentPage />
        </div>
      </main>
    </div>
  );
}
