import { FileText, Layers } from "lucide-react";
import { modeLabel } from "../api.js";

/** Open, scroll to, and briefly highlight an evidence card by DOM id. */
export function focusEvidence(id) {
  const element = document.getElementById(id);
  if (!element) return;
  if (element.tagName === "DETAILS") element.open = true;
  element.scrollIntoView({ behavior: "smooth", block: "center" });
  element.classList.remove("flash");
  void element.offsetWidth; // restart the highlight animation
  element.classList.add("flash");
}

// Only the user's own search settings are shown; models and raw ranking scores stay internal.
export function RetrievalMeta({ mode, reranked, children }) {
  return (
    <div className="meta-row">
      <span className="tag">
        <Layers size={13} /> {modeLabel(mode)} retrieval
      </span>
      <span className={`tag ${reranked ? "tag-on" : ""}`}>Reranking {reranked ? "on" : "off"}</span>
      {children}
    </div>
  );
}

/** Source passages, kept available for verification without crowding the answer. */
export default function EvidenceList({ passages, scope, title = "Evidence" }) {
  return (
    <div className="evidence">
      <div className="evidence-head">
        <h3>{title}</h3>
        <span className="badge">{passages.length} passages</span>
      </div>
      {passages.length === 0 && <p className="muted">No matching passages were returned.</p>}
      <div className="evidence-list">
        {passages.map((passage, index) => (
          <details key={index} id={`${scope}-${index}`} className="evidence-item">
            <summary>
              <span className="evidence-index">{index + 1}</span>
              <FileText size={15} />
              <span className="evidence-title">{passage.filename}</span>
              <span className="tag">p. {passage.page}</span>
            </summary>
            <p className="excerpt">{passage.excerpt}</p>
          </details>
        ))}
      </div>
    </div>
  );
}
