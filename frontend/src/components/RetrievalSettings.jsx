import { SlidersHorizontal, Sparkles } from "lucide-react";
import { RETRIEVAL_MODES } from "../api.js";
import { Collapsible, Slider, Toggle } from "./ui.jsx";

export const defaultRetrieval = (topK = 5) => ({
  top_k: topK,
  candidate_k: 12,
  retrieval_mode: "hybrid",
  rerank: true,
});

/** Shared hybrid-search and reranking controls. */
export default function RetrievalSettings({ value, onChange, topKMax = 12, topKLabel = "Evidence passages" }) {
  const set = (key) => (next) => onChange({ ...value, [key]: next });
  return (
    <Collapsible title="Search settings" icon={SlidersHorizontal}>
      <div className="settings-grid">
        <div className="mode-picker">
          <span className="field-label">Retrieval method</span>
          <div className="mode-options">
            {RETRIEVAL_MODES.map((mode) => (
              <button
                type="button"
                key={mode.value}
                className={value.retrieval_mode === mode.value ? "active" : ""}
                onClick={() => set("retrieval_mode")(mode.value)}
              >
                <strong>{mode.label}</strong>
                <small>{mode.hint}</small>
              </button>
            ))}
          </div>
        </div>
        <Slider label={topKLabel} min={1} max={topKMax} value={value.top_k} onChange={set("top_k")} />
        <Slider
          label="Candidates per search method"
          min={5}
          max={30}
          value={value.candidate_k}
          onChange={set("candidate_k")}
        />
        <Toggle
          icon={Sparkles}
          checked={value.rerank}
          onChange={set("rerank")}
          label="Cross-encoder reranking"
          description="Re-score candidates locally for sharper relevance"
        />
      </div>
    </Collapsible>
  );
}
