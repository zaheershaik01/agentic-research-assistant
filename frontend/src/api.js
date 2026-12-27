// All model and document work happens in FastAPI; this module only moves JSON and files.
const BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");

export const RETRIEVAL_MODES = [
  { value: "hybrid", label: "Hybrid", hint: "BM25 + vectors fused with RRF" },
  { value: "vector", label: "Vector", hint: "Dense embedding similarity" },
  { value: "bm25", label: "BM25", hint: "Keyword relevance only" },
];

export const modeLabel = (value) =>
  RETRIEVAL_MODES.find((mode) => mode.value === value)?.label ?? value;

export class ApiError extends Error {}

/**
 * A random, anonymous ID for this browser. On the public site the server uses it to keep
 * each visitor's uploaded papers private to them.
 */
const VISITOR_ID = (() => {
  const make = () =>
    globalThis.crypto?.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
  try {
    const saved = localStorage.getItem("ara-visitor-id");
    if (saved) return saved;
    const created = make();
    localStorage.setItem("ara-visitor-id", created);
    return created;
  } catch {
    return make();
  }
})();

/** Call the backend and turn network/API failures into readable messages. */
export async function apiRequest(path, { method = "GET", json, formData, signal } = {}) {
  const init = { method, signal, headers: { "X-Visitor-Id": VISITOR_ID } };
  if (json !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(json);
  } else if (formData) {
    init.body = formData;
  }

  let response;
  try {
    response = await fetch(`${BASE}${path}`, init);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError("Can’t reach the research service right now. Please try again in a moment.");
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    // Handled below with a generic message.
  }

  if (!response.ok) {
    // Server-side failures can mention models, providers, or storage; users get a plain message instead.
    if (response.status >= 500) throw new ApiError(SERVER_ERROR);
    throw new ApiError(formatDetail(payload?.detail));
  }
  if (!payload || typeof payload !== "object") {
    throw new ApiError(SERVER_ERROR);
  }
  return payload;
}

const SERVER_ERROR = "Something went wrong while processing your request. Please try again.";

function formatDetail(detail) {
  if (!detail) return "That request couldn’t be completed. Please check your input and try again.";
  if (typeof detail === "string") return detail;
  // FastAPI validation errors arrive as a list of {loc, msg} objects.
  if (Array.isArray(detail)) return detail.map((item) => item.msg ?? String(item)).join("; ");
  return JSON.stringify(detail);
}

export const fetchPapers = (signal) => apiRequest("/api/v1/research/papers", { signal });
