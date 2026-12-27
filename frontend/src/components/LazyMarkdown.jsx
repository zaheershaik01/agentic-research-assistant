import { lazy, Suspense } from "react";

// The renderer pulls in markdown, math (KaTeX), and citation handling. Loading it after the
// first paint keeps the initial page light; it is prefetched while the browser is idle.
const load = () => import("./Markdown.jsx");
const Markdown = lazy(load);

if (typeof window !== "undefined") {
  const prefetch = () => load().catch(() => {});
  if ("requestIdleCallback" in window) window.requestIdleCallback(prefetch, { timeout: 2000 });
  else setTimeout(prefetch, 1200);
}

export default function LazyMarkdown(props) {
  return (
    <Suspense fallback={<div className="prose">{props.children}</div>}>
      <Markdown {...props} />
    </Suspense>
  );
}
