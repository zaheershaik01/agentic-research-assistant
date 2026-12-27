import { lazy, Suspense } from "react";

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
