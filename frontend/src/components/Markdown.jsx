import { useMemo } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import "katex/dist/katex.min.css";
import { BookOpen, Globe } from "lucide-react";
import { focusEvidence } from "./Evidence.jsx";

const PDF_CITE = /\[([^\[\]\n]+?),\s*pp?\.\s*(\d+)(?:\s*[-–]\s*\d+)?\](?!\()/g;
const SOURCE_CITE = /\[(S\d+(?:\s*,\s*S\d+)*)\](?!\()/g;

const encode = (value) => encodeURIComponent(value).replace(/\(/g, "%28").replace(/\)/g, "%29");

function linkCitations(text) {
  return text
    .replace(/【([^【】\n]+)】/g, "[$1]")
    .replace(PDF_CITE, (_, file, page) => `[${file.trim()} · p. ${page}](#cite-pdf:${page}:${encode(file.trim())})`)
    .replace(SOURCE_CITE, (_, ids) =>
      ids
        .split(/\s*,\s*/)
        .map((id) => `[${id}](#cite-src:${id})`)
        .join(" ")
    );
}

function normalizeMath(text) {
  return text
    .split(/(```[\s\S]*?```|`[^`\n]*`)/g)
    .map((part, index) =>
      index % 2
        ? part
        : part
            .replace(/\\\[([\s\S]+?)\\\]/g, (_, body) => `\n$$\n${body.trim()}\n$$\n`)
            .replace(/\\\(([\s\S]+?)\\\)/g, (_, body) => `$$${body.trim()}$$`)
    )
    .join("");
}

export default function Markdown({ children, scope, passages = [], sources = [] }) {
  const text = useMemo(() => {
    const withMath = normalizeMath(children || "");
    return scope ? linkCitations(withMath) : withMath;
  }, [children, scope]);

  const components = useMemo(
    () => ({
      a({ href = "", children: label }) {
        if (href.startsWith("#cite-pdf:")) {
          const [, page, file] = href.match(/^#cite-pdf:(\d+):(.*)$/) || [];
          const filename = decodeURIComponent(file || "");
          const exact = passages.findIndex((p) => p.filename === filename && String(p.page) === page);
          const index = exact >= 0 ? exact : passages.findIndex((p) => p.filename === filename);
          const passage = passages[index];
          return (
            <button
              type="button"
              className={`cite-chip ${index < 0 ? "unmatched" : ""}`}
              title={passage ? `${passage.excerpt.slice(0, 280)}…` : "Source not in the evidence list"}
              onClick={() => index >= 0 && focusEvidence(`${scope}-${index}`)}
            >
              <BookOpen size={12} />
              <span className="cite-label">{label}</span>
            </button>
          );
        }
        if (href.startsWith("#cite-src:")) {
          const id = href.slice("#cite-src:".length);
          const source = sources.find((s) => s.id === id);
          const Icon = source?.source_type === "web" ? Globe : BookOpen;
          return (
            <button
              type="button"
              className={`cite-chip ${source ? "" : "unmatched"}`}
              title={source ? source.title : "Unknown source ID"}
              onClick={() => source && focusEvidence(`${scope}-${id}`)}
            >
              <Icon size={12} />
              <span className="cite-label">{label}</span>
            </button>
          );
        }
        return (
          <a href={href} target="_blank" rel="noreferrer">
            {label}
          </a>
        );
      },
      table({ children: rows }) {
        return (
          <div className="table-wrap">
            <table>{rows}</table>
          </div>
        );
      },
    }),
    [passages, sources, scope]
  );

  return (
    <div className="prose">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: "ignore" }]]}
        components={components}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}
