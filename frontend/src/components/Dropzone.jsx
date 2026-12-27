import { FileText, UploadCloud, X } from "lucide-react";
import { useRef, useState } from "react";

const formatSize = (bytes) =>
  bytes < 1024 * 1024 ? `${Math.ceil(bytes / 1024)} KB` : `${(bytes / 1048576).toFixed(1)} MB`;

/** Drag-and-drop PDF picker that mirrors the backend's size and type limits. */
export default function Dropzone({ files, onChange, multiple = false, maxFiles = 10, maxMb = 25 }) {
  const maxBytes = maxMb * 1024 * 1024;
  const input = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [notice, setNotice] = useState("");

  const accept = (incoming) => {
    const all = [...incoming];
    const pdfs = all.filter((file) => file.name.toLowerCase().endsWith(".pdf"));
    const oversized = pdfs.filter((file) => file.size > maxBytes);
    const valid = pdfs.filter((file) => file.size <= maxBytes);
    const messages = [];
    if (pdfs.length < all.length) messages.push("Only PDF files are accepted.");
    if (oversized.length) messages.push(`${oversized.map((f) => f.name).join(", ")} exceed ${maxMb} MB.`);

    // The backend identifies papers by filename, so a re-added name replaces the earlier pick.
    let next = multiple ? [...files] : [];
    for (const file of valid) {
      next = next.filter((existing) => existing.name.toLowerCase() !== file.name.toLowerCase());
      next.push(file);
    }
    if (!multiple) next = next.slice(-1);
    if (next.length > maxFiles) {
      messages.push(`Up to ${maxFiles} PDFs per upload.`);
      next = next.slice(0, maxFiles);
    }
    setNotice(messages.join(" "));
    onChange(next);
  };

  return (
    <div>
      <div
        className={`dropzone ${dragging ? "dragging" : ""}`}
        onClick={() => input.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          accept(e.dataTransfer.files);
        }}
        role="button"
        tabIndex={0}
      >
        <div className="dropzone-icon">
          <UploadCloud size={28} />
        </div>
        {/* Touch devices cannot drag files, so they get a tap-oriented prompt. */}
        <strong className="pointer-fine">{multiple ? "Drop research PDFs here" : "Drop a PDF here"}</strong>
        <strong className="pointer-coarse">{multiple ? "Tap to choose PDFs" : "Tap to choose a PDF"}</strong>
        <span>
          <span className="pointer-fine">or click to browse · </span>up to {maxMb} MB each
          {multiple ? ` · max ${maxFiles} files` : ""}
        </span>
        <input
          ref={input}
          type="file"
          accept="application/pdf,.pdf"
          multiple={multiple}
          hidden
          onChange={(e) => {
            accept(e.target.files);
            e.target.value = "";
          }}
        />
      </div>
      {notice && <p className="field-error">{notice}</p>}
      {files.length > 0 && (
        <ul className="file-list">
          {files.map((file) => (
            <li key={file.name}>
              <FileText size={16} />
              <span className="file-name">{file.name}</span>
              <span className="muted">{formatSize(file.size)}</span>
              <button
                type="button"
                className="icon-btn"
                aria-label={`Remove ${file.name}`}
                onClick={() => onChange(files.filter((f) => f !== file))}
              >
                <X size={15} />
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
