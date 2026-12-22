import React, { useRef, useState } from "react";
import { BookOpen, FileText, Loader2, Trash2, UploadCloud, X } from "lucide-react";
import { shortDate } from "../lib/format.jsx";

export default function Sidebar({
  papers,
  loading,
  uploading,
  selected,
  onToggle,
  onSelectAll,
  onClear,
  onUpload,
  onDelete,
  open,
  onClose,
}) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (fileList) => {
    const files = Array.from(fileList || []);
    if (files.length) onUpload(files);
    if (inputRef.current) inputRef.current.value = "";
  };

  return (
    <aside className={`sidebar ${open ? "open" : ""}`}>
      <div className="brand">
        <div className="brand-logo">
          <BookOpen size={22} />
        </div>
        <div>
          <h1>Research Companion</h1>
          <span className="brand-sub">Pro · RAG assistant</span>
        </div>
        <button className="icon-btn only-mobile" onClick={onClose} aria-label="Close menu">
          <X size={20} />
        </button>
      </div>

      <div
        className={`dropzone ${dragging ? "drag" : ""} ${uploading ? "busy" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
        onClick={() => !uploading && inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && !uploading && inputRef.current?.click()}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf,application/pdf"
          multiple
          hidden
          onChange={(e) => handleFiles(e.target.files)}
        />
        {uploading ? <Loader2 className="spin" size={30} /> : <UploadCloud size={30} />}
        <strong>{uploading ? "Reading & indexing…" : "Drop PDFs here"}</strong>
        <span>{uploading ? "Embedding every page, hang tight" : "or click to browse"}</span>
      </div>

      <div className="section-head">
        <h2>Library</h2>
        <span className="count-pill">{papers.length}</span>
        {papers.length > 0 && (
          <div className="section-actions">
            <button className="link-btn" onClick={onSelectAll}>All</button>
            <button className="link-btn" onClick={onClear} disabled={selected.size === 0}>Clear</button>
          </div>
        )}
      </div>
      {papers.length > 0 && (
        <p className="hint">
          {selected.size === 0 ? "Searching all papers." : `Searching ${selected.size} selected paper${selected.size > 1 ? "s" : ""}.`}
        </p>
      )}

      <div className="paper-list">
        {loading && papers.length === 0 && (
          <>
            <div className="skeleton" />
            <div className="skeleton" />
          </>
        )}
        {!loading && papers.length === 0 && (
          <div className="empty-lib">
            <FileText size={26} />
            <p>No papers yet. Upload a PDF to start asking questions.</p>
          </div>
        )}
        {papers.map((p, i) => {
          const isOn = selected.has(p.id);
          return (
            <div
              key={p.id}
              className={`paper tone-${i % 5} ${isOn ? "on" : ""}`}
              onClick={() => onToggle(p.id)}
              role="checkbox"
              aria-checked={isOn}
              tabIndex={0}
              onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onToggle(p.id))}
            >
              <div className="paper-check">{isOn ? "✓" : ""}</div>
              <div className="paper-body">
                <div className="paper-title" title={p.title}>{p.title}</div>
                <div className="paper-meta">
                  {p.total_pages} pages · {p.chunk_count} chunks · {shortDate(p.created_at)}
                </div>
              </div>
              <button
                className="icon-btn danger"
                title="Delete paper"
                aria-label={`Delete ${p.title}`}
                onClick={(e) => {
                  e.stopPropagation();
                  onDelete(p);
                }}
              >
                <Trash2 size={16} />
              </button>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
