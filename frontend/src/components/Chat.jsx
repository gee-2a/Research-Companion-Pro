import React, { useEffect, useRef, useState } from "react";
import { AlertTriangle, FileText, Loader2, Quote, Send, Sparkles, User } from "lucide-react";
import { RichText } from "../lib/format.jsx";

const SUGGESTIONS = [
  "Give me a quick overview of my papers",
  "What methods and datasets were used?",
  "Explain the main idea like I'm new to the topic",
  "What are the limitations and future work?",
];

function Citations({ citations }) {
  const [open, setOpen] = useState(null);
  if (!citations?.length) return null;
  const active = open !== null ? citations[open] : null;
  return (
    <div className="cites">
      <div className="cites-title">
        <Quote size={14} /> Sources
      </div>
      <div className="chips">
        {citations.map((c, i) => (
          <button
            key={c.chunk_id}
            className={`chip tone-${i % 5} ${open === i ? "on" : ""}`}
            onClick={() => setOpen(open === i ? null : i)}
            title={c.paper_title}
          >
            <span className="chip-n">{i + 1}</span>
            <span className="chip-t">{c.paper_title}</span>
            <span className="chip-p">p.{c.page_number}</span>
          </button>
        ))}
      </div>
      {active && (
        <div className="snippet">
          <div className="snippet-head">
            <FileText size={14} />
            <strong>{active.paper_title}</strong>
            <span>
              page {active.page_number} · chunk #{active.chunk_id} ·{" "}
              {active.kind === "overview" ? "overview excerpt" : `${Math.round(active.score * 100)}% match`}
            </span>
          </div>
          <p>“{active.snippet}{active.snippet.length >= 300 ? "…" : ""}”</p>
        </div>
      )}
    </div>
  );
}

function Message({ m, name }) {
  if (m.role === "user") {
    return (
      <div className="msg user">
        <div className="bubble">{m.text}</div>
        <div className="avatar user-av"><User size={16} /></div>
      </div>
    );
  }
  return (
    <div className="msg assistant">
      <div className={`avatar ${m.error ? "err-av" : "ai-av"}`}>
        {m.error ? <AlertTriangle size={16} /> : <Sparkles size={16} />}
      </div>
      <div className={`bubble ${m.error ? "error" : ""}`}>
        {!m.error && <div className="who">{name}</div>}
        {m.error ? <p>{m.text}</p> : <RichText text={m.text} />}
        <Citations citations={m.citations} />
        {m.model && <div className="model-tag">{m.model}</div>}
      </div>
    </div>
  );
}

export default function Chat({ messages, asking, onAsk, topK, setTopK, scopeLabel, hasPapers, assistantName }) {
  const [text, setText] = useState("");
  const endRef = useRef(null);
  const areaRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, asking]);

  const resize = () => {
    const el = areaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  };

  const submit = (value = text) => {
    const q = value.trim();
    if (q.length < 3 || asking) return;
    onAsk(q);
    setText("");
    requestAnimationFrame(resize);
  };

  return (
    <section className="chat">
      <div className="chat-scroll">
        {messages.length === 0 ? (
          <div className="welcome">
            <div className="welcome-art">
              <span className="blob b1" /><span className="blob b2" /><span className="blob b3" />
              <Sparkles size={34} />
            </div>
            <h2>Hi, I'm {assistantName}</h2>
            <p>
              {hasPapers
                ? "Your reading buddy. Ask me anything about your papers and I'll explain it, with page-level citations. Follow-up questions welcome!"
                : "Upload a PDF from the library and we can dig into it together."}
            </p>
            {hasPapers && (
              <div className="suggestions">
                {SUGGESTIONS.map((s, i) => (
                  <button key={s} className={`suggest tone-${i % 5}`} onClick={() => submit(s)}>
                    {s}
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="thread">
            {messages.map((m) => (
              <Message key={m.id} m={m} name={assistantName} />
            ))}
            {asking && (
              <div className="msg assistant">
                <div className="avatar ai-av"><Sparkles size={16} /></div>
                <div className="bubble typing" title={`${assistantName} is thinking`}><i /><i /><i /></div>
              </div>
            )}
            <div ref={endRef} />
          </div>
        )}
      </div>

      <div className="composer-wrap">
        <div className="composer">
          <textarea
            ref={areaRef}
            rows={1}
            value={text}
            placeholder={hasPapers ? `Ask ${assistantName} about your papers…` : "Upload a paper first…"}
            onChange={(e) => {
              setText(e.target.value);
              resize();
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit();
              }
            }}
          />
          <button className="send" onClick={() => submit()} disabled={asking || text.trim().length < 3} aria-label="Send">
            {asking ? <Loader2 className="spin" size={20} /> : <Send size={20} />}
          </button>
        </div>
        <div className="composer-meta">
          <span className="scope-pill">{scopeLabel}</span>
          <label>
            Sources
            <select value={topK} onChange={(e) => setTopK(Number(e.target.value))}>
              {[5, 8, 10, 15].map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </label>
        </div>
      </div>
    </section>
  );
}
