import React, { useCallback, useEffect, useRef, useState } from "react";
import { Menu } from "lucide-react";
import Sidebar from "./components/Sidebar.jsx";
import Chat from "./components/Chat.jsx";
import Toasts from "./components/Toasts.jsx";
import { askQuestion, deletePaper, getHealth, listPapers, uploadPaper } from "./lib/api.js";

export default function App() {
  const [papers, setPapers] = useState([]);
  const [loadingPapers, setLoadingPapers] = useState(true);
  const [selected, setSelected] = useState(() => new Set());
  const [messages, setMessages] = useState([]);
  const [asking, setAsking] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [health, setHealth] = useState(null);
  const [drawer, setDrawer] = useState(false);
  const [topK, setTopK] = useState(8);
  const [toasts, setToasts] = useState([]);
  const idRef = useRef(0);

  const toast = useCallback((kind, text) => {
    const id = ++idRef.current;
    setToasts((t) => [...t, { id, kind, text }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 5500);
  }, []);
  const dismissToast = (id) => setToasts((t) => t.filter((x) => x.id !== id));

  const refreshPapers = useCallback(async () => {
    try {
      const data = await listPapers();
      setPapers(data);
      setSelected((prev) => new Set([...prev].filter((id) => data.some((p) => p.id === id))));
    } catch (err) {
      toast("error", err.message);
    } finally {
      setLoadingPapers(false);
    }
  }, [toast]);

  const refreshHealth = useCallback(async () => {
    try {
      setHealth(await getHealth());
    } catch {
      setHealth({ status: "down" });
    }
  }, []);

  useEffect(() => {
    refreshPapers();
    refreshHealth();
    const timer = setInterval(refreshHealth, 15000);
    return () => clearInterval(timer);
  }, [refreshPapers, refreshHealth]);

  const handleUpload = async (files) => {
    setUploading(true);
    for (const file of files) {
      try {
        const res = await uploadPaper(file);
        toast("success", `Indexed “${res.paper.title}” — ${res.chunks_indexed} chunks`);
      } catch (err) {
        toast("error", `${file.name}: ${err.message}`);
      }
    }
    await Promise.all([refreshPapers(), refreshHealth()]);
    setUploading(false);
  };

  const handleDelete = async (paper) => {
    if (!window.confirm(`Delete “${paper.title}”? This removes its text and vectors.`)) return;
    try {
      await deletePaper(paper.id);
      toast("success", "Paper deleted.");
      await Promise.all([refreshPapers(), refreshHealth()]);
    } catch (err) {
      toast("error", err.message);
    }
  };

  const toggle = (id) =>
    setSelected((prev) => {
      const next = new Set(prev);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });

  const handleAsk = async (question) => {
    // Earlier turns give the assistant conversational memory for follow-up questions.
    const history = messages
      .filter((m) => !m.error && m.text)
      .slice(-8)
      .map((m) => ({ role: m.role, content: m.text }));
    const uid = ++idRef.current;
    setMessages((m) => [...m, { id: uid, role: "user", text: question }]);
    setAsking(true);
    try {
      const res = await askQuestion({ question, topK, paperIds: [...selected], history });
      setMessages((m) => [
        ...m,
        { id: ++idRef.current, role: "assistant", text: res.answer, citations: res.citations, model: res.model },
      ]);
    } catch (err) {
      setMessages((m) => [...m, { id: ++idRef.current, role: "assistant", error: true, text: err.message }]);
    } finally {
      setAsking(false);
    }
  };

  const online = health?.status === "ok";
  const assistantName = health?.assistant_name || "Sage";
  const scopeLabel =
    selected.size === 0
      ? `All papers (${papers.length})`
      : `${selected.size} selected paper${selected.size > 1 ? "s" : ""}`;

  return (
    <div className="app">
      <Sidebar
        papers={papers}
        loading={loadingPapers}
        uploading={uploading}
        selected={selected}
        onToggle={toggle}
        onSelectAll={() => setSelected(new Set(papers.map((p) => p.id)))}
        onClear={() => setSelected(new Set())}
        onUpload={handleUpload}
        onDelete={handleDelete}
        open={drawer}
        onClose={() => setDrawer(false)}
      />
      {drawer && <div className="scrim" onClick={() => setDrawer(false)} />}

      <main className="main">
        <header className="topbar">
          <button className="icon-btn only-mobile" onClick={() => setDrawer(true)} aria-label="Open library">
            <Menu size={22} />
          </button>
          <div className="topbar-title">
            <h2>Research chat</h2>
            <span>Grounded answers with citations</span>
          </div>
          <div className={`status ${health === null ? "wait" : online ? "ok" : "down"}`}>
            <i />
            {health === null ? "Connecting…" : online ? `API online · ${health.indexed_vectors ?? 0} vectors` : "API offline"}
          </div>
        </header>
        <Chat
          messages={messages}
          asking={asking}
          onAsk={handleAsk}
          topK={topK}
          setTopK={setTopK}
          scopeLabel={scopeLabel}
          hasPapers={papers.length > 0}
          assistantName={assistantName}
        />
      </main>

      <Toasts toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}
