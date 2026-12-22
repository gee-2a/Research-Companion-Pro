// Express server: proxies /api to the FastAPI backend and serves the built React app.
import express from "express";
import { createProxyMiddleware } from "http-proxy-middleware";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 3001);
const BACKEND_URL = process.env.BACKEND_URL || "http://127.0.0.1:8000";
const DIST = path.resolve(__dirname, "../dist");

const app = express();
app.disable("x-powered-by");

// Lightweight status check used by the UI's connection pill.
app.get("/api/health", async (_req, res) => {
  try {
    const r = await fetch(`${BACKEND_URL}/health`, { signal: AbortSignal.timeout(3000) });
    res.status(r.status).json(await r.json());
  } catch {
    res.status(502).json({ status: "down", detail: `Cannot reach the FastAPI backend at ${BACKEND_URL}.` });
  }
});

// Everything else under /api goes straight to FastAPI (no body parsing, so uploads stream through).
app.use(
  createProxyMiddleware({
    target: BACKEND_URL,
    changeOrigin: true,
    pathFilter: "/api",
    proxyTimeout: 180_000,
    timeout: 180_000,
    on: {
      error: (err, _req, res) => {
        if (typeof res.writeHead !== "function") return;
        if (!res.headersSent) res.writeHead(502, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ detail: `Cannot reach the FastAPI backend at ${BACKEND_URL}. Is it running?` }));
      },
    },
  })
);

if (fs.existsSync(path.join(DIST, "index.html"))) {
  app.use(express.static(DIST));
  app.use((_req, res) => res.sendFile(path.join(DIST, "index.html")));
} else {
  app.get("/", (_req, res) =>
    res.type("text").send("API proxy is running. Use `npm run dev` (http://localhost:5173) or run `npm run build` first.")
  );
}

app.listen(PORT, () => {
  console.log(`Express listening on http://localhost:${PORT}  ->  ${BACKEND_URL}`);
});
