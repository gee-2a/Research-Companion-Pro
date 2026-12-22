async function request(path, options) {
  let res;
  try {
    res = await fetch(path, options);
  } catch {
    throw new Error("Network error: could not reach the server.");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return res.status === 204 ? null : res.json();
}

export const getHealth = () => request("/api/health");
export const listPapers = () => request("/api/v1/papers");
export const deletePaper = (id) => request(`/api/v1/papers/${id}`, { method: "DELETE" });

export function uploadPaper(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/api/v1/papers/upload", { method: "POST", body: form });
}

export function askQuestion({ question, topK, paperIds, history }) {
  return request("/api/v1/rag/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      top_k: topK,
      paper_ids: paperIds && paperIds.length ? paperIds : undefined,
      history: history && history.length ? history : undefined,
    }),
  });
}
