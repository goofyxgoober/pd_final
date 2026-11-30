/**
 * PatchDiff Client-side Search Controller
 * Uses relative /api/search requests and textContent rendering for XSS safety.
 */
document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("search-form");
  const qInput = document.getElementById("q");
  const modeSelect = document.getElementById("mode");
  const note = document.getElementById("note");
  const list = document.getElementById("results");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const q = qInput.value.trim();
    const mode = modeSelect.value;

    if (!q) {
      note.textContent = "q is required";
      list.replaceChildren();
      return;
    }

    list.replaceChildren();
    note.textContent = "Searching…";

    // Show warming up message if cold start takes longer than 3 seconds
    const warmupTimer = setTimeout(() => {
      note.textContent = "Warming up…";
    }, 3000);

    const url = `/api/search?q=${encodeURIComponent(q)}&mode=${encodeURIComponent(mode)}`;

    try {
      const res = await fetch(url);
      clearTimeout(warmupTimer);

      if (res.status === 429) {
        note.textContent = "Search is busy, try again in a moment";
        list.replaceChildren();
        return;
      }

      const data = await res.json();
      if (!res.ok) {
        note.textContent = data.error || `Error ${res.status}`;
        list.replaceChildren();
        return;
      }

      note.textContent = data.error || data.note || `${data.total || 0} result(s)`;

      list.replaceChildren(...(data.results || []).map((r) => {
        const li = document.createElement("li");
        li.className = "result-item";

        const title = document.createElement("div");
        title.className = "result-title";
        title.textContent = r.parent ? `${r.parent}: ${r.text || ""}` : (r.text || "");

        const meta = document.createElement("div");
        meta.className = "meta";
        const parts = [];
        if (r.game) parts.push(r.game);
        if (r.date) parts.push(r.date);
        if (r.item) parts.push(r.item);
        if (r.stat) parts.push(r.stat);
        if (r.change_type) parts.push(r.change_type);
        if (r.old_value || r.new_value) parts.push(`${r.old_value || "-"} → ${r.new_value || "-"}`);
        if (r.score !== undefined) parts.push(`score ${r.score}`);
        meta.textContent = parts.join(" · ");

        li.append(title, meta);

        if (!r.validated && r.flags) {
          const warn = document.createElement("div");
          warn.className = "warn";
          warn.textContent = `unverified: ${r.flags}`;
          li.append(warn);
        }

        return li;
      }));
    } catch (err) {
      clearTimeout(warmupTimer);
      note.textContent = "Failed to connect to search service";
      list.replaceChildren();
    }
  });
});
