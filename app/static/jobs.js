// Add-a-game form + job progress polling. Uses textContent only (no innerHTML) to avoid XSS from game names.
(() => {
  const form = document.getElementById("add-game-form");
  if (!form) return;
  const input = document.getElementById("appid-input");
  const list = document.getElementById("games-list");
  const errEl = document.getElementById("games-error");
  const POLL_MS = 2500;
  const jobs = new Map();           // appid -> latest public job object
  let timer = null;

  const showError = (msg) => { errEl.hidden = !msg; errEl.textContent = msg || ""; };

  function render(games) {
    list.replaceChildren(...games.map((g) => {
      const job = jobs.get(g.appid);
      const active = job && (job.status === "queued" || job.status === "running");
      const li = document.createElement("li");
      li.className = "game-row";
      const meta = document.createElement("div");
      meta.className = "meta";
      const name = document.createElement("span");
      name.textContent = g.name || g.appid;
      const status = document.createElement("span");
      status.textContent = active ? `${job.stage || "queued"} · ${Math.round(job.progress * 100)}%`
        : (job && job.status === "failed" ? "failed" : `${g.records} changes`);
      meta.append(name, status);
      li.append(meta);
      if (active) {
        const bar = document.createElement("div"); bar.className = "bar";
        const fill = document.createElement("span"); fill.style.width = `${Math.round(job.progress * 100)}%`;
        bar.append(fill); li.append(bar);
      }
      return li;
    }));
  }

  async function refresh() {
    const { games } = await (await fetch("/api/games")).json();
    await Promise.all(games.filter((g) => g.status === "pending" || g.status === "ingesting").map(async (g) => {
      const r = await fetch(`/api/games/${g.appid}/job`);
      if (r.ok) jobs.set(g.appid, await r.json());
    }));
    render(games);
    const anyActive = games.some((g) => g.status === "pending" || g.status === "ingesting");
    if (anyActive && !timer) timer = setInterval(refresh, POLL_MS);
    if (!anyActive && timer) { clearInterval(timer); timer = null; }
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    showError("");
    const res = await fetch("/api/games", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ appid: input.value.trim() }),
    });
    const data = await res.json();
    if (!res.ok) return showError(data.error || "Something went wrong.");
    input.value = "";
    await refresh();
  });

  refresh();
})();
