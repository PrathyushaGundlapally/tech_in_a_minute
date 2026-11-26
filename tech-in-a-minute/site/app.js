(() => {
  const RANGES = [
    ["24h", "Last 24 hours"], ["yday", "Yesterday"], ["2d", "Last 2 days"], ["10d", "Last 10 days"],
    ["7d", "Last week"], ["wtd", "This week"], ["30d", "Last month"], ["mtd", "This month"],
  ];
  // Bigger range, stricter bar: cap the deck so people can finish it.
  const CAP = { "24h": 15, yday: 15, "2d": 15, "7d": 20, wtd: 20, "10d": 20, "30d": 25, mtd: 25 };
  const LABELS = [["all", "All"], ["act now", "Act now"], ["watch", "Watch"], ["skip", "Skip"]];
  const LABEL_W = { "act now": 1.0, watch: 0.9, skip: 0.6 };
  const H = 3600e3, D = 24 * H;

  const $ = (id) => document.getElementById(id);
  const chips = $("chips"), filters = $("filters"), deck = $("deck"), count = $("count"), toast = $("toast");
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const store = {
    get(k, d) { try { return JSON.parse(localStorage.getItem("tim-" + k)) ?? d; } catch { return d; } },
    set(k, v) { try { localStorage.setItem("tim-" + k, JSON.stringify(v)); } catch {} },
  };

  let range = store.get("range", "2d"), label = store.get("label", "all");
  const votes = store.get("votes", {});
  let days = [], cache = new Map(), focusId = (location.hash.match(/card=([\w-]+)/) || [])[1];

  // Range bounds in the viewer's local time.
  function bounds(k, now = new Date()) {
    const t = now.getTime();
    const midnight = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const monday = midnight - ((now.getDay() + 6) % 7) * D;
    const first = new Date(now.getFullYear(), now.getMonth(), 1).getTime();
    return {
      "24h": [t - D, t], yday: [midnight - D, midnight], "2d": [t - 2 * D, t], "10d": [t - 10 * D, t],
      "7d": [t - 7 * D, t], wtd: [monday, t], "30d": [t - 30 * D, t], mtd: [first, t],
    }[k];
  }

  async function getDay(d) {
    if (!cache.has(d)) {
      cache.set(d, fetch(`data/days/${d}.json`, { cache: "no-cache" })
        .then((r) => (r.ok ? r.json() : { cards: [] })).then((j) => j.cards || []).catch(() => []));
    }
    return cache.get(d);
  }

  async function cardsFor(k) {
    const [start, end] = bounds(k);
    // A card is filed under its run date, which is on or after its published date.
    const fromDay = new Date(start - 2 * D).toISOString().slice(0, 10);
    const need = days.filter((d) => d >= fromDay);
    const all = (await Promise.all(need.map(getDay))).flat();
    const seen = new Set();
    return all.filter((c) => {
      if (seen.has(c.id)) return false;
      seen.add(c.id);
      const p = Date.parse(c.published);
      return p >= start && p < end;
    });
  }

  const ago = (iso) => {
    const h = Math.max(0, (Date.now() - Date.parse(iso)) / H);
    return h < 1 ? "just now" : h < 24 ? Math.round(h) + "h ago" : Math.round(h / 24) + "d ago";
  };
  const labelCls = (l) => (l === "act now" ? "act" : l);

  function cardHTML(c) {
    const v = votes[c.id];
    const src = (c.sources || []).map((s) => `<li><a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.name)}</a></li>`).join("");
    return `<article class="card" id="c-${esc(c.id)}" data-id="${esc(c.id)}">
      <div class="meta"><span class="type">${esc(c.type)}</span><span class="label ${labelCls(c.label)}">${esc(c.label)}</span><span>${ago(c.published)}</span></div>
      <h3>${esc(c.title)}</h3>
      <p class="hook">${esc(c.hook)}</p>
      <div class="seg" role="tablist">
        <button role="tab" aria-selected="true" data-p="what">What</button>
        <button role="tab" aria-selected="false" data-p="how">How</button>
        <button role="tab" aria-selected="false" data-p="why">Why</button>
      </div>
      <div class="pane" data-pane="what"><p>${esc(c.what)}</p></div>
      <div class="pane" data-pane="how" hidden><ul>${(c.how || []).map((h) => `<li>${esc(h)}</li>`).join("")}</ul></div>
      <div class="pane why" data-pane="why" hidden><p>${esc(c.why)}</p></div>
      <div class="tags">${(c.tags || []).map((t) => `<span>${esc(t)}</span>`).join("")}</div>
      <details class="deep"><summary>Go deeper</summary><ul>${src}</ul></details>
      <div class="acts">
        <button data-a="up" class="${v === "up" ? "on" : ""}">Useful</button>
        <button data-a="down" class="${v === "down" ? "on" : ""}">Not for us</button>
        <button data-a="share">Share</button>
      </div>
    </article>`;
  }

  async function render() {
    chips.querySelectorAll(".chip").forEach((b) => b.setAttribute("aria-pressed", b.dataset.k === range));
    filters.querySelectorAll(".chip").forEach((b) => b.setAttribute("aria-pressed", b.dataset.k === label));
    let list = await cardsFor(range);
    if (label !== "all") list = list.filter((c) => c.label === label);
    list.sort((a, b) => b.score * (LABEL_W[b.label] || 0.8) - a.score * (LABEL_W[a.label] || 0.8));
    const total = list.length;
    list = list.slice(0, CAP[range]);
    const name = RANGES.find((r) => r[0] === range)[1].toLowerCase();
    count.textContent = total
      ? `${list.length} card${list.length > 1 ? "s" : ""}, ${name}${total > list.length ? ` (top ${list.length} of ${total})` : ""} · about ${Math.max(1, list.length)} min`
      : "";
    deck.innerHTML = list.length ? list.map(cardHTML).join("")
      : `<div class="empty"><h3>Nothing here yet</h3><p>No cards for ${esc(name)}${label !== "all" ? ` with label "${esc(label)}"` : ""}. Try a longer range.</p></div>`;
    if (focusId) {
      const el = document.getElementById("c-" + focusId);
      if (el) { el.classList.add("hl"); el.scrollIntoView({ inline: "start", block: "nearest" }); }
      focusId = null;
    } else deck.scrollLeft = 0;
  }

  function say(msg) {
    toast.textContent = msg; toast.classList.add("show");
    clearTimeout(say.t); say.t = setTimeout(() => toast.classList.remove("show"), 1800);
  }

  chips.innerHTML = RANGES.map(([k, n]) => `<button class="chip" data-k="${k}">${n}</button>`).join("");
  filters.innerHTML = LABELS.map(([k, n]) => `<button class="chip" data-k="${k}">${n}</button>`).join("");
  chips.addEventListener("click", (e) => { const b = e.target.closest(".chip"); if (b) { range = b.dataset.k; store.set("range", range); render(); } });
  filters.addEventListener("click", (e) => { const b = e.target.closest(".chip"); if (b) { label = b.dataset.k; store.set("label", label); render(); } });

  deck.addEventListener("click", async (e) => {
    const card = e.target.closest(".card"); if (!card) return;
    const tab = e.target.closest("[data-p]");
    if (tab) {
      card.querySelectorAll("[data-p]").forEach((b) => b.setAttribute("aria-selected", b === tab));
      card.querySelectorAll("[data-pane]").forEach((p) => (p.hidden = p.dataset.pane !== tab.dataset.p));
      return;
    }
    const act = e.target.closest("[data-a]"); if (!act) return;
    const id = card.dataset.id;
    if (act.dataset.a === "share") {
      const url = `${location.origin}${location.pathname}#card=${id}`;
      try { await navigator.clipboard.writeText(url); say("Link copied"); } catch { prompt("Copy this link", url); }
      return;
    }
    votes[id] = votes[id] === act.dataset.a ? undefined : act.dataset.a;
    store.set("votes", votes);
    card.querySelectorAll("[data-a=up],[data-a=down]").forEach((b) => b.classList.toggle("on", votes[id] === b.dataset.a));
    say(votes[id] ? "Thanks, noted" : "Vote removed");
  });

  const step = (dir) => { const c = deck.querySelector(".card"); if (c) deck.scrollBy({ left: dir * (c.offsetWidth + 18) }); };
  $("prev").onclick = () => step(-1);
  $("next").onclick = () => step(1);
  deck.addEventListener("keydown", (e) => { if (e.key === "ArrowRight") step(1); if (e.key === "ArrowLeft") step(-1); });

  fetch("data/index.json", { cache: "no-cache" }).then((r) => r.json()).then((idx) => {
    days = idx.days || [];
    if (idx.updated) $("updated").textContent = "Updated " + ago(idx.updated);
  }).catch(() => {}).finally(render);
})();
