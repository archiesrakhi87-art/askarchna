/*
 * AskArchna chat widget: a floating "AskArchna" chat button for a static site.
 * Usage (one line before </body>):
 *   <script src="askarchna-widget.js" data-api="https://YOUR-API-HOST" data-app="portfolio" defer></script>
 * It calls POST {data-api}/chat and shows the answer with its numbered sources.
 * Answers are rendered as plain text (never as HTML).
 */
(function () {
  "use strict";
  var script = document.currentScript;
  var API = (script && script.dataset.api || "").replace(/\/+$/, "");
  var APP = (script && script.dataset.app) || "portfolio";
  var TITLE = (script && script.dataset.title) || "AskArchna";
  // With no data-api yet, the button still shows and explains that answers are coming soon.
  var OFFLINE = !API;
  // Wake the server while the visitor reads the page, so the first question doesn't wait for a cold start.
  if (!OFFLINE && window.fetch) { fetch(API + "/health").catch(function () {}); }

  var KEY = "askarchna-session-" + APP;
  var session = null;
  try { session = window.sessionStorage.getItem(KEY); } catch (e) { /* storage blocked: use a per-page id */ }
  if (!session) {
    session = (window.crypto && crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random()).replace(/[^a-zA-Z0-9-]/g, "").slice(0, 36);
    try { window.sessionStorage.setItem(KEY, session); } catch (e) { /* ignore */ }
  }

  var css = "" +
    ".ab-btn{position:fixed;right:20px;bottom:20px;z-index:9999;border:0;border-radius:999px;padding:12px 18px;" +
    "background:var(--brand,#4338ca);color:#fff;font:600 15px/1.2 system-ui,sans-serif;box-shadow:0 8px 24px rgba(20,16,40,.18);cursor:pointer}" +
    ".ab-panel{position:fixed;right:20px;bottom:76px;z-index:9999;width:min(380px,calc(100vw - 40px));height:min(520px,calc(100vh - 120px));" +
    "display:none;flex-direction:column;background:var(--surface,#fff);color:var(--ink,#1c1b22);border:1px solid var(--line,#e7e4ee);" +
    "border-radius:16px;box-shadow:0 8px 32px rgba(20,16,40,.18);font:14px/1.5 system-ui,sans-serif;overflow:hidden}" +
    ".ab-panel.open{display:flex}.ab-head{padding:12px 14px;font-weight:600;border-bottom:1px solid var(--line,#e7e4ee);display:flex;justify-content:space-between;align-items:center}" +
    ".ab-x{border:0;background:none;font-size:20px;cursor:pointer;color:inherit}" +
    ".ab-log{flex:1;overflow-y:auto;padding:12px 14px;display:flex;flex-direction:column;gap:10px}" +
    ".ab-msg{max-width:88%;padding:8px 11px;border-radius:12px;white-space:pre-wrap;word-wrap:break-word}" +
    ".ab-me{align-self:flex-end;background:var(--brand,#4338ca);color:#fff}.ab-bot{align-self:flex-start;background:var(--brand-soft,#eef0ff)}" +
    ".ab-src{font-size:12px;color:var(--muted,#5d5a66);margin-top:6px}" +
    ".ab-form{display:flex;gap:8px;padding:10px;border-top:1px solid var(--line,#e7e4ee)}" +
    ".ab-in{flex:1;border:1px solid var(--line,#e7e4ee);border-radius:10px;padding:9px 10px;font:inherit}" +
    ".ab-send{border:0;border-radius:10px;padding:0 14px;background:var(--brand,#4338ca);color:#fff;font-weight:600;cursor:pointer}" +
    ".ab-send:disabled{opacity:.5;cursor:default}.ab-note{font-size:11px;color:var(--muted,#5d5a66);padding:0 14px 8px}";
  var style = document.createElement("style"); style.textContent = css; document.head.appendChild(style);

  function el(tag, cls, text) { var n = document.createElement(tag); if (cls) n.className = cls; if (text) n.textContent = text; return n; }

  var btn = el("button", "ab-btn", TITLE); btn.type = "button"; btn.setAttribute("aria-expanded", "false");
  var panel = el("div", "ab-panel"); panel.setAttribute("role", "dialog"); panel.setAttribute("aria-label", TITLE);
  var head = el("div", "ab-head", TITLE + ": ask about Archna's work"); var close = el("button", "ab-x", "×"); close.type = "button"; close.setAttribute("aria-label", "Close"); head.appendChild(close);
  var log = el("div", "ab-log"); log.setAttribute("aria-live", "polite");
  var form = el("form", "ab-form"); var input = el("input", "ab-in"); input.maxLength = 1000; input.placeholder = "Ask a question"; input.setAttribute("aria-label", "Your question");
  var send = el("button", "ab-send", "Send"); send.type = "submit"; form.appendChild(input); form.appendChild(send);
  var note = el("div", "ab-note", "AI answers come only from this site's content, with sources.");
  panel.appendChild(head); panel.appendChild(log); panel.appendChild(form); panel.appendChild(note);
  document.body.appendChild(panel); document.body.appendChild(btn);

  function add(text, who) { var m = el("div", "ab-msg " + who, text); log.appendChild(m); log.scrollTop = log.scrollHeight; return m; }
  function toggle(open) { panel.classList.toggle("open", open); btn.setAttribute("aria-expanded", String(open)); if (open) input.focus(); }
  btn.addEventListener("click", function () { toggle(!panel.classList.contains("open")); });
  close.addEventListener("click", function () { toggle(false); });
  // Any link marked data-askarchna-open (for example "Try it now") opens the chat.
  document.addEventListener("click", function (e) {
    var t = e.target && e.target.closest ? e.target.closest("[data-askarchna-open]") : null;
    if (t) { e.preventDefault(); toggle(true); }
  });
  add(OFFLINE
    ? "Hi, I'm AskArchna. I'm getting set up and will answer questions about Archna's work here soon. Until then, her projects, skills and experience are all on this page, and the Contact section reaches her directly."
    : "Hi, I'm AskArchna. Ask me about Archna's projects, skills or experience.", "ab-bot");

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    var q = input.value.trim(); if (!q) return;
    add(q, "ab-me"); input.value = "";
    if (OFFLINE) {
      add("I can't answer yet because I'm still being set up. Please check back soon, or use the Contact section to reach Archna.", "ab-bot");
      return;
    }
    send.disabled = true;
    var pending = add("Thinking…", "ab-bot");
    fetch(API + "/chat", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ app: APP, session_id: session, message: q }) })
      .then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
      .then(function (data) {
        pending.textContent = data.answer || "";
        var cited = (data.sources || []).filter(function (s) { return (data.answer || "").indexOf("[" + s.number + "]") !== -1; });
        if (cited.length) {
          pending.appendChild(el("div", "ab-src", "Sources: " + cited.map(function (s) { return "[" + s.number + "] " + s.section; }).join("; ")));
        }
      })
      .catch(function () { pending.textContent = "Sorry, I couldn't reach the assistant just now. Please try again in a moment."; })
      .then(function () { send.disabled = false; log.scrollTop = log.scrollHeight; });
  });
})();
