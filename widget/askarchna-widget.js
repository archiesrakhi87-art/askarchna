/*
 * AskArchna chat widget: a floating "AskArchna" chat button for a static site.
 * Usage (one line before </body>):
 *   <script src="askarchna-widget.js" data-api="https://YOUR-API-HOST" data-app="portfolio" defer></script>
 * It calls POST {data-api}/chat and shows the answer with its numbered sources.
 * Answers are rendered as plain text (never as HTML).
 *
 * Voice: a "Speak" button records a question (up to 30 seconds) and sends it to POST {data-api}/voice,
 * where Whisper on Groq turns it into text and the same RAG answers it. The answer comes back with
 * Deepgram audio when the API has a DEEPGRAM_API_KEY; otherwise, or if that audio can't play,
 * the browser reads it aloud with its own voice (speechSynthesis).
 * Options: data-voice="off" hides the button; data-voice-lang="en-IN" picks the spoken accent.
 */
(function () {
  "use strict";
  var script = document.currentScript;
  var API = (script && script.dataset.api || "").replace(/\/+$/, "");
  var APP = (script && script.dataset.app) || "portfolio";
  var TITLE = (script && script.dataset.title) || "AskArchna";
  // With no data-api yet, the button still shows and explains that answers are coming soon.
  var OFFLINE = !API;
  var VOICE_LANG = (script && script.dataset.voiceLang) || "en-IN";
  var CAN_RECORD = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder);
  var CAN_SPEAK = !!(window.speechSynthesis && window.SpeechSynthesisUtterance);
  var VOICE = !OFFLINE && CAN_RECORD && !(script && script.dataset.voice === "off");
  var MAX_SECONDS = 30;
  var VOICE_TIMEOUT = 45;  // seconds to wait for a spoken answer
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
    ".ab-in{flex:1;min-width:0;border:1px solid var(--line,#e7e4ee);border-radius:10px;padding:9px 10px;font:inherit}" +
    ".ab-send{flex-shrink:0;border:0;border-radius:10px;padding:0 14px;background:var(--brand,#4338ca);color:#fff;font-weight:600;cursor:pointer}" +
    ".ab-send:disabled{opacity:.5;cursor:default}" +
    ".ab-mic{flex-shrink:0;border:1px solid var(--brand,#4338ca);border-radius:10px;padding:0 12px;background:transparent;color:var(--brand,#4338ca);font-weight:600;cursor:pointer}" +
    ".ab-mic.on{background:#c62828;border-color:#c62828;color:#fff}.ab-mic:disabled{opacity:.5;cursor:default}.ab-note{font-size:11px;color:var(--muted,#5d5a66);padding:0 14px 8px}";
  var style = document.createElement("style"); style.textContent = css; document.head.appendChild(style);

  function el(tag, cls, text) { var n = document.createElement(tag); if (cls) n.className = cls; if (text) n.textContent = text; return n; }

  var btn = el("button", "ab-btn", TITLE); btn.type = "button"; btn.setAttribute("aria-expanded", "false");
  var panel = el("div", "ab-panel"); panel.setAttribute("role", "dialog"); panel.setAttribute("aria-label", TITLE);
  var head = el("div", "ab-head", TITLE + ": ask about Archna's work"); var close = el("button", "ab-x", "×"); close.type = "button"; close.setAttribute("aria-label", "Close"); head.appendChild(close);
  var log = el("div", "ab-log"); log.setAttribute("aria-live", "polite");
  var form = el("form", "ab-form"); var input = el("input", "ab-in"); input.maxLength = 1000; input.placeholder = "Ask a question"; input.setAttribute("aria-label", "Your question");
  var send = el("button", "ab-send", "Send"); send.type = "submit"; form.appendChild(input); form.appendChild(send);
  var mic = el("button", "ab-mic", "Speak"); mic.type = "button"; mic.setAttribute("aria-label", "Ask by voice");
  if (VOICE) form.appendChild(mic);
  var note = el("div", "ab-note", VOICE
    ? "AI answers come only from this site's content, with sources. Spoken questions are turned into text by Whisper on Groq."
    : "AI answers come only from this site's content, with sources.");
  panel.appendChild(head); panel.appendChild(log); panel.appendChild(form); panel.appendChild(note);
  document.body.appendChild(panel); document.body.appendChild(btn);

  function add(text, who) { var m = el("div", "ab-msg " + who, text); log.appendChild(m); log.scrollTop = log.scrollHeight; return m; }
  function toggle(open) { panel.classList.toggle("open", open); btn.setAttribute("aria-expanded", String(open)); if (open) input.focus(); }
  btn.addEventListener("click", function () { toggle(!panel.classList.contains("open")); });
  close.addEventListener("click", function () { toggle(false); stopSpeaking(); if (recorder && recorder.state === "recording") { cancelled = true; recorder.stop(); } });
  // Any link marked data-askarchna-open (for example "Try it now") opens the chat.
  document.addEventListener("click", function (e) {
    var t = e.target && e.target.closest ? e.target.closest("[data-askarchna-open]") : null;
    if (t) { e.preventDefault(); toggle(true); }
  });
  add(OFFLINE
    ? "Hi, I'm AskArchna. I'm getting set up and will answer questions about Archna's work here soon. Until then, her projects, skills and experience are all on this page, and the Contact section reaches her directly."
    : VOICE
      ? "Hi, I'm AskArchna. Ask me about Archna's projects, skills or experience. Type, or tap Speak and ask out loud."
      : "Hi, I'm AskArchna. Ask me about Archna's projects, skills or experience.", "ab-bot");

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    var q = input.value.trim(); if (!q) return;
    stopSpeaking();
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
      .then(function (data) { show(pending, data); })
      .catch(function () { pending.textContent = "Sorry, I couldn't reach the assistant just now. Please try again in a moment."; })
      .then(function () { send.disabled = false; log.scrollTop = log.scrollHeight; });
  });

  function show(bubble, data) {
    bubble.textContent = data.answer || "";
    var cited = (data.sources || []).filter(function (s) { return (data.answer || "").indexOf("[" + s.number + "]") !== -1; });
    if (cited.length) {
      bubble.appendChild(el("div", "ab-src", "Sources: " + cited.map(function (s) { return "[" + s.number + "] " + s.section; }).join("; ")));
    }
  }

  // ---- Voice: record, send to /voice, read the answer aloud ----
  var recorder = null, chunks = [], timer = null, cancelled = false, speaking = false;
  var player = window.Audio ? new Audio() : null;
  var SILENCE = "data:audio/wav;base64,UklGRnQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YVAAAACAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgA==";

  // Phones only let a page play sound that starts from a tap, so the Stop tap primes the player.
  function unlockAudio() {
    if (!player) return;
    try { player.src = SILENCE; var p = player.play(); if (p && p.catch) p.catch(function () {}); } catch (e) { /* ignore */ }
  }

  function done() { speaking = false; setMic("Speak", false); }

  function playAnswer(data) {
    if (!player || !data.audio) { speak(data.answer); return; }
    speaking = true; setMic("Stop voice", false);
    player.onended = done;
    player.onerror = function () { player.onerror = null; speak(data.answer); };
    player.src = "data:" + (data.audio_type || "audio/mpeg") + ";base64," + data.audio;
    var p = player.play();
    if (p && p.catch) p.catch(function () { player.onerror = null; speak(data.answer); });
  }

  function pickType() {
    var types = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
    for (var i = 0; i < types.length; i++) { if (MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(types[i])) return types[i]; }
    return "";
  }

  function setMic(label, on) { mic.textContent = label; mic.classList.toggle("on", !!on); }

  function stopSpeaking() {
    if (CAN_SPEAK && speaking) { window.speechSynthesis.cancel(); }
    if (player && speaking) { player.onended = player.onerror = null; try { player.pause(); } catch (e) { /* ignore */ } }
    speaking = false;
    if (!recorder || recorder.state !== "recording") setMic("Speak", false);
  }

  function speak(text) {
    if (!CAN_SPEAK || !text) return;
    var clean = text.replace(/\s*\[\d+\]/g, "").replace(/\s+/g, " ").trim();
    // Chrome stops long utterances after about 15 seconds, so speak one sentence at a time.
    var parts = clean.match(/[^.!?]+[.!?]*/g) || [clean];
    var voices = window.speechSynthesis.getVoices() || [];
    var voice = null;
    for (var i = 0; i < voices.length && !voice; i++) { if (voices[i].lang === VOICE_LANG) voice = voices[i]; }
    for (var j = 0; j < voices.length && !voice; j++) { if ((voices[j].lang || "").indexOf(VOICE_LANG.split("-")[0]) === 0) voice = voices[j]; }
    window.speechSynthesis.cancel();
    speaking = true; setMic("Stop voice", false);
    parts.forEach(function (part, n) {
      var u = new SpeechSynthesisUtterance(part.trim());
      u.lang = voice ? voice.lang : VOICE_LANG; if (voice) u.voice = voice;
      if (n === parts.length - 1) { u.onend = u.onerror = done; }
      window.speechSynthesis.speak(u);
    });
  }

  function sendVoice(blob) {
    var mine = add("Listening…", "ab-me");
    var pending = add("Thinking…", "ab-bot");
    mic.disabled = true; send.disabled = true;
    var url = API + "/voice?app=" + encodeURIComponent(APP) + "&session_id=" + encodeURIComponent(session) + "&lang=" + VOICE_LANG.split("-")[0];
    // Never leave "Thinking…" up for good: give up after VOICE_TIMEOUT seconds with a clear message.
    var ctrl = window.AbortController ? new AbortController() : null;
    var guard = setTimeout(function () { if (ctrl) ctrl.abort(); }, VOICE_TIMEOUT * 1000);
    fetch(url, { method: "POST", headers: { "Content-Type": (blob.type || "audio/webm").split(";")[0] }, body: blob,
      signal: ctrl ? ctrl.signal : undefined })
      .then(function (r) {
        return r.json().catch(function () { return {}; }).then(function (data) {
          if (!r.ok) { var e = new Error("HTTP " + r.status); e.status = r.status; e.detail = data && data.detail; throw e; }
          return data;
        });
      })
      .then(function (data) {
        mine.textContent = data.transcript || "(voice question)";
        show(pending, data);
        playAnswer(data);
      })
      .catch(function (err) {
        mine.textContent = "(voice question)";
        var friendly = err && [413, 415, 422, 429, 503].indexOf(err.status) !== -1 && typeof err.detail === "string";
        if (err && err.name === "AbortError") {
          pending.textContent = "That took too long, so I stopped waiting. Please try again, or type your question.";
        } else {
          pending.textContent = friendly ? err.detail : "Sorry, I couldn't reach the assistant just now. Please try again in a moment, or type your question.";
        }
      })
      .then(function () { clearTimeout(guard); mic.disabled = false; send.disabled = false; log.scrollTop = log.scrollHeight; });
  }

  function startRecording() {
    stopSpeaking();
    navigator.mediaDevices.getUserMedia({ audio: true }).then(function (stream) {
      var type = pickType();
      recorder = type ? new MediaRecorder(stream, { mimeType: type }) : new MediaRecorder(stream);
      chunks = []; cancelled = false;
      recorder.ondataavailable = function (e) { if (e.data && e.data.size) chunks.push(e.data); };
      recorder.onstop = function () {
        clearTimeout(timer);
        stream.getTracks().forEach(function (t) { t.stop(); });
        setMic("Speak", false);
        if (cancelled) return;
        var blob = new Blob(chunks, { type: recorder.mimeType || type || "audio/webm" });
        if (blob.size < 1000) { add("I didn't catch anything. Tap Speak, ask your question, then tap Stop.", "ab-bot"); return; }
        sendVoice(blob);
      };
      recorder.start();
      setMic("Stop", true);
      timer = setTimeout(function () { if (recorder.state === "recording") recorder.stop(); }, MAX_SECONDS * 1000);
    }).catch(function () {
      add("I couldn't use your microphone. Allow it in your browser, or type your question instead.", "ab-bot");
    });
  }

  mic.addEventListener("click", function () {
    if (recorder && recorder.state === "recording") { unlockAudio(); recorder.stop(); return; }
    if (speaking) { stopSpeaking(); return; }
    startRecording();
  });
})();
