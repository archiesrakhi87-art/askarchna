/*
 * AskArchna chat widget: a floating "AskArchna" chat button for a static site.
 * Usage (one line before </body>):
 *   <script src="askarchna-widget.js" data-api="https://YOUR-API-HOST" data-app="portfolio" defer></script>
 * It calls POST {data-api}/chat and shows the answer with its numbered sources.
 * Answers are rendered as plain text (never as HTML).
 *
 * Voice works like a call: tap "Speak" once and talk. Your words appear as you say them (the browser's
 * own speech recognition) with a sound level; after a short pause (data-voice-pause, default 1.5 s) the
 * question goes to POST {data-api}/chat with "speak": true and the answer is read aloud (Deepgram when the
 * API has a DEEPGRAM_API_KEY, otherwise the browser's voice). Then it listens again, until "End call".
 * Where the browser has no live speech recognition (Firefox), the recording goes to POST /voice and
 * Whisper on Groq reads it instead.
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
  var MAX_SECONDS = 30;  // longest single question
  // The question is done once you've been quiet this long (data-voice-pause, in seconds).
  var PAUSE_MS = Math.round(1000 * (parseFloat(script && script.dataset.voicePause) || 1.5));
  var QUIET_MS = 10000;  // end the call if nothing is said for this long
  var VOICE_TIMEOUT = 45;  // seconds to wait for a spoken answer
  // Wake the server and load the bot while the visitor reads the page, so the first question doesn't wait
  // for a cold start. Opening the chat wakes it again if the page has been open a while.
  var warmedAt = 0;
  function warm() {
    if (OFFLINE || !window.fetch || Date.now() - warmedAt < 240000) return;
    warmedAt = Date.now();
    fetch(API + "/health?warm=1").catch(function () {});
  }
  warm();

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
    ".ab-mic.on{background:#c62828;border-color:#c62828;color:#fff}" +
    ".ab-level{height:4px;margin-top:6px;border-radius:2px;background:rgba(255,255,255,.3);overflow:hidden}" +
    ".ab-level i{display:block;height:100%;width:0;background:#fff;transition:width .1s}.ab-mic:disabled{opacity:.5;cursor:default}.ab-note{font-size:11px;color:var(--muted,#5d5a66);padding:0 14px 8px}";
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
    ? "AI answers come only from this site's content, with sources. Spoken questions are turned into text by your browser, or by Whisper on Groq where the browser can't."
    : "AI answers come only from this site's content, with sources.");
  panel.appendChild(head); panel.appendChild(log); panel.appendChild(form); panel.appendChild(note);
  document.body.appendChild(panel); document.body.appendChild(btn);

  function add(text, who) { var m = el("div", "ab-msg " + who, text); log.appendChild(m); log.scrollTop = log.scrollHeight; return m; }
  function toggle(open) { panel.classList.toggle("open", open); btn.setAttribute("aria-expanded", String(open)); if (open) { input.focus(); warm(); } }
  btn.addEventListener("click", function () { toggle(!panel.classList.contains("open")); });
  var stopVoice = function () {};
  close.addEventListener("click", function () { toggle(false); stopVoice(); });
  // Any link marked data-askarchna-open (for example "Try it now") opens the chat.
  document.addEventListener("click", function (e) {
    var t = e.target && e.target.closest ? e.target.closest("[data-askarchna-open]") : null;
    if (t) { e.preventDefault(); toggle(true); }
  });
  add(OFFLINE
    ? "Hi, I'm AskArchna. I'm getting set up and will answer questions about Archna's work here soon. Until then, her projects, skills and experience are all on this page, and the Contact section reaches her directly."
    : VOICE
      ? "Hi, I'm AskArchna. Ask me about Archna's projects, skills or experience. Type, or tap Speak and just talk: I'll answer out loud and keep listening until you tap End call. Talk over me any time to interrupt."
      : "Hi, I'm AskArchna. Ask me about Archna's projects, skills or experience.", "ab-bot");

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    var q = input.value.trim(); if (!q) return;
    stopVoice();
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

  // ---- Voice: a call. Tap Speak once; it listens, answers out loud, then listens again until End call. ----
  var SR = window.SpeechRecognition || window.webkitSpeechRecognition;  // live words while speaking (Edge, Chrome, Safari)
  var callOn = false, phase = "idle", stream = null, ctx = null, analyser = null, meter = null;
  var rec = null, srBroken = !SR, heard = "", interim = "", recorder = null, chunks = [];
  var mine = null, liveText = null, level = null, turnStart = 0, lastSound = 0, lastWords = 0, firstSound = 0, spoke = false, noise = 0.01;
  var speaking = false, barge = null, loudSince = 0;
  var BARGE_MS = 350;  // talking over the answer for this long stops it and listens
  var player = window.Audio ? new Audio() : null;
  var SILENCE = "data:audio/wav;base64,UklGRnQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YVAAAACAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgA==";

  // Phones only let a page play sound that starts from a tap, so the Speak tap primes the player.
  function unlockAudio() {
    if (!player) return;
    try { player.src = SILENCE; var p = player.play(); if (p && p.catch) p.catch(function () {}); } catch (e) { /* ignore */ }
  }

  function setMic(label, on) { mic.textContent = label; mic.classList.toggle("on", !!on); }

  function pickType() {
    var types = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
    for (var i = 0; i < types.length; i++) { if (MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(types[i])) return types[i]; }
    return "";
  }

  // While the answer plays, keep an ear on the microphone: if the caller talks over it, stop and listen.
  // The browser's echo cancellation keeps the bot's own voice out, and the bar is set well above the room.
  function watchForInterruptions() {
    clearInterval(barge); loudSince = 0;
    if (!analyser) return;
    barge = setInterval(function () {
      if (phase !== "speaking" || !callOn) { clearInterval(barge); return; }
      var v = loudness(), now = Date.now();
      if (v > Math.max(0.035, noise * 4)) {
        if (!loudSince) loudSince = now;
        if (now - loudSince >= BARGE_MS) { clearInterval(barge); stopSpeaking(); listen(); }
      } else { loudSince = 0; }
    }, 50);
  }

  function stopSpeaking() {
    clearInterval(barge);
    if (CAN_SPEAK && speaking) { window.speechSynthesis.cancel(); }
    if (player && speaking) { player.onended = player.onerror = null; try { player.pause(); } catch (e) { /* ignore */ } }
    speaking = false;
  }

  // After the answer has been spoken, listen for the next question while the call is on.
  function afterSpeaking() { clearInterval(barge); speaking = false; if (callOn && phase === "speaking") listen(); }

  function playAnswer(data) {
    phase = "speaking";
    var src = data.audio_url ? API + data.audio_url
      : data.audio ? "data:" + (data.audio_type || "audio/mpeg") + ";base64," + data.audio : "";
    if (!player || !src) { speak(data.answer); return; }
    speaking = true;
    watchForInterruptions();
    player.onended = afterSpeaking;
    // If the voice link fails, the browser reads the answer instead.
    player.onerror = function () { player.onerror = null; speak(data.answer); };
    player.src = src;  // streams, so it starts playing before the whole answer has been voiced
    var p = player.play();
    if (p && p.catch) p.catch(function () { player.onerror = null; speak(data.answer); });
  }

  function speak(text) {
    if (!CAN_SPEAK || !text) { afterSpeaking(); return; }
    var clean = text.replace(/\s*\[\d+\]/g, "").replace(/\*+/g, "").replace(/\s+/g, " ").trim();
    // Chrome stops long utterances after about 15 seconds, so speak one sentence at a time.
    var parts = clean.match(/[^.!?]+[.!?]*/g) || [clean];
    var voices = window.speechSynthesis.getVoices() || [];
    var voice = null;
    for (var i = 0; i < voices.length && !voice; i++) { if (voices[i].lang === VOICE_LANG) voice = voices[i]; }
    for (var j = 0; j < voices.length && !voice; j++) { if ((voices[j].lang || "").indexOf(VOICE_LANG.split("-")[0]) === 0) voice = voices[j]; }
    window.speechSynthesis.cancel();
    speaking = true;
    if (callOn) watchForInterruptions();
    parts.forEach(function (part, n) {
      var u = new SpeechSynthesisUtterance(part.trim());
      u.lang = voice ? voice.lang : VOICE_LANG; if (voice) u.voice = voice;
      if (n === parts.length - 1) { u.onend = u.onerror = afterSpeaking; }
      window.speechSynthesis.speak(u);
    });
  }

  // How loud the microphone is right now (0 to about 0.5).
  function loudness() {
    if (!analyser) return 0;
    var buf = new Float32Array(analyser.fftSize); analyser.getFloatTimeDomainData(buf);
    var sum = 0; for (var i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
    return Math.sqrt(sum / buf.length);
  }

  function showWords() {
    if (!liveText) return;
    var words = (heard + " " + interim).replace(/\s+/g, " ").trim();
    liveText.textContent = words || "Listening… go ahead and ask";
    log.scrollTop = log.scrollHeight;
  }

  function startRecognition() {
    if (srBroken) return;
    try {
      rec = new SR(); rec.lang = VOICE_LANG; rec.continuous = true; rec.interimResults = true;
      rec.onresult = function (e) {
        interim = "";
        for (var i = e.resultIndex; i < e.results.length; i++) {
          var t = e.results[i][0].transcript;
          if (e.results[i].isFinal) heard += " " + t; else interim += " " + t;
        }
        if ((heard + interim).trim()) { spoke = true; lastWords = Date.now(); }
        showWords();
      };
      rec.onerror = function (e) { if (e && e.error !== "no-speech" && e.error !== "aborted") srBroken = true; };
      // Browsers end recognition on their own after a while; carry on while this turn is still listening.
      rec.onend = function () { if (phase === "listening" && !srBroken) { try { rec.start(); } catch (err) { /* ignore */ } } };
      rec.start();
    } catch (e) { srBroken = true; }
  }

  function listen() {
    if (!callOn) return;
    phase = "listening"; heard = ""; interim = ""; spoke = false; firstSound = 0; chunks = [];
    turnStart = lastSound = lastWords = Date.now();
    mine = add("", "ab-me");
    liveText = el("span", "", ""); mine.appendChild(liveText);
    level = el("div", "ab-level"); level.appendChild(el("i")); mine.appendChild(level);
    showWords();
    startRecognition();
    // A recording too, in case the browser's live words aren't available; Whisper then reads it.
    try {
      var type = pickType();
      recorder = type ? new MediaRecorder(stream, { mimeType: type }) : new MediaRecorder(stream);
      recorder.ondataavailable = function (e) { if (e.data && e.data.size) chunks.push(e.data); };
      recorder.start(250);
    } catch (e) { recorder = null; }
    clearInterval(meter);
    meter = setInterval(tick, 100);
  }

  // Ten times a second: move the sound level, and decide whether the question is finished.
  function tick() {
    if (phase !== "listening") return;
    var v = loudness(), now = Date.now();
    // Follow the room's background noise (down fast, up slowly), and count only sound well above it.
    noise = v < noise ? noise * 0.8 + v * 0.2 : noise * 0.995 + v * 0.005;
    if (v > Math.max(0.012, noise * 2.5)) {
      lastSound = now; if (!firstSound) firstSound = now;
      if (analyserOnly()) spoke = true;
    }
    // Sound but still no live words after a few seconds: the browser's recognition isn't working, so rely on the level.
    if (!analyserOnly() && firstSound && !spoke && now - firstSound > 2500) { srBroken = true; spoke = true; }
    if (level && level.firstChild) level.firstChild.style.width = Math.min(100, Math.round(v / 0.15 * 100)) + "%";
    // With live words, the question ends when the words stop; without them, when the sound stops.
    var quietSince = analyserOnly() ? lastSound : lastWords;
    if (spoke && now - quietSince >= PAUSE_MS) { finishTurn(); return; }
    if (!spoke && now - turnStart >= QUIET_MS) { mine.remove(); endCall("I didn't hear anything, so I ended the call. Tap Speak when you're ready."); return; }
    if (now - turnStart >= MAX_SECONDS * 1000) finishTurn();
  }

  // True when the browser isn't giving live words, so the sound level alone decides.
  function analyserOnly() { return srBroken || !rec; }

  function stopListening() {
    clearInterval(meter);
    if (rec) { rec.onend = null; try { rec.stop(); } catch (e) { /* ignore */ } rec = null; }
    if (recorder && recorder.state === "recording") { try { recorder.stop(); } catch (e) { /* ignore */ } }
    if (level) { level.remove(); level = null; }
  }

  function finishTurn() {
    phase = "thinking";
    var r = rec, proceeded = false;
    rec = null;
    stopListening();
    // Let the browser hand over its last words (and the recorder its last audio) before asking.
    function proceed() {
      if (proceeded) return; proceeded = true;
      if (!callOn) return;
      var words = (heard + " " + interim).replace(/\s+/g, " ").trim();
      var blob = chunks.length ? new Blob(chunks, { type: (recorder && recorder.mimeType) || "audio/webm" }) : null;
      if (!words && (!blob || blob.size < 1000)) {
        liveText.textContent = "(no words heard)";
        endCall("I didn't catch that, so I ended the call. Tap Speak to try again.");
        return;
      }
      liveText.textContent = words || "(voice question)";
      ask(words, blob);
    }
    if (r && !srBroken) {
      r.onend = proceed;
      try { r.stop(); } catch (e) { proceed(); }
      setTimeout(proceed, 900);
    } else {
      if (r) { r.onend = null; try { r.stop(); } catch (e) { /* ignore */ } }
      setTimeout(proceed, 300);
    }
  }

  function ask(words, blob) {
    var pending = add("Thinking…", "ab-bot");
    var ctrl = window.AbortController ? new AbortController() : null;
    var guard = setTimeout(function () { if (ctrl) ctrl.abort(); }, VOICE_TIMEOUT * 1000);
    var req = words
      ? fetch(API + "/chat", { method: "POST", headers: { "Content-Type": "application/json" }, signal: ctrl ? ctrl.signal : undefined,
          body: JSON.stringify({ app: APP, session_id: session, message: words.slice(0, 1000), speak: true }) })
      : fetch(API + "/voice?app=" + encodeURIComponent(APP) + "&session_id=" + encodeURIComponent(session) + "&lang=" + VOICE_LANG.split("-")[0],
          { method: "POST", headers: { "Content-Type": (blob.type || "audio/webm").split(";")[0] }, body: blob, signal: ctrl ? ctrl.signal : undefined });
    req.then(function (r) {
        return r.json().catch(function () { return {}; }).then(function (data) {
          if (!r.ok) { var e = new Error("HTTP " + r.status); e.status = r.status; e.detail = data && data.detail; throw e; }
          return data;
        });
      })
      .then(function (data) {
        if (data.transcript) liveText.textContent = data.transcript;
        show(pending, data);
        log.scrollTop = log.scrollHeight;
        if (callOn) playAnswer(data);
      })
      .catch(function (err) {
        var friendly = err && [413, 415, 422, 429, 503].indexOf(err.status) !== -1 && typeof err.detail === "string";
        if (err && err.name === "AbortError") pending.textContent = "That took too long, so I stopped waiting. Please try again, or type your question.";
        else pending.textContent = friendly ? err.detail : "Sorry, I couldn't reach the assistant just now. Please try again in a moment, or type your question.";
        endCall();
      })
      .then(function () { clearTimeout(guard); });
  }

  function startCall() {
    unlockAudio();
    var audio = { echoCancellation: true, noiseSuppression: true, autoGainControl: true };
    navigator.mediaDevices.getUserMedia({ audio: audio }).then(function (s) {
      stream = s; callOn = true; setMic("End call", true);
      var AC = window.AudioContext || window.webkitAudioContext;
      if (AC) {
        try {
          ctx = new AC(); analyser = ctx.createAnalyser(); analyser.fftSize = 1024;
          ctx.createMediaStreamSource(stream).connect(analyser);
          if (ctx.resume) ctx.resume();
        } catch (e) { analyser = null; }
      }
      listen();
    }).catch(function () {
      add("I couldn't use your microphone. Allow it in your browser, or type your question instead.", "ab-bot");
    });
  }

  function endCall(message) {
    callOn = false;
    stopListening();
    stopSpeaking();
    if (liveText && phase === "listening" && !(heard + interim).trim()) { mine.remove(); }
    phase = "idle";
    if (stream) { stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; }
    if (ctx && ctx.close) { try { ctx.close(); } catch (e) { /* ignore */ } }
    ctx = analyser = null;
    setMic("Speak", false);
    if (message) add(message, "ab-bot");
  }

  mic.addEventListener("click", function () { if (callOn) endCall(); else startCall(); });
  stopVoice = function () { if (callOn) endCall(); };
})();
