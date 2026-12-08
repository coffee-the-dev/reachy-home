/** Live transcript plus the backend's per-response timings: the Talk view's sidebar, opened from the header's
 * conversation button, or an always-open panel when there is no button (the live diagnostics page).
 * It starts from the app's history of this run, so a page opened mid-conversation still shows earlier turns.
 * User lines carry who said them when a voice was recognised; tool calls and quiet mode show between the lines.
 * Timings show when Settings turns them on (saved in this browser), or always when `latencies` says so. */

import { getConversationHistory, getQuietMode, setQuietMode, subscribe, untilReady } from "../api.js";
import { SHOW_LATENCIES_KEY } from "../constants.js";
import { h } from "../ui.js";

const LATENCY_STAGES = Object.freeze([
  ["vad_decision_ms", "VAD end decision"],
  ["smart_status", "Smart Turn decision"],
  ["stt_ms", "Transcription"],
  ["llm_ms", "Response generation"],
  ["tts_ttfa_ms", "Voice synthesis to first audio"],
  ["hold_ms", "Hold time before response"],
]);

const STATUS_LABELS = Object.freeze({
  cancelled: "Interrupted",
  failed: "Failed",
  incomplete: "Incomplete",
});

// Within this distance of the bottom, new rows keep the list scrolled down.
const STICK_TO_BOTTOM_PX = 24;

/** Build the panel, driven by the header `toggle` button when there is one. Returns { root, dispose }. */
export function createConversationPanel({ toggle = null, signal, latencies = null }) {
  // Read once per mount; a Settings change applies on return.
  const showLatencies = latencies ?? localStorage.getItem(SHOW_LATENCIES_KEY) === "1";
  let partialRow = null;
  let lastSeq = 0;
  // Final user rows by sequence number, for a speaker recognised after the text arrived.
  const userRows = new Map();
  // Live events that arrive before the history snapshot; null once it is rendered.
  let pending = [];

  const list = h("ol", {
    class: "talk-log__list",
    role: "log",
    "data-empty": "The conversation will show up here.",
  });
  const quiet = h("input", { type: "checkbox" });
  const quietToggle = h(
    "label",
    { class: "talk-log__quiet", title: 'Holds every reply until someone says "Reachy, disable quiet mode"' },
    quiet,
    "Quiet mode"
  );
  const root = h(
    "aside",
    { id: "talk-log", class: ["talk-log", !toggle && "talk-log--inline"], "aria-label": "Conversation" },
    h("div", { class: "talk-log__header" }, h("h2", { class: "talk-log__title" }, "Conversation"), quietToggle),
    list
  );
  const onToggle = () => setOpen(root.hidden);
  if (toggle) {
    toggle.addEventListener("click", onToggle);
    toggle.hidden = false;
    setOpen(false);
  }

  const renderers = {
    "conversation.transcript": onTranscript,
    "conversation.speaker": onSpeaker,
    "conversation.note": onNote,
    "conversation.latency": onLatency,
  };
  const unsubscribers = Object.entries(renderers).map(([method, render]) =>
    subscribe(method, (params) => (pending ? pending.push([render, params]) : apply(render, params)))
  );
  unsubscribers.push(subscribe("quiet.changed", ({ enabled }) => (quiet.checked = enabled)));
  quiet.addEventListener("change", () => {
    const wanted = quiet.checked;
    setQuietMode(wanted).catch((error) => {
      quiet.checked = !wanted;
      console.warn("Failed to change quiet mode", error);
    });
  });
  untilReady(getQuietMode, signal)
    .then(({ enabled }) => (quiet.checked = enabled))
    .catch(() => (quietToggle.hidden = true));
  // Retried: the desktop app can load this page before the app has mounted /rpc.
  untilReady(getConversationHistory, signal)
    .then(({ events }) => {
      for (const { method, params } of events) apply(renderers[method], params);
    })
    .catch((error) => {
      if (!signal.aborted) console.warn("Failed to load the conversation history", error);
    })
    .finally(() => {
      const buffered = pending;
      pending = null;
      // Buffered partials may predate a final transcript the snapshot already holds.
      for (const [render, params] of buffered) if (params.seq != null) apply(render, params);
    });

  function apply(render, params) {
    if (params.seq != null) {
      if (params.seq <= lastSeq) return;
      lastSeq = params.seq;
    }
    render(params);
  }

  function setOpen(open) {
    root.hidden = !open;
    toggle.classList.toggle("is-active", open);
    toggle.classList.remove("has-unread");
    toggle.setAttribute("aria-expanded", String(open));
    toggle.setAttribute("aria-label", open ? "Hide conversation" : "Show conversation");
    if (open) list.scrollTop = list.scrollHeight;
  }

  function keepScrolledDown(mutate) {
    const atBottom = list.scrollHeight - list.scrollTop - list.clientHeight <= STICK_TO_BOTTOM_PX;
    mutate();
    if (root.hidden && toggle) toggle.classList.add("has-unread");
    else if (atBottom) list.scrollTop = list.scrollHeight;
  }

  function onTranscript({ role, text, final, seq, ...rest }) {
    if (!text || (role !== "user" && role !== "assistant")) return;
    keepScrolledDown(() => {
      let row = role === "user" ? partialRow : null;
      // A user partial still open when the robot answers never got a final transcript.
      if (role === "assistant") partialRow = null;
      if (!row) {
        row = h("li", { class: ["talk-log__row", `talk-log__row--${role}`] }, h("span", { class: "talk-log__text" }));
        list.append(row);
      }
      row.querySelector(".talk-log__text").textContent = text;
      row.classList.toggle("is-partial", !final);
      if (role !== "user") return;
      partialRow = final ? null : row;
      if (!final) return;
      userRows.set(seq, row);
      if ("speaker" in rest) showSpeaker(row, rest.speaker, rest.speaker_score);
    });
  }

  function onSpeaker({ transcript_seq: transcriptSeq, speaker, speaker_score: score }) {
    const row = userRows.get(transcriptSeq);
    if (row) showSpeaker(row, speaker, score);
  }

  function showSpeaker(row, name, score) {
    const label = typeof score === "number" ? `${name ?? "Unknown voice"} · ${score.toFixed(2)}` : name ?? "Unknown voice";
    row.querySelector(".talk-log__speaker")?.remove();
    row.prepend(h("span", { class: ["talk-log__speaker", !name && "is-unknown"] }, label));
  }

  function onNote({ kind, text }) {
    keepScrolledDown(() =>
      list.append(
        h(
          "li",
          { class: ["talk-log__row", "talk-log__row--note"] },
          h("span", { class: "talk-log__kind" }, kind),
          h("span", { class: "talk-log__text" }, text)
        )
      )
    );
  }

  function onLatency(latency) {
    if (!showLatencies) return;
    const status = STATUS_LABELS[latency.status];
    const summary = `End-to-end ${formatMs(latency.e2e_ms)}${status ? ` · ${status}` : ""}`;
    keepScrolledDown(() => {
      list.append(
        h(
          "li",
          { class: "talk-log__row talk-log__row--timings" },
          h(
            "details",
            { class: "talk-log__timings" },
            h("summary", {}, summary),
            h(
              "dl",
              {},
              LATENCY_STAGES.map(([key, label]) => [
                h("dt", {}, label),
                h("dd", {}, typeof latency[key] === "string" ? latency[key] : formatMs(latency[key])),
              ])
            )
          )
        )
      );
    });
  }

  return {
    root,
    dispose() {
      for (const unsubscribe of unsubscribers) unsubscribe();
      if (!toggle) return;
      toggle.removeEventListener("click", onToggle);
      toggle.classList.remove("is-active", "has-unread");
      toggle.hidden = true;
    },
  };
}

function formatMs(ms) {
  return typeof ms === "number" ? `${ms} ms` : "n/a";
}
