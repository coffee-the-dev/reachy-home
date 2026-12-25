/** Live diagnostics: what the robot sees, hears and decides, refreshed live. */

import { describeError, getAttentionDebug, getRecentActivity, subscribe, untilReady } from "../api.js";
import { createConversationPanel } from "../components/conversation-panel.js";
import { h } from "../ui.js";

// The timeline keeps as many events as the app does; older ones drop off the end.
const TIMELINE_KEPT = 500;
const POLL_MS = 250;
const SVG_NS = "http://www.w3.org/2000/svg";
const MODES = {
  tracking: { label: "Following", color: "var(--success)" },
  searching: { label: "Searching", color: "var(--warn)" },
  sound: { label: "Turning to a sound", color: "var(--accent)" },
  scanning: { label: "Scanning", color: "#60a5fa" },
  rest: { label: "Resting", color: "var(--text-muted)" },
  holding: { label: "Holding still (thrash guard)", color: "var(--danger)" },
};

export async function mountAttentionView({ outlet, signal }) {
  const modePanel = buildModePanel();
  const radarPanel = buildRadarPanel();
  const cameraPanel = buildCameraPanel();
  const soundPanel = buildSoundPanel();
  const timelinePanel = buildTimelinePanel(signal);
  const conversation = createConversationPanel({ signal, latencies: true });
  signal.addEventListener("abort", () => conversation.dispose(), { once: true });
  const error = h("p", { class: "settings-status is-error", role: "status", hidden: "hidden" });

  const root = h("section", { class: "view view--attention" },
    h("header", { class: "view-header" },
      h("h1", { class: "view-title" }, "Live diagnostics"),
      h("p", { class: "view-subtitle" },
        "What the robot sees, hears and decides, as it happens: attention, the conversation, recognised voices and " +
        "faces, greetings, tool calls and idle moves. Settings are under Settings → Attention.")),
    error,
    h("div", { class: "attention-grid" },
      modePanel.element, radarPanel.element, soundPanel.element, cameraPanel.element, conversation.root,
      timelinePanel.element));
  outlet.replaceChildren(root);

  while (!signal.aborted) {
    const started = performance.now();
    try {
      const state = await getAttentionDebug();
      if (signal.aborted) return;
      error.hidden = true;
      root.style.setProperty("--mode-color", (MODES[state.mode] || MODES.rest).color);
      modePanel.render(state);
      radarPanel.render(state);
      cameraPanel.render(state);
      soundPanel.render(state);
    } catch (err) {
      if (signal.aborted) return;
      error.textContent = `Attention diagnostics unavailable: ${describeError(err)}`;
      error.hidden = false;
    }
    await new Promise((resolve) => setTimeout(resolve, Math.max(0, POLL_MS - (performance.now() - started))));
  }
}

function panel(title, ...children) {
  return h("section", { class: "settings-section" }, h("h2", { class: "settings-section-title" }, title), ...children);
}

function rows(list, entries) {
  list.replaceChildren(...entries.filter(Boolean).map(([label, value, tone]) =>
    h("div", { class: ["settings-status-row", tone && `is-${tone}`] },
      h("dt", { class: "settings-status-label" }, label),
      h("dd", { class: "settings-status-value" }, value))));
}

const deg = (value) => (value == null ? "-" : `${value >= 0 ? "+" : ""}${value.toFixed(0)}°`);
const secs = (value) => (value == null ? "-" : `${value.toFixed(1)} s`);
const onOff = (value) => (value ? "on" : "off");
// "#3 Alex" for a tracked person the face gallery recognised; "" when there is neither.
const tag = (person) => [person.track_id != null && `#${person.track_id}`, person.name].filter(Boolean).join(" ");

function buildModePanel() {
  const dot = h("span", { class: "attention-mode__dot" });
  const label = h("span", {});
  const since = h("span", { class: "attention-mode__for" });
  const list = h("dl", { class: "settings-status-grid" });
  const element = panel("Mode", h("div", { class: "attention-mode" }, dot, label, since), list);
  return {
    element,
    render({ mode, mode_for_s: modeFor, focus, gaze, settings, guard, robot_speaking: speaking, robot_moving: moving }) {
      const info = MODES[mode] || { label: mode, color: "var(--text-muted)" };
      label.textContent = info.label;
      since.textContent = `for ${secs(modeFor)}`;
      rows(list, [
        ["Target", `${deg(focus.target_yaw_deg)} yaw, ${deg(focus.target_pitch_deg)} pitch`],
        ["Looking now", `${deg(gaze.yaw_deg)} yaw, ${deg(gaze.pitch_deg)} pitch`],
        ["Body", deg(gaze.body_deg)],
        focus.track_id != null && ["Following", `person #${focus.track_id}, moving ${deg(focus.person_speed_deg_s)}/s`],
        focus.mode_ends_in_s != null && ["Ends in", secs(focus.mode_ends_in_s)],
        ["Quiet for", secs(focus.quiet_for_s)],
        focus.scan_in_s != null && ["Scan starts in", secs(focus.scan_in_s)],
        ["Robot speaking", speaking ? "yes" : "no"],
        ["Robot moving", moving ? "yes (sounds ignored)" : "no"],
        ["Body travel", `${guard.travel_deg.toFixed(0)}° in the last ${guard.window_s.toFixed(0)} s (guard at ${guard.limit_deg.toFixed(0)}°)`,
          guard.travel_deg > 0.7 * guard.limit_deg ? "warn" : undefined],
        ["Body limits", `${guard.body_speed_deg_s.toFixed(0)}°/s, ${guard.body_accel_deg_s2.toFixed(0)}°/s²`],
        ["Features", `sound ${onOff(settings.sound_turn_enabled)} · people ${onOff(settings.tracking_enabled)} · scan ${onOff(settings.idle_scan_enabled)}`],
      ]);
    },
  };
}

function svg(tag, attrs = {}, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) if (value != null) el.setAttribute(key, String(value));
  el.append(...children);
  return el;
}

function buildRadarPanel() {
  const size = 300;
  const c = size / 2;
  const r = 120;
  // Yaw is left-positive; straight ahead points up.
  const at = (yawDeg, radius) => {
    const a = (yawDeg * Math.PI) / 180;
    return [c - radius * Math.sin(a), c - radius * Math.cos(a)];
  };
  const ray = (yawDeg, radius, attrs) => {
    const [x, y] = at(yawDeg, radius);
    return svg("line", { x1: c, y1: c, x2: x, y2: y, ...attrs });
  };
  const radar = svg("svg", { viewBox: `0 0 ${size} ${size}`, class: "attention-radar", role: "img", "aria-label": "Top-down view" });
  const legend = h("p", { class: "settings-hint" },
    "Seen from above, front up. Solid: where it looks; dashed: its target; thick: the body; dots: people; orange: the mic array.");
  return {
    element: panel("Top-down", radar, legend),
    render({ settings, gaze, focus, detector, sound }) {
      const parts = [
        svg("circle", { cx: c, cy: c, r, fill: "none", stroke: "var(--border-strong)" }),
        svg("circle", { cx: c, cy: c, r: r / 2, fill: "none", stroke: "var(--border)" }),
        ...[["front", 0], ["left", 90], ["right", -90], ["back", 180]].map(([name, yaw]) => {
          const [x, y] = at(yaw, r + 14);
          return svg("text", { x, y, "text-anchor": "middle", "dominant-baseline": "middle", class: "attention-radar__label" }, name);
        }),
      ];
      if (settings.idle_scan_enabled) {
        const range = settings.idle_scan_range_deg;
        const [x1, y1] = at(range, r - 6);
        const [x2, y2] = at(-range, r - 6);
        parts.push(svg("path", {
          d: `M ${x1} ${y1} A ${r - 6} ${r - 6} 0 ${range > 90 ? 1 : 0} 1 ${x2} ${y2}`,
          fill: "none", stroke: "#60a5fa", "stroke-dasharray": "3 5", "stroke-width": 2, opacity: 0.6,
        }));
      }
      const doa = sound.doa;
      if (doa && doa.age_s < 2) {
        parts.push(ray(doa.yaw_deg, r, { stroke: "var(--accent)", "stroke-width": doa.speech ? 3 : 1.5, opacity: doa.speech || sound.loud ? 0.9 : 0.35 }));
      }
      if (sound.last && sound.last.age_s < 5) {
        const [x, y] = at(sound.last.yaw_deg, r);
        parts.push(svg("circle", { cx: x, cy: y, r: 7, fill: "var(--accent)", opacity: 1 - sound.last.age_s / 5 }));
      }
      for (const person of detector.people) {
        const [x, y] = at(person.yaw_deg, r * 0.72);
        const used = person.used;
        parts.push(svg("circle", { cx: x, cy: y, r: person.track_id === focus.track_id ? 8 : 6, fill: used ? "var(--success)" : "var(--text-muted)" }));
        if (tag(person)) {
          parts.push(svg("text", { x: x + 10, y: y - 8, class: "attention-radar__label" }, tag(person)));
        }
      }
      parts.push(
        ray(gaze.body_deg, 44, { stroke: "var(--text-soft)", "stroke-width": 8, "stroke-linecap": "round" }),
        svg("circle", { cx: c, cy: c, r: 16, fill: "var(--bg-soft)", stroke: "var(--text-soft)" }),
        ray(focus.target_yaw_deg, r, { stroke: "var(--mode-color, var(--text))", "stroke-dasharray": "5 5", "stroke-width": 2 }),
        ray(gaze.yaw_deg, r * 0.9, { stroke: "var(--text)", "stroke-width": 2.5, "stroke-linecap": "round" }),
      );
      radar.replaceChildren(...parts);
    },
  };
}

function buildCameraPanel() {
  const image = h("img", { alt: "Last frame sent to the detect service" });
  const canvas = h("canvas", {});
  const empty = h("div", { class: "attention-camera__empty" });
  const frame = h("div", { class: "attention-camera" }, image, canvas, empty);
  const list = h("dl", { class: "settings-status-grid" });
  const table = h("table", { class: "attention-table" });
  let shownFrames = -1;
  let pending = null;

  image.addEventListener("load", () => {
    if (pending) draw(pending);
  });

  function draw({ image: size, people }) {
    frame.style.aspectRatio = `${size.width} / ${size.height}`;
    const scale = frame.clientWidth / size.width;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = frame.clientWidth * ratio;
    canvas.height = frame.clientHeight * ratio;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio * scale, 0, 0, ratio * scale, 0, 0);
    ctx.lineWidth = 2 / scale;
    ctx.font = `${13 / scale}px system-ui, sans-serif`;
    for (const person of people) {
      const color = person.used ? "#34d399" : "#848b98";
      const { x1, y1, x2, y2 } = person.box;
      ctx.strokeStyle = color;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.fillStyle = color;
      const text = `${tag(person) ? `${tag(person)} ` : ""}${person.confidence.toFixed(2)}`;
      ctx.fillText(text, x1 + 4 / scale, y1 + 15 / scale);
      const [u, v] = person.aim;
      ctx.beginPath();
      ctx.arc(u, v, 6 / scale, 0, Math.PI * 2);
      if (person.from_face) ctx.fill();
      else ctx.stroke();
    }
  }

  return {
    element: Object.assign(panel("Camera and people", frame, list, table), { className: "settings-section attention-wide" }),
    render({ settings, detector }) {
      if (detector.image && detector.frames !== shownFrames) {
        shownFrames = detector.frames;
        pending = detector;
        image.src = `/api/attention/frame.jpg?frame=${detector.frames}`;
      }
      const hasFrame = Boolean(detector.image);
      image.hidden = canvas.hidden = !hasFrame;
      empty.hidden = hasFrame;
      empty.textContent = !settings.tracking_enabled
        ? "Following people is off: no frames are sent."
        : `No frame yet: detector ${detector.state}.`;
      const tone = detector.state === "connected" ? "ok" : settings.tracking_enabled ? "warn" : undefined;
      rows(list, [
        ["Detector", detector.state, tone],
        ["Service", settings.detect_url ? `${settings.detect_model} · ${settings.detect_url}` : "Not set (Settings → Attention)"],
        ["Rate", `${detector.fps.toFixed(1)} fps of ${settings.detect_fps} · ${detector.frames} frames`],
        detector.round_trip_ms != null && ["Latency", `${detector.round_trip_ms.toFixed(0)} ms round trip, ${detector.server_ms != null ? detector.server_ms.toFixed(0) : "-"} ms on the server`],
        detector.answer_age_s != null && ["Last answer", `${secs(detector.answer_age_s)} ago`, detector.answer_age_s > 2 ? "warn" : undefined],
        detector.last_error && ["Last error", detector.last_error, "warn"],
      ]);
      table.replaceChildren(
        h("thead", {}, h("tr", {}, ...["Track", "Confidence", "Yaw", "Pitch", "Aim"].map((name) => h("th", {}, name)))),
        h("tbody", {}, ...(detector.people.length
          ? detector.people.map((person) => h("tr", { class: person.used ? null : "is-ignored" },
            h("td", {}, tag(person) ? `${tag(person)}${person.name && person.name_score != null ? ` (${person.name_score.toFixed(2)})` : ""}` : "-"),
            h("td", {}, `${person.confidence.toFixed(2)}${person.used ? "" : " (ignored)"}`),
            h("td", {}, deg(person.yaw_deg)),
            h("td", {}, deg(person.pitch_deg)),
            h("td", {}, person.from_face ? "face" : "top of box")))
          : [h("tr", {}, h("td", { colspan: "5", class: "attention-table__empty" }, "Nobody in the last frame."))])));
    },
  };
}

function buildSoundPanel() {
  const fill = h("div", { class: "attention-meter__fill" });
  const mark = h("div", { class: "attention-meter__mark" });
  const meter = h("div", { class: "attention-meter", role: "meter", "aria-label": "Microphone level" }, fill, mark);
  const list = h("dl", { class: "settings-status-grid" });
  const toPercent = (dbfs) => Math.min(100, Math.max(0, ((dbfs + 90) / 90) * 100));
  return {
    element: panel("Sound", list, h("p", { class: "settings-hint" }, "Microphone level (−90 to 0 dBFS); the mark is the noise threshold."), meter),
    render({ sound }) {
      const { doa, last } = sound;
      fill.style.width = `${sound.level_dbfs == null ? 0 : toPercent(sound.level_dbfs)}%`;
      fill.classList.toggle("is-loud", sound.loud);
      mark.style.left = `${toPercent(sound.threshold_dbfs)}%`;
      rows(list, [
        ["Mic array", doa ? `${doa.angle_deg.toFixed(0)}° raw (0 left, 90 ahead, 180 right) · ${doa.speech ? "speech" : "no speech"}` : "no reading", doa ? (doa.speech ? "ok" : undefined) : "warn"],
        doa && ["Direction", `${deg(doa.yaw_deg)} in the room`],
        ["Level", sound.level_dbfs == null ? "-" : `${sound.level_dbfs.toFixed(0)} dBFS (threshold ${sound.threshold_dbfs.toFixed(0)})`, sound.loud ? "warn" : undefined],
        ["Decision", sound.status],
        ["Last turn", last ? `${last.trigger} at ${deg(last.yaw_deg)}, ${secs(last.age_s)} ago` : "none yet"],
      ]);
    },
  };
}

function eventRow(event) {
  return h("li", {},
    h("time", {}, new Date(event.at * 1000).toLocaleTimeString()),
    h("span", { class: "attention-badge" }, event.kind),
    h("span", {}, event.text));
}

function buildTimelinePanel(signal) {
  const events = [];
  const hiddenKinds = new Set();
  const kindBoxes = new Map();
  const filters = h("div", { class: "activity-filters", role: "group", "aria-label": "Event kinds shown" });
  const list = h("ol", { class: "attention-events", role: "log" });
  const element = panel("Timeline", filters, list);
  element.classList.add("activity-timeline");

  const render = () => {
    const shown = events.filter((event) => !hiddenKinds.has(event.kind));
    list.replaceChildren(...(shown.length
      ? shown.slice().reverse().map(eventRow)
      : [h("li", { class: "attention-events__empty" }, "No events yet.")]));
  };
  const addKind = (kind) => {
    if (kindBoxes.has(kind)) return;
    const box = h("input", { type: "checkbox", checked: "checked" });
    box.addEventListener("change", () => {
      if (box.checked) hiddenKinds.delete(kind);
      else hiddenKinds.add(kind);
      render();
    });
    kindBoxes.set(kind, box);
    filters.append(h("label", { class: "activity-filter" }, box, h("span", { class: "attention-badge" }, kind)));
  };
  const add = (event) => {
    addKind(event.kind);
    events.push(event);
    if (events.length > TIMELINE_KEPT) events.shift();
  };

  // Live events that arrive before the backlog; null once the backlog is in.
  let pending = [];
  const unsubscribe = subscribe("activity.event", (event) => {
    if (pending) {
      pending.push(event);
      return;
    }
    add(event);
    render();
  });
  signal.addEventListener("abort", unsubscribe, { once: true });
  // Retried: the page can load before the app has mounted /rpc.
  untilReady(getRecentActivity, signal)
    .then(({ events: recent }) => {
      for (const event of recent) add(event);
      const last = recent.length ? recent[recent.length - 1].at : -Infinity;
      for (const event of pending) if (event.at > last) add(event);
    })
    .catch((err) => {
      if (!signal.aborted) console.warn("Failed to load the recent activity", err);
    })
    .finally(() => {
      pending = null;
      render();
    });
  render();
  return { element };
}
