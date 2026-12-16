/** Settings view: Hugging Face connection, voice, and runtime status. */

import {
  applyVoice,
  deleteWakeWordModel,
  describeError,
  getAttention,
  getCurrentVoice,
  getStatus,
  getWakeWord,
  listVoices,
  saveBackendConfig,
  saveVoice,
  saveSpeechConfig,
  saveAttention,
  saveWakeWord,
  setGesturesEnabled,
  setGesturesLevel,
  setIdleMoveWeights,
  standbyNow,
  subscribe,
  untilReady,
  uploadWakeWordModel,
  wakeNow,
} from "../api.js";
import { SHOW_LATENCIES_KEY } from "../constants.js";
import { h } from "../ui.js";
import { ROUTES } from "../constants.js";

const HF_CONNECTION_MODES = Object.freeze({
  DEPLOYED: "deployed",
  LOCAL: "local",
});

const DEFAULT_HF_HOST = "localhost";
const DEFAULT_HF_PORT = 8765;

const HF_MODE_HINTS = Object.freeze({
  [HF_CONNECTION_MODES.DEPLOYED]: "Uses the hosted Hugging Face backend. No API key required.",
  [HF_CONNECTION_MODES.LOCAL]: "Connects directly to the host and port below.",
});

export async function mountSettingsView({ outlet, signal, navigate }) {
  const connectionSection = buildConnectionSection({
    onSaved: () =>
      Promise.all([
        refreshStatus({ statusSection, connectionSection, speechSection, movementSection, signal }),
        refreshVoices({ voiceSection, signal }),
      ]),
  });
  const voiceSection = buildVoiceSection();
  const statusSection = buildStatusSection({ navigate });
  const speechSection = buildSpeechSection();
  const wakeWordSection = buildWakeWordSection({ signal });
  const movementSection = buildMovementSection();
  const attentionSection = buildAttentionSection();
  const developerSection = buildDeveloperSection();

  const view = h(
    "section",
    { class: "view view--settings" },
    h(
      "header",
      { class: "view-header" },
      h("h1", { class: "view-title" }, "Settings"),
      h("p", { class: "view-subtitle" }, "Connection, voice, speech behavior, wake word, movement, attention, and runtime state for Reachy Mini.")
    ),
    connectionSection.element,
    voiceSection.element,
    speechSection.element,
    wakeWordSection.element,
    movementSection.element,
    attentionSection.element,
    statusSection.element,
    developerSection
  );
  outlet.replaceChildren(view);

  await Promise.all([
    refreshStatus({ statusSection, connectionSection, speechSection, movementSection, signal }),
    refreshVoices({ voiceSection, signal }),
    refreshWakeWord({ wakeWordSection, signal }),
    refreshAttention({ attentionSection, signal }),
  ]);
}

function buildConnectionSection({ onSaved } = {}) {
  const hfModeSelect = h(
    "select",
    { class: "settings-select", name: "hf_mode" },
    h("option", { value: HF_CONNECTION_MODES.DEPLOYED }, "Hosted"),
    h("option", { value: HF_CONNECTION_MODES.LOCAL }, "Local")
  );
  const hfHostInput = h("input", {
    type: "text",
    name: "hf_host",
    autocomplete: "off",
    placeholder: DEFAULT_HF_HOST,
    value: DEFAULT_HF_HOST,
    class: "settings-input",
  });
  const hfPortInput = h("input", {
    type: "number",
    name: "hf_port",
    min: "1",
    max: "65535",
    step: "1",
    inputmode: "numeric",
    value: String(DEFAULT_HF_PORT),
    class: "settings-input",
  });
  const hfLocalFields = h(
    "div",
    { class: "settings-field-row", "data-role": "hf-local-fields" },
    h(
      "label",
      { class: "settings-field" },
      h("span", { class: "settings-label" }, "Host/IP"),
      hfHostInput
    ),
    h(
      "label",
      { class: "settings-field" },
      h("span", { class: "settings-label" }, "Port"),
      hfPortInput
    )
  );
  const hint = h("p", { class: "settings-hint" }, "");
  const status = h("p", { class: "settings-status", role: "status", "aria-live": "polite" });
  const submitButton = h("button", { type: "submit", class: "btn btn--primary" }, "Save connection");

  const form = h(
    "form",
    { class: "settings-form" },
    h(
      "label",
      { class: "settings-field" },
      h("span", { class: "settings-label" }, "Hugging Face connection"),
      hfModeSelect
    ),
    hfLocalFields,
    hint,
    h("div", { class: "settings-actions" }, submitButton),
    status
  );

  const element = h(
    "section",
    { class: "settings-section" },
    h("h2", { class: "settings-section-title" }, "Connection"),
    form
  );

  function syncLocalFields() {
    const isLocal = hfModeSelect.value === HF_CONNECTION_MODES.LOCAL;
    hfLocalFields.style.display = isLocal ? "" : "none";
    hfHostInput.disabled = !isLocal;
    hfPortInput.disabled = !isLocal;
    hfHostInput.required = isLocal;
    hfPortInput.required = isLocal;
    hint.textContent = HF_MODE_HINTS[hfModeSelect.value] || "";
  }

  hfModeSelect.addEventListener("change", syncLocalFields);

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (submitButton.disabled) return;
    submitButton.disabled = true;
    hfModeSelect.disabled = true;
    hfHostInput.disabled = true;
    hfPortInput.disabled = true;
    form.setAttribute("aria-busy", "true");
    status.classList.remove("is-error");
    status.textContent = "Saving…";
    try {
      const payload = { hf_mode: hfModeSelect.value };
      if (hfModeSelect.value === HF_CONNECTION_MODES.LOCAL) {
        payload.hf_host = hfHostInput.value.trim();
        if (hfPortInput.value) {
          payload.hf_port = Number.parseInt(hfPortInput.value, 10);
        }
      }
      const result = await saveBackendConfig(payload);
      status.textContent =
        result?.message || (result?.requires_restart ? "Saved. Restart the app to apply." : "Saved.");
      await onSaved?.();
    } catch (error) {
      status.textContent = `Failed to save: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      submitButton.disabled = false;
      hfModeSelect.disabled = false;
      syncLocalFields();
      form.removeAttribute("aria-busy");
    }
  });

  syncLocalFields();

  return {
    element,
    syncFromStatus(payload) {
      if (Object.values(HF_CONNECTION_MODES).includes(payload?.hf_connection_mode)) {
        hfModeSelect.value = payload.hf_connection_mode;
      }
      if (payload?.hf_direct_host) {
        hfHostInput.value = payload.hf_direct_host;
      }
      if (payload?.hf_direct_port != null) {
        hfPortInput.value = String(payload.hf_direct_port);
      }
      syncLocalFields();
    },
  };
}

function buildVoiceSection() {
  const select = h(
    "select",
    { class: "settings-select", name: "voice", disabled: "disabled" },
    h("option", { value: "" }, "Loading voices…")
  );
  const status = h("p", { class: "settings-status", role: "status", "aria-live": "polite" });
  // Apply lasts until the personality changes; Save makes it the personality's own voice.
  const submitButton = h(
    "button",
    { type: "submit", class: "btn btn--primary", disabled: "disabled" },
    "Apply voice"
  );
  const saveButton = h(
    "button",
    { type: "button", class: "btn btn--secondary", disabled: "disabled" },
    "Save for personality"
  );
  const form = h(
    "form",
    { class: "settings-form" },
    h("label", { class: "settings-field" }, h("span", { class: "settings-label" }, "Voice"), select),
    h("div", { class: "settings-actions" }, submitButton, saveButton),
    status
  );

  const element = h(
    "section",
    { class: "settings-section" },
    h("h2", { class: "settings-section-title" }, "Voice"),
    form
  );

  async function runVoiceAction({ action, pending, done, failure }) {
    if (submitButton.disabled || !select.value) return;
    submitButton.disabled = true;
    saveButton.disabled = true;
    select.disabled = true;
    form.setAttribute("aria-busy", "true");
    status.classList.remove("is-error");
    status.textContent = pending;
    try {
      const result = await action(select.value);
      status.textContent = result?.status || done;
    } catch (error) {
      status.textContent = `${failure}: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      submitButton.disabled = !select.value;
      saveButton.disabled = !select.value;
      select.disabled = !select.value;
      form.removeAttribute("aria-busy");
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    runVoiceAction({
      action: applyVoice,
      pending: "Applying…",
      done: "Voice applied.",
      failure: "Failed to apply",
    });
  });

  saveButton.addEventListener("click", () => {
    runVoiceAction({
      action: saveVoice,
      pending: "Saving…",
      done: "Voice saved for this personality.",
      failure: "Failed to save",
    });
  });

  return {
    element,
    setOptions(voices, current) {
      select.replaceChildren();
      if (!voices.length) {
        select.appendChild(h("option", { value: "" }, "No voices available"));
        select.disabled = true;
        submitButton.disabled = true;
        saveButton.disabled = true;
        status.textContent = "Voices are unavailable right now.";
        return;
      }
      for (const v of voices) {
        const opt = h("option", { value: v }, v);
        if (v === current) opt.selected = true;
        select.appendChild(opt);
      }
      select.disabled = false;
      submitButton.disabled = false;
      saveButton.disabled = false;
      status.textContent = "";
    },
  };
}

function buildSpeechSection() {
  const localVad = h("input", { type: "checkbox", name: "local_vad_enabled", disabled: "disabled" });
  const localBargeIn = h("input", { type: "checkbox", name: "local_barge_in_enabled", disabled: "disabled" });
  const status = h("p", { class: "settings-status", role: "status", "aria-live": "polite" });
  const submitButton = h("button", { type: "submit", class: "btn btn--primary", disabled: "disabled" }, "Save speech settings");
  const form = h("form", { class: "settings-form" },
    h("label", { class: "settings-toggle" }, localVad,
      h("span", {}, h("strong", {}, "Local speech detection"),
        h("span", { class: "settings-hint" }, "Detect speech on the robot to pause antenna and idle movement sooner."))),
    h("label", { class: "settings-toggle" }, localBargeIn,
      h("span", {}, h("strong", {}, "Local barge-in"),
        h("span", { class: "settings-hint" }, "Stop the robot's speech sooner when you speak. Requires local speech detection."))),
    h("p", { class: "settings-hint" }, "Changes are saved and reconnect the conversation to apply."),
    h("div", { class: "settings-actions" }, submitButton), status);
  const element = h("section", { class: "settings-section" },
    h("h2", { class: "settings-section-title" }, "Speech behavior"), form);

  localVad.addEventListener("change", () => { localBargeIn.disabled = !localVad.checked; });

  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (submitButton.disabled) return;
    submitButton.disabled = true;
    localVad.disabled = true;
    localBargeIn.disabled = true;
    form.setAttribute("aria-busy", "true");
    status.classList.remove("is-error");
    status.textContent = "Saving…";
    try {
      const result = await saveSpeechConfig({ local_vad_enabled: localVad.checked, local_barge_in_enabled: localBargeIn.checked });
      localVad.checked = result.local_vad_enabled;
      localBargeIn.checked = result.local_barge_in_enabled;
      status.textContent = result.message || "Saved.";
    } catch (error) {
      status.textContent = `Failed to save: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      submitButton.disabled = false;
      localVad.disabled = false;
      localBargeIn.disabled = !localVad.checked;
      form.removeAttribute("aria-busy");
    }
  });
  return {
    element,
    syncFromStatus(payload) {
      localVad.checked = payload.local_vad_enabled;
      localBargeIn.checked = payload.local_barge_in_enabled;
      localVad.disabled = false;
      localBargeIn.disabled = !localVad.checked;
      submitButton.disabled = false;
    },
  };
}

function buildWakeWordSection({ signal }) {
  const enabled = h("input", { type: "checkbox", name: "wake_enabled", disabled: "disabled" });
  const modelSelect = h(
    "select",
    { class: "settings-select", name: "wake_model", disabled: "disabled" },
    h("option", { value: "" }, "Loading models…")
  );
  const thresholdInput = h("input", {
    type: "number", name: "wake_threshold", inputmode: "decimal", class: "settings-input",
    min: "0.05", max: "0.99", step: "0.05", value: "0.5", disabled: "disabled",
  });
  const windowInput = h("input", {
    type: "number", name: "wake_window_s", inputmode: "decimal", class: "settings-input",
    min: "0", max: "600", step: "1", value: "20", disabled: "disabled",
  });
  const cooldownInput = h("input", {
    type: "number", name: "wake_cooldown_s", inputmode: "decimal", class: "settings-input",
    min: "0", max: "10", step: "0.5", value: "1.5", disabled: "disabled",
  });
  const stateLine = h("p", { class: "settings-hint" }, "");
  const status = h("p", { class: "settings-status", role: "status", "aria-live": "polite" });
  const submitButton = h("button", { type: "submit", class: "btn btn--primary", disabled: "disabled" }, "Save wake word settings");
  const manualToggle = h("button", { type: "button", class: "btn btn--secondary", hidden: "hidden" }, "Wake now");

  const uploadInput = h("input", { type: "file", accept: ".onnx", class: "settings-input" });
  const uploadButton = h("button", { type: "button", class: "btn btn--secondary" }, "Upload .onnx");
  const customList = h("div", { class: "settings-form" });
  const customPanel = h(
    "details",
    { class: "settings-subsection" },
    h("summary", {}, "Custom openWakeWord models"),
    h("p", { class: "settings-hint" },
      "Upload custom-trained openWakeWord .onnx files (or drop them into the instance wake_words/ folder)."),
    h("div", { class: "settings-field-row" }, uploadInput, uploadButton),
    customList
  );

  const form = h(
    "form",
    { class: "settings-form" },
    h(
      "label",
      { class: "settings-toggle" },
      enabled,
      h("span", {},
        h("strong", {}, "Require wake word"),
        h("span", { class: "settings-hint" },
          "Keep microphone audio out of the conversation until the wake word is heard, then stay open for follow-ups. Attention, idle moves and sight greetings stay active."))
    ),
    h("label", { class: "settings-field" }, h("span", { class: "settings-label" }, "Wake word model (openWakeWord)"), modelSelect),
    h(
      "div",
      { class: "settings-field-row" },
      h("label", { class: "settings-field" }, h("span", { class: "settings-label" }, "Threshold"), thresholdInput),
      h("label", { class: "settings-field" }, h("span", { class: "settings-label" }, "Follow-up window (s)"), windowInput),
      h("label", { class: "settings-field" }, h("span", { class: "settings-label" }, "Cooldown (s)"), cooldownInput)
    ),
    stateLine,
    h("div", { class: "settings-actions" }, submitButton, manualToggle),
    customPanel,
    status
  );
  const element = h("section", { class: "settings-section" }, h("h2", { class: "settings-section-title" }, "Wake word"), form);

  let latest = null;
  let dirty = false;

  const syncFieldsDisabled = () => {
    const off = !enabled.checked;
    modelSelect.disabled = off;
    thresholdInput.disabled = off;
    windowInput.disabled = off;
    cooldownInput.disabled = off;
  };
  enabled.addEventListener("change", () => { dirty = true; syncFieldsDisabled(); });
  for (const input of [modelSelect, thresholdInput, windowInput, cooldownInput]) {
    input.addEventListener("change", () => { dirty = true; });
  }

  const renderStateLine = (payload) => {
    const activeLabel = (payload.models || []).find((m) => m.id === payload.model)?.label || payload.model;
    const stateLabels = {
      disabled: "Always listening (wake word off)",
      standby: `Standby · waiting for "${activeLabel}"`,
      awake: payload.window_remaining_s != null ? `Awake · ${payload.window_remaining_s} s follow-up left` : "Awake",
    };
    const err = payload.error ? ` · Error: ${payload.error}` : "";
    stateLine.textContent = `Now: ${stateLabels[payload.state] || payload.state}${err}`;
    manualToggle.hidden = !payload.enabled;
    manualToggle.textContent = payload.state === "awake" ? "Return to standby" : "Wake now";
  };

  const renderCustomModels = (payload) => {
    customList.replaceChildren();
    const custom = (payload.models || []).filter((m) => m.source === "custom");
    if (!custom.length) {
      customList.append(h("p", { class: "settings-hint" }, "No custom models uploaded yet."));
      return;
    }
    for (const model of custom) {
      const inUse = payload.enabled && payload.model === model.id;
      const removeButton = h(
        "button",
        {
          type: "button",
          class: "btn btn--secondary",
          disabled: inUse ? "disabled" : null,
          title: inUse ? "Switch models or disable wake word before deleting" : "Delete custom model",
        },
        "Delete"
      );
      removeButton.addEventListener("click", async () => {
        removeButton.disabled = true;
        status.classList.remove("is-error");
        status.textContent = `Deleting ${model.label}…`;
        try {
          show(await deleteWakeWordModel(model.id), { force: true });
          status.textContent = `Deleted ${model.label}.`;
        } catch (error) {
          status.textContent = `Failed to delete: ${describeError(error)}`;
          status.classList.add("is-error");
          removeButton.disabled = false;
        }
      });
      customList.append(
        h("div", { class: "settings-actions" }, h("span", { class: "settings-label" }, `${model.label} (${model.id}.onnx)`), removeButton)
      );
    }
  };

  const show = (payload, { force = false } = {}) => {
    latest = payload;
    renderStateLine(payload);
    renderCustomModels(payload);
    if (!dirty || force) {
      enabled.checked = Boolean(payload.enabled);
      enabled.disabled = false;
      const models = payload.models || [];
      modelSelect.replaceChildren();
      for (const model of models) {
        const tag = model.source === "custom" ? "custom" : model.cached ? "ready" : "downloads on enable";
        const option = h("option", { value: model.id }, `${model.label} (${tag})`);
        if (model.id === payload.model) option.selected = true;
        modelSelect.append(option);
      }
      if (payload.model && !models.some((m) => m.id === payload.model)) {
        const extra = h("option", { value: payload.model, selected: "selected" }, payload.model);
        modelSelect.append(extra);
      }
      thresholdInput.value = String(payload.threshold);
      windowInput.value = String(payload.window_s);
      cooldownInput.value = String(payload.cooldown_s);
      syncFieldsDisabled();
      submitButton.disabled = false;
      dirty = false;
    }
  };

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (submitButton.disabled) return;
    submitButton.disabled = true;
    form.setAttribute("aria-busy", "true");
    status.classList.remove("is-error");
    status.textContent = enabled.checked ? "Saving and loading model…" : "Saving…";
    try {
      const result = await saveWakeWord({
        enabled: enabled.checked,
        model: modelSelect.value,
        threshold: Number(thresholdInput.value),
        window_s: Number(windowInput.value),
        cooldown_s: Number(cooldownInput.value),
      });
      show(result, { force: true });
      status.textContent = result.enabled ? "Saved. Listening for wake word." : "Saved. Wake word off.";
    } catch (error) {
      status.textContent = `Failed to save: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      submitButton.disabled = false;
      form.removeAttribute("aria-busy");
    }
  });

  manualToggle.addEventListener("click", async () => {
    if (!latest) return;
    manualToggle.disabled = true;
    status.classList.remove("is-error");
    try {
      const result = latest.state === "awake" ? await standbyNow() : await wakeNow();
      show(result);
    } catch (error) {
      status.textContent = `Failed: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      manualToggle.disabled = false;
    }
  });

  uploadButton.addEventListener("click", async () => {
    const file = uploadInput.files?.[0];
    if (!file) {
      status.textContent = "Choose a .onnx file first.";
      status.classList.add("is-error");
      return;
    }
    uploadButton.disabled = true;
    status.classList.remove("is-error");
    status.textContent = `Uploading ${file.name}…`;
    try {
      const result = await uploadWakeWordModel(file);
      uploadInput.value = "";
      if (result.wake) show(result.wake, { force: true });
      if (result.model?.id) {
        modelSelect.value = result.model.id;
        dirty = true;
      }
      status.textContent = `Uploaded ${result.model?.label || file.name}. Save settings to use it.`;
    } catch (error) {
      status.textContent = `Upload failed: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      uploadButton.disabled = false;
    }
  });

  const unsubscribe = subscribe("wake.changed", (payload) => {
    if (!signal.aborted) show(payload);
  });
  signal.addEventListener("abort", unsubscribe, { once: true });

  return {
    element,
    show,
    showUnavailable(error) {
      stateLine.textContent = `Wake word settings unavailable: ${describeError(error)}`;
    },
  };
}

// Expressiveness stops, calmest first; the backend maps each to how sure the gesture model must be.
const GESTURE_LEVELS = [
  { value: "when_necessary", label: "When necessary", hint: "Only for clearly emotional sentences." },
  { value: "when_sure", label: "When sure", hint: "When the model is confident a gesture fits. The default." },
  { value: "when_unsure", label: "Even when unsure", hint: "More gestures, including some that don't fit." },
  {
    value: "every_sentence",
    label: "Every sentence",
    hint: "Also fills the robot's other sentences with a calm nod or thinking look, unless it already reacted to you.",
  },
];
const DEFAULT_GESTURE_STOP = GESTURE_LEVELS.findIndex((level) => level.value === "when_sure");

function gestureStop(level) {
  const index = GESTURE_LEVELS.findIndex((entry) => entry.value === level);
  return index === -1 ? DEFAULT_GESTURE_STOP : index;
}

// The settings' names for idle moves; the backend's are recording ids.
const IDLE_MOVE_LABELS = {
  yawning: "Yawn",
  stretching: "Stretch",
  sneezing: "Sneeze",
  "hiccup-full": "Hiccups",
  boredom1: "Bored",
  tired1: "Tired",
  serenity1: "Serene",
  curious1: "Curious",
  lonely1: "Lonely",
};

function buildMovementSection() {
  const gestures = h("input", { type: "checkbox", name: "gestures_enabled", disabled: "disabled" });
  const status = h("p", { class: "settings-status", role: "status", "aria-live": "polite" });
  const expressiveness = h("input", {
    type: "range",
    name: "gestures_expressiveness",
    min: "0",
    max: String(GESTURE_LEVELS.length - 1),
    step: "1",
    value: String(DEFAULT_GESTURE_STOP),
    disabled: "disabled",
    "aria-label": "Expressiveness",
  });
  const expressivenessValue = h("span", { class: "settings-range-value" });
  const expressivenessHint = h("p", { class: "settings-hint" });
  const showGestureStop = (index) => {
    expressivenessValue.textContent = GESTURE_LEVELS[index].label;
    expressivenessHint.textContent = GESTURE_LEVELS[index].hint;
  };
  showGestureStop(DEFAULT_GESTURE_STOP);
  const expressivenessPanel = h("details", { class: "settings-subsection" },
    h("summary", {}, "Expressiveness"),
    h("div", { class: "settings-range" },
      h("div", { class: "settings-range-row" },
        h("span", { class: "settings-hint" }, "Calm"),
        expressiveness,
        h("span", { class: "settings-hint" }, "Lively")),
      expressivenessValue,
      expressivenessHint));
  const idleList = h("div", { class: "settings-field-row" });
  const idlePanel = h("details", { class: "settings-subsection" },
    h("summary", {}, "Idle moves"),
    h("p", { class: "settings-hint" },
      "How likely each move is when the robot plays one after a quiet spell, relative to the others: 2 is twice as likely as 1, and 0 never plays it."),
    idleList);
  const element = h("section", { class: "settings-section" },
    h("h2", { class: "settings-section-title" }, "Movement"),
    h("div", { class: "settings-form" },
      h("label", { class: "settings-toggle" }, gestures,
        h("span", {}, h("strong", {}, "Gestures while talking"),
          h("span", { class: "settings-hint" },
            "Play a short emotion that fits what the robot says and hears. The first time, a 118 MB model downloads after the next reply."))),
      expressivenessPanel,
      idlePanel,
      status));

  // Saved and applied as soon as it is switched: the conversation reads it for every sentence.
  gestures.addEventListener("change", async () => {
    const wanted = gestures.checked;
    gestures.disabled = true;
    status.classList.remove("is-error");
    status.textContent = "Saving…";
    try {
      const result = await setGesturesEnabled(wanted);
      gestures.checked = result.enabled;
      status.textContent = result.enabled ? "Gestures on." : "Gestures off.";
    } catch (error) {
      gestures.checked = !wanted;
      status.textContent = `Failed to save: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      gestures.disabled = false;
      expressiveness.disabled = !gestures.checked;
    }
  });

  let savedStop = DEFAULT_GESTURE_STOP;
  expressiveness.addEventListener("input", () => {
    showGestureStop(Number(expressiveness.value));
  });
  // Saved when the slider is released, not on every step it passes through.
  expressiveness.addEventListener("change", async () => {
    const wanted = Number(expressiveness.value);
    expressiveness.disabled = true;
    status.classList.remove("is-error");
    status.textContent = "Saving…";
    try {
      const result = await setGesturesLevel(GESTURE_LEVELS[wanted].value);
      savedStop = gestureStop(result.level);
      status.textContent = "Expressiveness saved.";
    } catch (error) {
      status.textContent = `Failed to save: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      expressiveness.value = String(savedStop);
      showGestureStop(savedStop);
      expressiveness.disabled = !gestures.checked;
    }
  });

  const idleInputs = {};
  let savedIdleWeights = {};
  const showIdleWeights = (weights) => {
    for (const [name, weight] of Object.entries(weights)) {
      if (!idleInputs[name]) {
        const input = h("input", {
          type: "number", name: `idle_${name}`, inputmode: "decimal", class: "settings-input", min: "0", max: "10", step: "0.1",
        });
        // Saved as soon as a weight is changed; the next idle move uses it.
        input.addEventListener("change", () => saveIdleWeight(name, input));
        idleInputs[name] = input;
        idleList.append(h("label", { class: "settings-field" },
          h("span", { class: "settings-label" }, IDLE_MOVE_LABELS[name] || name), input));
      }
      idleInputs[name].value = String(weight);
    }
  };
  const saveIdleWeight = async (name, input) => {
    input.disabled = true;
    status.classList.remove("is-error");
    status.textContent = "Saving…";
    try {
      // A blank or unreadable entry goes as null, which the backend refuses, instead of silently becoming 0.
      const result = await setIdleMoveWeights({ [name]: input.valueAsNumber });
      savedIdleWeights = result.weights;
      status.textContent = "Idle moves saved.";
    } catch (error) {
      status.textContent = `Failed to save: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      showIdleWeights(savedIdleWeights);
      input.disabled = false;
    }
  };
  return {
    element,
    syncFromStatus(payload) {
      gestures.checked = Boolean(payload.gestures_enabled);
      gestures.disabled = false;
      if (typeof payload.gestures_level === "string") {
        savedStop = gestureStop(payload.gestures_level);
        expressiveness.value = String(savedStop);
        showGestureStop(savedStop);
      }
      expressiveness.disabled = !gestures.checked;
      if (payload.idle_move_weights) {
        savedIdleWeights = payload.idle_move_weights;
        showIdleWeights(savedIdleWeights);
      }
    },
  };
}

// One group per feature: its switch, then the settings that tune it (disabled while it is off).
const ATTENTION_GROUPS = [
  {
    toggle: ["sound_turn_enabled", "Turn toward sounds", "Look toward whoever is talking, or toward a sudden noise. Uses the head's microphone array."],
    fields: [["noise_threshold_dbfs", "Noise threshold (dBFS)", { min: -90, max: 0, step: 1 }]],
  },
  {
    toggle: ["tracking_enabled", "Follow people", "Keep looking at a person or face the camera sees, turning the body when they move away, and keep turning the way they left."],
    fields: [
      ["detect_url", "Detect service", "text"],
      ["detect_model", "Model", "text"],
      ["detect_fps", "Frames per second", { min: 1, max: 30, step: 1 }],
      ["min_confidence", "Minimum confidence", { min: 0.05, max: 0.95, step: 0.05 }],
      ["search_s", "Search for someone who left (s)", { min: 0, max: 30, step: 0.5 }],
    ],
  },
  {
    toggle: ["idle_scan_enabled", "Idle scan", "After a quiet spell with nobody seen or heard, pan the body back and forth until someone shows up."],
    fields: [
      ["idle_scan_after_s", "Start after quiet (s)", { min: 5, max: 3600, step: 5 }],
      ["idle_scan_range_deg", "Range (± degrees)", { min: 10, max: 170, step: 5 }],
      ["idle_scan_speed_deg_s", "Speed (degrees/s)", { min: 2, max: 90, step: 1 }],
    ],
  },
];

const ATTENTION_MODES = { rest: "Resting", tracking: "Following someone", searching: "Searching", sound: "Turning to a sound", scanning: "Scanning", holding: "Holding still (thrash guard)" };

function buildAttentionSection() {
  const inputs = {};
  const groups = ATTENTION_GROUPS.map(({ toggle: [name, label, hint], fields }) => {
    const toggle = h("input", { type: "checkbox", name, disabled: "disabled" });
    inputs[name] = toggle;
    const row = h("div", { class: "settings-field-row" }, ...fields.map(([field, fieldLabel, spec]) => {
      const input = spec === "text"
        ? h("input", { type: "text", name: field, autocomplete: "off", class: "settings-input", disabled: "disabled" })
        : h("input", { type: "number", name: field, inputmode: "decimal", class: "settings-input", disabled: "disabled", ...spec });
      inputs[field] = input;
      return h("label", { class: "settings-field" }, h("span", { class: "settings-label" }, fieldLabel), input);
    }));
    const syncDisabled = () => fields.forEach(([field]) => { inputs[field].disabled = !toggle.checked; });
    toggle.addEventListener("change", syncDisabled);
    const toggleLabel = h("label", { class: "settings-toggle" }, toggle,
      h("span", {}, h("strong", {}, label), h("span", { class: "settings-hint" }, hint)));
    return { elements: [toggleLabel, row], syncDisabled };
  });
  const state = h("p", { class: "settings-hint" }, "");
  const status = h("p", { class: "settings-status", role: "status", "aria-live": "polite" });
  const submitButton = h("button", { type: "submit", class: "btn btn--primary", disabled: "disabled" }, "Save attention settings");
  const form = h("form", { class: "settings-form" },
    ...groups.flatMap((group) => group.elements), state,
    h("a", { href: "#/attention", class: "settings-hint" }, "Open the live attention diagnostics →"),
    h("div", { class: "settings-actions" }, submitButton), status);
  const element = h("section", { class: "settings-section" }, h("h2", { class: "settings-section-title" }, "Attention"), form);

  const show = (payload) => {
    for (const [name, input] of Object.entries(inputs)) {
      if (input.type === "checkbox") input.checked = Boolean(payload[name]);
      else input.value = String(payload[name]);
      input.disabled = false;
    }
    groups.forEach((group) => group.syncDisabled());
    const sound = payload.sound_available ? "" : " · Microphone array unavailable";
    state.textContent = `Now: ${ATTENTION_MODES[payload.mode] || payload.mode} · Detector ${payload.detector}${sound}`;
    submitButton.disabled = false;
  };

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (submitButton.disabled) return;
    const values = {};
    for (const [name, input] of Object.entries(inputs)) {
      values[name] = input.type === "checkbox" ? input.checked : input.type === "number" ? Number(input.value) : input.value;
    }
    submitButton.disabled = true;
    form.setAttribute("aria-busy", "true");
    status.classList.remove("is-error");
    status.textContent = "Saving…";
    try {
      show(await saveAttention(values));
      status.textContent = "Saved. Applies right away.";
    } catch (error) {
      status.textContent = `Failed to save: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      submitButton.disabled = false;
      form.removeAttribute("aria-busy");
    }
  });
  return {
    element,
    show,
    showUnavailable(error) {
      state.textContent = `Attention settings unavailable: ${describeError(error)}`;
    },
  };
}

function buildDeveloperSection() {
  const showLatencies = h("input", {
    type: "checkbox",
    name: "show_latencies",
    checked: localStorage.getItem(SHOW_LATENCIES_KEY) === "1",
    onChange: (event) => localStorage.setItem(SHOW_LATENCIES_KEY, event.target.checked ? "1" : "0"),
  });
  return h(
    "details",
    { class: "settings-section settings-developer" },
    h("summary", { class: "settings-section-title" }, "Developer options"),
    h(
      "div",
      { class: "settings-form" },
      h(
        "label",
        { class: "settings-toggle" },
        showLatencies,
        h(
          "span",
          {},
          h("strong", {}, "Show response latencies"),
          h("span", { class: "settings-hint" }, "Adds the backend's timing breakdown under each reply in the conversation panel.")
        )
      )
    )
  );
}

function buildStatusSection({ navigate } = {}) {
  const list = h(
    "dl",
    { class: "settings-status-grid" },
    statusRow("Backend", "Loading…")
  );
  const element = h(
    "section",
    { class: "settings-section" },
    h("h2", { class: "settings-section-title" }, "Current state"),
    list
  );

  return {
    element,
    render(payload) {
      list.replaceChildren();
      list.appendChild(statusRow("HF connection", formatHfMode(payload.hf_connection_mode)));
      if (payload.hf_connection_mode === HF_CONNECTION_MODES.LOCAL) {
        list.appendChild(statusRow("HF target", formatHfTarget(payload)));
      }
      list.appendChild(
        statusRow(
          "Configuration",
          payload.has_hf_connection ? "Ready" : "Missing",
          payload.has_hf_connection ? "ok" : "warn"
        )
      );
      const backendState = payload.backend_connected
        ? "connected"
        : payload.backend_connection_state || "not_started";
      const backendLabels = {
        connected: "Connected",
        connecting: "Connecting…",
        disconnected: "Disconnected",
        not_started: "Not started",
        restart_required: "Restart required",
        waiting_for_config: "Waiting for configuration",
      };
      list.appendChild(
        statusRow(
          "Backend",
          backendLabels[backendState] || "Unavailable",
          backendState === "connected" ? "ok" : backendState === "not_started" ? undefined : "warn"
        )
      );
      if (payload.backend_error) {
        list.appendChild(statusRow("Backend error", payload.backend_error, "warn"));
      }
      if (payload.requires_restart) {
        list.appendChild(statusRow("Restart", "Required to apply changes", "warn"));
      }
      list.append(...accessoryReaderRows(payload, navigate));
    },
    renderUnavailable(error) {
      list.replaceChildren(statusRow("Backend", `Unavailable: ${describeError(error)}`, "warn"));
    },
  };
}

/**
 * The NFC accessory reader. No add-on fitted is the ordinary state of a robot,
 * not a warning, so it stays grey and offers the explanation instead. Only a
 * genuine fault — port busy, link lost — is amber and says what went wrong.
 */
function accessoryReaderRows(payload, navigate) {
  const rows = [];
  if (payload.nfc_connected) {
    rows.push(statusRow("Accessory reader", "Connected", "ok"));
  } else if (payload.nfc_enabled === false) {
    // Someone switched it off on purpose: nothing to explain or to buy.
    rows.push(statusRow("Accessory reader", "Turned off"));
  } else {
    const label = payload.nfc_supported ? "Not connected" : "Not installed on this robot";
    rows.push(statusRow("Accessory reader", [label, accessoryHelpButton(navigate)]));
  }
  // The daemon clears it as soon as the chip answers, and console.py drops the
  // one that only means "no add-on fitted", so this is a fault worth the amber.
  if (payload.nfc_error) {
    rows.push(statusRow("Accessory reader error", payload.nfc_error, "warn"));
  }
  return rows;
}

/** Sends the reader to the page that explains what the feature needs. */
function accessoryHelpButton(navigate) {
  if (!navigate) return null;
  return h(
    "button",
    {
      type: "button",
      class: "settings-status-help",
      "aria-label": "What does the accessory feature require?",
      title: "What does the accessory feature require?",
      onClick: () => navigate(ROUTES.ACCESSORY),
    },
    "?"
  );
}

function statusRow(label, value, tone) {
  return h(
    "div",
    { class: ["settings-status-row", tone && `is-${tone}`] },
    h("dt", { class: "settings-status-label" }, label),
    h("dd", { class: "settings-status-value" }, value)
  );
}

function formatHfMode(mode) {
  if (mode === HF_CONNECTION_MODES.LOCAL) return "Local";
  if (mode === HF_CONNECTION_MODES.DEPLOYED) return "Hosted";
  return "-";
}

function formatHfTarget(payload) {
  const host = payload?.hf_direct_host;
  const port = payload?.hf_direct_port;
  if (!host) return "-";
  return `${host}:${port || DEFAULT_HF_PORT}`;
}

async function refreshStatus({ statusSection, connectionSection, speechSection, movementSection, signal }) {
  try {
    const payload = await untilReady(getStatus, signal);
    if (signal.aborted) return;
    statusSection.render(payload);
    connectionSection.syncFromStatus(payload);
    speechSection.syncFromStatus(payload);
    movementSection.syncFromStatus(payload);
  } catch (error) {
    if (signal.aborted) return;
    statusSection.renderUnavailable(error);
  }
}

async function refreshVoices({ voiceSection, signal }) {
  let voices = [];
  let current = "";
  try {
    voices = await untilReady(listVoices, signal);
  } catch {
    voices = [];
  }
  if (signal.aborted) return;
  try {
    const data = await getCurrentVoice();
    current = data?.voice || "";
  } catch {
    current = "";
  }
  if (signal.aborted) return;
  voiceSection.setOptions(voices, current);
}

async function refreshAttention({ attentionSection, signal }) {
  try {
    const payload = await untilReady(getAttention, signal);
    if (!signal.aborted) attentionSection.show(payload);
  } catch (error) {
    if (!signal.aborted) attentionSection.showUnavailable(error);
  }
}

async function refreshWakeWord({ wakeWordSection, signal }) {
  try {
    const payload = await untilReady(getWakeWord, signal);
    if (!signal.aborted) wakeWordSection.show(payload);
  } catch (error) {
    if (!signal.aborted) wakeWordSection.showUnavailable(error);
  }
}
