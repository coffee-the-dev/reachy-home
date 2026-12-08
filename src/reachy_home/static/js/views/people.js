/** People: who the robot knows by voice and face, and enrolment of new samples. */

import { confirmDialog } from "../components/confirm-dialog.js";
import { addFaceSample, addVoiceSample, deletePerson, describeError, listPeople, subscribe } from "../api.js";
import { h } from "../ui.js";

const NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}$/;
const SECONDS_CHOICES = [5, 8, 10, 15];
const DEFAULT_SECONDS = 8;
const LOW_CONSISTENCY = 0.6;

const plural = (count, noun) => `${count} ${noun}${count === 1 ? "" : "s"}`;

function sampleSummary(samples) {
  return samples ? plural(samples, "sample") : "not enrolled";
}

/** How well a new sample matches the earlier ones; null for a person's first. */
function consistencyNote(consistency, what) {
  if (consistency == null) return "First sample saved; add another for a more reliable match.";
  const value = consistency.toFixed(2);
  return consistency < LOW_CONSISTENCY
    ? `Saved, but it matches the earlier ${what} samples poorly (${value}). Make sure it is the same person, and try again in better conditions.`
    : `Saved. It matches the earlier ${what} samples well (${value}).`;
}

export async function mountPeopleView({ outlet, signal }) {
  let people = [];
  let speaker = { name: null, score: null };
  let services = { voice: "ok", faces: "ok" };
  let loaded = false;
  let busy = false;
  let countdownTimer = null;
  const drafts = new Set(); // names added here but not yet enrolled on the backend

  const status = h("p", { class: "settings-status", role: "status", "aria-live": "polite" });
  const countdown = h("p", { class: "people-countdown", "aria-hidden": "true", hidden: "hidden" });
  const unavailable = h("p", { class: "settings-status is-error", role: "status", hidden: "hidden" });
  const servicesList = h("dl", { class: "settings-status-grid" });
  const servicesPanel = Object.assign(panel("Services", servicesList), { hidden: true });
  const speakerList = h("dl", { class: "settings-status-grid" });
  const list = h("ul", { class: "people-list" });

  const nameInput = h("input", {
    id: "people-name", class: "settings-input", type: "text", maxlength: "64", autocomplete: "off",
    "aria-describedby": "people-name-hint", placeholder: "Alex",
  });
  const secondsSelect = h("select", { id: "people-seconds", class: "settings-select" },
    ...SECONDS_CHOICES.map((value) => h("option", { value, selected: value === DEFAULT_SECONDS }, `${value} seconds`)));
  const addForm = h("form", { class: "people-add" },
    h("div", { class: "settings-field" },
      h("label", { class: "settings-label", for: "people-name" }, "Name"),
      nameInput),
    h("button", { type: "submit", class: "btn btn--secondary" }, "Add person"));
  const addPanel = Object.assign(panel("Add someone",
    addForm,
    h("p", { id: "people-name-hint", class: "settings-hint" },
      "Letters, numbers, spaces, dots, dashes and underscores. Then record their voice and capture their face below.")),
  { hidden: true });
  const refreshButton = h("button", { type: "button", class: "btn btn--ghost" }, "Refresh");

  const root = h("section", { class: "view view--people" },
    h("header", { class: "view-header" },
      h("h1", { class: "view-title" }, "People"),
      h("p", { class: "view-subtitle" }, "Teach Reachy to recognise who is speaking and who is in front of it.")),
    unavailable,
    servicesPanel,
    panel("Speaking now", speakerList),
    addPanel,
    panel("Known people",
      h("div", { class: "people-toolbar" },
        h("div", { class: "settings-field" },
          h("label", { class: "settings-label", for: "people-seconds" }, "Voice sample length"),
          secondsSelect),
        refreshButton),
      h("p", { class: "settings-hint" },
        "A voice sample uses the robot's microphone, so the conversation does not hear it while recording. " +
        "For a face sample, stand in front of the robot, facing it, with good light."),
      status,
      countdown,
      list));
  outlet.replaceChildren(root);

  const unsubscribe = subscribe("people.speaker", (params) => {
    speaker = { name: params.name ?? null, score: params.score ?? null };
    renderSpeaker();
    renderList();
  });
  signal.addEventListener("abort", () => {
    unsubscribe();
    stopCountdown();
  }, { once: true });

  function say(message, isError = false) {
    status.textContent = message;
    status.classList.toggle("is-error", isError);
  }

  function setBusy(value) {
    busy = value;
    syncDisabled();
  }

  function syncDisabled() {
    for (const control of root.querySelectorAll("button, select, input")) control.disabled = busy;
  }

  function startCountdown(seconds) {
    let left = seconds;
    countdown.hidden = false;
    const tick = () => {
      countdown.textContent = left > 0 ? `Speak now: ${left} s left` : "Processing the recording…";
      left = Math.max(0, left - 1);
    };
    tick();
    countdownTimer = setInterval(tick, 1000);
  }

  function stopCountdown() {
    clearInterval(countdownTimer);
    countdownTimer = null;
    countdown.hidden = true;
  }

  /** Run one enrolment/delete action with every control locked, then refresh the list. */
  async function act(startMessage, work) {
    if (busy) return;
    setBusy(true);
    say(startMessage);
    try {
      const message = await work();
      if (signal.aborted) return;
      say(message);
    } catch (error) {
      if (signal.aborted) return;
      say(describeError(error), true);
    } finally {
      stopCountdown();
    }
    await refresh();
    if (!signal.aborted) setBusy(false);
  }

  async function refresh() {
    try {
      const state = await listPeople();
      if (signal.aborted) return;
      people = state.people;
      services = state.services;
      if (state.speaker) speaker = state.speaker;
      loaded = true;
      unavailable.hidden = true;
      for (const person of people) drafts.delete(person.name);
    } catch (error) {
      if (signal.aborted) return;
      unavailable.textContent = `People unavailable: ${describeError(error)}`;
      unavailable.hidden = false;
    }
    renderServices();
    renderSpeaker();
    renderList();
  }

  function renderServices() {
    const problems = [["Voice recognition", services.voice], ["Face recognition", services.faces]]
      .filter(([, state]) => state !== "ok");
    servicesPanel.hidden = !loaded || problems.length === 0;
    servicesList.replaceChildren(...problems.map(([label, state]) => row(label, state, "warn")));
  }

  function renderSpeaker() {
    const { name, score } = speaker;
    speakerList.replaceChildren(
      row("Speaker", name ? `${name}${score != null ? ` (score ${score.toFixed(2)})` : ""}` : "Nobody identified", name ? "ok" : undefined));
  }

  function renderList() {
    const known = new Set(people.map((person) => person.name));
    const entries = [
      ...people,
      ...[...drafts].filter((name) => !known.has(name)).map((name) => ({ name, voice_samples: 0, face_samples: 0, facts: [] })),
    ].sort((a, b) => a.name.localeCompare(b.name));
    addPanel.hidden = !loaded;
    list.replaceChildren(...(entries.length
      ? entries.map(personCard)
      : loaded ? [h("li", { class: "people-list__empty" }, "Nobody yet. Add someone above.")] : []));
    syncDisabled();
  }

  function personCard(person) {
    const { name } = person;
    const speaking = speaker.name === name;
    const facts = person.facts || [];
    return h("li", { class: ["people-card", speaking && "is-speaking"] },
      h("div", { class: "people-card__head" },
        h("h3", { class: "people-card__name" }, name),
        speaking && h("span", { class: "attention-badge" }, "speaking now")),
      h("p", { class: "people-card__counts" },
        `Voice: ${sampleSummary(person.voice_samples)} · Face: ${sampleSummary(person.face_samples)}`),
      facts.length > 0 && h("details", { class: "people-card__facts" },
        h("summary", {}, `Memories (${facts.length})`),
        h("ul", {}, ...facts.map((fact) => h("li", {}, fact.text)))),
      h("div", { class: "people-card__actions" },
        h("button", {
          type: "button", class: "btn btn--secondary", "aria-label": `Record a voice sample for ${name}`,
          onclick: () => recordVoice(name),
        }, "Record voice"),
        h("button", {
          type: "button", class: "btn btn--secondary", "aria-label": `Capture a face sample for ${name}`,
          onclick: () => captureFace(name),
        }, "Capture face"),
        h("button", {
          type: "button", class: "btn btn--ghost", "aria-label": `Delete ${name}`,
          onclick: () => remove(person),
        }, "Delete")));
  }

  function recordVoice(name) {
    const seconds = Number(secondsSelect.value);
    return act(`Recording ${name}'s voice for ${seconds} seconds: speak now, a few normal sentences.`, async () => {
      startCountdown(seconds);
      const result = await addVoiceSample(name, seconds);
      return `${name}: ${plural(result.samples, "voice sample")}. ${consistencyNote(result.consistency, "voice")}`;
    });
  }

  function captureFace(name) {
    return act(`Capturing ${name}'s face: stand in front of the robot and look at it.`, async () => {
      const result = await addFaceSample(name);
      return `${name}: ${plural(result.samples, "face sample")}. ${consistencyNote(result.consistency, "face")}`;
    });
  }

  async function remove(person) {
    if (busy) return;
    if (!people.some((known) => known.name === person.name)) {
      drafts.delete(person.name);
      renderList();
      return;
    }
    const ok = await confirmDialog({
      title: "Delete person?",
      message: `${person.name}'s voice profile and face gallery entry will be removed. Their memories are kept.`,
      confirmLabel: "Delete",
      danger: true,
      signal,
    });
    if (!ok || signal.aborted) return;
    await act(`Deleting ${person.name}…`, async () => {
      await deletePerson(person.name);
      return `Deleted ${person.name}.`;
    });
  }

  addForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const name = nameInput.value.trim();
    if (!NAME_PATTERN.test(name)) {
      say("Names start with a letter or number, use only letters, numbers, spaces, dots, dashes and underscores, and are at most 64 characters.", true);
      nameInput.focus();
      return;
    }
    if ([...people.map((person) => person.name), ...drafts].some((known) => known.toLowerCase() === name.toLowerCase())) {
      say(`${name} is already in the list.`, true);
      return;
    }
    drafts.add(name);
    nameInput.value = "";
    renderList();
    say(`Added ${name}. Record their voice or capture their face to enrol them.`);
  });
  refreshButton.addEventListener("click", refresh);

  renderSpeaker();
  renderList();
  await refresh();
}

function panel(title, ...children) {
  return h("section", { class: "settings-section" }, h("h2", { class: "settings-section-title" }, title), ...children);
}

function row(label, value, tone) {
  return h("div", { class: ["settings-status-row", tone && `is-${tone}`] },
    h("dt", { class: "settings-status-label" }, label),
    h("dd", { class: "settings-status-value" }, value));
}
