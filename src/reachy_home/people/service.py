"""Who is speaking and who is in view: identify them, tell the conversation, and manage the enrolled people."""

import re
import math
import time
import asyncio
import logging
import itertools
from typing import Any
from collections import deque
from dataclasses import dataclass
from collections.abc import Callable, Awaitable

import numpy as np
from numpy.typing import NDArray

from reachy_mini import ReachyMini
from reachy_home.memory import list_memory_facts
from reachy_home.activity_log import activity
from reachy_home.people.client import IdentityError, IdentityClient
from reachy_home.people.utterance import UtteranceRecorder, encode_wav


logger = logging.getLogger(__name__)

# The same name rule as the services; checked up front so a bad name does not cost a recording.
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}$")
MIN_ENROL_SECONDS, MAX_ENROL_SECONDS, DEFAULT_ENROL_SECONDS = 3.0, 15.0, 8.0
# Someone already announced is announced again after this long, and a speaker older than this is not "current".
REPEAT_AFTER_S = 300.0
# A voice scoring under this against everyone enrolled is someone else. Between this and the service's own match
# threshold it may be a known voice heard badly, so the model's idea of who is talking is left alone.
OTHER_VOICE_BELOW = 0.4
# Greeting someone on sight is decided here, not by the model: the same face held this long (an identity that
# flickers is no arrival), a conversation silent this long, and once per person per cooldown.
GREET_SEEN_FOR_S = 2.0
GREET_QUIET_S = 30.0
GREET_COOLDOWN_S = 4 * 3600.0
# A face not reported for this long has left; seeing it again is a new arrival.
FACE_GONE_AFTER_S = 3.0
# Utterances kept, so someone can be enrolled from what they said rather than talking on cue.
HEARD_KEPT = 40


@dataclass(frozen=True)
class Speaker:
    """The last voice identified: who (None if unknown), how well it matched, and the unix time."""

    name: str | None = None
    score: float | None = None
    at: float | None = None


@dataclass(frozen=True)
class Heard:
    """One utterance heard in the conversation: its id, unix time, best match (None if unknown), score and WAV."""

    id: int
    at: float
    name: str | None
    score: float | None
    wav: bytes


class People:
    """Identify the speaker from each utterance, tell the conversation who speaks and who is in view, enrol people."""

    def __init__(
        self,
        robot: ReachyMini,
        client: IdentityClient,
        instance_path: str | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Use ``robot``'s microphone and camera, ``client``'s services and the memories in ``instance_path``."""
        self._robot = robot
        self._client = client
        self._instance_path = instance_path
        self._clock = clock
        self._recorder = UtteranceRecorder(self._on_utterance)
        self._identifying: asyncio.Task[None] | None = None
        self._enrolling: list[NDArray[np.int16]] | None = None
        self._enrol_rate = 0
        self._announced: dict[str, tuple[str | None, float]] = {}
        self._announce: Callable[[str], Awaitable[None]] | None = None
        self._greet: Callable[[str], Awaitable[None]] | None = None
        self._quiet_for: Callable[[], float] = lambda: 0.0
        # The face followed (name, since when), when it was last reported, and whether its arrival was decided.
        self._arrival: tuple[str, float] | None = None
        self._last_face_at = -math.inf
        self._arrival_decided = False
        # When each person was last greeted or heard talking: the greeting cooldown runs from then.
        self._greeted: dict[str, float] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self.speaker = Speaker()
        self._heard: deque[Heard] = deque(maxlen=HEARD_KEPT)
        self._heard_ids = itertools.count(1)
        # Called with {"name", "score"} whenever the identified speaker changes; any thread.
        self.on_speaker: Callable[[dict[str, Any]], None] | None = None
        # Called with the new Speaker after every identification, known voice or not; on the conversation loop.
        self.on_identified: Callable[[Speaker], None] | None = None
        # Returns the camera's latest JPEG; main points it at attention's, which owns the camera's frames.
        self.latest_frame: Callable[[], bytes | None] = robot.media.get_frame_jpeg

    def bind(
        self,
        announce: Callable[[str], Awaitable[None]],
        greet: Callable[[str], Awaitable[None]],
        quiet_for: Callable[[], float],
    ) -> None:
        """Talk on the calling loop: ``announce`` adds context, ``greet`` asks for a reply; ``quiet_for`` is silence (s)."""
        self._announce, self._greet, self._quiet_for = announce, greet, quiet_for
        self._loop = asyncio.get_running_loop()

    def speaker_name(self) -> str | None:
        """Return who is speaking, or None when unknown or not heard for a while."""
        if self.speaker.at is None or self._clock() - self.speaker.at > REPEAT_AFTER_S:
            return None
        return self.speaker.name

    @property
    def recording(self) -> bool:
        """Whether microphone audio is going to an enrolment instead of the conversation."""
        return self._enrolling is not None

    def record(self, rate: int, frame: NDArray[np.int16]) -> None:
        """Add one mono microphone frame to the enrolment recording."""
        if self._enrolling is not None:
            self._enrol_rate = rate
            self._enrolling.append(frame)

    def hear(self, rate: int, frame: NDArray[np.int16], listening: bool, speaking: bool) -> None:
        """Take one mono microphone frame of the conversation, on its event loop."""
        if self._client.configured:
            self._recorder.feed(rate, frame, listening, speaking)

    def see(self, name: str) -> None:
        """Note that the person followed is ``name``; any thread, cheap enough for every tick."""
        if self._loop is None:
            return
        now = self._clock()
        arrival = self._arrival
        if arrival is None or arrival[0] != name or now - self._last_face_at > FACE_GONE_AFTER_S:
            arrival = self._arrival = (name, now)
            self._arrival_decided = False
        self._last_face_at = now
        if self._due("face", name):
            activity.note("face", f"{name} in view, told the conversation")
            asyncio.run_coroutine_threadsafe(self._tell(f"{name} is in front of you."), self._loop)
        if not self._arrival_decided and now - arrival[1] >= GREET_SEEN_FOR_S:
            self._arrival_decided = True
            self._arrived(name, now)

    def _arrived(self, name: str, now: float) -> None:
        """Greet ``name``, now settled in view, unless greeted or heard lately or the conversation is busy."""
        if self._loop is None:
            return
        since = now - self._greeted.get(name, -math.inf)
        if since < GREET_COOLDOWN_S:
            activity.note("greet", f"not greeting {name}: greeted or heard {since / 60:.0f} min ago")
            return
        # Arriving mid-conversation counts as greeted, so a later lull does not bring a belated hello.
        self._greeted[name] = now
        quiet = self._quiet_for()
        if self.recording:
            activity.note("greet", f"not greeting {name}: recording a voice sample")
            return
        if quiet < GREET_QUIET_S:
            activity.note("greet", f"not greeting {name}: conversation busy ({quiet:.0f} s quiet)")
            return
        logger.info("Greeting %s on sight", name)
        activity.note("greet", f"greeting {name}")
        text = f"[System event: {name} has just come up to you. Greet them by name, in one short, natural sentence.]"
        asyncio.run_coroutine_threadsafe(self._tell(text, respond=True), self._loop)

    def _due(self, kind: str, name: str | None) -> bool:
        """Whether to announce ``name`` as ``kind``: when it changed, or after the repeat interval."""
        now = self._clock()
        last = self._announced.get(kind)
        if last is not None and last[0] == name and now - last[1] < REPEAT_AFTER_S:
            return False
        self._announced[kind] = (name, now)
        return True

    async def _tell(self, text: str, respond: bool = False) -> None:
        send = self._greet if respond else self._announce
        if send is None:
            return
        try:
            await send(text)
        except Exception:
            logger.exception("Failed to tell the conversation: %s", text)

    def _on_utterance(self, rate: int, samples: NDArray[np.int16]) -> None:
        # One at a time: a slow service must not queue up utterances that are no longer current.
        if self._identifying is None or self._identifying.done():
            self._identifying = asyncio.get_running_loop().create_task(self._identify(encode_wav(rate, samples)))

    async def _identify(self, wav: bytes) -> None:
        try:
            result = await self._client.identify_voice(wav)
        except IdentityError as e:
            logger.warning("Voice identification failed: %s", e)
            activity.note("voice", f"identification failed: {e}")
            return
        name, score = result.get("speaker"), result.get("score")
        scored = f"{score:.2f}" if isinstance(score, (int, float)) else "no score"
        activity.note("voice", f"{name or 'unknown voice'} ({scored})")
        changed = name != self.speaker.name
        self.speaker = Speaker(name, score, self._clock())
        self._heard.append(Heard(next(self._heard_ids), self._clock(), name, score, wav))
        if changed and self.on_speaker is not None:
            self.on_speaker({"name": name, "score": score})
        if self.on_identified is not None:
            self.on_identified(self.speaker)
        if name is not None:
            # Someone talking is already in the conversation: no greeting on sight for a while.
            self._greeted[name] = self._clock()
            if self._due("voice", name):
                await self._tell(f"The person speaking now is {name}.")
        elif (
            isinstance(score, (int, float))
            and score < OTHER_VOICE_BELOW
            and self._announced.get("voice", (None, 0.0))[0] is not None
            and self._due("voice", None)
        ):
            # Otherwise the model goes on calling a new voice by the last name it was told.
            await self._tell(
                "The person speaking now is not someone you recognise by voice; "
                "do not assume they are who you were told about before."
            )

    async def list_people(self) -> dict[str, Any]:
        """Return everyone known by voice, face or memories, the current speaker and the services' health."""
        services = {"voice": "ok", "faces": "ok"}

        async def fetch(service: str, call: Awaitable[list[dict[str, Any]]]) -> list[dict[str, Any]]:
            try:
                return await call
            except IdentityError as e:
                logger.warning("Listing %s failed: %s", service, e)
                services[service] = str(e)
                return []

        voices, faces, facts = await asyncio.gather(
            fetch("voice", self._client.speakers()),
            fetch("faces", self._client.faces()),
            asyncio.to_thread(list_memory_facts, self._instance_path),
        )
        people: dict[str, dict[str, Any]] = {}

        def person(name: str) -> dict[str, Any]:
            return people.setdefault(name, {"name": name, "voice_samples": 0, "face_samples": 0, "facts": []})

        for voice in voices:
            person(voice["name"])["voice_samples"] = voice["samples"]
        for face in faces:
            person(face["name"])["face_samples"] = face["samples"]
        for fact in facts:
            if fact.person is not None:
                person(fact.person)["facts"].append({"id": fact.id, "text": fact.text})
        speaker = self.speaker
        return {
            "people": [people[name] for name in sorted(people)],
            "speaker": {"name": speaker.name, "score": speaker.score, "at": speaker.at},
            "services": services,
        }

    async def add_voice_sample(self, name: str, seconds: float = DEFAULT_ENROL_SECONDS) -> dict[str, Any]:
        """Record ``seconds`` from the microphone, away from the conversation, and enrol it as ``name``'s voice."""
        self._check_name(name)
        if not MIN_ENROL_SECONDS <= seconds <= MAX_ENROL_SECONDS:
            raise IdentityError(f"seconds must be between {MIN_ENROL_SECONDS:g} and {MAX_ENROL_SECONDS:g}")
        if self._enrolling is not None:
            raise IdentityError("already recording a voice sample")
        self._enrolling = []
        try:
            await asyncio.sleep(seconds)
        finally:
            clip, self._enrolling = self._enrolling, None
        if not clip:
            raise IdentityError("no microphone audio arrived; is the microphone muted?")
        return await self._client.add_voice_sample(name, encode_wav(self._enrol_rate, np.concatenate(clip)))

    def heard(self) -> list[Heard]:
        """Return the utterances kept, oldest first; any thread."""
        return list(self._heard)

    async def add_heard_voice(self, name: str, wav: bytes) -> dict[str, Any]:
        """Enrol ``wav``, an utterance heard in the conversation, as ``name``'s voice."""
        self._check_name(name)
        return await self._client.add_voice_sample(name, wav)

    async def add_face_sample(self, name: str) -> dict[str, Any]:
        """Enrol the face in the camera's current frame as ``name``'s."""
        self._check_name(name)
        frame = await asyncio.to_thread(self.latest_frame)
        if frame is None:
            raise IdentityError("no camera frame available")
        return await self._client.add_face_sample(name, frame)

    async def delete(self, name: str) -> dict[str, str]:
        """Forget ``name``'s voice and face; memories about them stay."""
        self._check_name(name)
        await asyncio.gather(self._client.delete_voice(name), self._client.delete_face(name))
        return {"deleted": name}

    @staticmethod
    def _check_name(name: str) -> None:
        if not NAME_RE.match(name):
            raise IdentityError("name must be 1-64 characters: letters, digits, space, _ . -")
