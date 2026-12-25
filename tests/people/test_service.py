import json
import time
import asyncio
from typing import Any
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest
import pytest_asyncio

import reachy_home.people.service as service_mod
from reachy_home.memory import add_memory_fact
from reachy_home.activity_log import activity
from reachy_home.people.client import IdentityError, IdentityClient
from reachy_home.people.service import GREET_QUIET_S, REPEAT_AFTER_S, GREET_COOLDOWN_S, People


RATE = 16000
FRAME = np.full(512, 1000, dtype=np.int16)
SPEECH_FRAMES = int(1.5 * RATE / len(FRAME))


class FakeServices:
    """Stands in for the identity services: records requests and answers from what it is set up with."""

    def __init__(self) -> None:
        """Start with Alex as the speaker and no one enrolled."""
        self.speaker: str | None = "Alex"
        self.requests: list[httpx.Request] = []
        self.speakers: list[dict[str, Any]] = []
        self.faces: list[dict[str, Any]] = []
        self.faces_status = 200
        self.unknown_score = 0.2

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Answer one request like the services do."""
        self.requests.append(request)
        path = request.url.path
        if path == "/v1/speakers/identify":
            score = 0.8 if self.speaker else self.unknown_score
            return httpx.Response(200, json={"speaker": self.speaker, "score": score})
        if path == "/v1/speakers" and request.method == "GET":
            return httpx.Response(200, json={"speakers": self.speakers})
        if path == "/v1/faces" and request.method == "GET":
            if self.faces_status != 200:
                return httpx.Response(self.faces_status, text="faces down")
            return httpx.Response(200, json={"faces": self.faces, "threshold": 0.4})
        if request.method == "DELETE" and path.startswith("/v1/faces/"):
            return httpx.Response(404, json={"detail": "unknown"})
        return httpx.Response(200, json={"name": path.split("/")[3], "samples": 1, "consistency": None})


class Harness:
    """A People service wired to fake services, a controllable clock and a recorded conversation."""

    def __init__(self, tmp_path: Path) -> None:
        """Bind the service to this event loop."""
        self.services = FakeServices()
        self.now = 1000.0
        self.told: list[str] = []
        self.greetings: list[str] = []
        self.quiet = GREET_QUIET_S + 1
        self.speakers: list[dict[str, Any]] = []
        self.robot = MagicMock()
        client = IdentityClient("http://identity", httpx.MockTransport(self.services))
        self.people = People(self.robot, client, str(tmp_path), clock=lambda: self.now)
        self.people.on_speaker = self.speakers.append

        async def tell(text: str) -> None:
            self.told.append(text)

        async def greet(text: str) -> None:
            self.greetings.append(text)

        self.people.bind(tell, greet, lambda: self.quiet)

    async def watch(self, name: str, seconds: float, step: float = 0.5) -> None:
        """Report ``name`` as the face followed every ``step`` for ``seconds``, like the attention loop."""
        for _ in range(int(seconds / step) + 1):
            self.people.see(name)
            self.now += step
        await asyncio.sleep(0.01)

    async def utterance(self) -> None:
        """Speak for 1.5 s, stop, and wait for the identification to finish."""
        for _ in range(SPEECH_FRAMES):
            self.people.hear(RATE, FRAME, True, False)
        self.people.hear(RATE, FRAME, False, False)
        await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))


@pytest_asyncio.fixture
async def harness(tmp_path: Path) -> Harness:
    """Return a harness bound to the test's event loop."""
    return Harness(tmp_path)


@pytest.mark.asyncio
async def test_the_speaker_is_announced_once_then_again_after_a_change_or_five_minutes(harness: Harness) -> None:
    """The model hears who speaks when it changes or has not been said for 5 minutes, never on every utterance."""
    await harness.utterance()
    await harness.utterance()
    assert harness.told == ["The person speaking now is Alex."]
    assert harness.people.speaker.name == "Alex"
    assert harness.speakers == [{"name": "Alex", "score": 0.8}]

    harness.services.speaker = "Bea"
    await harness.utterance()
    harness.services.speaker = "Alex"
    await harness.utterance()
    assert harness.told[1:] == ["The person speaking now is Bea.", "The person speaking now is Alex."]

    harness.now += REPEAT_AFTER_S + 1
    await harness.utterance()
    assert len(harness.told) == 4
    assert [speaker["name"] for speaker in harness.speakers] == ["Alex", "Bea", "Alex"]


@pytest.mark.asyncio
async def test_a_clearly_different_voice_after_a_known_one_is_announced_once(harness: Harness) -> None:
    """After a known speaker, a clearly unknown voice is announced once, so the model stops using the old name."""
    await harness.utterance()
    harness.services.speaker = None
    await harness.utterance()
    await harness.utterance()

    assert harness.told == [
        "The person speaking now is Alex.",
        "The person speaking now is not someone you recognise by voice; "
        "do not assume they are who you were told about before.",
    ]
    assert harness.people.speaker.name is None
    assert harness.speakers[-1] == {"name": None, "score": 0.2}
    assert harness.people.speaker_name() is None

    harness.services.speaker = "Alex"
    await harness.utterance()
    assert harness.told[-1] == "The person speaking now is Alex."


@pytest.mark.asyncio
async def test_an_unsure_or_unprompted_unknown_voice_is_not_announced(harness: Harness) -> None:
    """A near miss may be the known speaker heard badly, and with no one announced there is nothing to correct."""
    harness.services.speaker = None
    await harness.utterance()
    assert harness.told == []

    harness.services.speaker = "Alex"
    await harness.utterance()
    harness.services.speaker = None
    harness.services.unknown_score = 0.55
    await harness.utterance()
    assert harness.told == ["The person speaking now is Alex."]
    assert harness.people.speaker.name is None


@pytest.mark.asyncio
async def test_utterances_heard_are_kept_and_one_can_be_enrolled(harness: Harness) -> None:
    """Each identified utterance is kept with its match, so an unknown voice can be enrolled after the fact."""
    await harness.utterance()
    harness.services.speaker = None
    await harness.utterance()

    heard = harness.people.heard()
    assert [(h.id, h.name, h.score) for h in heard] == [(1, "Alex", 0.8), (2, None, 0.2)]
    assert heard[1].wav.startswith(b"RIFF")

    await harness.people.add_heard_voice("Maya", heard[1].wav)
    request = harness.services.requests[-1]
    assert request.url.path == "/v1/speakers/Maya/samples"
    assert heard[1].wav in request.content


@pytest.mark.asyncio
async def test_a_speaker_is_current_for_five_minutes(harness: Harness) -> None:
    """Facts are tagged with whoever spoke last, but not with someone who left long ago."""
    await harness.utterance()
    assert harness.people.speaker_name() == "Alex"

    harness.now += REPEAT_AFTER_S + 1

    assert harness.people.speaker_name() is None


@pytest.mark.asyncio
async def test_identification_failures_do_not_break_the_conversation(harness: Harness) -> None:
    """A dead service leaves the current speaker as it was and announces nothing."""
    harness.people._client = IdentityClient(
        "http://identity", httpx.MockTransport(lambda _request: httpx.Response(503, text="down"))
    )

    await harness.utterance()

    assert harness.people.speaker.name is None
    assert harness.told == []


@pytest.mark.asyncio
async def test_without_a_service_no_voice_clip_leaves_the_robot(harness: Harness) -> None:
    """With no IDENTITY_URL nothing is uploaded or kept, and the People page says why."""
    harness.people._client = IdentityClient("", httpx.MockTransport(harness.services))

    await harness.utterance()
    listed = await harness.people.list_people()

    assert harness.services.requests == []
    assert harness.people.heard() == []
    assert "IDENTITY_URL" in listed["services"]["voice"]


@pytest.mark.asyncio
async def test_a_followed_face_is_announced_once_per_name(harness: Harness) -> None:
    """The person in view is named when it changes or after 5 minutes, however often attention reports it."""
    for _ in range(20):
        harness.people.see("Alex")
    await asyncio.sleep(0.01)
    harness.people.see("Bea")
    await asyncio.sleep(0.01)

    assert harness.told == ["Alex is in front of you.", "Bea is in front of you."]

    harness.now += REPEAT_AFTER_S + 1
    harness.people.see("Bea")
    await asyncio.sleep(0.01)
    assert len(harness.told) == 3


@pytest.mark.asyncio
async def test_a_voice_and_a_face_are_announced_independently(harness: Harness) -> None:
    """Hearing Alex does not silence seeing Alex."""
    await harness.utterance()
    harness.people.see("Alex")
    await asyncio.sleep(0.01)

    assert harness.told == ["The person speaking now is Alex.", "Alex is in front of you."]


@pytest.mark.asyncio
async def test_a_known_face_held_in_a_quiet_room_is_greeted_once_per_cooldown(harness: Harness) -> None:
    """Alex settling in view gets one greeting; leaving and coming back soon does not repeat it, hours later does."""
    await harness.watch("Alex", 1.5)
    assert harness.greetings == []

    await harness.watch("Alex", 10)
    assert len(harness.greetings) == 1 and "Alex" in harness.greetings[0]

    harness.now += 600
    await harness.watch("Alex", 10)
    assert len(harness.greetings) == 1

    harness.now += GREET_COOLDOWN_S
    await harness.watch("Alex", 10)
    assert len(harness.greetings) == 2


@pytest.mark.asyncio
async def test_a_flickering_identity_is_not_an_arrival(harness: Harness) -> None:
    """A face recognised as Alex, then Bea, then Alex never holds one name long enough to be greeted."""
    for _ in range(10):
        await harness.watch("Alex", 1)
        await harness.watch("Bea", 1)

    assert harness.greetings == []


@pytest.mark.asyncio
async def test_no_greeting_mid_conversation_nor_in_the_next_lull(harness: Harness) -> None:
    """Arriving while the conversation is busy uses up the greeting, so a pause later brings no belated hello."""
    harness.quiet = 5
    await harness.watch("Alex", 5)
    harness.quiet = GREET_QUIET_S + 1
    harness.now += 60
    await harness.watch("Alex", 5)

    assert harness.greetings == []


@pytest.mark.asyncio
async def test_someone_heard_talking_is_not_greeted_on_sight(harness: Harness) -> None:
    """Alex already spoke to the robot, so seeing them settle in view is no arrival worth a hello."""
    await harness.utterance()
    await harness.watch("Alex", 5)

    assert harness.greetings == []


@pytest.mark.asyncio
async def test_the_diagnostics_show_who_was_heard_and_why_nobody_was_greeted(harness: Harness) -> None:
    """Each voice is noted with its score, and a greeting not given says why, so the live page shows the decision."""
    started = time.time()
    await harness.utterance()
    harness.quiet = 5
    await harness.watch("Bea", 5)

    texts = [event["text"] for event in activity.recent() if event["at"] >= started]
    assert "Alex (0.80)" in texts
    assert "not greeting Bea: conversation busy (5 s quiet)" in texts
    assert harness.greetings == []


@pytest.mark.asyncio
async def test_people_are_the_union_of_voices_faces_and_memories(harness: Harness, tmp_path: Path) -> None:
    """Someone known by only one source still shows up, sorted, with their samples and facts."""
    harness.services.speakers = [{"name": "Bea", "samples": 2, "updated": 1}]
    harness.services.faces = [
        {"name": "Alex", "samples": 3, "updated": 1},
        {"name": "Bea", "samples": 1, "updated": 1},
    ]
    fact = add_memory_fact(tmp_path, "Likes jazz", person="Cy")
    add_memory_fact(tmp_path, "A general fact")
    assert fact is not None
    await harness.utterance()

    listed = await harness.people.list_people()

    assert [(p["name"], p["voice_samples"], p["face_samples"]) for p in listed["people"]] == [
        ("Alex", 0, 3),
        ("Bea", 2, 1),
        ("Cy", 0, 0),
    ]
    assert listed["people"][2]["facts"] == [{"id": fact.id, "text": "Likes jazz"}]
    assert listed["services"] == {"voice": "ok", "faces": "ok"}
    assert listed["speaker"] == {"name": "Alex", "score": 0.8, "at": 1000.0}


@pytest.mark.asyncio
async def test_a_down_service_is_reported_and_the_rest_still_listed(harness: Harness) -> None:
    """The page gets what the other sources know, and why one is missing."""
    harness.services.speakers = [{"name": "Bea", "samples": 2, "updated": 1}]
    harness.services.faces_status = 500

    listed = await harness.people.list_people()

    assert [p["name"] for p in listed["people"]] == ["Bea"]
    assert listed["services"]["voice"] == "ok"
    assert listed["services"]["faces"] == "Internal Server Error"


@pytest.mark.asyncio
async def test_a_voice_sample_takes_the_microphone_away_from_the_conversation(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While recording, frames go to the enrolment (and the conversation is told to stop listening), then upload."""
    monkeypatch.setattr(service_mod, "MIN_ENROL_SECONDS", 0.0)
    enrolment = asyncio.create_task(harness.people.add_voice_sample("Alex", 0.05))
    await asyncio.sleep(0.01)

    assert harness.people.recording
    harness.people.record(RATE, FRAME)
    harness.people.record(RATE, FRAME)
    result = await enrolment

    assert not harness.people.recording
    assert result["samples"] == 1
    (upload,) = [r for r in harness.services.requests if r.method == "POST"]
    assert upload.url.path == "/v1/speakers/Alex/samples"
    assert b"RIFF" in upload.content and FRAME.tobytes() * 2 in upload.content


@pytest.mark.asyncio
async def test_a_voice_sample_with_no_audio_or_a_bad_name_is_refused(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is uploaded for silence, and a bad name is refused before anyone is asked to talk."""
    monkeypatch.setattr(service_mod, "MIN_ENROL_SECONDS", 0.0)

    with pytest.raises(IdentityError, match="microphone"):
        await harness.people.add_voice_sample("Alex", 0.01)
    with pytest.raises(IdentityError, match="name"):
        await harness.people.add_voice_sample("../x", 0.01)
    with pytest.raises(IdentityError, match="seconds"):
        await harness.people.add_voice_sample("Alex", -1.0)

    assert harness.services.requests == []


@pytest.mark.asyncio
async def test_a_face_sample_uploads_the_cameras_current_frame(harness: Harness) -> None:
    """The robot camera's JPEG is what gets enrolled; no frame is a readable error."""
    harness.robot.media.get_frame_jpeg.return_value = b"\xff\xd8jpeg"

    await harness.people.add_face_sample("Alex")

    assert b"\xff\xd8jpeg" in harness.services.requests[-1].content
    assert harness.services.requests[-1].url.path == "/v1/faces/Alex/samples"

    harness.robot.media.get_frame_jpeg.return_value = None
    with pytest.raises(IdentityError, match="no camera frame"):
        await harness.people.add_face_sample("Alex")


@pytest.mark.asyncio
async def test_deleting_a_person_removes_voice_and_face_but_not_memories(harness: Harness, tmp_path: Path) -> None:
    """Both services are asked (a missing face is fine) and the person's memories stay."""
    add_memory_fact(tmp_path, "Likes jazz", person="Alex")

    result = await harness.people.delete("Alex")

    assert result == {"deleted": "Alex"}
    assert sorted((r.method, r.url.path) for r in harness.services.requests) == [
        ("DELETE", "/v1/faces/Alex"),
        ("DELETE", "/v1/speakers/Alex"),
    ]
    assert json.loads((tmp_path / "memory.v1.json").read_text())["facts"][0]["person"] == "Alex"
