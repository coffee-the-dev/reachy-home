"""What the robot just did, from every part of the app, for the live diagnostics page.

Attention, tool calls and idle moves, voices and faces recognised and greetings decided are noted here. The page reads
the recent ones once (`activity.recent`) and then gets each new one pushed (`activity.event`).
"""

import time
import logging
import threading
from typing import Any
from collections import deque
from collections.abc import Callable


logger = logging.getLogger(__name__)

# Several minutes of a busy room: attention notes a few events a second at most.
_KEPT = 500


class ActivityLog:
    """A ring of recent events, written from any thread, with one listener for new ones."""

    def __init__(self) -> None:
        """Start empty, with no listener."""
        self._lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=_KEPT)
        self._listener: Callable[[dict[str, Any]], None] | None = None

    def note(self, kind: str, text: str) -> None:
        """Record one event and pass it to the listener; any thread."""
        event = {"at": time.time(), "kind": kind, "text": text}
        with self._lock:
            self._events.append(event)
            listener = self._listener
        if listener is not None:
            try:
                listener(event)
            except Exception:
                logger.exception("Activity listener failed on %s", event)

    def recent(self) -> list[dict[str, Any]]:
        """Return the events still kept, oldest first."""
        with self._lock:
            return list(self._events)

    def listen(self, listener: Callable[[dict[str, Any]], None] | None) -> None:
        """Pass every new event to ``listener`` (None stops); it runs on the noting thread, so it must not block."""
        with self._lock:
            self._listener = listener


activity = ActivityLog()
