"""Small match-lifecycle gates shared by the local Discord monitor."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MatchSequenceGate:
    """Keep noisy frame classifications inside the real match lifecycle.

    The durable phases are draft -> loading -> game -> result -> draft.
    Scoreboard is an in-game overlay rather than another match phase. Unknown
    frames never advance the phase. A stable queue observation after gameplay
    is accepted as exit evidence in case the short result screen was missed.

    The initial phase deliberately accepts any durable state because the tool
    may connect to an already-running stream in the middle of a match.
    """

    phase: str = "idle"

    @staticmethod
    def phase_for(state: str) -> str:
        state = str(state or "unknown")
        return "game" if state == "scoreboard" else state

    def can_transition(self, state: str) -> bool:
        state = str(state or "unknown")
        if state in {"unknown", "queue"}:
            return True
        target = self.phase_for(state)
        if target not in {"draft", "loading", "game", "result"}:
            return False
        if self.phase == "idle" or target == self.phase:
            return True
        allowed = {
            "draft": {"loading", "game"},
            "loading": {"game"},
            "game": {"result"},
            "result": {"draft"},
        }
        return target in allowed.get(self.phase, set())

    def accept(self, state: str, *, conclusive: bool = False) -> bool:
        state = str(state or "unknown")
        # A missed queue/result frame must not brick every later match.  The
        # caller may mark only two highly specific visual states conclusive:
        # a real champion-select title/layout, or the complete two-row loading
        # card grid.  Either one is a safe synchronization point even when the
        # previous noisy phase was incorrectly left at ``game``.
        if conclusive and state in {"draft", "loading"}:
            self.phase = state
            return True
        if not self.can_transition(state):
            return False
        if state == "unknown":
            return True
        if state == "queue":
            # Queue after gameplay means the match has exited even if the
            # result screen was too short or obscured to classify reliably.
            if self.phase == "game":
                self.phase = "result"
            return True
        self.phase = self.phase_for(state)
        return True

    def disconnect(self) -> None:
        """A new Discord connection may begin at any point in a match."""
        self.phase = "idle"

    def correct_false_loading_to_draft(self) -> bool:
        """Recover when conclusive champion-select evidence disproves loading.

        Normal backward transitions remain forbidden. This narrow correction
        is called only after the full-frame draft structure or multiple role /
        empty-player labels are present, so a false loading guess cannot lock
        the lifecycle gate and keep the UI in roster-recognition mode.
        """
        if self.phase != "loading":
            return False
        self.phase = "draft"
        return True


@dataclass
class DraftResetGate:
    """Allow one roster reset per real champion-select episode.

    Draft classification can briefly flicker to ``unknown`` or ``queue`` while
    the same champion-select screen is still open.  A time-based debounce would
    eventually fire again.  This gate only rearms after the match has genuinely
    progressed to a real game/scoreboard or reached a result screen. Loading is
    intentionally not enough because a draft frame can sometimes look loading-
    like; that false transition must not rearm another clear.
    """

    armed: bool = True
    match_progress_seen: bool = False

    def observe(self, state: str, *, conclusive: bool = False) -> bool:
        state = str(state or "unknown")
        if state == "draft":
            if not self.armed:
                # If the result/queue screen was missed but gameplay really
                # occurred, a conclusive new draft is itself proof that the
                # next match has begun and must clear the previous roster.
                if conclusive and self.match_progress_seen:
                    self.match_progress_seen = False
                    return True
                return False
            self.armed = False
            self.match_progress_seen = False
            return True
        if state in {"game", "scoreboard"}:
            self.match_progress_seen = True
            return False
        if state == "result" or (state == "queue" and self.match_progress_seen):
            self.armed = True
            self.match_progress_seen = False
        return False

    def disconnect(self) -> None:
        """A reconnect may occur in the next match, but not during draft flicker."""
        if self.match_progress_seen:
            self.armed = True
            self.match_progress_seen = False
