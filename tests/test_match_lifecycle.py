from __future__ import annotations

import unittest

from match_lifecycle import DraftResetGate, MatchSequenceGate


class MatchSequenceGateTests(unittest.TestCase):
    def test_normal_match_cycle_is_accepted_in_order(self) -> None:
        gate = MatchSequenceGate()

        for state, phase in (
            ("draft", "draft"),
            ("loading", "loading"),
            ("game", "game"),
            ("result", "result"),
            ("draft", "draft"),
        ):
            self.assertTrue(gate.accept(state), state)
            self.assertEqual(gate.phase, phase)

    def test_scoreboard_is_an_overlay_inside_game_phase(self) -> None:
        gate = MatchSequenceGate()

        self.assertTrue(gate.accept("game"))
        self.assertTrue(gate.accept("scoreboard"))
        self.assertEqual(gate.phase, "game")
        self.assertTrue(gate.accept("game"))
        self.assertEqual(gate.phase, "game")

    def test_backward_or_out_of_order_classifications_are_rejected(self) -> None:
        gate = MatchSequenceGate()

        self.assertTrue(gate.accept("draft"))
        self.assertTrue(gate.accept("loading"))
        self.assertFalse(gate.accept("draft"))
        self.assertEqual(gate.phase, "loading")
        self.assertTrue(gate.accept("game"))
        self.assertFalse(gate.accept("loading"))
        self.assertFalse(gate.accept("draft"))
        self.assertEqual(gate.phase, "game")
        self.assertTrue(gate.accept("result"))
        self.assertFalse(gate.accept("game"))
        self.assertEqual(gate.phase, "result")

    def test_unknown_does_not_advance_phase(self) -> None:
        gate = MatchSequenceGate()

        self.assertTrue(gate.accept("loading"))
        self.assertTrue(gate.accept("unknown"))
        self.assertEqual(gate.phase, "loading")

    def test_queue_after_game_can_stand_in_for_a_missed_result_screen(self) -> None:
        gate = MatchSequenceGate()

        self.assertTrue(gate.accept("game"))
        self.assertTrue(gate.accept("queue"))
        self.assertEqual(gate.phase, "result")
        self.assertTrue(gate.accept("draft"))
        self.assertEqual(gate.phase, "draft")

    def test_initial_connection_can_join_mid_match(self) -> None:
        for state, expected_phase in (
            ("loading", "loading"),
            ("game", "game"),
            ("scoreboard", "game"),
            ("result", "result"),
        ):
            with self.subTest(state=state):
                gate = MatchSequenceGate()
                self.assertTrue(gate.accept(state))
                self.assertEqual(gate.phase, expected_phase)

    def test_disconnect_allows_rejoining_at_any_phase(self) -> None:
        gate = MatchSequenceGate()
        self.assertTrue(gate.accept("game"))

        gate.disconnect()

        self.assertEqual(gate.phase, "idle")
        self.assertTrue(gate.accept("loading"))

    def test_conclusive_draft_can_correct_only_a_false_loading_phase(self) -> None:
        gate = MatchSequenceGate()
        self.assertTrue(gate.accept("draft"))
        self.assertTrue(gate.accept("loading"))

        self.assertTrue(gate.correct_false_loading_to_draft())
        self.assertEqual(gate.phase, "draft")
        self.assertFalse(gate.correct_false_loading_to_draft())

        self.assertTrue(gate.accept("game"))
        self.assertFalse(gate.correct_false_loading_to_draft())
        self.assertEqual(gate.phase, "game")

    def test_conclusive_new_draft_recovers_when_result_and_queue_were_missed(self) -> None:
        gate = MatchSequenceGate()
        self.assertTrue(gate.accept("game"))

        self.assertFalse(gate.accept("draft"))
        self.assertEqual(gate.phase, "game")
        self.assertTrue(gate.accept("draft", conclusive=True))
        self.assertEqual(gate.phase, "draft")

    def test_conclusive_loading_grid_can_resynchronize_from_stale_game(self) -> None:
        gate = MatchSequenceGate()
        self.assertTrue(gate.accept("game"))

        self.assertFalse(gate.accept("loading"))
        self.assertTrue(gate.accept("loading", conclusive=True))
        self.assertEqual(gate.phase, "loading")


class DraftResetGateTests(unittest.TestCase):
    def test_long_draft_and_classifier_flicker_only_reset_once(self) -> None:
        gate = DraftResetGate()

        self.assertTrue(gate.observe("draft"))
        for state in ("draft", "unknown", "draft", "queue", "unknown", "draft"):
            self.assertFalse(gate.observe(state), state)

    def test_next_draft_rearms_only_after_match_progress_and_exit(self) -> None:
        gate = DraftResetGate()

        self.assertTrue(gate.observe("draft"))
        self.assertFalse(gate.observe("loading"))
        # A loading classifier flicker back to draft is still the same match.
        self.assertFalse(gate.observe("draft"))
        self.assertFalse(gate.observe("game"))
        self.assertFalse(gate.observe("scoreboard"))
        self.assertFalse(gate.observe("result"))
        self.assertTrue(gate.observe("draft"))

    def test_loading_like_flicker_and_queue_do_not_rearm_before_game(self) -> None:
        gate = DraftResetGate()

        self.assertTrue(gate.observe("draft"))
        self.assertFalse(gate.observe("loading"))
        self.assertFalse(gate.observe("queue"))
        self.assertFalse(gate.observe("draft"))

    def test_disconnect_during_draft_does_not_rearm(self) -> None:
        gate = DraftResetGate()

        self.assertTrue(gate.observe("draft"))
        gate.disconnect()
        self.assertFalse(gate.observe("draft"))

    def test_disconnect_after_game_allows_a_future_match_reset(self) -> None:
        gate = DraftResetGate()

        self.assertTrue(gate.observe("draft"))
        self.assertFalse(gate.observe("game"))
        gate.disconnect()
        self.assertTrue(gate.observe("draft"))

    def test_conclusive_draft_rearms_after_game_when_result_was_missed(self) -> None:
        gate = DraftResetGate()
        self.assertTrue(gate.observe("draft"))
        self.assertFalse(gate.observe("game"))

        self.assertFalse(gate.observe("draft"))
        self.assertTrue(gate.observe("draft", conclusive=True))
        self.assertFalse(gate.observe("draft", conclusive=True))


if __name__ == "__main__":
    unittest.main()
