"""Presentation coordinator regression checks; no model or robot I/O."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from nova.core import SafetyController, Telemetry
from nova.expressions import PAN_LIMIT, TILT_MAX, TILT_MIN
from nova.runtime import ControlActions, PerceptionPacket, PresentationCoordinator


GOOD = Telemetry.parse("ST,0,0,0,0,22,50,0")


class FakeSpeech:
    def __init__(self):
        self.phrases = []
        self.cancel_count = 0

    def say(self, phrase):
        self.phrases.append(phrase)
        return True

    def cancel(self):
        self.cancel_count += 1


class PresentationCoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.controller = SafetyController()
        self.epoch = self.controller.set_mode("present")
        self.speech = FakeSpeech()
        self.coordinator = PresentationCoordinator(self.controller, self.speech)
        self.coordinator.update(None, 10.0)

    def packet(self, at, sequence=1, *, epoch=None, completed=None, events=()):
        # Deliberately hostile motion suggestions verify that presentation
        # composition permits only bounded neck expression, never wheel speed.
        result = SimpleNamespace(reason="fake camera judgment", events=events,
                                 target_visible=False, left_mm_s=400,
                                 right_mm_s=-400, pan_deg=999, tilt_deg=999)
        return PerceptionPacket(self.controller.epoch if epoch is None else epoch,
                                sequence, at, at if completed is None else completed,
                                result, 20.0)

    def feed(self, at, sequence, **kwargs):
        packet = self.packet(at, sequence, **kwargs)
        self.controller.note_frame(at)
        self.controller.note_link(GOOD, at)
        self.coordinator.update(packet, at)
        return packet

    def activate(self):
        self.feed(10.0, 1)
        self.coordinator.request("greet",10.0)
        self.assertFalse(self.controller.arm(10.0))
        self.assertTrue(self.controller.arm_pending)
        # Simulate the sender's completed center request; no transport is used.
        self.controller.pose_ready(self.epoch, 10.8)
        self.feed(10.3, 2)
        self.feed(10.6, 3)
        packet = self.feed(10.81, 4)
        self.assertTrue(self.controller.output(10.81).armed)
        self.assertTrue(self.coordinator.player.active)
        return packet

    def test_gesture_requires_explicit_arm_and_completed_preparation(self):
        self.feed(10.0, 1, events=("wave", "person_entered"))
        self.assertFalse(self.coordinator.request("nod", 10.0))
        self.assertFalse(self.coordinator.player.active)
        self.assertEqual(self.speech.phrases, [])
        self.controller.arm(10.0)
        self.assertFalse(self.coordinator.request("nod", 10.0))
        self.assertFalse(self.coordinator.player.active)
        self.controller.pose_ready(self.epoch, 10.8)
        self.feed(10.3, 2)
        self.feed(10.6, 3)
        self.feed(10.81, 4)
        self.assertTrue(self.coordinator.request("nod", 10.82))
        self.assertEqual(self.coordinator.gesture, "nod")

    def test_fresh_packets_do_not_arm_without_operator_request(self):
        for sequence, at in enumerate((10.0, 10.2, 10.4, 10.6), 1):
            self.feed(at, sequence, events=("wave",))
            self.assertFalse(self.controller.output(at).armed)
            self.assertFalse(self.controller.arm_pending)
        self.assertFalse(self.coordinator.player.active)
        self.assertEqual(self.speech.phrases, [])

    def test_mode_change_cancels_player_speech_and_rejects_old_epoch_packet(self):
        old_packet = self.activate()
        cancel_count = self.speech.cancel_count
        self.controller.set_mode("recognize")
        with patch.object(self.controller, "submit", wraps=self.controller.submit) as submit:
            self.coordinator.update(old_packet, 10.82)
            submit.assert_not_called()
        self.assertFalse(self.coordinator.player.active)
        self.assertGreater(self.speech.cancel_count, cancel_count)
        self.assertEqual(self.coordinator.gesture, "")
        self.assertFalse(self.controller.output(10.82).armed)
        self.assertFalse(self.coordinator.request("greet", 10.82))

    def test_old_epoch_packet_cannot_begin_preparation_or_react(self):
        self.controller.note_frame(10.0)
        self.controller.note_link(GOOD, 10.0)
        packet = self.packet(10.0, epoch=self.epoch - 1,
                             events=("person_entered", "wave"))
        self.coordinator.update(packet, 10.0)
        self.assertFalse(self.controller.arm(10.0))
        self.assertFalse(self.controller.arm_pending)
        self.assertFalse(self.coordinator.player.active)
        self.assertEqual(self.speech.phrases, [])

    def test_player_updates_never_renew_frame_or_decision_timestamp(self):
        packet = self.activate()
        with patch.object(self.controller, "submit", wraps=self.controller.submit) as submit:
            self.coordinator.update(packet, 10.95)
            self.assertGreaterEqual(submit.call_count, 1)
            for call in submit.call_args_list:
                intent = call.args[0]
                self.assertEqual(intent.frame_at, packet.frame_at)
                self.assertEqual(intent.decided_at, packet.completed_at)
                self.assertEqual((intent.left_mm_s, intent.right_mm_s), (0, 0))

    def test_stale_judgment_cancels_active_player_and_does_not_auto_resume(self):
        packet = self.activate()
        self.controller.note_frame(11.17)
        self.controller.note_link(GOOD, 11.17)
        self.coordinator.update(packet, 11.17)
        self.assertFalse(self.controller.output(11.17).armed)
        self.assertFalse(self.coordinator.player.active)
        self.feed(11.18, 5, events=("wave",))
        self.assertFalse(self.controller.output(11.18).armed)
        self.assertFalse(self.coordinator.player.active)
        self.assertFalse(self.controller.arm_pending)

    def test_stale_camera_cancels_even_with_fresh_decision_timestamp(self):
        self.activate()
        self.controller.note_link(GOOD, 11.42)
        packet = self.packet(10.81, 5, completed=11.42)
        self.coordinator.update(packet, 11.42)
        self.assertFalse(self.controller.output(11.42).armed)
        self.assertFalse(self.coordinator.player.active)

    def test_stale_link_cancels_player_even_with_new_camera_judgment(self):
        self.activate()
        self.controller.note_frame(11.42)
        packet = self.packet(11.42, 5)
        self.coordinator.update(packet, 11.42)
        self.assertFalse(self.controller.output(11.42).armed)
        self.assertFalse(self.coordinator.player.active)
        self.controller.note_link(GOOD, 11.43)
        self.feed(11.43, 6)
        self.assertFalse(self.controller.output(11.43).armed)

    def test_missing_packet_staleness_also_cancels_player_and_speech(self):
        self.activate()
        cancel_count = self.speech.cancel_count
        self.controller.note_frame(11.42)
        self.controller.note_link(GOOD, 11.42)
        self.coordinator.update(None, 11.42)
        self.assertFalse(self.controller.output(11.42).armed)
        self.assertFalse(self.coordinator.player.active)
        self.assertGreater(self.speech.cancel_count, cancel_count)

    def test_wrong_epoch_packet_staleness_also_cancels_active_player(self):
        self.activate()
        self.controller.note_frame(11.42)
        self.controller.note_link(GOOD, 11.42)
        packet = self.packet(11.42, 5, epoch=self.epoch - 1)
        self.coordinator.update(packet, 11.42)
        self.assertFalse(self.controller.output(11.42).armed)
        self.assertFalse(self.coordinator.player.active)

    def test_stop_then_fresh_input_does_not_restart_gesture(self):
        self.activate()
        self.controller.stop("operator X")
        self.feed(10.82, 5, events=("wave",))
        self.assertFalse(self.coordinator.player.active)
        self.assertFalse(self.controller.output(10.82).armed)
        self.feed(10.9, 6, events=("person_entered",))
        self.assertFalse(self.coordinator.player.active)
        self.assertFalse(self.coordinator.request("nod", 10.9))

    def test_presentation_output_always_has_zero_wheel_speed(self):
        self.activate()
        self.coordinator.request("showcase", 10.82)
        for sequence in range(5, 30):
            at = 10.82 + (sequence - 5) * .05
            self.feed(at, sequence)
            out = self.controller.output(at)
            self.assertTrue(out.armed)
            self.assertEqual((out.left_mm_s, out.right_mm_s), (0, 0))
            self.assertLessEqual(abs(out.pan_deg), PAN_LIMIT)
            self.assertGreaterEqual(out.tilt_deg, TILT_MIN)
            self.assertLessEqual(out.tilt_deg, TILT_MAX)

    def test_replayed_packet_does_not_retrigger_event_processing(self):
        self.activate()
        self.coordinator.player.cancel()
        self.coordinator._manual_until=0
        self.coordinator.reactor.react = Mock(return_value=None)
        packet = self.feed(10.82, 5, events=("unknown",))
        self.coordinator.update(packet, 10.83)
        self.coordinator.update(packet, 10.84)
        self.coordinator.reactor.react.assert_called_once_with(("unknown",), 10.82)


class ControlActionsTests(unittest.TestCase):
    """One click on a gesture card selects it; only START may move the robot."""

    def setUp(self):
        self.controller = SafetyController()
        self.controller.set_mode("recognize")
        self.coordinator = PresentationCoordinator(self.controller, FakeSpeech())
        self.coordinator.update(None, 10.0)
        self.actions = ControlActions(self.controller, self.coordinator, live=True)

    def feed(self, at, sequence):
        result = SimpleNamespace(reason="fake", events=(), target_visible=False,
                                 left_mm_s=0, right_mm_s=0, pan_deg=0, tilt_deg=0)
        packet = PerceptionPacket(self.controller.epoch, sequence, at, at, result, 20.0)
        self.controller.note_frame(at)
        self.controller.note_link(GOOD, at)
        self.coordinator.update(packet, at)

    def moving(self, at):
        return self.controller.output(at).armed or self.controller.arm_pending

    def test_face_button_changes_only_the_face(self):
        mode, armed = self.controller.mode, self.controller.output(10.0).armed
        self.assertTrue(self.actions.handle("face", "love", 10.0))
        self.assertEqual(self.actions.faces.manual, "love")
        self.assertEqual((self.controller.mode, self.controller.output(10.0).armed), (mode, armed))
        self.assertFalse(self.actions.handle("face", "bored", 10.0))

    def test_camera_button_switches_camera_and_controller_together(self):
        camera = SimpleNamespace(enabled=True)
        camera.set_enabled = lambda on: setattr(camera, "enabled", on)
        actions = ControlActions(self.controller, self.coordinator, live=True, camera=camera)
        actions.handle("gesture", "dance", 10.0)
        actions.handle("camera", "", 10.1)
        self.assertFalse(camera.enabled)
        self.assertFalse(self.controller.camera_on)
        self.assertEqual(self.coordinator.selected_gesture, "dance")  # the show stays usable
        actions.handle("camera", "on", 10.2)
        self.assertTrue(camera.enabled)
        self.assertTrue(self.controller.camera_on)

    def test_picking_a_camera_tab_turns_the_camera_back_on(self):
        camera = SimpleNamespace(enabled=False)
        camera.set_enabled = lambda on: setattr(camera, "enabled", on)
        self.controller.set_camera(False)
        actions = ControlActions(self.controller, self.coordinator, live=True, camera=camera)
        actions.handle("show", "", 10.0)
        self.assertFalse(camera.enabled)
        actions.handle("mode", "follow", 10.1)
        self.assertTrue(camera.enabled)
        self.assertTrue(self.controller.camera_on)
        self.assertEqual(self.controller.mode, "follow")
        self.assertFalse(self.moving(10.1))

    def test_gesture_click_from_recognize_selects_head_show_without_moving(self):
        self.actions.handle("gesture", "dance", 10.0)
        self.assertEqual(self.controller.mode, "present")
        self.assertEqual(self.coordinator.selected_gesture, "dance")
        self.assertFalse(self.moving(10.0))

    def test_wheels_preference_chooses_the_wheels_show(self):
        actions = ControlActions(self.controller, self.coordinator, live=True, wheels=True)
        actions.handle("gesture", "scan", 10.0)
        self.assertEqual(self.controller.mode, "perform")
        self.assertFalse(self.moving(10.0))

    def test_refused_start_keeps_the_chosen_card(self):
        self.actions.handle("gesture", "nod", 10.0)
        self.actions.handle("arm", "", 10.1)  # no camera/link yet
        self.assertFalse(self.moving(10.1))
        self.assertEqual(self.coordinator.selected_gesture, "nod")

    def test_start_then_wheels_switch_disarms_but_keeps_selection(self):
        self.actions.handle("gesture", "scan", 10.0)
        self.feed(10.0, 1)
        self.actions.handle("arm", "", 10.0)
        self.assertTrue(self.controller.arm_pending)
        self.actions.handle("wheels", "", 10.1)
        self.assertEqual(self.controller.mode, "perform")
        self.assertFalse(self.moving(10.1))
        self.assertEqual(self.coordinator.selected_gesture, "scan")
        self.assertIn("다시", self.coordinator.phrase)

    def test_show_tab_does_not_interrupt_a_running_show(self):
        self.actions.handle("mode", "follow", 10.0)
        self.actions.handle("show", "", 10.0)
        self.assertEqual(self.controller.mode, "present")
        self.actions.handle("gesture", "greet", 10.0)
        self.feed(10.0, 1)
        self.actions.handle("arm", "", 10.0)
        self.actions.handle("show", "", 10.1)
        self.assertTrue(self.controller.arm_pending)

    def test_stop_and_mode_change_always_disarm(self):
        self.actions.handle("gesture", "greet", 10.0)
        self.feed(10.0, 1)
        self.actions.handle("arm", "", 10.0)
        self.actions.handle("stop", "", 10.1)
        self.assertFalse(self.moving(10.1))
        self.actions.handle("mode", "perform", 10.2)
        self.assertTrue(self.actions.wheels)
        self.assertFalse(self.moving(10.2))
        self.assertFalse(self.actions.handle("unknown", "", 10.3))


if __name__ == "__main__":
    unittest.main()


class PanTrimFileTests(unittest.TestCase):
    def test_saved_trim_is_loaded_and_clamped(self):
        import tempfile
        from pathlib import Path
        from nova.runtime import load_pan_trim, save_pan_trim
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.json"
            self.assertEqual(load_pan_trim(path), 0)          # no file yet
            save_pan_trim(-6, path)
            self.assertEqual(load_pan_trim(path), -6)
            path.write_text('{"pan_trim_deg": 90}', encoding="utf-8")
            self.assertEqual(load_pan_trim(path), 45)
            path.write_text("garbage", encoding="utf-8")
            self.assertEqual(load_pan_trim(path), 0)
