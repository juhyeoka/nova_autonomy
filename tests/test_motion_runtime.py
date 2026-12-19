"""Explicit selection and combined motion without physical robot I/O."""
from types import SimpleNamespace
import unittest

from nova.core import SafetyController,Telemetry
from nova.performance import WHEEL_SPEED_LIMIT
from nova.runtime import PerceptionPacket,PresentationCoordinator

GOOD=Telemetry(0,0,0,0,None,None,0)


class MotionRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.c=SafetyController()
        self.c.set_mode("perform")
        self.p=PresentationCoordinator(self.c)
        self.p.update(None,10)
        self.sequence=0

    def feed(self,at,events=()):
        self.sequence+=1
        result=SimpleNamespace(reason="fresh",events=events)
        packet=PerceptionPacket(self.c.epoch,self.sequence,at,at,result,10)
        self.c.note_frame(at)
        self.c.note_link(GOOD,at)
        self.p.update(packet,at)
        return packet

    def arm(self,choice=None):
        self.feed(10)
        if choice:
            self.assertFalse(self.p.request(choice,10))
        self.c.arm(10)
        self.c.pose_ready(self.c.epoch,10.8)
        self.feed(10.3)
        self.feed(10.6)
        self.feed(10.81)
        self.assertTrue(self.c.output(10.81).armed)

    def test_arm_without_choice_does_not_force_greeting_or_wheels(self):
        self.arm()
        self.assertFalse(self.p.player.active)
        out=self.c.output(10.81)
        self.assertEqual((out.left_mm_s,out.right_mm_s),(0,0))
        self.assertEqual(self.p.gesture,"")

    def test_selected_before_space_survives_preparation(self):
        self.arm("shake")
        self.assertTrue(self.p.player.active)
        self.assertEqual(self.p.gesture,"shake")
        self.assertEqual(self.p.selected_gesture,"shake")

    def test_selection_immediately_after_mode_switch_is_not_erased(self):
        self.c.set_mode("present")
        self.p.request("curious",10)
        self.feed(10.01)
        self.assertEqual(self.p.selected_gesture,"curious")
        self.assertFalse(self.p.player.active)

    def test_performance_has_bounded_nonzero_wheels_and_finishes_stopped(self):
        self.arm("greet")
        moved=False
        for tick in range(1,601):
            at=10.81+tick*.02
            self.feed(at)
            out=self.c.output(at)
            self.assertTrue(out.armed)
            self.assertLessEqual(abs(out.left_mm_s),WHEEL_SPEED_LIMIT)
            self.assertLessEqual(abs(out.right_mm_s),WHEEL_SPEED_LIMIT)
            moved|=bool(out.left_mm_s or out.right_mm_s)
        self.assertTrue(moved)
        self.assertEqual((out.left_mm_s,out.right_mm_s),(0,0))

    def test_neck_mode_keeps_zero_wheels_for_same_script(self):
        self.c.set_mode("present")
        self.p.update(None,10)
        self.arm("showcase")
        for tick in range(1,100):
            at=10.81+tick*.04
            self.feed(at)
            out=self.c.output(at)
            self.assertEqual((out.left_mm_s,out.right_mm_s),(0,0))

    def test_ai_reaction_never_starts_wheel_script(self):
        self.arm()
        # Maintain fresh inputs while the initial event grace expires.
        for tick in range(1,8):
            self.feed(10.81+tick*.2)
        self.feed(12.3,events=("wave",))
        self.assertEqual(self.p.gesture,"greet")
        for tick in range(1,30):
            at=12.3+tick*.05
            self.feed(at)
            out=self.c.output(at)
            self.assertEqual((out.left_mm_s,out.right_mm_s),(0,0))

    def test_interrupt_starts_at_sampled_pose_and_wheel_targets(self):
        self.arm("greet")
        for tick in range(1,20):
            self.feed(10.81+tick*.04)
        at=11.58
        before=self.p.player.sample(at)
        self.assertTrue(self.p.request("curious",at))
        after=self.p.player.sample(at)
        for field in ("pan_deg","tilt_deg","left_mm_s","right_mm_s"):
            self.assertAlmostEqual(getattr(before,field),getattr(after,field))

    def test_stale_perception_stops_wheels_and_clears_selection(self):
        self.arm("greet")
        packet=None
        for tick in range(1,25):
            packet=self.feed(10.81+tick*.04)
        at=packet.completed_at+.36
        self.c.note_frame(at)
        self.c.note_link(GOOD,at)
        self.p.update(packet,at)
        out=self.c.output(at)
        self.assertFalse(out.armed)
        self.assertEqual((out.left_mm_s,out.right_mm_s),(0,0))
        self.assertFalse(self.p.player.active)
        self.assertIsNone(self.p.selected_gesture)
        self.feed(at+.01)
        self.assertFalse(self.c.output(at+.01).armed)


if __name__=="__main__":
    unittest.main()
