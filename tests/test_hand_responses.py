"""Different visible hand gestures can trigger different neck responses."""
import unittest
from nova.vision import VisionEngine,VisionConfig
from nova.expressions import PresentationReactor


class HandResponseTests(unittest.TestCase):
    def test_both_hands_are_debounced_and_not_reported_as_one_hand(self):
        engine=VisionEngine(VisionConfig())
        events=[]
        for now in (0,.15,.31,.45,.60):
            events.extend(engine._hand_events(True,{"left":.5,"right":-.5},now))
        self.assertEqual(events.count("both_hands_up"),1)
        self.assertNotIn("hand_up",events)
        self.assertEqual(PresentationReactor().react(tuple(events),1),"bow")

    def test_single_hand_maps_to_nod_instead_of_another_greeting(self):
        engine=VisionEngine(VisionConfig())
        events=[]
        for now in (0,.15,.31,.45):
            events.extend(engine._hand_events(True,{"left":.5},now))
        self.assertEqual(events.count("hand_up"),1)
        self.assertNotIn("both_hands_up",events)
        self.assertEqual(PresentationReactor().react(tuple(events),1),"nod")
