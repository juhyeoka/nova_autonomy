import unittest

from nova.climate import comfort, phrase, reading


class ClimateTests(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(comfort(23, 45).level, "ok")
        self.assertEqual(comfort(30, 50).level, "hot")
        self.assertEqual(comfort(27, 80).level, "hot")        # muggy: discomfort index
        self.assertEqual(comfort(15, 50).level, "cold")
        self.assertEqual(comfort(22, 25).level, "dry")
        self.assertEqual(comfort(22, 75).level, "humid")
        self.assertIsNone(comfort(None, None))
        self.assertEqual(comfort(None, 50).level, "ok")         # one sensor value is enough

    def test_words_for_screen_and_speech(self):
        self.assertEqual(reading(23.44, 41.2), "23.4°C · 41%")
        self.assertEqual(reading(None, None), "--")
        self.assertEqual(phrase(23.4, 41), "지금 방은 23도, 습도 41퍼센트로 쾌적해요.")
        self.assertIn("가습기", phrase(22, 25))
        self.assertNotIn("·", phrase(22, 25))
        self.assertEqual(phrase(None, None), "")


    def test_mood_for_the_idle_face_does_not_flicker_at_a_limit(self):
        from nova.climate import mood
        self.assertEqual(mood(29, 50), "hot")
        self.assertEqual(mood(13.6, 46), "cold")
        self.assertEqual(mood(22, 25), "thirsty")
        self.assertEqual(mood(22, 75), "sleepy")
        self.assertEqual(mood(22, 45), "")
        self.assertEqual(mood(None, 45), "")
        self.assertEqual(mood(17.3, 45, "cold"), "cold")      # stays until 17.5
        self.assertEqual(mood(17.6, 45, "cold"), "")
        self.assertEqual(mood(17.3, 45, ""), "")              # enters only at 17
        self.assertEqual(mood(22, 31, "thirsty"), "thirsty")


if __name__ == "__main__":
    unittest.main()
