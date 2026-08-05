import unittest

from detect_and_track import ObjectDetTracker


def make_detection(conf, bbox):
    return {
        "bbox": list(bbox),
        "conf": float(conf),
        "cls": 0,
        "name": "UAV",
    }


class TrackConfirmationGateTest(unittest.TestCase):
    def make_tracker(self, **rules):
        defaults = {
            "center": [960, 540],
            "detect_conf": 0.5,
            "object_size": 24,
            "confirm_frames": 3,
            "confirm_window": 5,
            "confirm_iou": 0.2,
        }
        defaults.update(rules)
        return ObjectDetTracker(None, None, dettrack_rules=defaults)

    def test_requires_three_consecutive_matching_detections(self):
        tracker = self.make_tracker()
        detections = [
            [make_detection(0.61, [100, 100, 130, 130])],
            [make_detection(0.62, [102, 101, 132, 131])],
            [make_detection(0.63, [103, 101, 133, 131])],
        ]

        self.assertFalse(tracker.track_judge(detections[0]))
        self.assertFalse(tracker.track_judge(detections[1]))
        selected = tracker.track_judge(detections[2])

        self.assertIsNot(selected, False)
        self.assertEqual(selected["bbox"], [103, 101, 133, 131])

    def test_three_hits_within_five_frames_confirm_track(self):
        tracker = self.make_tracker()

        self.assertFalse(tracker.track_judge([make_detection(0.61, [100, 100, 130, 130])]))
        self.assertFalse(tracker.track_judge([]))
        self.assertFalse(tracker.track_judge([make_detection(0.62, [102, 101, 132, 131])]))
        self.assertFalse(tracker.track_judge([]))
        selected = tracker.track_judge([make_detection(0.63, [103, 101, 133, 131])])

        self.assertIsNot(selected, False)
        self.assertEqual(selected["bbox"], [103, 101, 133, 131])

    def test_two_hits_within_five_frames_do_not_confirm_track(self):
        tracker = self.make_tracker()

        sequence = [
            [make_detection(0.61, [100, 100, 130, 130])],
            [],
            [make_detection(0.62, [102, 101, 132, 131])],
            [],
            [],
        ]

        self.assertTrue(all(tracker.track_judge(detections) is False for detections in sequence))

    def test_different_boxes_do_not_chain_together(self):
        tracker = self.make_tracker(confirm_iou=0.5)

        self.assertFalse(tracker.track_judge([make_detection(0.61, [100, 100, 130, 130])]))
        self.assertFalse(tracker.track_judge([make_detection(0.62, [400, 400, 430, 430])]))
        self.assertFalse(tracker.track_judge([make_detection(0.63, [402, 401, 432, 431])]))

    def test_default_behavior_stays_single_frame(self):
        tracker = ObjectDetTracker(
            None,
            None,
            dettrack_rules={"center": [960, 540], "detect_conf": 0.5, "object_size": 24},
        )

        selected = tracker.track_judge([make_detection(0.61, [100, 100, 130, 130])])

        self.assertIsNot(selected, False)
        self.assertEqual(selected["bbox"], [100, 100, 130, 130])


if __name__ == "__main__":
    unittest.main()
