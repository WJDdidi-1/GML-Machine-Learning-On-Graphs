import unittest

from video_split import split_by_video


class VideoSplitTests(unittest.TestCase):
    def test_disjoint_reproducible_and_class_preserving(self):
        labels = [0] * 6 + [1] * 6
        videos = ['a', 'b', 'c', 'a', 'b', 'c', 'd', 'e', 'f', 'd', 'e', 'f']
        train, val = split_by_video(labels, videos, 0.2, 100)
        self.assertEqual(set(train) | set(val), set(range(12)))
        self.assertFalse(set(train) & set(val))
        self.assertFalse({videos[i] for i in train} & {videos[i] for i in val})
        self.assertEqual({labels[i] for i in train}, {0, 1})
        self.assertEqual({labels[i] for i in val}, {0, 1})
        self.assertEqual((train, val), split_by_video(labels, videos, 0.2, 100))

    def test_rejects_impossible_and_conflicting_groups(self):
        for labels, videos in [([0, 0], ['a', 'a']), ([0, 1], ['a', 'a']), ([0], [])]:
            with self.assertRaises(ValueError):
                split_by_video(labels, videos, 0.2, 100)
