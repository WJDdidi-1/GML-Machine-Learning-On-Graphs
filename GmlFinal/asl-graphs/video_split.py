"""Deterministic, class-aware splitting by source video."""
import random


def split_by_video(labels, video_ids, validation_fraction, seed):
    if len(labels) != len(video_ids) or not labels:
        raise ValueError("each sample needs a label and a source video")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")

    groups_by_label = {}
    labels_by_video = {}
    for label, video in zip(labels, video_ids):
        if labels_by_video.setdefault(video, label) != label:
            raise ValueError("video {!r} has conflicting labels".format(video))
        groups_by_label.setdefault(label, set()).add(video)

    rng = random.Random(seed)
    validation_videos = set()
    for label, videos in sorted(groups_by_label.items()):
        if len(videos) < 2:
            raise ValueError("class {} needs at least two distinct videos".format(label))
        ordered = sorted(videos)
        rng.shuffle(ordered)
        count = max(1, min(len(ordered) - 1, round(len(ordered) * validation_fraction)))
        validation_videos.update(ordered[:count])

    train, validation = [], []
    for index, video in enumerate(video_ids):
        (validation if video in validation_videos else train).append(index)
    return train, validation
