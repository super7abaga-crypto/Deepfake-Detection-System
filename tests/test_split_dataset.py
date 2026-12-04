"""Pair-wise dataset splitting, which must stay reproducible."""

from __future__ import annotations

import random

import pytest

from ml_models.image_detector.split_dataset import split_dataset

VIDEO_PAIRS = [
    ("183", "253"),
    ("469", "481"),
    ("585", "599"),
    ("672", "720"),
    ("866", "878"),
]


def _build_frames_tree(root):
    """Create the frames/<class>/<video_id> layout split_dataset expects."""
    for original_a, original_b in VIDEO_PAIRS:
        for video_id in (original_a, original_b):
            folder = root / "real" / video_id
            folder.mkdir(parents=True)
            for index in range(2):
                (folder / f"frame_{index}.jpg").write_bytes(b"real-frame")

        for video_id in (f"{original_a}_{original_b}", f"{original_b}_{original_a}"):
            folder = root / "fake" / video_id
            folder.mkdir(parents=True)
            for index in range(2):
                (folder / f"frame_{index}.jpg").write_bytes(b"fake-frame")

    return root


def _expected_split():
    pairs = list(VIDEO_PAIRS)
    random.Random(42).shuffle(pairs)
    return {"train": pairs[:3], "validation": pairs[3:4], "test": pairs[4:]}


@pytest.fixture()
def frames_root(tmp_path):
    return _build_frames_tree(tmp_path / "frames")


def test_split_dataset_returns_three_pairs_plus_one_plus_one(frames_root, tmp_path):
    splits = split_dataset(frames_root, tmp_path / "splits")

    assert len(splits["train"]) == 3
    assert len(splits["validation"]) == 1
    assert len(splits["test"]) == 1


def test_split_dataset_covers_every_pair_exactly_once(frames_root, tmp_path):
    splits = split_dataset(frames_root, tmp_path / "splits")

    seen = splits["train"] + splits["validation"] + splits["test"]

    assert sorted(seen) == sorted(VIDEO_PAIRS)


def test_split_dataset_is_reproducible_across_runs(frames_root, tmp_path):
    first = split_dataset(frames_root, tmp_path / "splits_a")
    second = split_dataset(frames_root, tmp_path / "splits_b")

    assert first == second
    assert first == _expected_split()


def test_split_dataset_is_stable_when_random_state_is_dirty(frames_root, tmp_path):
    random.seed(1234)
    random.random()

    splits = split_dataset(frames_root, tmp_path / "splits")

    assert splits == _expected_split()


def test_split_dataset_copies_the_real_videos(frames_root, tmp_path):
    splits = split_dataset(frames_root, tmp_path / "splits")

    for split_name, pairs in splits.items():
        for original_a, original_b in pairs:
            for video_id in (original_a, original_b):
                folder = tmp_path / "splits" / split_name / "real" / video_id
                assert folder.is_dir()
                assert len(list(folder.glob("*.jpg"))) == 2


def test_split_dataset_copies_both_directions_of_each_fake_pair(frames_root, tmp_path):
    splits = split_dataset(frames_root, tmp_path / "splits")

    for split_name, pairs in splits.items():
        for original_a, original_b in pairs:
            for video_id in (f"{original_a}_{original_b}", f"{original_b}_{original_a}"):
                folder = tmp_path / "splits" / split_name / "fake" / video_id
                assert folder.is_dir()
                assert len(list(folder.glob("*.jpg"))) == 2


def test_split_dataset_keeps_the_frame_bytes_identical(frames_root, tmp_path):
    splits = split_dataset(frames_root, tmp_path / "splits")
    split_name, pairs = next(iter(splits.items()))
    video_id = pairs[0][0]

    copied = tmp_path / "splits" / split_name / "real" / video_id / "frame_0.jpg"

    assert copied.read_bytes() == b"real-frame"


def test_split_dataset_never_leaks_a_pair_across_splits(frames_root, tmp_path):
    splits = split_dataset(frames_root, tmp_path / "splits")

    train, validation, test = splits["train"], splits["validation"], splits["test"]

    assert not set(train) & set(validation)
    assert not set(train) & set(test)
    assert not set(validation) & set(test)


def test_split_dataset_creates_the_output_tree(frames_root, tmp_path):
    split_dataset(frames_root, tmp_path / "splits")

    for split_name in ("train", "validation", "test"):
        assert (tmp_path / "splits" / split_name).is_dir()


def test_split_dataset_silently_copies_nothing_for_missing_video_folders(tmp_path):
    """Known behaviour: a missing source folder is not an error, it just yields
    an empty split. This is why a wrong ``frames`` root produces an empty
    dataset rather than a crash."""
    empty_root = tmp_path / "frames"
    empty_root.mkdir()

    splits = split_dataset(empty_root, tmp_path / "splits")

    assert len(splits["train"]) == 3
    assert not any((tmp_path / "splits").rglob("*.jpg"))
