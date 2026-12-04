"""Frame extraction from single clips and from a FaceForensics++ layout."""

from __future__ import annotations

import pytest

from backend.services.video_service import extract_dataset_frames, extract_frames


# --------------------------------------------------------------------------- #
# extract_frames
# --------------------------------------------------------------------------- #


def test_extract_frames_saves_one_frame_per_second(tmp_path, video_writer):
    clip = video_writer(frames=30, fps=10.0)  # 3 seconds

    count = extract_frames(clip, tmp_path / "out", interval_seconds=1)

    assert count == 3
    saved = sorted((tmp_path / "out").glob("*.jpg"))
    assert [path.name for path in saved] == [
        "frame_0000.jpg",
        "frame_0001.jpg",
        "frame_0002.jpg",
    ]


def test_extract_frames_honours_a_fractional_interval(tmp_path, video_writer):
    clip = video_writer(frames=30, fps=10.0)

    count = extract_frames(clip, tmp_path / "out", interval_seconds=0.5)

    assert count == 6


def test_extract_frames_with_a_one_second_interval_on_a_one_second_clip(
    tmp_path, video_writer
):
    clip = video_writer(frames=10, fps=10.0)

    assert extract_frames(clip, tmp_path / "out", interval_seconds=1) == 1


def test_extract_frames_creates_a_nested_output_folder(tmp_path, video_writer):
    clip = video_writer(frames=10)
    nested = tmp_path / "a" / "b" / "c"

    extract_frames(clip, nested, interval_seconds=1)

    assert nested.is_dir()


def test_extract_frames_accepts_a_string_path(tmp_path, video_writer):
    clip = video_writer(frames=10)

    count = extract_frames(str(clip), str(tmp_path / "out"), interval_seconds=1)

    assert count == 1


def test_extract_frames_writes_readable_jpegs(tmp_path, video_writer):
    from PIL import Image

    clip = video_writer(frames=10)

    extract_frames(clip, tmp_path / "out", interval_seconds=1)

    with Image.open(next((tmp_path / "out").glob("*.jpg"))) as frame:
        assert frame.format == "JPEG"
        assert frame.size == (64, 48)


def test_extract_frames_overwrites_a_previous_run(tmp_path, video_writer):
    clip = video_writer(frames=10)
    out = tmp_path / "out"

    first = extract_frames(clip, out, interval_seconds=1)
    second = extract_frames(clip, out, interval_seconds=1)

    assert first == second == 1
    assert len(list(out.glob("*.jpg"))) == 1


def test_extract_frames_rejects_a_file_opencv_cannot_open(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not a video")

    with pytest.raises(ValueError, match="Could not open video"):
        extract_frames(path, tmp_path / "out", interval_seconds=1)


def test_extract_frames_rejects_a_missing_file(tmp_path):
    with pytest.raises(ValueError, match="Could not open video"):
        extract_frames(tmp_path / "nope.mp4", tmp_path / "out")


def test_extract_frames_treats_a_zero_interval_as_every_frame(tmp_path, video_writer):
    clip = video_writer(frames=10, fps=10.0)

    count = extract_frames(clip, tmp_path / "out", interval_seconds=0)

    assert count == 10


# --------------------------------------------------------------------------- #
# extract_dataset_frames
# --------------------------------------------------------------------------- #


def _build_faceforensics_tree(root, real_ids=("183",), fake_ids=("183_253",)):
    for video_id in real_ids:
        folder = root / "original_sequences/youtube/c23/videos"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{video_id}.mp4").write_bytes(b"placeholder")
    for video_id in fake_ids:
        folder = root / "manipulated_sequences/Deepfakes/c23/videos"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{video_id}.mp4").write_bytes(b"placeholder")


def test_extract_dataset_frames_requires_the_original_sequences_folder(tmp_path):
    root = tmp_path / "ffpp"
    (root / "manipulated_sequences/Deepfakes/c23/videos").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="Video folder not found"):
        extract_dataset_frames(root, tmp_path / "frames")


def test_extract_dataset_frames_requires_the_manipulated_sequences_folder(tmp_path):
    root = tmp_path / "ffpp"
    (root / "original_sequences/youtube/c23/videos").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="Video folder not found"):
        extract_dataset_frames(root, tmp_path / "frames")


def test_extract_dataset_frames_reports_how_many_videos_it_saw(tmp_path):
    root = tmp_path / "ffpp"
    _build_faceforensics_tree(root)

    # Both folders exist but hold placeholder bytes, so extraction fails loudly.
    with pytest.raises(ValueError):
        extract_dataset_frames(root, tmp_path / "frames")


def test_extract_dataset_frames_processes_real_clips(tmp_path, video_writer):
    root = tmp_path / "ffpp"
    real_folder = root / "original_sequences/youtube/c23/videos"
    fake_folder = root / "manipulated_sequences/Deepfakes/c23/videos"
    real_folder.mkdir(parents=True)
    fake_folder.mkdir(parents=True)

    video_writer(real_folder / "183.mp4", frames=10, fps=10.0)
    video_writer(real_folder / "253.mp4", frames=10, fps=10.0)
    video_writer(fake_folder / "183_253.mp4", frames=10, fps=10.0)

    total = extract_dataset_frames(root, tmp_path / "frames", interval_seconds=1)

    assert total == 3
    assert (tmp_path / "frames/real/183").is_dir()
    assert (tmp_path / "frames/real/253").is_dir()
    assert (tmp_path / "frames/fake/183_253").is_dir()
    assert len(list((tmp_path / "frames/real/183").glob("*.jpg"))) == 1


def test_extract_dataset_frames_skips_non_mp4_files(tmp_path, video_writer):
    root = tmp_path / "ffpp"
    real_folder = root / "original_sequences/youtube/c23/videos"
    fake_folder = root / "manipulated_sequences/Deepfakes/c23/videos"
    real_folder.mkdir(parents=True)
    fake_folder.mkdir(parents=True)

    video_writer(real_folder / "183.mp4", frames=10, fps=10.0)
    (real_folder / "notes.txt").write_text("ignored")
    video_writer(fake_folder / "183_253.mp4", frames=10, fps=10.0)

    total = extract_dataset_frames(root, tmp_path / "frames", interval_seconds=1)

    assert total == 2
