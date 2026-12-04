"""The torch Dataset wrappers around the split folders."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from ml_models.image_detector.dataset import (  # noqa: E402
    DeepfakeImageDataset,
    create_data_loader,
)
from ml_models.image_detector.transfer_dataset import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    ResNetImageDataset,
)

TARGET = 224


# --------------------------------------------------------------------------- #
# DeepfakeImageDataset
# --------------------------------------------------------------------------- #


def test_dataset_indexes_both_classes(split_dataset_dir):
    dataset = DeepfakeImageDataset(dataset_dir=split_dataset_dir, split="train")

    assert len(dataset) == 6
    assert dataset.class_labels == {"real": 0, "fake": 1}


def test_dataset_assigns_the_expected_labels(split_dataset_dir):
    dataset = DeepfakeImageDataset(dataset_dir=split_dataset_dir, split="train")

    labels = {label for _, label in dataset.samples}

    assert labels == {0, 1}


def test_dataset_item_is_a_chw_float_tensor_and_a_long_label(split_dataset_dir):
    dataset = DeepfakeImageDataset(dataset_dir=split_dataset_dir, split="train")

    image, label = dataset[0]

    assert image.shape == (3, TARGET, TARGET)
    assert image.dtype == torch.float32
    assert label.dtype == torch.long


def test_dataset_covers_every_split(split_dataset_dir):
    for split in ("train", "validation", "test"):
        dataset = DeepfakeImageDataset(dataset_dir=split_dataset_dir, split=split)
        assert len(dataset) == 6


def test_dataset_finds_images_in_nested_folders(split_dataset_dir):
    nested = split_dataset_dir / "train" / "real" / "video_183"
    nested.mkdir()
    (nested / "frame_0000.png").write_bytes(
        (split_dataset_dir / "train" / "real" / "real_0.png").read_bytes()
    )

    dataset = DeepfakeImageDataset(dataset_dir=split_dataset_dir, split="train")

    assert len(dataset) == 7


def test_dataset_ignores_files_that_are_not_images(split_dataset_dir):
    (split_dataset_dir / "train" / "real" / "notes.txt").write_text("ignore me")

    dataset = DeepfakeImageDataset(dataset_dir=split_dataset_dir, split="train")

    assert len(dataset) == 6


def test_dataset_raises_when_a_class_folder_is_missing(split_dataset_dir):
    import shutil

    shutil.rmtree(split_dataset_dir / "train" / "fake")

    with pytest.raises(FileNotFoundError, match="Dataset folder not found"):
        DeepfakeImageDataset(dataset_dir=split_dataset_dir, split="train")


def test_dataset_raises_when_the_split_is_empty(tmp_path):
    for class_name in ("real", "fake"):
        (tmp_path / "train" / class_name).mkdir(parents=True)

    with pytest.raises(ValueError, match="No images found"):
        DeepfakeImageDataset(dataset_dir=tmp_path, split="train")


def test_dataset_raises_for_an_unknown_split(split_dataset_dir):
    with pytest.raises(FileNotFoundError):
        DeepfakeImageDataset(dataset_dir=split_dataset_dir, split="holdout")


def test_augmentation_is_enabled_only_for_the_training_split(split_dataset_dir):
    train = DeepfakeImageDataset(dataset_dir=split_dataset_dir, split="train", augment=True)
    validation = DeepfakeImageDataset(
        dataset_dir=split_dataset_dir, split="validation", augment=True
    )

    assert train.augment is True
    assert validation.augment is False


def test_augmentation_is_off_by_default(split_dataset_dir):
    dataset = DeepfakeImageDataset(dataset_dir=split_dataset_dir, split="train")

    assert dataset.augment is False


def test_augmentation_only_mirrors_training_images(split_dataset_dir, monkeypatch):
    """With the coin flip forced on, a training item must be the mirror image of
    the same item loaded without augmentation."""
    import ml_models.image_detector.dataset as dataset_module

    plain = DeepfakeImageDataset(dataset_dir=split_dataset_dir, split="train")
    mirrored = DeepfakeImageDataset(
        dataset_dir=split_dataset_dir, split="train", augment=True
    )

    monkeypatch.setattr(dataset_module.random, "random", lambda: 0.0)

    plain_image, _ = plain[0]
    mirrored_image, _ = mirrored[0]

    assert torch.allclose(mirrored_image, torch.flip(plain_image, dims=[2]))


# --------------------------------------------------------------------------- #
# create_data_loader
# --------------------------------------------------------------------------- #


def test_create_data_loader_batches_the_dataset(split_dataset_dir):
    dataset = DeepfakeImageDataset(dataset_dir=split_dataset_dir, split="train")

    loader = create_data_loader(dataset, batch_size=3, shuffle=False)
    images, labels = next(iter(loader))

    assert images.shape == (3, 3, TARGET, TARGET)
    assert labels.shape == (3,)


def test_create_data_loader_uses_the_requested_batch_size(split_dataset_dir):
    dataset = DeepfakeImageDataset(dataset_dir=split_dataset_dir, split="train")

    loader = create_data_loader(dataset, batch_size=2, shuffle=False)

    assert loader.batch_size == 2
    assert len(loader) == 3


# --------------------------------------------------------------------------- #
# ResNetImageDataset
# --------------------------------------------------------------------------- #


def test_resnet_dataset_normalises_with_imagenet_statistics(split_dataset_dir):
    dataset = ResNetImageDataset(dataset_dir=split_dataset_dir, split="train")

    image, _ = dataset[0]

    # A grey letterbox of 127/255 normalised by the ImageNet mean/std must move
    # outside the 0..1 range, proving the transform actually ran.
    assert float(image.min()) < 0.0 or float(image.max()) > 1.0


def test_resnet_dataset_keeps_the_tensor_shape(split_dataset_dir):
    dataset = ResNetImageDataset(dataset_dir=split_dataset_dir, split="train")

    image, label = dataset[0]

    assert image.shape == (3, TARGET, TARGET)
    assert label.dtype == torch.long


def test_resnet_dataset_uses_the_documented_constants():
    assert IMAGENET_MEAN == [0.485, 0.456, 0.406]
    assert IMAGENET_STD == [0.229, 0.224, 0.225]


def test_resnet_dataset_still_validates_the_split(split_dataset_dir):
    with pytest.raises(FileNotFoundError):
        ResNetImageDataset(dataset_dir=split_dataset_dir, split="holdout")
