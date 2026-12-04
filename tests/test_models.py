"""The two classifier architectures."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from ml_models.image_detector.model import DeepfakeImageClassifier  # noqa: E402
from ml_models.image_detector import transfer_model  # noqa: E402
from ml_models.image_detector.transfer_model import DeepfakeResNet18  # noqa: E402

BATCH = 2
SIDE = 224


# --------------------------------------------------------------------------- #
# DeepfakeImageClassifier
# --------------------------------------------------------------------------- #


def test_classifier_returns_two_logits_per_image():
    model = DeepfakeImageClassifier()
    model.eval()

    with torch.inference_mode():
        output = model(torch.zeros(BATCH, 3, SIDE, SIDE))

    assert output.shape == (BATCH, 2)


def test_classifier_accepts_a_different_input_size():
    model = DeepfakeImageClassifier()
    model.eval()

    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 64, 64))

    assert output.shape == (1, 2)


def test_classifier_output_depends_on_the_input():
    model = DeepfakeImageClassifier()
    model.eval()

    with torch.inference_mode():
        first = model(torch.zeros(1, 3, SIDE, SIDE))
        second = model(torch.ones(1, 3, SIDE, SIDE))

    assert not torch.allclose(first, second)


def test_classifier_has_the_expected_layer_stack():
    model = DeepfakeImageClassifier()

    conv_layers = [layer for layer in model.features if isinstance(layer, torch.nn.Conv2d)]

    assert [layer.out_channels for layer in conv_layers] == [16, 32, 64]
    assert model.classifier.in_features == 64
    assert model.classifier.out_features == 2


def test_classifier_parameters_receive_gradients():
    model = DeepfakeImageClassifier()
    output = model(torch.rand(1, 3, SIDE, SIDE))

    output.sum().backward()

    assert all(
        parameter.grad is not None for parameter in model.parameters()
    )


# --------------------------------------------------------------------------- #
# DeepfakeResNet18
# --------------------------------------------------------------------------- #


class _StubResNet(torch.nn.Module):
    """A tiny stand-in for torchvision's resnet18, so no weights are downloaded."""

    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Linear(3 * SIDE * SIDE, 8)
        self.fc = torch.nn.Linear(8, 1000)

    def forward(self, images):
        return self.fc(self.stem(images.flatten(1)))


@pytest.fixture()
def stub_resnet(monkeypatch):
    monkeypatch.setattr(transfer_model, "resnet18", lambda **kwargs: _StubResNet())
    return _StubResNet


def test_resnet_head_is_replaced_with_two_outputs(stub_resnet):
    model = DeepfakeResNet18()

    assert model.model.fc.out_features == 2


def test_pretrained_layers_are_frozen_but_the_new_head_trains(stub_resnet):
    model = DeepfakeResNet18()

    assert model.model.stem.weight.requires_grad is False
    assert model.model.fc.weight.requires_grad is True


def test_resnet_forward_delegates_to_the_wrapped_model(stub_resnet):
    model = DeepfakeResNet18()
    model.eval()

    with torch.inference_mode():
        output = model(torch.zeros(1, 3, SIDE, SIDE))

    assert output.shape == (1, 2)


def test_resnet_requests_pretrained_imagenet_weights(monkeypatch):
    seen = {}

    def fake_resnet(weights=None, **kwargs):
        seen["weights"] = weights
        return _StubResNet()

    monkeypatch.setattr(transfer_model, "resnet18", fake_resnet)

    DeepfakeResNet18()

    assert seen["weights"] is transfer_model.ResNet18_Weights.DEFAULT
