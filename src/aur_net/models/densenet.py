"""DenseNet-121 with optional organ supervision and stochastic classification head."""

from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import DenseNet121_Weights, densenet121

from aur_net.metrics.prediction_provenance import file_sha256


INITIAL_WEIGHTS_SHA256 = "a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395"


@contextmanager
def perturbed_batch_statistics(module):
    """Normalize the perturbed training view with its batch, updating buffers only on clean data."""
    norms = [m for m in module.modules() if isinstance(m, nn.BatchNorm2d)]
    original = [m.track_running_stats for m in norms]
    try:
        for m in norms:
            m.track_running_stats = False
        yield
    finally:
        for m, setting in zip(norms, original):
            m.track_running_stats = setting


class AURNet(nn.Module):
    def __init__(self, config, *, pretrained=True):
        super().__init__()
        weights = None
        if pretrained:
            hub = Path(config["paths"]["outputs_root"]) / "pretrained" / "hub"
            path = hub / "checkpoints" / "densenet121-a639ec97.pth"
            if file_sha256(path) != INITIAL_WEIGHTS_SHA256:
                raise ValueError("DenseNet initial weights digest mismatch")
            torch.hub.set_dir(str(hub))
            weights = DenseNet121_Weights.IMAGENET1K_V1
        self.features = densenet121(weights=weights).features
        self.classifier = nn.Linear(1024, config["model"]["num_classes"])
        self.dropout = 0.2 if config["model"]["uncertainty_enabled"] else 0.0
        self.anatomy = config["model"]["anatomy_enabled"]
        if self.anatomy:
            self.fine = nn.Conv2d(256, 64, 1)
            self.coarse = nn.Conv2d(1024, 64, 1)
            self.organ_head = nn.Conv2d(64, 3, 3, padding=1)

    def encode(self, image, *, organs=False):
        x = image
        fine = None
        for name, layer in self.features.named_children():
            x = layer(x)
            if organs and name == "denseblock1":
                fine = self.fine(x)
        x = F.relu(x)
        masks = None
        if organs:
            coarse = F.interpolate(self.coarse(x), size=fine.shape[-2:], mode="nearest")
            masks = self.organ_head(F.relu(fine + coarse))
            masks = F.interpolate(masks, size=image.shape[-2:], mode="nearest")
        return F.adaptive_avg_pool2d(x, 1).flatten(1), masks

    def forward(self, image, perturbed=None):
        pooled, organs = self.encode(image, organs=self.anatomy)
        mask = F.dropout(torch.ones_like(pooled), p=self.dropout, training=self.training)
        logits = self.classifier(pooled * mask)
        perturbed_logits = None
        if perturbed is not None:
            with perturbed_batch_statistics(self.features):
                other, _ = self.encode(perturbed)
            perturbed_logits = self.classifier(other * mask)
        return logits, organs, perturbed_logits

    def predictive_logits(self, image, samples=1):
        """Return [images, draws, classes] with fixed batch-normalization statistics."""
        if self.training or samples < 1:
            raise ValueError("Predictive draws require eval mode and a positive count")
        if samples > 1 and not self.dropout:
            raise ValueError("Multiple draws require a stochastic head")
        pooled, _ = self.encode(image)
        draws = pooled.unsqueeze(1).expand(-1, samples, -1)
        return self.classifier(F.dropout(draws, p=self.dropout, training=samples > 1))
