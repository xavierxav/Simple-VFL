import logging
import os

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR
from torchvision.models import resnet18

from .mlp import MLP4_Credit

# Use the same logger as in the main file
logger = logging.getLogger(__name__)

FEATURE_DIM = 1536  # DINOv2 ViT-g/14 class token


def _encoder(hidden_dim, in_dim=FEATURE_DIM):
    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU())


def _classifier(hidden_dim, num_classes, in_dim=FEATURE_DIM):
    return _encoder(hidden_dim, in_dim).append(nn.Linear(hidden_dim, num_classes))


class CompleteModel(nn.Module):
    """General container for SplitNN and aggregation models.

    ``models`` holds the local models followed by the global model. The forward
    pass concatenates the local outputs and feeds them to the global model.
    Setting the local models to ``nn.Identity`` and the global model to the
    real model turns this into a standard centralized model.

    The optimizer and the optional scheduler are built from the arguments.
    """

    def __init__(self, models, args):
        super().__init__()
        self.models = nn.ModuleList(models)

        weight_decay = args.get("weight_decay") or 0

        self.optimizer = torch.optim.Adam(self.parameters(), weight_decay=weight_decay, lr=args.lr)

        scheduler_config = args.get("scheduler")
        if scheduler_config is not None:
            if scheduler_config.type == "ReduceLROnPlateau":
                self.scheduler = ReduceLROnPlateau(
                    self.optimizer, patience=scheduler_config.patience, factor=scheduler_config.factor
                )
            elif scheduler_config.type == "StepLR":
                self.scheduler = StepLR(self.optimizer, scheduler_config.step_size, scheduler_config.factor)
            else:
                raise ValueError(f"Unknown scheduler type: {scheduler_config.type}")

        continue_training = args.get("continue_training")
        if continue_training:
            self.load_model(os.path.normpath(continue_training))

    def forward(self, features):
        # Here the last model is the global model, the others are local models (but can be adapted)
        bottom_outputs = [self.models[i](features[i]) for i in range(len(self.models) - 1)]
        return bottom_outputs, self.models[-1](torch.cat(bottom_outputs, dim=1))

    def scheduler_step(self, metrics=None):
        if hasattr(self, "scheduler"):
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(metrics)
            else:
                self.scheduler.step()
            logger.debug(f"lr={self.scheduler.get_last_lr()[0]}")

    def save_model(self, path):
        state = {
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if hasattr(self, "scheduler") else None,
        }
        torch.save(state, path)

    def load_model(self, path):
        state = torch.load(path, weights_only=True)
        self.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        if state["scheduler_state_dict"] is not None and hasattr(self, "scheduler"):
            self.scheduler.load_state_dict(state["scheduler_state_dict"])


class SatelliteFeaturesCentralized(CompleteModel):
    """Centralized model trained on pre-extracted satellite features.

    The local models are ``nn.Identity`` (no party-specific encoder) and the
    global model is a single linear layer over the concatenated features.
    """

    def __init__(self, args):
        global_model = nn.Linear(FEATURE_DIM * args.k, args.dataset.num_classes)
        super().__init__([nn.Identity() for _ in range(args.k)] + [global_model], args)


class SatelliteFeaturesCentralized2layers(CompleteModel):
    """Same model as SatelliteFeaturesCentralized but with 2 layers in the global model."""

    def __init__(self, args):
        global_model = _classifier(args.hidden_dim, args.dataset.num_classes, in_dim=FEATURE_DIM * args.k)
        super().__init__([nn.Identity() for _ in range(args.k)] + [global_model], args)


class SpecialModel(CompleteModel):
    """Shared-weight variant: one encoder is applied to every view.

    All views go through the same layer, then a second layer is applied to the
    concatenated outputs. This was an attempt to reduce overfitting by exploiting
    the similarity between views; it did not beat
    ``SatelliteFeaturesCentralized2layers``.
    """

    def __init__(self, args):
        shared_encoder = _encoder(args.hidden_dim)
        head = nn.Linear(args.hidden_dim * args.k, args.dataset.num_classes)
        super().__init__([shared_encoder, head], args)
        self.k = args.k

    def forward(self, features):
        bottom_outputs = [self.models[0](view) for view in features[: self.k]]
        return bottom_outputs, self.models[-1](torch.cat(bottom_outputs, dim=1))


class CreditModel(CompleteModel):
    """SplitNN for the credit dataset: two MLP encoders (the views have different widths) and a linear head."""

    def __init__(self, args):
        local_models = [MLP4_Credit(11, args.hidden_dim), MLP4_Credit(12, args.hidden_dim)]
        global_model = nn.Linear(args.hidden_dim * 2, args.dataset.num_classes)
        super().__init__(local_models + [global_model], args)


class AggregationModel(CompleteModel):
    """Late-fusion model: one encoder per party, averaged logits, no global head.

    Averaging (instead of summing) keeps the logit scale independent of the
    number of parties ``k``.
    """

    def __init__(self, args):
        super().__init__([_classifier(args.hidden_dim, args.dataset.num_classes) for _ in range(args.k)], args)

    def forward(self, x):
        bottom_outputs = [model(view) for model, view in zip(self.models, x, strict=False)]
        return bottom_outputs, torch.stack(bottom_outputs).mean(dim=0)


class FederatedAggregationModel(CompleteModel):
    """One shared encoder applied to every view, with averaged logits.

    It behaves like classical federated learning during training (a single set
    of weights) but aggregates the outputs of all views at inference time.
    Averaging (instead of summing) keeps the logit scale independent of ``k``.
    """

    def __init__(self, args):
        super().__init__([_classifier(args.hidden_dim, args.dataset.num_classes)], args)
        self.k = args.k

    def forward(self, x):
        bottom_outputs = [self.models[0](view) for view in x[: self.k]]
        return bottom_outputs, torch.stack(bottom_outputs).mean(dim=0)


class SPOTandSentinelAggregationModel(CompleteModel):
    """Late-fusion model combining one SPOT view (``x[0]``) and ``k - 1`` Sentinel views.

    The SPOT view goes through ``models[0]``. Every Sentinel view goes through
    ``models[1]`` and is scaled by ``sentinel_weight / (k - 1)``, so the Sentinel
    contribution is averaged over the views before the weighted sum with SPOT.
    """

    def __init__(self, args):
        super().__init__([_classifier(args.hidden_dim, args.dataset.num_classes) for _ in range(2)], args)
        self.k = args.k
        self.sentinel_weight = args.sentinel_weight

    def forward(self, x):
        spot_logits = self.models[0](x[0])
        sentinel_logits = [self.models[1](view) / (self.k - 1) * self.sentinel_weight for view in x[1 : self.k]]
        bottom_outputs = [spot_logits, *sentinel_logits]
        return bottom_outputs, torch.stack(bottom_outputs).sum(dim=0)


class SPOTandSentinelMeanEmbeddingModel(CompleteModel):
    """Two-party fusion: SPOT embedding plus the mean Sentinel embedding.

    The Sentinel party applies one shared encoder to its revisits and averages
    the resulting embeddings before sending a single vector to the coordinator.
    This keeps the coordinator input at ``2 * hidden_dim`` instead of
    ``k * hidden_dim``, which matters when the number of training POIs is small.
    """

    def __init__(self, args):
        spot_encoder, sentinel_encoder = _encoder(args.hidden_dim), _encoder(args.hidden_dim)
        head = nn.Linear(2 * args.hidden_dim, args.dataset.num_classes)
        super().__init__([spot_encoder, sentinel_encoder, head], args)

    def forward(self, x):
        sentinel_embedding = torch.stack([self.models[1](view) for view in x[1:]]).mean(dim=0)
        bottom_outputs = [self.models[0](x[0]), sentinel_embedding]
        return bottom_outputs, self.models[2](torch.cat(bottom_outputs, dim=1))


class SPOTandSentinelSharedConcatModel(CompleteModel):
    """Separate SPOT encoder, one shared encoder for the Sentinel revisits.

    Each Sentinel view produces a hidden vector with the same encoder, and the
    coordinator concatenates the SPOT vector with all Sentinel vectors. This is
    the shared-weight variant described in the experiment notes: one Sentinel
    model, one SPOT model, then a linear head over the concatenation.
    """

    def __init__(self, args):
        spot_encoder, sentinel_encoder = _encoder(args.hidden_dim), _encoder(args.hidden_dim)
        head = nn.Linear(args.hidden_dim * args.k, args.dataset.num_classes)
        super().__init__([spot_encoder, sentinel_encoder, head], args)

    def forward(self, x):
        bottom_outputs = [self.models[0](x[0])] + [self.models[1](view) for view in x[1:]]
        return bottom_outputs, self.models[2](torch.cat(bottom_outputs, dim=1))


class SentinelSplitNN(CompleteModel):
    """Feature-level SplitNN: one trainable encoder per Sentinel view.

    Each party maps its 1536-d feature to ``hidden_dim``; the coordinator
    concatenates the party outputs and trains a linear head. This matches the
    one-shot concatenation model's capacity but trains the local encoders
    end-to-end instead of using identity layers.
    """

    def __init__(self, args):
        local_models = [_encoder(args.hidden_dim) for _ in range(args.k)]
        global_model = nn.Linear(args.hidden_dim * args.k, args.dataset.num_classes)
        super().__init__(local_models + [global_model], args)


class VertibenchReproduction(CompleteModel):
    """ResNet-18 per party on raw VertiBench patches, then an MLP over the concatenation."""

    def __init__(self, args, kernel_size=9, channels=None):
        channels = channels or args.get("channels", 13)
        local_models = []
        cut_dim = 0
        for _ in range(args.k):
            resnet = resnet18(weights=None)
            cut_dim += resnet.fc.in_features
            resnet.fc = nn.Identity()
            resnet.conv1 = nn.Conv2d(channels, 64, kernel_size, stride=2, padding=3, bias=False)
            local_models.append(resnet)
        global_model = nn.Sequential(
            nn.Linear(cut_dim, args.hidden_dim), nn.ReLU(), nn.Linear(args.hidden_dim, args.dataset.num_classes)
        )
        super().__init__(local_models + [global_model], args)
