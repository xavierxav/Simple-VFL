"""
MainTaskVFL: training and evaluation of a vertical federated learning model across several parties.

Loads the datasets, builds the model named in the configuration, trains it with optional early stopping (best
checkpoint on the validation loss) and learning-rate schedule, then tests it. Losses, accuracies and AUCs go to the
logger and to TensorBoard, per-class losses and accuracies to the debug log.
"""

import logging
from collections import defaultdict
from typing import Any

import torch
import torch.nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.classification import MulticlassAUROC

from .dataset.load_dataset import load_datasets
from .models import complete_model as model_zoo
from .utils.basic_functions import seed_worker
from .utils.early_stopping import EarlyStopping

# Use the same logger as in the main file
logger = logging.getLogger(__name__)


class RunningMetrics:
    """Loss and accuracy accumulated over batches, over all samples and per class."""

    def __init__(self):
        self.loss, self.correct, self.total = 0.0, 0, 0
        self.per_class = defaultdict(lambda: {"loss": 0, "correct": 0, "total": 0})

    def update(self, criterion, pred: torch.Tensor, label: torch.Tensor, loss: float):
        """``loss``: value of the criterion on the batch."""
        correct = pred.max(1).indices.eq(label)
        self.loss += loss * len(label)
        self.correct += correct.sum().item()
        self.total += len(label)
        for class_idx in label.unique().tolist():
            mask = label == class_idx
            count = mask.sum().item()
            metrics = self.per_class[class_idx]
            metrics["loss"] += criterion(pred[mask], label[mask]).item() * count
            metrics["correct"] += correct[mask].sum().item()
            metrics["total"] += count

    def mean(self) -> tuple[float, float]:
        return self.loss / self.total, self.correct / self.total

    def log_per_class(self, split: str):
        for class_idx, metrics in self.per_class.items():
            logger.debug(
                f"class_{class_idx} {split}_loss: {metrics['loss'] / metrics['total']:.4f}, "
                f"{split}_accuracy: {metrics['correct'] / metrics['total']:.4f}"
            )


class MainTaskVFL:
    def __init__(self, args: Any):
        self.args = args
        self.device = args.runtime.device
        self.epochs = args.epochs
        self.num_classes = args.dataset.num_classes
        self.num_total_comms = 0
        self.criterion = self._initialize_criterion(args)

        self.train_dataset, self.val_dataset, self.test_dataset = load_datasets(args)
        self.train_loader = self._loader(self.train_dataset, shuffle=True)
        self.val_loader = self._loader(self.val_dataset)
        self.test_loader = self._loader(self.test_dataset)

        # The model class is selected from `model` in the config.
        self.complete_model = getattr(model_zoo, args.model)(args).to(self.device)
        self.early_stopping = None
        if args.get("early_stopping") is not None:
            self.early_stopping = EarlyStopping(args.early_stopping)

    def _initialize_criterion(self, args: Any) -> torch.nn.Module:
        """Cross-entropy with the optional label smoothing and class weights (normalised to sum to 1) of the config."""
        weights = None
        if args.get("class_weight"):
            weights = torch.tensor(args.class_weight, dtype=torch.float32, device=self.device)
            weights = weights / weights.sum()
        return torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=args.get("label_smoothing") or 0.0)

    def _loader(self, dataset, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            num_workers=self.args.runtime.num_workers,
            shuffle=shuffle,
            worker_init_fn=seed_worker,
        )

    def _predict(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits and labels of a batch ``(views of the parties, labels)``."""
        parties_data, label = batch
        _, pred = self.complete_model([data.to(self.device) for data in parties_data])
        return pred, label.to(self.device)

    def train_epoch(self) -> RunningMetrics:
        """One pass over the training set: forward pass, joint update of the local and global models."""
        metrics = RunningMetrics()
        self.complete_model.train()
        for batch in self.train_loader:
            pred, label = self._predict(batch)
            loss = self.criterion(pred, label)
            self.complete_model.zero_grad()
            loss.backward()
            self.complete_model.optimizer.step()
            metrics.update(self.criterion, pred.detach(), label, loss.item())
            self.num_total_comms += 1
        return metrics

    def train(self):
        """
        Main training loop over all epochs, then evaluation on the test set.
        Tracks and logs training and validation performance (loss, accuracy, AUC, and per-class metrics).
        Performs early stopping and model saving/loading based on the configuration.
        """
        writer = SummaryWriter()  # for tensorboard
        for epoch in range(self.epochs):
            train_metrics = self.train_epoch()
            train_loss, train_acc = train_metrics.mean()
            val_loss, val_acc, val_auc = self.evaluate("val")
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            self._write_scalars(writer, "val", (val_loss, val_acc, val_auc), epoch)
            train_metrics.log_per_class("train")
            logger.info(
                f"Epoch {epoch + 1}, {(epoch + 1) / self.epochs * 100:.2f}% \t "
                f"train_loss:{train_loss:.4f} train_acc:{train_acc:.4f} "
                f"val_loss:{val_loss:.4f} val_acc:{val_acc:.4f} val_auc:{val_auc:.4f}"
            )

            if self.early_stopping is not None:
                self.early_stopping(val_loss, self.complete_model)
                if self.early_stopping.early_stop:
                    logger.info("Early stopping")
                    break
            self.complete_model.scheduler_step(val_loss)

        if self.args.runtime.save_model:
            self.complete_model.save_model("trained.pt")

        # Restore the best model saved by early stopping before testing
        if self.early_stopping is not None:
            self.complete_model.load_model("best_model.pt")

        test_loss, test_acc, test_auc = self.evaluate("test")
        logger.info(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}, Test AUC: {test_auc:.4f}")
        self._write_scalars(writer, "test", (test_loss, test_acc, test_auc), self.epochs)
        writer.close()

    @staticmethod
    def _write_scalars(writer: SummaryWriter, split: str, scores: tuple[float, float, float], step: int):
        for name, score in zip(("Loss", "Accuracy", "AUC"), scores, strict=True):
            writer.add_scalar(f"{name}/{split}", score, step)

    @torch.no_grad()
    def evaluate(self, split: str = "test") -> tuple[float, float, float]:
        """Loss, accuracy and macro AUC on the validation ("val") or test set; per-class metrics go to the debug log."""
        self.complete_model.eval()
        metrics = RunningMetrics()
        preds, labels = [], []
        for batch in self.val_loader if split == "val" else self.test_loader:
            pred, label = self._predict(batch)
            metrics.update(self.criterion, pred, label, self.criterion(pred, label).item())
            preds.append(pred)
            labels.append(label)
        metrics.log_per_class(split)
        auroc = MulticlassAUROC(num_classes=self.num_classes).to(self.device)
        return *metrics.mean(), auroc(torch.cat(preds), torch.cat(labels)).item()
