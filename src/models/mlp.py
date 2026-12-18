"""Small early-stopped PyTorch baseline with portable, CPU-backed weights."""
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common import LABELS


def network(n_features: int) -> nn.Sequential:
    """Build the fixed three-hidden-layer MLP."""
    return nn.Sequential(nn.Linear(n_features, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, len(LABELS)))


class MLP:
    """Provide fit, predict and predict_proba for the PyTorch baseline."""

    def __init__(self, parameters: dict, seed: int, weights: dict | None, threads: int):
        self.parameters = parameters
        self.seed = seed
        self.weights = weights
        self.threads = threads
        self.classes_ = np.asarray(LABELS)

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "MLP":
        """Optimize weighted or unweighted cross-entropy and restore the best validation epoch."""
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.threads)
        torch.use_deterministic_algorithms(True, warn_only=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.training_device = str(device)
        train_x = torch.as_tensor(X, dtype=torch.float32)
        train_y = torch.as_tensor(np.asarray(y), dtype=torch.long)
        val_x = torch.as_tensor(X_val, dtype=torch.float32, device=device)
        val_y = torch.as_tensor(np.asarray(y_val), dtype=torch.long, device=device)
        self.model_ = network(X.shape[1]).to(device)
        weights = None if self.weights is None else torch.tensor(
            [self.weights[label] for label in LABELS], dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.parameters["learning_rate"])
        batch_size = self.parameters["batch_size"]
        batches = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True,
                             generator=torch.Generator().manual_seed(self.seed),
                             drop_last=len(train_y) % batch_size == 1)
        self.history = []
        best_score = -1.0
        best_epoch = 0
        for epoch in range(1, self.parameters["epochs"] + 1):
            self.model_.train()
            for features, labels in batches:
                optimizer.zero_grad()
                loss = loss_fn(self.model_(features.to(device)), labels.to(device))
                loss.backward()
                optimizer.step()
            self.model_.eval()
            with torch.inference_mode():
                train_logits = self.model_(train_x.to(device))
                val_logits = self.model_(val_x)
                record = {"epoch": epoch, "train_loss": loss_fn(train_logits, train_y.to(device)).item(),
                          "validation_loss": loss_fn(val_logits, val_y).item()}
                for name, logits, labels in (("train", train_logits, y), ("validation", val_logits, y_val)):
                    record[f"{name}_macro_f1"] = float(f1_score(labels, logits.argmax(1).cpu(),
                                                               labels=LABELS, average="macro", zero_division=0))
            self.history.append(record)
            score = record["validation_macro_f1"]
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best = {name: value.detach().cpu().clone() for name, value in self.model_.state_dict().items()}
            if epoch - best_epoch >= self.parameters["patience"]:
                break
        self.model_ = self.model_.cpu()
        self.model_.load_state_dict(best)
        self.model_.eval()
        self.best_epoch = best_epoch
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return CPU softmax probabilities in class order."""
        with torch.inference_mode():
            return self.model_(torch.as_tensor(X, dtype=torch.float32)).softmax(1).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return maximum-probability class IDs."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

