"""Fold-local tabular encoders and compact PyTorch classifiers."""
from dataclasses import dataclass
import copy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.feature_engineering import AccidentFeatures, INCLUDED
from src.losses import focal_loss
from src.study.core import Partition


class Encoder:
    def __init__(self, config, mask_aware=False):
        self.features = AccidentFeatures(config["placeholders"])
        self.mask_aware = mask_aware

    def fit(self, x):
        matrix = self.features.fit_transform(x)
        self.numerical = list(matrix.select_dtypes(include="number"))
        self.categories = {col: {key: i + 2 for i, key in enumerate(sorted(matrix[col].dropna().unique()))}
                           for col in matrix.columns if col not in self.numerical}
        self.center = matrix[self.numerical].median().fillna(0)
        self.scale = matrix[self.numerical].std().fillna(1).replace(0, 1)
        return self

    def transform(self, x):
        matrix = self.features.transform(x)
        n = ((matrix[self.numerical] - self.center) / self.scale).fillna(0).to_numpy(dtype=np.float32)
        if self.mask_aware:
            n = np.column_stack((n, x[INCLUDED].isna().to_numpy(dtype=np.float32)))
        c = np.column_stack([np.where(matrix[key].isna(), 0, matrix[key].map(vocab).fillna(1)).astype(np.int64)
                             for key, vocab in self.categories.items()])
        return torch.from_numpy(n), torch.from_numpy(c)


class Network(nn.Module):
    def __init__(self, name, numbers, categories, width):
        super().__init__()
        self.name = name
        self.enc = nn.ModuleList([nn.Embedding(size, 8) for size in categories])
        self.token_count = len(categories)
        self.transformer = name in {"ft_transformer", "tabtransformer", "saint"}
        self.ft = name in {"ft_transformer", "saint"}
        if self.transformer:
            self.project = nn.Linear(8, width)
            self.category_position = nn.Parameter(torch.zeros(1, len(categories), width))
            self.feature_attention = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(width, 4, 2 * width, .15, batch_first=True, norm_first=True),
                2, enable_nested_tensor=False)
        if self.ft:
            self.numeric_scale = nn.Parameter(torch.randn(numbers, width) * .05)
            self.numeric_shift = nn.Parameter(torch.zeros(numbers, width))
            self.cls = nn.Parameter(torch.zeros(1, 1, width))
        if name == "saint":
            self.row_attention = nn.TransformerEncoderLayer(width, 4, width * 2, .15, batch_first=True)
        if name == "tabnet":
            from pytorch_tabnet.tab_network import TabNet

            self.tabnet = TabNet(numbers + 8 * len(categories), 3, n_d=12, n_a=12, n_steps=3,
                                 virtual_batch_size=64, group_attention_matrix=torch.eye(numbers + 8 * len(categories)))
            # The upstream module keeps these tensors as plain attributes.
            for module in self.tabnet.modules():
                for key in ("group_attention_matrix", "embedding_group_matrix"):
                    tensor = getattr(module, key, None)
                    if isinstance(tensor, torch.Tensor) and key not in module._buffers:
                        delattr(module, key)
                        module.register_buffer(key, tensor)
        dim = width if self.ft else numbers + (width if self.transformer else 8) * len(categories)
        hidden = width * 2
        self.input = nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(.2))
        self.block = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(.2))
        self.output = nn.Linear(hidden, 3)
        if name == "wide_deep":
            self.wide_categories = nn.ModuleList([nn.Embedding(size, 3) for size in categories])
            self.wide_numbers = nn.Linear(numbers, 3)

    def forward(self, n, c):
        embedded = torch.stack([embedding(c[:, i]) for i, embedding in enumerate(self.enc)], dim=1)
        if self.name == "tabnet":
            logits, sparse_reward = self.tabnet(torch.cat((n, embedded.flatten(1)), dim=1))
            return logits, -1e-3 * sparse_reward
        if self.transformer:
            embedded = self.project(embedded) + self.category_position
        if self.ft:
            numeric = n.unsqueeze(-1) * self.numeric_scale + self.numeric_shift
            tokens = torch.cat((self.cls.expand(len(n), -1, -1), numeric, embedded), dim=1)
            h = self.feature_attention(tokens)[:, 0]
            if self.name == "saint":
                h = self.row_attention(h.unsqueeze(0)).squeeze(0)
        else:
            if self.transformer:
                embedded = self.feature_attention(embedded)
            h = torch.cat((n, embedded.flatten(1)), dim=1)
        h = self.input(h)
        z = self.block(h)
        result = self.output(h + z if self.name == "residual_mlp" else z)
        if self.name == "wide_deep":
            result = result + self.wide_numbers(n) + sum(layer(c[:, i]) for i, layer in enumerate(self.wide_categories))
        return result, result.new_zeros(())


@dataclass
class Neural:
    encoder: Encoder
    network: Network
    history: list
    parameter_count: int
    peak_gpu_bytes: int | None
    device: str
    batch_size: int

    def probabilities(self, x, dropout=False, seed=42):
        self.network.eval()
        if dropout:
            torch.manual_seed(seed)
            for layer in self.network.modules():
                if isinstance(layer, nn.Dropout):
                    layer.train()
        n, c = self.encoder.transform(x)
        with torch.no_grad():
            output = [self.network(n[start:start+self.batch_size], c[start:start+self.batch_size])[0].softmax(1).numpy()
                      for start in range(0, len(n), self.batch_size)]
        self.network.eval()
        probabilities = np.vstack(output).astype(float)
        return probabilities / probabilities.sum(axis=1, keepdims=True)


def fit_neural(study, part, architecture, seed, settings, gamma=0., weights_fn=None, transform_fit=None,
               mask_aware=False):
    """Reserve inner early stopping before fitting transforms, weighting or augmentation."""
    tr, va = train_test_split(np.arange(len(part.y)), stratify=part.y, test_size=.18, random_state=seed)
    real, stop = part.take(tr), part.take(va)
    encoder = Encoder(study.pre, mask_aware).fit(real.x)
    training = transform_fit(real) if transform_fit else real
    n, c = encoder.transform(training.x)
    vn, vc = encoder.transform(stop.x)
    torch.manual_seed(seed)
    torch.set_num_threads(study.threads)
    use_cuda = settings.get("device", "auto") != "cpu" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    amp = use_cuda and architecture != "tabnet"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    net = Network(architecture, n.shape[1], [len(v)+2 for v in encoder.categories.values()], settings["width"]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    epochs = 3 if study.run.smoke else settings["epochs"]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=.0001)
    batch = settings["batch_size"]
    loader = DataLoader(TensorDataset(n, c, torch.from_numpy(training.y)), batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), drop_last=len(n) % batch == 1 and architecture == "tabnet")
    alpha = None if weights_fn is None else weights_fn(real.y)
    weights = None if alpha is None else torch.tensor(alpha, dtype=torch.float32, device=device)
    vy = torch.from_numpy(stop.y).to(device)
    best_score, best_epoch, best = -1., 0, None
    history = []
    for epoch in range(epochs):
        net.train()
        accumulated = []
        for x_num, x_cat, target in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits, regularizer = net(x_num.to(device), x_cat.to(device))
                loss = focal_loss(logits, target.to(device), gamma, weights) + regularizer
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            accumulated.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():
            logits = torch.cat([net(vn[i:i+batch].to(device), vc[i:i+batch].to(device))[0]
                                for i in range(0, len(vn), batch)])
            valid = f1_score(stop.y, logits.argmax(1).cpu(), labels=[0, 1, 2], average="macro", zero_division=0)
            val_loss = float(focal_loss(logits, vy, gamma, weights))
        history.append({"epoch": epoch + 1, "training_loss": float(np.mean(accumulated)),
                        "validation_loss": val_loss, "macro_f1": float(valid), "lr": schedule.get_last_lr()[0]})
        schedule.step()
        if valid > best_score:
            best_score, best_epoch = valid, epoch
            best = copy.deepcopy(net.state_dict())
        if epoch - best_epoch >= settings["patience"]:
            break
    net.load_state_dict(best)
    return Neural(encoder, net.to("cpu").eval(), history, sum(p.numel() for p in net.parameters()),
                  int(torch.cuda.max_memory_allocated()) if use_cuda else None, str(device), batch)

