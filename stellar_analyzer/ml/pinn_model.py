"""Physics-informed sequence model and reproducible training loop."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random

import numpy as np

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, Subset
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    DataLoader = None
    Dataset = object
    Subset = None


DELTA_NAMES = ("delta_n_conv", "delta_n_deg", "delta_n_mu", "delta_n_nuc", "delta_n_rad")


def transform_delta_n(values):
    """Compress wide dynamic ranges while preserving sign and zero."""

    if torch is not None and isinstance(values, torch.Tensor):
        return torch.sign(values) * torch.log1p(torch.abs(values))
    values = np.asarray(values)
    return np.sign(values) * np.log1p(np.abs(values))


def inverse_transform_delta_n(values):
    """Restore signed-log deviation targets to their physical values."""

    if torch is not None and isinstance(values, torch.Tensor):
        return torch.sign(values) * torch.expm1(torch.abs(values))
    values = np.asarray(values)
    return np.sign(values) * np.expm1(np.abs(values))


def _require_torch() -> None:
    if torch is None or nn is None:
        raise ImportError("PyTorch is required; install the training dependencies first")


def build_input_features(mass, teff, metallicity, age, radius_fraction):
    """Build the 15 dimensionless features used by the PINN."""

    values = [
        np.asarray(mass, dtype=float),
        np.asarray(teff, dtype=float) / 10000.0,
        np.asarray(metallicity, dtype=float),
        np.asarray(age, dtype=float) / 10.0,
        np.asarray(radius_fraction, dtype=float),
    ]
    m, t, z, a, r = values
    smooth_root = (np.sqrt(r + 0.01) - 0.1) / (np.sqrt(1.01) - 0.1)
    return np.stack(
        values
        + [r**2, smooth_root, np.sin(np.pi * r), np.cos(np.pi * r),
           np.sin(2.0 * np.pi * r), np.cos(2.0 * np.pi * r), np.log1p(np.clip(m, 0.0, None)),
           t**4, z * r, a * r],
        axis=-1,
    )


def build_differentiable_features(stored_features):
    """Reconnect engineered radial columns to a differentiable radius tensor."""

    m, t, z, a = (stored_features[..., index].detach() for index in range(4))
    radius = stored_features[..., 4].detach().requires_grad_(True)
    smooth_root = (torch.sqrt(radius + 0.01) - 0.1) / (np.sqrt(1.01) - 0.1)
    features = torch.stack(
        [m, t, z, a, radius, radius**2, smooth_root,
         torch.sin(torch.pi * radius), torch.cos(torch.pi * radius),
         torch.sin(2.0 * torch.pi * radius), torch.cos(2.0 * torch.pi * radius),
         torch.log1p(torch.clamp(m, min=0.0)), t**4, z * radius, a * radius],
        dim=-1,
    )
    return features, radius


class RadialAttention(nn.Module if nn is not None else object):
    """Additive (Bahdanau-style) multi-head attention over the radial axis.

    Each head keeps its own ``tanh`` scoring MLP and produces one scalar
    score per radial point, exactly as the original single-head module did.
    With ``num_heads=1`` this reduces to the original module bit-for-bit:
    same score network shape, same value projection, same residual sum.
    Extra heads are independent score/value pairs whose per-head contexts
    are summed into the residual, so the trunk's output width, and the
    model's output shape, are unchanged by ``num_heads``.
    """

    def __init__(self, width: int, num_heads: int = 1):
        _require_torch()
        super().__init__()
        if num_heads < 1:
            raise ValueError("num_heads must be at least 1")
        self.num_heads = num_heads
        self.scores = nn.ModuleList(
            [nn.Sequential(nn.Linear(width, width // 2), nn.Tanh(), nn.Linear(width // 2, 1))
             for _ in range(num_heads)]
        )
        self.values = nn.ModuleList([nn.Linear(width, width) for _ in range(num_heads)])

    def forward(self, x):
        context = 0.0
        for score, value in zip(self.scores, self.values):
            weights = torch.softmax(score(x), dim=1)
            context = context + torch.sum(weights * value(x), dim=1, keepdim=True)
        return x + context


class StellarPINN(nn.Module if nn is not None else object):
    """Radial sequence PINN with global deviation and profile heads."""

    def __init__(self, input_dim: int = 15, width: int = 128, depth: int = 5, num_heads: int = 1):
        _require_torch()
        super().__init__()
        self.architecture = {"input_dim": input_dim, "width": width, "depth": depth, "num_heads": num_heads}
        layers = []
        current = input_dim
        for _ in range(depth):
            layers.extend([nn.Linear(current, width), nn.Tanh()])
            current = width
        self.trunk = nn.Sequential(*layers)
        self.attention = RadialAttention(width, num_heads=num_heads)
        self.delta_head = nn.Sequential(nn.Linear(width, width // 2), nn.Tanh(), nn.Linear(width // 2, 5))
        self.profile_head = nn.Sequential(nn.Linear(width, width // 2), nn.Tanh(), nn.Linear(width // 2, 3))

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError("PINN input must have shape [batch, radial_points, features]")
        hidden = self.trunk(x)
        attended = self.attention(hidden)
        return {"delta_n": self.delta_head(attended.mean(dim=1)), "profiles": self.profile_head(hidden)}


class NpzStellarDataset(Dataset):
    """In-memory, non-pickled dataset produced by ``prepare-pinn``."""

    def __init__(self, path: str | Path):
        _require_torch()
        with np.load(path, allow_pickle=False) as data:
            self.features = torch.from_numpy(data["features"].astype(np.float32))
            self.profiles = torch.from_numpy(data["profiles"].astype(np.float32))
            self.delta_n = torch.from_numpy(data["delta_n"].astype(np.float32))
            self.n_index = torch.from_numpy(data["n_index"].astype(np.float32))

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return {"features": self.features[index], "profiles": self.profiles[index],
                "delta_n": self.delta_n[index], "n_index": self.n_index[index]}


class Hdf5StellarDataset(Dataset):
    """Lazy dataset for grids too large to fit in memory."""

    def __init__(self, path: str | Path):
        _require_torch()
        import h5py
        self.path = str(Path(path))
        self._handle = None
        with h5py.File(self.path, "r") as handle:
            self.length = len(handle["features"])

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        import h5py
        if self._handle is None:
            self._handle = h5py.File(self.path, "r")
        return {key: torch.from_numpy(np.asarray(self._handle[key][index], dtype=np.float32))
                for key in ("features", "profiles", "delta_n", "n_index")}

    def __del__(self):
        handle = getattr(self, "_handle", None)
        if handle is not None:
            handle.close()


def load_training_dataset(path: str | Path):
    path = Path(path)
    if path.suffix.lower() in {".h5", ".hdf5", ".hdf"}:
        return Hdf5StellarDataset(path)
    return NpzStellarDataset(path)


def physics_residual_loss(radius, theta, n_index):
    """Lane-Emden residual using model-predicted theta and the radial feature."""

    grad = torch.autograd.grad(theta.sum(), radius, create_graph=True, retain_graph=True)[0]
    second = torch.autograd.grad(grad.sum(), radius, create_graph=True, retain_graph=True)[0]
    residual = second + 2.0 * grad / torch.clamp(radius, min=0.03) + torch.clamp(theta, min=0.0) ** n_index[:, None]
    interior = radius > 0.03
    equation_loss = torch.mean(residual[interior] ** 2)
    boundary_loss = torch.mean((theta[:, 0] - 1.0) ** 2 + grad[:, 0] ** 2 + theta[:, -1] ** 2)
    return equation_loss + boundary_loss


@dataclass
class TrainingConfig:
    epochs: int = 300
    batch_size: int = 32
    learning_rate: float = 1e-3
    lambda_physics: float = 1e-2
    patience: int = 20
    weight_decay: float = 1e-4
    num_heads: int = 1
    seed: int = 42
    device: str = "auto"
    output_path: str = "models/pinn_checkpoint.pt"


def _split_dataset(dataset, seed: int):
    if len(dataset) < 3:
        raise ValueError("Training requires at least three samples")
    indices = np.random.default_rng(seed).permutation(len(dataset)).tolist()
    val_count = max(1, round(len(indices) * 0.15))
    test_count = max(1, round(len(indices) * 0.15))
    train_count = len(indices) - val_count - test_count
    if train_count < 1:
        raise ValueError("Dataset is too small for train/validation/test splits")
    return (Subset(dataset, indices[:train_count]),
            Subset(dataset, indices[train_count:train_count + val_count]),
            Subset(dataset, indices[train_count + val_count:]))


def _supervised_loss(prediction, batch, mse):
    return mse(prediction["delta_n"], batch["delta_n"]) + mse(prediction["profiles"], batch["profiles"])


def _evaluate(model, loader, device, mse):
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            losses.append(float(_supervised_loss(model(batch["features"]), batch, mse).cpu()))
    return float(np.mean(losses))


def evaluate_loss_components(model, dataset, indices, device, lambda_physics: float,
                             batch_size: int = 64) -> dict[str, float]:
    """Data and physics parts of the loss on ``indices``, in float32 without autocast.

    ``data_loss`` = MSE(delta_n) + MSE(profiles), the same quantity as the
    ``test_loss`` returned by :func:`train_pinn`. ``physics_residual`` is the
    Lane-Emden residual of :func:`physics_residual_loss` (needs autograd through
    the radius input, so gradients are on, but no parameter is updated).
    ``total_loss`` = data_loss + lambda_physics * physics_residual, the
    training objective.
    """

    _require_torch()
    model.to(device).eval()
    indices = list(map(int, indices))
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size)
    delta_sq = profile_sq = physics_sum = 0.0
    delta_count = profile_count = samples = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        features, radius = build_differentiable_features(batch["features"])
        prediction = model(features)
        physics = physics_residual_loss(radius, prediction["profiles"][..., 0], batch["n_index"])
        size = batch["features"].shape[0]
        # Every sample has the same radial grid, so per-batch means weighted by
        # sample count give the exact mean over all samples.
        physics_sum += float(physics.detach().cpu()) * size
        samples += size
        delta_sq += float(torch.sum((prediction["delta_n"].detach() - batch["delta_n"]) ** 2).cpu())
        profile_sq += float(torch.sum((prediction["profiles"].detach() - batch["profiles"]) ** 2).cpu())
        delta_count += batch["delta_n"].numel()
        profile_count += batch["profiles"].numel()
    delta_mse, profile_mse = delta_sq / delta_count, profile_sq / profile_count
    physics_residual = physics_sum / samples
    return {"data_loss": delta_mse + profile_mse, "delta_n_mse": delta_mse, "profile_mse": profile_mse,
            "physics_residual": physics_residual,
            "total_loss": delta_mse + profile_mse + lambda_physics * physics_residual}


def train_pinn(
    dataset,
    config: TrainingConfig | None = None,
    model: StellarPINN | None = None,
    split_indices: tuple[list[int], list[int], list[int]] | None = None,
) -> dict:
    """Train, validate, test, and save a metadata-rich checkpoint.

    ``split_indices`` optionally gives explicit (train, validation, test) sample
    indices, e.g. a held-out stellar track; by default a seeded random 70/15/15
    per-snapshot split is used.
    """

    _require_torch()
    config = config or TrainingConfig()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    device = torch.device("cuda" if config.device == "auto" and torch.cuda.is_available() else
                          "cpu" if config.device == "auto" else config.device)
    model = (model or StellarPINN(num_heads=config.num_heads)).to(device)
    if split_indices is None:
        train_set, val_set, test_set = _split_dataset(dataset, config.seed)
        split_method = "random per-snapshot 70/15/15 (seeded)"
    else:
        train_idx, val_idx, test_idx = (list(map(int, part)) for part in split_indices)
        if not (train_idx and val_idx and test_idx):
            raise ValueError("Explicit splits need at least one train, validation and test sample")
        if set(train_idx) & set(test_idx) or set(val_idx) & set(test_idx):
            raise ValueError("Explicit splits must not share samples with the test set")
        train_set, val_set, test_set = Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx)
        split_method = "explicit indices"
    train_loader = DataLoader(train_set, batch_size=min(config.batch_size, len(train_set)), shuffle=True)
    val_loader = DataLoader(val_set, batch_size=len(val_set))
    test_loader = DataLoader(test_set, batch_size=len(test_set))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    mse = nn.MSELoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_loss, best_state, stale_epochs, history = float("inf"), None, 0, []

    for epoch in range(config.epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            features, radius = build_differentiable_features(batch["features"])
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                prediction = model(features)
                supervised = _supervised_loss(prediction, batch, mse)
                physics = physics_residual_loss(radius, prediction["profiles"][..., 0], batch["n_index"])
                loss = supervised + config.lambda_physics * physics
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach().cpu()))
        validation = _evaluate(model, val_loader, device, mse)
        scheduler.step()
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(train_losses)), "validation_loss": validation})
        if validation < best_loss:
            best_loss = validation
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    model.load_state_dict(best_state)
    model.to(device)
    test_loss = _evaluate(model, test_loader, device, mse)
    metrics = {"best_validation_loss": best_loss, "test_loss": test_loss, "epochs_ran": len(history),
               "split_sizes": {"train": len(train_set), "validation": len(val_set), "test": len(test_set)},
               "split_method": split_method}
    output = Path(config.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": 1, "state_dict": best_state, "architecture": model.architecture,
                "training_config": asdict(config), "metrics": metrics, "history": history}, output)
    return {**metrics, "weights": str(output), "device": str(device)}


def load_pinn_weights(path: str | Path = "models/pinn_checkpoint.pt", map_location: str = "cpu") -> StellarPINN:
    _require_torch()
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=False)
    if "state_dict" in checkpoint:
        model = StellarPINN(**checkpoint.get("architecture", {}))
        model.load_state_dict(checkpoint["state_dict"])
    else:  # Compatibility with early state-dict-only checkpoints.
        model = StellarPINN()
        model.load_state_dict(checkpoint)
    model.eval()
    return model
