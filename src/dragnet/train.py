"""Train DragNet (the heteroscedastic MLP) and save it.

Steps
-----
1. Load the error dataset and split it by time (splits.py).
2. Fit the feature scaler and the target scaler on TRAIN only.
3. Minimise the Gaussian NLL with Adam, in mini-batches.
4. After every pass over the training set, measure the NLL on the VALIDATION
   block. Keep the weights from the best pass and stop when validation has
   not improved for a while ("early stopping"). The test block is never
   touched here.
5. Save the weights (models/dragnet_<kind>.pt) and everything needed to use
   them - scalers, settings, training history - as readable JSON
   (models/dragnet_<kind>_scaler.json). <kind> is the dataset's data_kind
   ("synthetic" or "real"), so the two can never be mixed up.

Run:  python -m dragnet.train [--data path/to/errors.parquet]
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dragnet import MODELS_DIR, schema, splits
from dragnet.model import (
    TARGET_SCALERS,
    FeatureScaler,
    HeteroscedasticMLP,
    gaussian_nll,
    target_scaler_from_dict,
)
from dragnet.synthetic import OUTPUT_PATH as DEFAULT_DATA_PATH

SEED = 0
TARGET_SCALER = "drag"  # "drag" or "horizon"; model.py explains the two options
HIDDEN = 64
N_HIDDEN_LAYERS = 2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 512
MAX_EPOCHS = 80  # an "epoch" here is one pass over the training rows
PATIENCE = 10  # stop after this many passes without a better validation NLL


def load_dataset(path: Path) -> tuple[pd.DataFrame, str]:
    """Read the error dataset and return it with its data_kind label."""
    data = pd.read_parquet(path)
    missing = [name for name in schema.ALL_COLUMNS if name not in data.columns]
    assert not missing, f"dataset is missing columns: {missing}"
    kinds = data["data_kind"].unique()
    assert len(kinds) == 1, f"dataset mixes data kinds: {kinds}"
    return data, str(kinds[0])


def to_tensors(rows: pd.DataFrame, feature_scaler: FeatureScaler, target_scaler):
    """Scaled features and scaled along-track target as torch tensors."""
    features = torch.from_numpy(feature_scaler.transform(rows))
    target = rows[schema.PRIMARY_TARGET].to_numpy(float) / target_scaler.scale_km(rows)
    return features, torch.from_numpy(target.astype(np.float32))


def train_model(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    seed: int = SEED,
    max_epochs: int = MAX_EPOCHS,
    verbose: bool = True,
) -> tuple[HeteroscedasticMLP, list[dict]]:
    """The training loop. Returns the best model and the per-epoch history."""
    torch.manual_seed(seed)  # fixes the initial weights
    shuffler = torch.Generator().manual_seed(seed)  # fixes the batch order
    model = HeteroscedasticMLP(train_x.shape[1], HIDDEN, N_HIDDEN_LAYERS)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_since_best = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(train_x), generator=shuffler)
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            mean, log_var = model(train_x[batch])
            loss = gaussian_nll(mean, log_var, train_y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_nll = gaussian_nll(*model(train_x), train_y).item()
            val_nll = gaussian_nll(*model(val_x), val_y).item()
        history.append({"epoch": epoch, "train_nll": train_nll, "val_nll": val_nll})
        if verbose:
            print(f"  epoch {epoch:3d}  train NLL {train_nll:8.4f}  val NLL {val_nll:8.4f}")

        if val_nll < best_val - 1e-4:
            best_val = val_nll
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_best = 0
        else:
            epochs_since_best += 1
            if epochs_since_best >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history


def model_paths(kind: str) -> tuple[Path, Path]:
    return MODELS_DIR / f"dragnet_{kind}.pt", MODELS_DIR / f"dragnet_{kind}_scaler.json"


def save_model(model, feature_scaler, target_scaler, history, kind: str) -> None:
    weights_path, scaler_path = model_paths(kind)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_path)
    best = min(history, key=lambda entry: entry["val_nll"])
    info = {
        "data_kind": kind,
        "target": schema.PRIMARY_TARGET,
        "hidden": HIDDEN,
        "n_hidden_layers": N_HIDDEN_LAYERS,
        "seed": SEED,
        "best_epoch": best["epoch"],
        "best_val_nll": best["val_nll"],
        "feature_scaler": feature_scaler.to_dict(),
        "target_scaler": target_scaler.to_dict(),
        "history": history,
    }
    scaler_path.write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_model(kind: str):
    """Load (model, feature_scaler, target_scaler) saved by save_model."""
    weights_path, scaler_path = model_paths(kind)
    info = json.loads(scaler_path.read_text(encoding="utf-8"))
    feature_scaler = FeatureScaler.from_dict(info["feature_scaler"])
    target_scaler = target_scaler_from_dict(info["target_scaler"])
    model = HeteroscedasticMLP(len(feature_scaler.columns), info["hidden"], info["n_hidden_layers"])
    model.load_state_dict(torch.load(weights_path, weights_only=True))
    model.eval()
    return model, feature_scaler, target_scaler


def predict_km(model, feature_scaler, target_scaler, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Predicted along-track error and its 1-sigma (uncalibrated), both in km."""
    with torch.no_grad():
        mean, log_var = model(torch.from_numpy(feature_scaler.transform(rows)))
    sigma = torch.exp(0.5 * log_var)  # sigma = sqrt(variance)
    scale_km = target_scaler.scale_km(rows)  # back from scaled units to km
    return mean.numpy() * scale_km, sigma.numpy() * scale_km


def main(data_path: Path = DEFAULT_DATA_PATH) -> None:
    data, kind = load_dataset(data_path)
    parts = splits.make_splits(data)
    print(f"[{kind.upper()} DATA] training DragNet on {data_path}")
    print(splits.describe_splits(parts).to_string(index=False))

    feature_scaler = FeatureScaler().fit(parts["train"])
    target_scaler = TARGET_SCALERS[TARGET_SCALER]().fit(parts["train"])
    print(f"\nTarget scaler ({target_scaler.name}), fitted on the training block:")
    print(json.dumps(target_scaler.to_dict(), indent=2))

    train_x, train_y = to_tensors(parts["train"], feature_scaler, target_scaler)
    val_x, val_y = to_tensors(parts["val"], feature_scaler, target_scaler)
    model, history = train_model(train_x, train_y, val_x, val_y)

    save_model(model, feature_scaler, target_scaler, history, kind)
    best = min(history, key=lambda entry: entry["val_nll"])
    print(f"\nBest validation NLL {best['val_nll']:.4f} at epoch {best['epoch']} of {len(history)} run.")
    print(f"Saved {model_paths(kind)[0]} and {model_paths(kind)[1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    main(parser.parse_args().data)
