"""Time-aware GRU autoencoder for raw synthetic quasar microlensing light curves.

Input NPZ:
    X          (n_curves, max_samples), raw magnitudes; NaN padding is allowed
    y          (n_curves,), physical labels (e.g. R_half in R_E)
    time       optional 1D shared or 2D per-curve times; NaN padding allowed
    time_unit  optional string, e.g. 'days' or 'normalized'

The autoencoder is trained without using y. The labels are saved alongside
latent vectors for later downstream tests of how much physical information z
retains.

Dependencies: numpy, matplotlib, torch
Install PyTorch if needed: pip install torch
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


@dataclass
class AutoencoderConfig:
    input_file: str = "light_curve_output/test50000_parallel_LC.npz"
    # Separate output directory so this experiment does not overwrite
    # results from the original 64-hidden / 1-layer / 8-latent baseline.
    output_dir: str = "rnn_autoencoder_64h_2layers_latent9"
    latent_dim: int = 9
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.15
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    random_seed: int = 42
    batch_size: int = 64
    epochs: int = 200
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-5
    gradient_clip: float = 1.0
    patience: int = 20
    min_delta: float = 1.0e-6
    num_reconstruction_plots: int = 6

    # CPU parallelism. Set num_cpu_threads to the number of CPU cores
    # allocated to this job (e.g. 4, 6, or 10).
    num_cpu_threads: int = 10
    num_interop_threads: int = 1


def configure_cpu_parallelism(config: AutoencoderConfig) -> None:
    """Configure PyTorch CPU thread pools before model execution.

    num_cpu_threads controls intra-op parallelism (parallel work inside
    tensor operations and supported CPU kernels). num_interop_threads
    controls parallelism between independent PyTorch operations.
    """
    if config.num_cpu_threads < 1:
        raise ValueError("num_cpu_threads must be >= 1.")
    if config.num_interop_threads < 1:
        raise ValueError("num_interop_threads must be >= 1.")

    # Do this at the start of main(), before creating tensors/models or
    # starting training. It configures the CPU backend used by PyTorch.
    torch.set_num_threads(config.num_cpu_threads)

    try:
        torch.set_num_interop_threads(config.num_interop_threads)
    except RuntimeError as exc:
        # PyTorch only allows changing inter-op threads before inter-op
        # work has started. This can occur when main() is rerun in a
        # notebook; the existing setting remains in effect.
        warnings.warn(
            "Could not change PyTorch inter-op thread count; keeping the "
            f"existing setting. Details: {exc}",
            RuntimeWarning,
        )

    print("CPU thread configuration")
    print(f"  Intra-op threads: {torch.get_num_threads()}")
    print(f"  Inter-op threads: {torch.get_num_interop_threads()}")


def load_raw_lightcurve_dataset(filename: str | Path) -> dict:
    """Load raw light curves and labels from an NPZ file."""
    filename = Path(filename)
    if not filename.exists():
        raise FileNotFoundError(f"Dataset not found: {filename}")
    with np.load(filename, allow_pickle=False) as data:
        if "X" not in data or "Y" not in data:
            raise KeyError("Input NPZ must contain both 'X' and 'Y'.")
        X = np.asarray(data["X"], dtype=np.float64)
        Y = np.asarray(data["Y"], dtype=np.float64).reshape(-1)
        time = np.asarray(data["time"], dtype=np.float64) if "time" in data else None
        time_unit = str(np.asarray(data["time_unit"]).item()) if "time_unit" in data else "normalized"
    if X.ndim != 2:
        raise ValueError("'X' must have shape (n_curves, n_samples).")
    if len(Y) != X.shape[0] or not np.all(np.isfinite(Y)):
        raise ValueError("'Y' must contain one finite label per light curve.")
    if time is None:
        warnings.warn(
            "No 'time' key found. Using normalized time [0, 1]. "
            "Save the physical timestamps in the NPZ for time-aware training.",
            UserWarning,
        )
    return {"X": X, "Y": Y, "time": time, "time_unit": time_unit}


def prepare_sequences(raw_data: dict) -> dict:
    """Remove padding, sort by time, and retain variable-length sequences."""
    X = np.asarray(raw_data["X"], dtype=np.float64)
    Y = np.asarray(raw_data["Y"], dtype=np.float64)
    raw_time = raw_data.get("time")
    time_unit = raw_data.get("time_unit", "normalized")
    n_curves, n_columns = X.shape

    if raw_time is None:
        shared = np.linspace(0.0, 1.0, n_columns, dtype=np.float64)
        time_matrix = np.broadcast_to(shared, X.shape)
    else:
        raw_time = np.asarray(raw_time, dtype=np.float64)
        if raw_time.ndim == 1:
            if len(raw_time) != n_columns:
                raise ValueError("1D 'time' length must match X.shape[1].")
            time_matrix = np.broadcast_to(raw_time, X.shape)
        elif raw_time.ndim == 2:
            if raw_time.shape != X.shape:
                raise ValueError("2D 'time' must have the same shape as X.")
            time_matrix = raw_time
        else:
            raise ValueError("'time' must be 1D or 2D.")

    curves, times, labels, original_indices = [], [], [], []
    for i in range(n_curves):
        valid = np.isfinite(X[i]) & np.isfinite(time_matrix[i])
        m_i, t_i = X[i, valid], time_matrix[i, valid]
        if len(m_i) < 2:
            warnings.warn(f"Skipping curve {i}: fewer than two valid points.")
            continue
        order = np.argsort(t_i)
        m_i, t_i = m_i[order], t_i[order]
        if np.any(np.diff(t_i) <= 0):
            raise ValueError(f"Curve {i} has duplicate or non-increasing timestamps.")
        curves.append(m_i.astype(np.float32))
        times.append(t_i.astype(np.float64))
        labels.append(float(Y[i]))
        original_indices.append(i)

    if len(curves) < 10:
        raise ValueError("Fewer than 10 usable curves remain after cleaning.")
    lengths = np.asarray([len(c) for c in curves], dtype=np.int64)
    print("\nLoaded sequences")
    print(f"Curves: {len(curves)} | min/median/max length: "
          f"{lengths.min()}/{np.median(lengths):.1f}/{lengths.max()} | time unit: {time_unit}")
    return {
        "curves": curves,
        "times": times,
        "Y": np.asarray(labels, dtype=np.float32),
        "lengths": lengths,
        "original_indices": np.asarray(original_indices, dtype=np.int64),
        "time_unit": time_unit,
    }


def stratified_curve_split(labels: np.ndarray, train_fraction: float = 0.70,
                           validation_fraction: float = 0.15,
                           seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split by curve, stratifying repeated discrete source-size labels when possible."""
    if train_fraction <= 0 or validation_fraction <= 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("Invalid train/validation fractions.")
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    unique, counts = np.unique(labels, return_counts=True)
    if len(unique) > 1 and np.min(counts) >= 3:
        train_idx, val_idx, test_idx = [], [], []
        for label in unique:
            group = np.flatnonzero(labels == label)
            rng.shuffle(group)
            n = len(group)
            n_train = max(1, int(round(train_fraction * n)))
            n_val = max(1, int(round(validation_fraction * n)))
            if n_train + n_val >= n:
                n_train, n_val = max(1, n - 2), 1
            train_idx.extend(group[:n_train])
            val_idx.extend(group[n_train:n_train + n_val])
            test_idx.extend(group[n_train + n_val:])
        train_idx = np.asarray(train_idx, dtype=np.int64)
        val_idx = np.asarray(val_idx, dtype=np.int64)
        test_idx = np.asarray(test_idx, dtype=np.int64)
    else:
        warnings.warn("Labels cannot be stratified; using a random curve-level split.")
        indices = rng.permutation(len(labels))
        n_train = int(round(train_fraction * len(indices)))
        n_val = int(round(validation_fraction * len(indices)))
        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise ValueError("A data split is empty; increase the dataset size.")
    for idx in (train_idx, val_idx, test_idx):
        rng.shuffle(idx)
    return train_idx, val_idx, test_idx


def prepare_model_arrays(sequences: dict, train_indices: np.ndarray) -> dict:
    """Fit scaling on training curves only; pad sequences and make model inputs."""
    curves, times = sequences["curves"], sequences["times"]
    lengths = sequences["lengths"]
    n_curves, max_len = len(curves), int(lengths.max())

    train_values = np.concatenate([curves[i] for i in train_indices])
    mag_mean = float(np.mean(train_values))
    mag_std = float(np.std(train_values))
    if not np.isfinite(mag_std) or mag_std < 1e-12:
        mag_std = 1.0

    durations = np.asarray([times[i][-1] - times[i][0] for i in train_indices])
    durations = durations[durations > 0]
    if not len(durations):
        raise ValueError("No positive time baselines in training data.")
    time_scale = float(np.median(durations))

    target = np.zeros((n_curves, max_len), dtype=np.float32)
    time_scaled = np.zeros((n_curves, max_len), dtype=np.float32)
    mask = np.zeros((n_curves, max_len), dtype=bool)
    raw_mag = np.full((n_curves, max_len), np.nan, dtype=np.float32)
    raw_time = np.full((n_curves, max_len), np.nan, dtype=np.float64)

    for i, (m_i, t_i) in enumerate(zip(curves, times)):
        n = len(m_i)
        target[i, :n] = (m_i - mag_mean) / mag_std
        time_scaled[i, :n] = (t_i - t_i[0]) / time_scale
        mask[i, :n] = True
        raw_mag[i, :n] = m_i
        raw_time[i, :n] = t_i

    # Encoder sees magnitude AND timestamp. Decoder receives z and timestamp.
    encoder_input = np.stack([target, time_scaled], axis=-1).astype(np.float32)
    return {
        "encoder_input": encoder_input,
        "target": target,
        "time_scaled": time_scaled,
        "mask": mask,
        "lengths": lengths,
        "raw_magnitude": raw_mag,
        "raw_time": raw_time,
        "mag_mean": mag_mean,
        "mag_std": mag_std,
        "time_scale": time_scale,
    }


class GRUAutoencoder(nn.Module):
    """Time-aware GRU encoder-decoder with a fixed-size latent bottleneck."""
    def __init__(self, input_dim: int = 2, hidden_dim: int = 128,
                 latent_dim: int = 9, num_layers: int = 2,
                 dropout: float = 0.15) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")
        gru_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.GRU(input_dim, hidden_dim, num_layers=num_layers,
                              batch_first=True, dropout=gru_dropout)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.GRU(latent_dim + 1, hidden_dim, num_layers=num_layers,
                              batch_first=True, dropout=gru_dropout)
        self.output_layer = nn.Linear(hidden_dim, 1)

    def encode(self, encoder_input: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(encoder_input, lengths.detach().cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, hidden = self.encoder(packed)
        return self.to_latent(hidden[-1])

    def decode(self, latent: torch.Tensor, time_scaled: torch.Tensor,
               lengths: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = time_scaled.shape
        z_repeated = latent.unsqueeze(1).expand(-1, seq_len, -1)
        decoder_input = torch.cat([z_repeated, time_scaled.unsqueeze(-1)], dim=-1)
        packed = pack_padded_sequence(decoder_input, lengths.detach().cpu(),
                                      batch_first=True, enforce_sorted=False)
        decoded_packed, _ = self.decoder(packed)
        decoded, _ = pad_packed_sequence(decoded_packed, batch_first=True,
                                         total_length=seq_len)
        return self.output_layer(decoded).squeeze(-1)

    def forward(self, encoder_input: torch.Tensor,
                lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        time_scaled = encoder_input[:, :, 1]
        latent = self.encode(encoder_input, lengths)
        reconstruction = self.decode(latent, time_scaled, lengths)
        return reconstruction, latent


def masked_curve_mse(reconstruction: torch.Tensor, target: torch.Tensor,
                     mask: torch.Tensor) -> torch.Tensor:
    """Compute valid-point MSE per curve, then average equally over curves."""
    squared_error = (reconstruction - target) ** 2
    mask_float = mask.to(dtype=squared_error.dtype)
    per_curve = (squared_error * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp_min(1.0)
    return per_curve.mean()


def make_loader(arrays: dict, indices: np.ndarray, batch_size: int,
                shuffle: bool) -> DataLoader:
    tensors = TensorDataset(
        torch.from_numpy(arrays["encoder_input"][indices]).float(),
        torch.from_numpy(arrays["target"][indices]).float(),
        torch.from_numpy(arrays["lengths"][indices]).long(),
        torch.from_numpy(arrays["mask"][indices]).bool(),
    )
    return DataLoader(tensors, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def run_epoch(model: nn.Module, loader: DataLoader, device: torch.device,
              optimizer: torch.optim.Optimizer | None = None,
              gradient_clip: float = 1.0) -> float:
    """Run one training or evaluation epoch.

    The returned loss is weighted by the number of curves in each batch,
    so a smaller final batch does not receive the same weight as a full batch.
    """
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_curves = 0

    for encoder_input, target, lengths, mask in loader:
        encoder_input = encoder_input.to(device)
        target = target.to(device)
        mask = mask.to(device)
        lengths = lengths.cpu()

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            reconstruction, _ = model(encoder_input, lengths)
            loss = masked_curve_mse(reconstruction, target, mask)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()

        batch_curves = encoder_input.shape[0]
        total_loss += float(loss.detach().cpu()) * batch_curves
        total_curves += batch_curves

    return total_loss / total_curves if total_curves else float("nan")


def train_autoencoder(model: GRUAutoencoder, train_loader: DataLoader,
                      validation_loader: DataLoader, config: AutoencoderConfig,
                      device: torch.device, checkpoint_path: Path) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=6
    )
    history = {"train_loss": [], "validation_loss": []}
    best_val = np.inf
    best_epoch = 0
    no_improvement = 0
    best_state = None

    for epoch in range(1, config.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer,
                               config.gradient_clip)
        val_loss = run_epoch(model, validation_loader, device)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:03d}/{config.epochs} | train={train_loss:.6f} "
              f"| val={val_loss:.6f} | lr={lr:.2e}")

        if val_loss < best_val - config.min_delta:
            best_val = val_loss
            best_epoch = epoch
            no_improvement = 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            torch.save({
                "model_state_dict": best_state,
                "latent_dim": config.latent_dim,
                "hidden_dim": config.hidden_dim,
                "num_layers": config.num_layers,
                "dropout": config.dropout,
            }, checkpoint_path)
        else:
            no_improvement += 1

        if no_improvement >= config.patience:
            print(f"Early stopping at epoch {epoch}; best epoch: {best_epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best validation loss: {best_val:.6f} (epoch {best_epoch})")
    return history


def encode_all_curves(model: GRUAutoencoder, arrays: dict, device: torch.device,
                      batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Return latent vectors and normalized reconstructions for all curves."""
    model.eval()
    data = TensorDataset(
        torch.from_numpy(arrays["encoder_input"]).float(),
        torch.from_numpy(arrays["lengths"]).long(),
    )
    loader = DataLoader(data, batch_size=batch_size, shuffle=False)
    all_z, all_recon = [], []
    with torch.no_grad():
        for encoder_input, lengths in loader:
            encoder_input = encoder_input.to(device)
            reconstruction, latent = model(encoder_input, lengths.cpu())
            all_z.append(latent.cpu().numpy())
            all_recon.append(reconstruction.cpu().numpy())
    return np.concatenate(all_z), np.concatenate(all_recon)


def plot_training_history(history: dict, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["train_loss"], label="Training loss")
    ax.plot(history["validation_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked MSE (standardized magnitudes)")
    ax.set_title("GRU autoencoder training history")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_history.png", dpi=160)
    plt.show()
    plt.close(fig)


def plot_reconstructions(sequences: dict, arrays: dict,
                         reconstruction_norm: np.ndarray,
                         test_indices: np.ndarray, output_dir: Path,
                         n_examples: int = 6, seed: int = 123) -> None:
    rng = np.random.default_rng(seed)
    n_examples = min(n_examples, len(test_indices))
    selected = rng.choice(test_indices, size=n_examples, replace=False)
    ncols = 2
    nrows = int(np.ceil(n_examples / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.8 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax, idx in zip(axes, selected):
        t = sequences["times"][idx]
        original = sequences["curves"][idx]
        n = len(original)
        reconstructed = reconstruction_norm[idx, :n] * arrays["mag_std"] + arrays["mag_mean"]
        ax.plot(t, original, marker="o", markersize=2.5, linewidth=1.0, label="Original")
        ax.plot(t, reconstructed, marker=".", markersize=2.5, linewidth=1.0,
                label="Reconstruction")
        ax.set_title(f"Curve {idx} | R_half={sequences['Y'][idx]:.4g}")
        ax.set_xlabel(f"Time [{sequences['time_unit']}]")
        ax.set_ylabel(r"$\Delta m$ [mag]")
        ax.grid(alpha=0.2)
        ax.legend()
    for ax in axes[n_examples:]:
        ax.set_visible(False)
    fig.suptitle("GRU autoencoder: original vs reconstructed light curves")
    fig.tight_layout()
    fig.savefig(output_dir / "reconstruction_examples.png", dpi=160)
    plt.show()
    plt.close(fig)

    
def plot_latent_pca(latent: np.ndarray, labels: np.ndarray,
                    output_dir: Path) -> None:
    """Plot a two-component PCA projection of the learned latent vectors."""
    if latent.shape[1] < 2:
        warnings.warn("Latent dimension < 2; skipping PCA plot.")
        return
    centered = latent - np.mean(latent, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ vt[:2].T
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(projected[:, 0], projected[:, 1], c=labels, s=22, alpha=0.8)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"Source half-light radius [$R_E$]")
    ax.set_xlabel("Latent PCA component 1")
    ax.set_ylabel("Latent PCA component 2")
    ax.set_title("GRU autoencoder latent representation")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "latent_pca.png", dpi=160)
    plt.show()
    plt.close(fig)


def main() -> None:
    config = AutoencoderConfig()

    # Configure CPU parallelism before model/tensor operations.
    configure_cpu_parallelism(config)

    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.random_seed)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("GRU autoencoder architecture:")
    print(f"  Hidden dimension: {config.hidden_dim}")
    print(f"  GRU layers:       {config.num_layers}")
    print(f"  Dropout:          {config.dropout}")
    print(f"  Latent dimension: {config.latent_dim}")

    # Load raw curves (do not use the hand-crafted feature matrix here).
    raw_data = load_raw_lightcurve_dataset(config.input_file)
    sequences = prepare_sequences(raw_data)

    train_idx, val_idx, test_idx = stratified_curve_split(
        sequences["Y"], config.train_fraction,
        config.validation_fraction, config.random_seed
    )
    print(f"\nSplit: train={len(train_idx)}, validation={len(val_idx)}, test={len(test_idx)}")

    arrays = prepare_model_arrays(sequences, train_idx)
    print(f"Magnitude scaling: mean={arrays['mag_mean']:.6g}, std={arrays['mag_std']:.6g}")
    print(f"Time scaling:      {arrays['time_scale']:.6g} {sequences['time_unit']}")

    train_loader = make_loader(arrays, train_idx, config.batch_size, shuffle=True)
    val_loader = make_loader(arrays, val_idx, config.batch_size, shuffle=False)
    test_loader = make_loader(arrays, test_idx, config.batch_size, shuffle=False)

    model = GRUAutoencoder(
        input_dim=2,
        hidden_dim=config.hidden_dim,
        latent_dim=config.latent_dim,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)

    checkpoint_path = output_dir / "gru_autoencoder_best.pt"
    history = train_autoencoder(model, train_loader, val_loader, config,
                                device, checkpoint_path)

    test_loss = run_epoch(model, test_loader, device)
    print(f"\nHeld-out test reconstruction loss: {test_loss:.6f}")

    latent, reconstruction_norm = encode_all_curves(
        model, arrays, device, batch_size=config.batch_size
    )

    # Save latent vectors with original physical labels and provenance.
    latent_path = output_dir / "latent_representation.npz"
    np.savez_compressed(
        latent_path,
        z=latent.astype(np.float32),
        Y=sequences["Y"],
        lengths=sequences["lengths"],
        original_indices=sequences["original_indices"],
        time_unit=np.asarray(sequences["time_unit"]),
        latent_dim=np.asarray(config.latent_dim),
        test_reconstruction_loss=np.asarray(test_loss),
    )

    reconstruction_raw = reconstruction_norm * arrays["mag_std"] + arrays["mag_mean"]
    recon_path = output_dir / "reconstructed_lightcurves.npz"
    np.savez_compressed(
        recon_path,
        original=arrays["raw_magnitude"],
        reconstructed=reconstruction_raw.astype(np.float32),
        time=arrays["raw_time"],
        lengths=sequences["lengths"],
        Y=sequences["Y"],
        time_unit=np.asarray(sequences["time_unit"]),
    )

    np.savez_compressed(
        output_dir / "training_metadata.npz",
        train_indices=train_idx,
        validation_indices=val_idx,
        test_indices=test_idx,
        magnitude_mean=np.asarray(arrays["mag_mean"]),
        magnitude_std=np.asarray(arrays["mag_std"]),
        time_scale=np.asarray(arrays["time_scale"]),
        latent_dim=np.asarray(config.latent_dim),
        num_cpu_threads=np.asarray(torch.get_num_threads()),
        num_interop_threads=np.asarray(torch.get_num_interop_threads()),
    )

    plot_training_history(history, output_dir)
    plot_reconstructions(sequences, arrays, reconstruction_norm, test_idx,
                         output_dir, config.num_reconstruction_plots,
                         config.random_seed)
    plot_latent_pca(latent, sequences["Y"], output_dir)

    print("\nFinished.")
    print(f"Best model:      {checkpoint_path}")
    print(f"Latent vectors:  {latent_path}")
    print(f"Reconstructions: {recon_path}")
    print(f"Latent matrix shape: {latent.shape}")


if __name__ == "__main__":
    main()
