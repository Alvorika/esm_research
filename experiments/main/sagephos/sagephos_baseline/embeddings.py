from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch


MODEL_SPECS = {
    "esm2_t33_650M_UR50D": {
        "loader": "esm2_t33_650M_UR50D",
        "repr_layer": 33,
        "dim": 1280,
    },
    "esm2_t6_8M_UR50D": {
        "loader": "esm2_t6_8M_UR50D",
        "repr_layer": 6,
        "dim": 320,
    },
}


def chunk_sequence(sequence: str, max_len: int = 1022) -> list[str]:
    if len(sequence) <= max_len:
        return [sequence]
    return [sequence[i : i + max_len] for i in range(0, len(sequence), max_len)]


def load_esm_model(model_name: str, device: torch.device, model_dir: Path | None = None):
    import esm

    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unsupported ESM model {model_name}. Choose from {sorted(MODEL_SPECS)}")
    if model_dir is not None:
        model_path = model_dir / f"{model_name}.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing local ESM weights: {model_path}")
        model_data = torch.load(str(model_path), map_location="cpu", weights_only=False)
        regression_path = model_dir / f"{model_name}-contact-regression.pt"
        regression_data = (
            torch.load(str(regression_path), map_location="cpu", weights_only=False)
            if regression_path.exists()
            else None
        )
        model, alphabet = esm.pretrained.load_model_and_alphabet_core(model_name, model_data, regression_data)
    else:
        loader = getattr(esm.pretrained, MODEL_SPECS[model_name]["loader"])
        model, alphabet = loader()
    model.eval().to(device)
    return model, alphabet


@torch.no_grad()
def embed_chunk_batch(
    model,
    alphabet,
    labels: list[str],
    sequences: list[str],
    repr_layer: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    converter = alphabet.get_batch_converter()
    _, _, tokens = converter(list(zip(labels, sequences)))
    tokens = tokens.to(device)
    out = model(tokens, repr_layers=[repr_layer], return_contacts=False)
    reps = out["representations"][repr_layer]
    pooled = {}
    for i, label in enumerate(labels):
        length = len(sequences[i])
        pooled[label] = reps[i, 1 : length + 1].mean(dim=0).detach().cpu().numpy().astype(np.float32)
    return pooled


def embed_sequences(
    unique_sequences_csv: Path,
    output_npz: Path,
    manifest_path: Path,
    seq_type: str,
    model_name: str = "esm2_t33_650M_UR50D",
    long_policy: str = "chunk_pool",
    batch_size: int = 8,
    max_len: int = 1022,
    limit: int | None = None,
    device_name: str | None = None,
    model_dir: Path | None = None,
) -> None:
    if long_policy not in {"chunk_pool", "truncate_first_1022"}:
        raise ValueError("long_policy must be chunk_pool or truncate_first_1022")

    df = pd.read_csv(unique_sequences_csv)
    if limit is not None:
        df = df.head(limit).copy()
    if df.empty:
        raise ValueError(f"No sequences found in {unique_sequences_csv}")

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, alphabet = load_esm_model(model_name, device, model_dir=model_dir)
    repr_layer = MODEL_SPECS[model_name]["repr_layer"]
    dim = MODEL_SPECS[model_name]["dim"]

    seq_hashes: list[str] = []
    embeddings: list[np.ndarray] = []
    lengths: list[int] = []
    chunk_counts: list[int] = []

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    pending_labels: list[str] = []
    pending_sequences: list[str] = []
    pending_meta: list[tuple[str, int, int]] = []

    def flush() -> None:
        if not pending_labels:
            return
        pooled = embed_chunk_batch(model, alphabet, pending_labels, pending_sequences, repr_layer, device)
        grouped: dict[str, list[tuple[np.ndarray, int]]] = {}
        for label, sequence, (seq_hash, orig_len, n_chunks) in zip(pending_labels, pending_sequences, pending_meta):
            grouped.setdefault(seq_hash, []).append((pooled[label], len(sequence)))
            if len(grouped[seq_hash]) == n_chunks:
                vecs = grouped.pop(seq_hash)
                weights = np.array([w for _, w in vecs], dtype=np.float32)
                mat = np.stack([v for v, _ in vecs]).astype(np.float32)
                emb = (mat * weights[:, None]).sum(axis=0) / weights.sum()
                seq_hashes.append(seq_hash)
                embeddings.append(emb.astype(np.float32))
                lengths.append(orig_len)
                chunk_counts.append(n_chunks)
        pending_labels.clear()
        pending_sequences.clear()
        pending_meta.clear()

    # Keep group state outside batch flushes for sequences with many chunks.
    grouped_vectors: dict[str, list[tuple[np.ndarray, int]]] = {}
    grouped_expected: dict[str, tuple[int, int]] = {}

    def flush_stable() -> None:
        if not pending_labels:
            return
        pooled = embed_chunk_batch(model, alphabet, pending_labels, pending_sequences, repr_layer, device)
        for label, sequence, (seq_hash, orig_len, n_chunks) in zip(pending_labels, pending_sequences, pending_meta):
            grouped_vectors.setdefault(seq_hash, []).append((pooled[label], len(sequence)))
            grouped_expected[seq_hash] = (orig_len, n_chunks)
            if len(grouped_vectors[seq_hash]) == n_chunks:
                vecs = grouped_vectors.pop(seq_hash)
                grouped_expected.pop(seq_hash, None)
                weights = np.array([w for _, w in vecs], dtype=np.float32)
                mat = np.stack([v for v, _ in vecs]).astype(np.float32)
                emb = (mat * weights[:, None]).sum(axis=0) / weights.sum()
                seq_hashes.append(seq_hash)
                embeddings.append(emb.astype(np.float32))
                lengths.append(orig_len)
                chunk_counts.append(n_chunks)
        pending_labels.clear()
        pending_sequences.clear()
        pending_meta.clear()

    total_chunks = 0
    for _, row in df.iterrows():
        seq_hash = str(row["seq_hash"])
        sequence = str(row["sequence"])
        if long_policy == "truncate_first_1022":
            chunks = [sequence[:max_len]]
        else:
            chunks = chunk_sequence(sequence, max_len=max_len)
        for j, chunk in enumerate(chunks):
            pending_labels.append(f"{seq_hash}:{j}")
            pending_sequences.append(chunk)
            pending_meta.append((seq_hash, len(sequence), len(chunks)))
            total_chunks += 1
            if len(pending_labels) >= batch_size:
                flush_stable()
    flush_stable()
    if grouped_vectors:
        raise RuntimeError(f"Unfinished chunk groups: {list(grouped_vectors)[:5]}")

    order = np.argsort(np.array(seq_hashes))
    seq_hash_arr = np.array(seq_hashes, dtype=object)[order]
    emb_arr = np.stack(embeddings).astype(np.float32)[order]
    length_arr = np.array(lengths, dtype=np.int32)[order]
    chunk_arr = np.array(chunk_counts, dtype=np.int32)[order]

    if emb_arr.shape[1] != dim:
        raise RuntimeError(f"Expected embedding dim {dim}, got {emb_arr.shape[1]}")

    np.savez_compressed(
        output_npz,
        seq_hashes=seq_hash_arr,
        embeddings=emb_arr,
        lengths=length_arr,
        chunk_counts=chunk_arr,
    )
    manifest = {
        "seq_type": seq_type,
        "input_csv": str(unique_sequences_csv),
        "output_npz": str(output_npz),
        "model_name": model_name,
        "repr_layer": repr_layer,
        "embedding_dim": dim,
        "long_policy": long_policy,
        "max_len": max_len,
        "batch_size": batch_size,
        "device": str(device),
        "model_dir": str(model_dir) if model_dir else None,
        "num_sequences": int(len(seq_hash_arr)),
        "total_chunks": int(total_chunks),
        "max_chunks_per_sequence": int(chunk_arr.max()),
        "mean_chunks_per_sequence": float(chunk_arr.mean()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_embedding_npz(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {str(k): v.astype(np.float32) for k, v in zip(data["seq_hashes"], data["embeddings"])}
