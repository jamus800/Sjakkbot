"""Minneeffektivt Replay Buffer for AlphaZero-trening (5x5 og 8x8).

Hvorfor trenger AlphaZero et Replay Buffer?
- Hvis nettverket bare trente på partiene fra *siste* iterasjon, ville det raskt
  overtilpasse seg (overfitte) til de få åpningene som skjedde akkurat da, og
  glemme taktikker det lærte tidligere.
- Ved å trekke tilfeldige minibatches fra et vindu av de siste f.eks. 80 000
  stillingene får vi stabil og jevn læring.

Minneoptimalisering:
- En rå policy-vektor har 1825 tall (4672 i 8x8), men bare ~10–25 av dem er > 0!
- Vi lagrer derfor policyen som to bittesmå lister med kun de besøkte indeksene
  og sannsynlighetene deres. Da tar 80 000 stillinger bare ~10–15 MB på disk
  (lagres til Google Drive på under 1 sekund) og fungerer likt for 5x5 og 8x8.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TrainingSample:
    """Ett treningseksempel fra ett trekk i et selvspill-parti."""

    state_tensor: np.ndarray  # Form: (C, H, W), float32
    policy: np.ndarray        # Form: (action_size,), float32 (summerer til 1.0)
    value: float              # Faktisk partiutfall z i {-1.0, 0.0, +1.0} for spilleren i trekket


class ReplayBuffer:
    """Ringbuffer som lagrer de nyeste `capacity` treningseksemplene."""

    def __init__(
        self,
        capacity: int = 80_000,
        state_shape: Tuple[int, int, int] = (20, 5, 5),
        action_size: int = 1825,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity må være > 0, fikk {capacity}")
        self.capacity = capacity
        self.state_shape = state_shape
        self.action_size = action_size

        # Brett-tensorer lagres som float16 (halverer RAM, eksakt for 0/1 brikkeplan)
        self._states = np.zeros((capacity, *state_shape), dtype=np.float16)
        self._values = np.zeros((capacity,), dtype=np.float32)
        # Sparsom policy: hver plass lagrer (indekser[int32], sannsynligheter[float32])
        self._policy_indices: List[Optional[np.ndarray]] = [None] * capacity
        self._policy_probs: List[Optional[np.ndarray]] = [None] * capacity

        self._write_pos = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, sample: TrainingSample) -> None:
        """Legger til ett treningseksempel (overskriver eldste når bufferet er fullt)."""
        idx = self._write_pos
        self._states[idx] = sample.state_tensor.astype(np.float16, copy=False)
        self._values[idx] = float(sample.value)

        nz_indices = np.flatnonzero(sample.policy > 0.0).astype(np.int32)
        nz_probs = sample.policy[nz_indices].astype(np.float32)
        prob_sum = float(nz_probs.sum())
        if prob_sum > 0.0:
            nz_probs /= prob_sum

        self._policy_indices[idx] = nz_indices
        self._policy_probs[idx] = nz_probs

        self._write_pos = (self._write_pos + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    def extend(self, samples: Sequence[TrainingSample]) -> None:
        """Legger til mange treningseksempler på én gang."""
        for sample in samples:
            self.add(sample)

    def sample_batch(
        self,
        batch_size: int,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trekker en tilfeldig minibatch `(states, policies, values)` til PyTorch-trening."""
        if self._size == 0:
            raise ValueError("Kan ikke trekke batch fra et tomt ReplayBuffer.")

        gen = rng if rng is not None else np.random.default_rng()
        replace = batch_size > self._size
        indices = gen.choice(self._size, size=batch_size, replace=replace)

        batch_states = self._states[indices].astype(np.float32)
        batch_values = self._values[indices].copy()
        batch_policies = np.zeros((batch_size, self.action_size), dtype=np.float32)

        for row_i, buf_idx in enumerate(indices):
            p_idx = self._policy_indices[buf_idx]
            p_val = self._policy_probs[buf_idx]
            if p_idx is not None and p_val is not None:
                batch_policies[row_i, p_idx] = p_val

        return batch_states, batch_policies, batch_values

    def save(self, filepath: str) -> None:
        """Lagrer hele bufferet atomisk til en komprimert `.npz`-fil (trygt på Google Drive)."""
        n = self._size
        offsets = np.zeros(n + 1, dtype=np.int64)
        idx_chunks: List[np.ndarray] = []
        prob_chunks: List[np.ndarray] = []

        cursor = 0
        for i in range(n):
            p_idx = self._policy_indices[i]
            p_val = self._policy_probs[i]
            if p_idx is not None and p_val is not None and len(p_idx) > 0:
                idx_chunks.append(p_idx)
                prob_chunks.append(p_val)
                cursor += len(p_idx)
            offsets[i + 1] = cursor

        flat_indices = np.concatenate(idx_chunks) if idx_chunks else np.zeros(0, dtype=np.int32)
        flat_probs = np.concatenate(prob_chunks) if prob_chunks else np.zeros(0, dtype=np.float32)

        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        # np.savez_compressed legger til .npz hvis den ikke ender på .npz -> bruk open() direkte
        tmp_path = filepath + ".tmp"
        with open(tmp_path, "wb") as f:
            np.savez_compressed(
                f,
                states=self._states[:n],
                values=self._values[:n],
                flat_indices=flat_indices,
                flat_probs=flat_probs,
                offsets=offsets,
                meta=np.array(
                    [self.capacity, self.action_size, self._write_pos, self._size],
                    dtype=np.int64,
                ),
                state_shape=np.array(self.state_shape, dtype=np.int64),
            )
        os.replace(tmp_path, filepath)

    @classmethod
    def load(cls, filepath: str, capacity: Optional[int] = None) -> "ReplayBuffer":
        """Laster inn et tidligere lagret ReplayBuffer fra `.npz`-fil."""
        with np.load(filepath, allow_pickle=False) as data:
            saved_capacity, action_size, write_pos, size = [int(v) for v in data["meta"]]
            state_shape = tuple(int(v) for v in data["state_shape"])
            target_capacity = saved_capacity if capacity is None else capacity

            buf = cls(
                capacity=target_capacity,
                state_shape=(state_shape[0], state_shape[1], state_shape[2]),
                action_size=action_size,
            )

            states = data["states"]
            values = data["values"]
            flat_indices = data["flat_indices"]
            flat_probs = data["flat_probs"]
            offsets = data["offsets"]

            if target_capacity >= size:
                buf._states[:size] = states
                buf._values[:size] = values
                for i in range(size):
                    start = int(offsets[i])
                    end = int(offsets[i + 1])
                    buf._policy_indices[i] = flat_indices[start:end].copy()
                    buf._policy_probs[i] = flat_probs[start:end].copy()
                buf._size = size
                if target_capacity == saved_capacity:
                    buf._write_pos = write_pos % target_capacity
                else:
                    buf._write_pos = size % target_capacity
            else:
                # Hvis brukeren reduserte kapasiteten: behold de nyeste `target_capacity` prøvene
                ordered_indices = (
                    [(write_pos + k) % size for k in range(size)]
                    if size == saved_capacity
                    else list(range(size))
                )
                keep = ordered_indices[-target_capacity:]
                for new_i, old_i in enumerate(keep):
                    buf._states[new_i] = states[old_i]
                    buf._values[new_i] = values[old_i]
                    start = int(offsets[old_i])
                    end = int(offsets[old_i + 1])
                    buf._policy_indices[new_i] = flat_indices[start:end].copy()
                    buf._policy_probs[new_i] = flat_probs[start:end].copy()
                buf._size = len(keep)
                buf._write_pos = 0

        return buf
