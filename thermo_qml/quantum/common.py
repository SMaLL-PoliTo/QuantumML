from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, LiteralString

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp


@dataclass(frozen=True)
class ExpandedMinMaxScaler:
    feature_min: np.ndarray
    feature_max: np.ndarray
    expanded_min: np.ndarray
    expanded_max: np.ndarray
    safe_expanded_range: np.ndarray
    clip_normalized: bool = False

    def transform(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be two-dimensional.")

        if X.shape[1] != len(self.feature_min):
            raise ValueError(
                f"Unexpected number of features: {X.shape[1]}, "
                f"expected {len(self.feature_min)}."
            )

        result = (X - self.expanded_min) / self.safe_expanded_range

        if self.clip_normalized:
            result = np.clip(result, 0.0, 1.0)

        return result


def count_values_outside_unit_interval(X) -> int:
    X = np.asarray(X, dtype=float)
    return int(np.sum((X < 0.0) | (X > 1.0)))


def normalize_quantum_data(
    X_train,
    X_val,
    X_test,
    *,
    margin: float = 0.10,
    clip: bool = False,
    verbose: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    ExpandedMinMaxScaler,
]:
    """Fit expanded min-max normalization on training data only."""

    if not np.isfinite(margin):
        raise ValueError("margin must be finite.")
    if margin < 0:
        raise ValueError("margin must be non-negative.")

    arrays = [np.asarray(X, dtype=float) for X in (X_train, X_val, X_test)]

    train, val, test = arrays

    if train.ndim != 2 or len(train) == 0:
        raise ValueError("Training data must be a nonempty matrix.")

    for name, X in zip(("train", "val", "test"), arrays):
        if X.ndim != 2 or X.shape[1] != train.shape[1]:
            raise ValueError(f"Invalid {name} feature matrix.")
        if not np.all(np.isfinite(X)):
            raise ValueError(f"{name} contains non-finite values.")

    feature_min = np.min(train, axis=0)
    feature_max = np.max(train, axis=0)
    feature_range = feature_max - feature_min

    expanded_min = feature_min - margin * feature_range
    expanded_max = feature_max + margin * feature_range

    expanded_range = expanded_max - expanded_min
    safe_range = np.where(
        np.isclose(expanded_range, 0.0),
        1.0,
        expanded_range,
    )

    scaler = ExpandedMinMaxScaler(
        feature_min=feature_min,
        feature_max=feature_max,
        expanded_min=expanded_min,
        expanded_max=expanded_max,
        safe_expanded_range=safe_range,
        clip_normalized=clip,
    )

    if verbose:
        for name, X in zip(("train", "val", "test"), arrays):
            unscaled = (X - expanded_min) / safe_range
            count = count_values_outside_unit_interval(unscaled)
            print(f"{name}: {count} values outside [0, 1]")

    return (
        scaler.transform(train),
        scaler.transform(val),
        scaler.transform(test),
        scaler,
    )


def l2_normalize_rows(X) -> np.ndarray:
    """Normalize each feature vector for amplitude encoding."""

    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be two-dimensional.")

    norms = np.linalg.norm(X, axis=1, keepdims=True)

    if np.any(np.isclose(norms, 0.0)):
        raise ValueError("Amplitude encoding requires nonzero row norms.")

    return X / norms


def entanglement_edges(
    num_qubits: int,
    topology: Literal["ring", "star"] = "ring",
    *,
    center: int | None = None,
    bidirectional_two_qubit_ring: bool = False,
) -> list[tuple[int, int]]:
    """Directed entanglement edges; star leaves control the middle qubit.

    By default a two-qubit ring has one edge, preserving the VQC convention.
    Set ``bidirectional_two_qubit_ring=True`` for the LRA manuscript's
    directed q -> (q+1) mod n cycle, which has both edges when n == 2.
    """
    if num_qubits < 1:
        raise ValueError("num_qubits must be positive.")
    if topology not in ("ring", "star"):
        raise ValueError(f"Unknown entanglement topology: {topology!r}")
    if bidirectional_two_qubit_ring and topology != "ring":
        raise ValueError("Bidirectional two-qubit ring only applies to ring topology.")
    if topology == "ring":
        if num_qubits == 1:
            return []
        if num_qubits == 2:
            return [(0, 1), (1, 0)] if bidirectional_two_qubit_ring else [(0, 1)]
        return [(q, (q + 1) % num_qubits) for q in range(num_qubits)]
    if center is None:
        center = num_qubits // 2
    if not 0 <= center < num_qubits:
        raise ValueError("Star center is outside the circuit.")
    return [(q, center) for q in range(num_qubits) if q != center]


def ring_entanglement_edges(num_qubits: int) -> list[tuple[int, int]]:
    """Backward-compatible edge helper."""
    return entanglement_edges(num_qubits, "ring")


def add_entanglement(
    circuit: QuantumCircuit,
    *,
    topology: Literal["ring", "star"] = "ring",
    gate: Literal["cx", "cz", "cry"] = "cx",
    angles=None,
    center: int | None = None,
    bidirectional_two_qubit_ring: bool = False,
) -> None:
    """Apply literal CX/CZ or trainable CRy along directed edges."""
    if gate not in ("cx", "cz", "cry"):
        raise ValueError(f"Unsupported entanglement gate: {gate!r}")
    edges = entanglement_edges(
        circuit.num_qubits,
        topology,
        center=center,
        bidirectional_two_qubit_ring=bidirectional_two_qubit_ring,
    )
    if gate == "cry":
        if angles is None or len(angles) != len(edges):
            raise ValueError(f"CRy requires exactly {len(edges)} angles.")
        for (control, target), angle in zip(edges, angles):
            circuit.cry(angle, control, target)
    else:
        if angles is not None:
            raise ValueError(f"{gate.upper()} does not accept angle parameters.")
        for control, target in edges:
            getattr(circuit, gate)(control, target)


def add_ring_entanglement(
    circuit: QuantumCircuit,
    *,
    gate: Literal["cx", "cz", "cry"] = "cx",
    angles=None,
) -> None:
    """Backward-compatible ring helper (defaults to the original CX ring)."""
    add_entanglement(circuit, topology="ring", gate=gate, angles=angles)


def make_z_observable(
    num_qubits: int,
    observable: Literal["last_z", "all_z"],
) -> str:
    """Create a single Pauli-Z observable."""

    if num_qubits < 1:
        raise ValueError("num_qubits must be positive.")

    if observable == "last_z":
        pauli = "I" * (num_qubits - 1) + "Z"

    elif observable == "all_z":
        pauli = "Z" * num_qubits

    else:
        raise ValueError(f"Unknown observable: {observable}")

    return pauli
