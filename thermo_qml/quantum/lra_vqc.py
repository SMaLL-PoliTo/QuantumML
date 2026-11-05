"""Logistic-regression-anchored VQC (manuscript Section VII).

The anchor is fitted on training samples only. Two *exactly anchored* encodings:

* ``cos_angle``: Ry(arccos(x'_q)), x'_q in [-1, 1], O=bI+sum w_q Z_q.
* ``probability_with_size``: sqrt(x_j/Smax) and a residual auxiliary
  amplitude, O=bI+Smax sum_j w_j |j><j|, Smax=n_features.

Trainable rotations and entanglement are configured independently, following
VQC conventions. The manuscript uses RY or RX+RY followed by trainable
ring CRY interactions. Optional fixed CX/CZ entanglement is applied as
an identity-at-zero conjugation, so the LR anchor is never broken.
All encoded-data transformations use the *anchor's* fitted MinMaxScaler.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, log2
from typing import Literal

import numpy as np
import pandas as pd
from scipy.linalg import hadamard
from scipy.optimize import Bounds, minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

# Qiskit is needed to build physical circuits and for the optional Estimator
# backend. The NumPy exact-state backend and its mathematical helpers do not
# require Qiskit at import time.
try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.primitives import StatevectorEstimator
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_machine_learning.circuit.library import raw_feature_vector
except ImportError:
    QuantumCircuit = None
    ParameterVector = None
    StatevectorEstimator = None
    SparsePauliOp = None
    raw_feature_vector = None

Encoding = Literal["cos_angle", "probability_with_size"]
Ansatz = Literal["ry", "rx_ry"]
EntanglementTopology = Literal["ring", "star"]
EntanglementGate = Literal["cx", "cz", "cry"]
Backend = Literal["cached_state", "estimator"]


@dataclass(frozen=True)
class LRAVQCConfig:
    encoding: Encoding = "probability_with_size"
    ansatz: Ansatz = "ry"
    num_ansatz_layers: int = 1
    ansatz_entanglement: bool = True
    ansatz_entanglement_topology: EntanglementTopology = "ring"
    ansatz_entanglement_gate: EntanglementGate = "cry"
    evaluation_backend: Backend = "cached_state"
    logistic_max_iter: int = 1000
    logistic_C: float = 1.0
    optimizer: Literal["cobyla"] = "cobyla"
    maxiter: int = 500
    tolerance: float = 1e-6  # COBYLA's own termination tolerance
    maximum_correction: float | None = 0.35  # notebook-derived bound, radians
    regularization_strength: float = 0.0
    early_stopping: bool = True
    early_stopping_threshold: float = 1e-5  # manuscript Section VIII-A
    early_stopping_interval: int = 10
    early_stopping_patience: int = 3
    random_state: int = 42
    verbose: bool = False


@dataclass(frozen=True)
class LRAEncoding:
    circuit: object
    feature_parameters: object
    num_features: int
    num_qubits: int
    encoding: Encoding
    num_encoded_parameters: int
    s_max: float | None


@dataclass(frozen=True)
class LRAAnsatz:
    circuit: object
    weight_parameters: object
    num_qubits: int
    num_layers: int
    ansatz: Ansatz
    # (gate name, target qubit, control qubit or None, weight index or None)
    # Fixed entanglers (CX/CZ) have no weight index.
    operations: tuple[tuple[str, int, int | None, int | None], ...]
    entanglement: bool = True
    entanglement_topology: EntanglementTopology = "ring"
    entanglement_gate: EntanglementGate = "cry"

    @property
    def num_weights(self) -> int:
        return len(self.weight_parameters)


@dataclass(frozen=True)
class LRAVQCCircuit:
    circuit: object
    observable: object
    observable_diagonal: np.ndarray
    anchor: Pipeline
    encoding: LRAEncoding
    ansatz: LRAAnsatz
    feature_indices: np.ndarray
    weight_indices: np.ndarray
    evaluation_backend: Backend

    @property
    def num_weights(self) -> int:
        return self.ansatz.num_weights

    @property
    def num_features(self) -> int:
        return self.encoding.num_features

    @property
    def num_qubits(self) -> int:
        return self.encoding.num_qubits


@dataclass(frozen=True)
class LRATrainingResult:
    initial_weights: np.ndarray
    optimal_weights: np.ndarray
    baseline_bce: float
    final_loss: float  # BCE at selected best point
    best_objective: float  # BCE + anchoring penalty
    loss_history: np.ndarray
    objective_history: np.ndarray
    checkpoint_evaluations: np.ndarray
    checkpoint_losses: np.ndarray
    optimizer: str
    optimization_success: bool | None
    stopping_reason: str
    n_function_evaluations: int
    n_iterations: int | None
    optimization_message: str | None


@dataclass(frozen=True)
class LRAEvaluation:
    subset: str
    y_pred: np.ndarray
    y_score: np.ndarray
    metrics: dict[str, float]
    predictions: pd.DataFrame


def _validate_config(config: LRAVQCConfig) -> None:
    if config.encoding not in ("cos_angle", "probability_with_size"):
        raise ValueError(f"Unsupported LRA encoding: {config.encoding!r}.")
    if config.ansatz not in ("ry", "rx_ry"):
        raise ValueError(f"Unsupported LRA rotation sequence: {config.ansatz!r}.")
    if config.ansatz_entanglement_topology not in ("ring", "star"):
        raise ValueError("Unsupported LRA entanglement topology.")
    if config.ansatz_entanglement_gate not in ("cx", "cz", "cry"):
        raise ValueError("Unsupported LRA entanglement gate.")
    if config.evaluation_backend not in ("cached_state", "estimator"):
        raise ValueError("Unsupported LRA evaluation backend.")
    if config.num_ansatz_layers < 1 or config.logistic_max_iter < 1:
        raise ValueError("Layer count and logistic_max_iter must be positive.")
    if config.logistic_C <= 0 or not np.isfinite(config.logistic_C):
        raise ValueError("logistic_C must be positive and finite.")
    if config.optimizer != "cobyla" or config.maxiter < 1 or config.tolerance <= 0:
        raise ValueError(
            "Only COBYLA is supported; maxiter and tolerance must be positive."
        )
    if config.maximum_correction is not None and (
        not np.isfinite(config.maximum_correction) or config.maximum_correction <= 0
    ):
        raise ValueError("maximum_correction must be positive or null.")
    if (
        not np.isfinite(config.regularization_strength)
        or config.regularization_strength < 0
    ):
        raise ValueError("regularization_strength must be nonnegative and finite.")
    if config.early_stopping_threshold <= 0 or not np.isfinite(
        config.early_stopping_threshold
    ):
        raise ValueError("early_stopping_threshold must be positive and finite.")
    if config.early_stopping_interval < 1 or config.early_stopping_patience < 1:
        raise ValueError("Early-stopping interval and patience must be positive.")


def fit_lra_anchor(X_train, y_train, config: LRAVQCConfig) -> Pipeline:
    """Fit LR (including its MinMaxScaler) using training observations only."""
    _validate_config(config)
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train).reshape(-1)
    if X.ndim != 2 or X.shape[0] != len(y) or len(y) == 0:
        raise ValueError("Training features and labels must be nonempty and aligned.")
    if X.shape[1] < 2 or not np.isfinite(X).all():
        raise ValueError("LRA requires >=2 finite features.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Training labels must contain both classes 0 and 1.")
    scale_range = (-1.0, 1.0) if config.encoding == "cos_angle" else (0.0, 1.0)
    anchor = Pipeline(
        [
            ("scaler", MinMaxScaler(feature_range=scale_range, clip=True)),
            (
                "classifier",
                LogisticRegression(
                    C=config.logistic_C,
                    max_iter=config.logistic_max_iter,
                    random_state=config.random_state,
                ),
            ),
        ]
    )
    anchor.fit(X_train, y.astype(int))
    return anchor


def build_lra_encoder(num_features: int, config: LRAVQCConfig) -> LRAEncoding:
    """Build the circuit encoding corresponding to Section VII-A or VII-B."""
    _validate_config(config)
    if QuantumCircuit is None or (
        config.encoding == "probability_with_size" and raw_feature_vector is None
    ):
        raise ImportError(
            "Install qiskit and qiskit-machine-learning to build LRA circuits."
        )
    if num_features < 2:
        raise ValueError("LRA requires at least two input features.")
    num_qubits = (
        num_features if config.encoding == "cos_angle" else ceil(log2(num_features + 1))
    )
    # Cos-angle of 145 features requires 145 qubits. Do not silently allocate
    # an exponentially large exact-state simulation.
    if num_qubits > 12:
        raise ValueError(
            f"LRA statevector construction requires 2**{num_qubits} amplitudes. "
            "Use fewer features or probability_with_size; the supported backends "
            "are exact statevector simulations, not large-register hardware runs."
        )
    circuit = QuantumCircuit(num_qubits)
    num_parameters = (
        num_features if config.encoding == "cos_angle" else num_features + 1
    )
    features = ParameterVector("Data", num_parameters)
    s_max = None
    if config.encoding == "cos_angle":
        for q in range(num_qubits):
            circuit.ry(features[q], q)
    else:
        s_max = float(num_features)
        block = raw_feature_vector(2**num_qubits)
        mapping = {
            p: (features[i] if i < num_parameters else 0.0)
            for i, p in enumerate(block.parameters)
        }
        circuit.compose(block.assign_parameters(mapping), inplace=True)
    return LRAEncoding(
        circuit=circuit,
        feature_parameters=features,
        num_features=num_features,
        num_qubits=num_qubits,
        encoding=config.encoding,
        num_encoded_parameters=num_parameters,
        s_max=s_max,
    )


def build_lra_ansatz(num_qubits: int, config: LRAVQCConfig) -> LRAAnsatz:
    """Build an identity-initialized ansatz with independent VQC-style choices.

    The manuscript configuration is ``ansatz='ry'`` or ``'rx_ry'`` with a
    trainable CRY ring. A two-qubit manuscript ring includes both directed
    edges, provided through a backwards-compatible option in common.py.

    Fixed CX/CZ gates cannot be applied *once* at theta=0 without destroying
    the LR anchor. For those configurations we use an entangling conjugation
    E^-1 R(theta) E (circuit order E, R, E^-1), which is the identity at zero.
    These fixed-gate options are extensions, not the manuscript's benchmarks.
    """
    _validate_config(config)
    if QuantumCircuit is None:
        raise ImportError("Install qiskit to build LRA circuits.")
    if num_qubits < 1:
        raise ValueError("At least one qubit is required.")
    if config.ansatz_entanglement and num_qubits < 2:
        raise ValueError("Entanglement requires at least two qubits.")

    # Shared utilities are imported at circuit-building time to allow the
    # mathematical/scikit-learn tests to import this file without Qiskit.
    from thermo_qml.quantum.common import add_entanglement, entanglement_edges

    rotations = ("ry",) if config.ansatz == "ry" else ("rx", "ry")
    enabled = config.ansatz_entanglement
    gate = config.ansatz_entanglement_gate
    topology = config.ansatz_entanglement_topology
    full_two_qubit_ring = enabled and topology == "ring"
    edges = (
        entanglement_edges(
            num_qubits,
            topology=topology,
            bidirectional_two_qubit_ring=full_two_qubit_ring,
        )
        if enabled
        else []
    )
    rotations_per_layer = len(rotations) * num_qubits
    cry_per_layer = len(edges) if enabled and gate == "cry" else 0
    count = config.num_ansatz_layers * (rotations_per_layer + cry_per_layer)
    weights = ParameterVector("Weights", count)
    circuit = QuantumCircuit(num_qubits)
    operations: list[tuple[str, int, int | None, int | None]] = []
    idx = 0

    def apply_rotations() -> None:
        nonlocal idx
        for q in range(num_qubits):
            for rotation in rotations:
                getattr(circuit, rotation)(weights[idx], q)
                operations.append((rotation, q, None, idx))
                idx += 1

    def fixed_entangling_block():
        block = QuantumCircuit(num_qubits)
        add_entanglement(
            block,
            topology=topology,
            gate=gate,
            bidirectional_two_qubit_ring=full_two_qubit_ring,
        )
        return block

    for layer in range(config.num_ansatz_layers):
        if enabled and gate in ("cx", "cz"):
            # Echo the fixed gate network to guarantee V_A(0) == I.
            entangler = fixed_entangling_block()
            circuit.compose(entangler, inplace=True)
            operations.extend(
                (gate, target, control, None) for control, target in edges
            )

        apply_rotations()

        if enabled and gate == "cry":
            angles = weights[idx : idx + len(edges)]
            add_entanglement(
                circuit,
                topology=topology,
                gate="cry",
                angles=angles,
                bidirectional_two_qubit_ring=full_two_qubit_ring,
            )
            for control, target in edges:
                operations.append(("cry", target, control, idx))
                idx += 1
        elif enabled and gate in ("cx", "cz"):
            circuit.compose(entangler.inverse(), inplace=True)
            operations.extend(
                (gate, target, control, None) for control, target in reversed(edges)
            )

        if layer < config.num_ansatz_layers - 1:
            circuit.barrier()

    if idx != count:
        raise RuntimeError("LRA parameter allocation error.")
    return LRAAnsatz(
        circuit=circuit,
        weight_parameters=weights,
        num_qubits=num_qubits,
        num_layers=config.num_ansatz_layers,
        ansatz=config.ansatz,
        operations=tuple(operations),
        entanglement=enabled,
        entanglement_topology=topology,
        entanglement_gate=gate,
    )


def anchored_observable_diagonal(anchor: Pipeline, encoding: LRAEncoding) -> np.ndarray:
    """Compute the exact diagonal of the LR-anchored Hermitian observable."""
    clf = anchor.named_steps["classifier"]
    weights = np.asarray(clf.coef_[0], dtype=float)
    bias = float(clf.intercept_[0])
    if len(weights) != encoding.num_features:
        raise ValueError("Anchor feature count does not match LRA encoding.")
    dimension = 1 << encoding.num_qubits
    diagonal = np.full(dimension, bias, dtype=float)
    if encoding.encoding == "probability_with_size":
        diagonal[: encoding.num_features] += float(encoding.s_max) * weights
    else:
        index = np.arange(dimension)
        for q, weight in enumerate(weights):
            diagonal += weight * (1.0 - 2.0 * ((index >> q) & 1))
    return diagonal


def _observable_from_diagonal(diagonal: np.ndarray):
    """Pauli-Z expansion, with Qiskit's little-endian basis convention."""
    if SparsePauliOp is None:
        raise ImportError("Install qiskit to construct the LRA observable.")
    dimension = len(diagonal)
    n = int(log2(dimension))
    if dimension != 1 << n:
        raise ValueError("Observable diagonal length must be a power of 2.")
    # A Walsh-Hadamard transform gives every Z-only Pauli coefficient.
    coefficients = hadamard(dimension, dtype=float) @ diagonal / dimension
    terms = []
    for mask, coefficient in enumerate(coefficients):
        if abs(coefficient) > 1e-12:
            label = "".join(
                "Z" if (mask & (1 << q)) else "I" for q in range(n - 1, -1, -1)
            )
            terms.append((label, float(coefficient)))
    return SparsePauliOp.from_list(terms or [("I" * n, 0.0)])


def build_lra_vqc(
    anchor: Pipeline, encoding: LRAEncoding, config: LRAVQCConfig
) -> LRAVQCCircuit:
    """Assemble fixed LR readout and identity-initialized trainable circuit."""
    _validate_config(config)
    if config.encoding != encoding.encoding:
        raise ValueError("LRA configuration and encoding disagree.")
    expected_range = (-1.0, 1.0) if config.encoding == "cos_angle" else (0.0, 1.0)
    if tuple(anchor.named_steps["scaler"].feature_range) != expected_range:
        raise ValueError("Anchor scaler range is incompatible with selected encoding.")
    ansatz = build_lra_ansatz(encoding.num_qubits, config)
    circuit = encoding.circuit.copy()
    circuit.barrier()
    circuit.compose(ansatz.circuit, inplace=True)
    expected = set(encoding.feature_parameters) | set(ansatz.weight_parameters)
    if set(circuit.parameters) != expected:
        raise ValueError("Combined circuit's parameters are inconsistent.")
    positions = {p: i for i, p in enumerate(circuit.parameters)}
    feature_indices = np.array(
        [positions[p] for p in encoding.feature_parameters], dtype=int
    )
    weight_indices = np.array(
        [positions[p] for p in ansatz.weight_parameters], dtype=int
    )
    diagonal = anchored_observable_diagonal(anchor, encoding)
    return LRAVQCCircuit(
        circuit=circuit,
        observable=_observable_from_diagonal(diagonal),
        observable_diagonal=diagonal,
        anchor=anchor,
        encoding=encoding,
        ansatz=ansatz,
        feature_indices=feature_indices,
        weight_indices=weight_indices,
        evaluation_backend=config.evaluation_backend,
    )


def prepare_lra_amplitudes(X_scaled, encoding: LRAEncoding) -> np.ndarray:
    """Return exact initial state amplitudes in computational-basis order."""
    X = np.asarray(X_scaled, dtype=float)
    if X.ndim != 2 or X.shape[1] != encoding.num_features or not np.isfinite(X).all():
        raise ValueError("Invalid scaled feature matrix.")
    if encoding.encoding == "cos_angle":
        if np.any((X < -1 - 1e-12) | (X > 1 + 1e-12)):
            raise ValueError("Cos-angle features must belong to [-1,1].")
        angles = np.arccos(np.clip(X, -1.0, 1.0))
        # q=0 is the least significant basis index, so each successive qubit
        # creates a new high-order half of the amplitude array.
        states = np.ones((len(X), 1), dtype=complex)
        for q in range(encoding.num_qubits):
            half_angle = angles[:, q : q + 1] / 2
            states = np.concatenate(
                (
                    states * np.cos(half_angle),
                    states * np.sin(half_angle),
                ),
                axis=1,
            )
    else:
        if np.any((X < -1e-12) | (X > 1 + 1e-12)):
            raise ValueError("Probability-with-size features must belong to [0,1].")
        X = np.clip(X, 0.0, 1.0)
        feature_probs = X / float(encoding.s_max)
        auxiliary_prob = 1.0 - feature_probs.sum(axis=1, keepdims=True)
        if np.any(auxiliary_prob < -1e-12):
            raise ValueError("Smax does not bound the sum of scaled features.")
        states = np.zeros((len(X), 1 << encoding.num_qubits), dtype=complex)
        states[:, : encoding.num_features] = np.sqrt(feature_probs)
        states[:, encoding.num_features] = np.sqrt(
            np.maximum(auxiliary_prob[:, 0], 0.0)
        )
    if not np.allclose(np.linalg.norm(states, axis=1), 1.0, atol=1e-10):
        raise RuntimeError("LRA quantum states are not normalized.")
    return states


def encode_lra_data(X, lra: LRAVQCCircuit) -> np.ndarray:
    """Scale with LR's training-fitted scaler and return circuit-ready values."""
    scaled = np.asarray(lra.anchor.named_steps["scaler"].transform(X), dtype=float)
    if lra.encoding.encoding == "cos_angle":
        return np.arccos(np.clip(scaled, -1.0, 1.0))
    # Amplitudes include the auxiliary component and omit power-of-two padding.
    amplitudes = prepare_lra_amplitudes(scaled, lra.encoding)
    return amplitudes[:, : lra.encoding.num_encoded_parameters].real


def _cached_initial_states(X_encoded: np.ndarray, lra: LRAVQCCircuit) -> np.ndarray:
    X = np.asarray(X_encoded, dtype=float)
    if X.ndim != 2 or X.shape[1] != lra.encoding.num_encoded_parameters:
        raise ValueError("Encoded LRA data has the wrong shape.")
    if not np.isfinite(X).all():
        raise ValueError("Encoded LRA data must be finite.")
    if lra.encoding.encoding == "probability_with_size":
        states = np.zeros((len(X), 1 << lra.num_qubits), dtype=complex)
        states[:, : X.shape[1]] = X
        if not np.allclose(np.linalg.norm(states, axis=1), 1.0, atol=1e-10):
            raise ValueError(
                "Encoded probability-with-size states must have unit norm."
            )
        return states
    states = np.ones((len(X), 1), dtype=complex)
    for q in range(lra.num_qubits):
        half_angle = X[:, q : q + 1] / 2.0
        states = np.concatenate(
            (states * np.cos(half_angle), states * np.sin(half_angle)), axis=1
        )
    return states


@dataclass(frozen=True)
class LRACachedEvaluator:
    """Batched noiseless statevector simulation using direct elementary gates."""

    initial_states: np.ndarray
    operations: tuple[tuple[str, int, int | None, int | None], ...]
    observable_diagonal: np.ndarray
    num_weights: int
    # (target, control) -> (basis indices with target=0, paired indices target=1)
    pairs: dict[tuple[int, int | None], tuple[np.ndarray, np.ndarray]]

    def expectation_values(self, weights) -> np.ndarray:
        weights = np.asarray(weights, dtype=float).reshape(-1)
        if weights.size != self.num_weights or not np.isfinite(weights).all():
            raise ValueError("Invalid LRA variational weights.")
        states = self.initial_states.copy()
        for gate, target, control, idx in self.operations:
            if gate == "cz":
                # CZ is diagonal: multiply amplitudes for |control=1,target=1>.
                high = self.pairs[(target, control)][1]
                states[:, high] *= -1
                continue
            low, high = self.pairs[(target, control)]
            if gate == "cx":
                # Swap the two basis amplitudes, conditioned on control=1.
                a = states[:, low].copy()
                states[:, low] = states[:, high]
                states[:, high] = a
                continue
            if idx is None:
                raise ValueError(f"Trainable gate {gate!r} has no parameter index.")
            angle = weights[idx] / 2.0
            c, s = np.cos(angle), np.sin(angle)
            a, b = states[:, low].copy(), states[:, high].copy()
            if gate == "rx":
                states[:, low] = c * a - 1j * s * b
                states[:, high] = c * b - 1j * s * a
            elif gate in ("ry", "cry"):
                states[:, low] = c * a - s * b
                states[:, high] = s * a + c * b
            else:
                raise ValueError(f"Unknown cached LRA operation: {gate!r}.")
        probabilities = np.abs(states) ** 2
        return probabilities @ self.observable_diagonal


def prepare_lra_cached_evaluator(X_encoded, lra: LRAVQCCircuit) -> LRACachedEvaluator:
    states = _cached_initial_states(X_encoded, lra)
    dimension = states.shape[1]
    indices = np.arange(dimension)
    pairs = {}
    for _gate, target, control, _idx in lra.ansatz.operations:
        key = (target, control)
        if key not in pairs:
            mask = (indices & (1 << target)) == 0
            if control is not None:
                mask &= (indices & (1 << control)) != 0
            low = indices[mask]
            pairs[key] = (low, low | (1 << target))
    return LRACachedEvaluator(
        initial_states=states,
        operations=lra.ansatz.operations,
        observable_diagonal=lra.observable_diagonal,
        num_weights=lra.num_weights,
        pairs=pairs,
    )


def build_lra_parameter_matrix(X_encoded, weights, lra: LRAVQCCircuit) -> np.ndarray:
    X = np.asarray(X_encoded, dtype=float)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    if X.ndim != 2 or X.shape[1] != lra.encoding.num_encoded_parameters:
        raise ValueError("Encoded data shape is incompatible with LRA parameters.")
    if (
        weights.size != lra.num_weights
        or not np.isfinite(weights).all()
        or not np.isfinite(X).all()
    ):
        raise ValueError("Weights and data must be finite with matching dimensions.")
    result = np.empty((len(X), lra.circuit.num_parameters), dtype=float)
    result[:, lra.feature_indices] = X
    result[:, lra.weight_indices] = weights
    return result


def lra_expectation_values(
    X_encoded,
    weights,
    lra: LRAVQCCircuit,
    *,
    cached_evaluator: LRACachedEvaluator | None = None,
    estimator=None,
    chunk_size: int | None = None,
) -> np.ndarray:
    X = np.asarray(X_encoded, dtype=float)
    if lra.evaluation_backend == "cached_state":
        evaluator = cached_evaluator or prepare_lra_cached_evaluator(X, lra)
        if len(X) != len(evaluator.initial_states):
            raise ValueError("Cached evaluator does not match the encoded data length.")
        return evaluator.expectation_values(weights)
    if StatevectorEstimator is None:
        raise ImportError("Qiskit StatevectorEstimator is not installed.")
    if cached_evaluator is not None:
        raise ValueError("Cached evaluator is incompatible with estimator backend.")
    if chunk_size is None:
        chunk_size = max(len(X), 1)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")
    estimator = estimator or StatevectorEstimator()
    values = np.empty(len(X), dtype=float)
    for start in range(0, len(X), chunk_size):
        stop = min(len(X), start + chunk_size)
        parameters = build_lra_parameter_matrix(X[start:stop], weights, lra)
        result = estimator.run([(lra.circuit, lra.observable, parameters)]).result()[0]
        chunk = np.asarray(result.data.evs, dtype=float).ravel()
        if len(chunk) != stop - start:
            raise RuntimeError("Estimator returned an unexpected number of values.")
        values[start:stop] = chunk
    return values


def lra_predict_probabilities(
    X_encoded,
    weights,
    lra: LRAVQCCircuit,
    *,
    cached_evaluator: LRACachedEvaluator | None = None,
    estimator=None,
    chunk_size: int | None = None,
) -> np.ndarray:
    logits = lra_expectation_values(
        X_encoded,
        weights,
        lra,
        cached_evaluator=cached_evaluator,
        estimator=estimator,
        chunk_size=chunk_size,
    )
    return np.clip(expit(logits), 1e-12, 1.0 - 1e-12)


def verify_lra_anchor(
    X_raw,
    lra: LRAVQCCircuit,
    *,
    atol: float = 1e-10,
    estimator=None,
    chunk_size: int | None = None,
) -> dict[str, float]:
    """Fail fast if θ=0 does not reproduce LR logits and probabilities."""
    encoded = encode_lra_data(X_raw, lra)
    zeros = np.zeros(lra.num_weights)
    quantum_logits = lra_expectation_values(
        encoded,
        zeros,
        lra,
        estimator=estimator,
        chunk_size=chunk_size,
    )
    classical_logits = np.asarray(lra.anchor.decision_function(X_raw), dtype=float)
    logit_error = float(np.max(np.abs(quantum_logits - classical_logits)))
    quantum_probs = np.clip(expit(quantum_logits), 1e-12, 1 - 1e-12)
    classical_probs = np.asarray(lra.anchor.predict_proba(X_raw)[:, 1], dtype=float)
    prob_error = float(np.max(np.abs(quantum_probs - classical_probs)))
    if logit_error > atol or prob_error > atol:
        raise RuntimeError(
            f"Zero-weight anchor mismatch: logit={logit_error:.3e}, "
            f"probability={prob_error:.3e}."
        )
    return {"max_logit_error": logit_error, "max_probability_error": prob_error}


class _StopOnStableBCE(Exception):
    """Internal control-flow signal terminating a SciPy optimization."""


@dataclass
class _EarlyStoppingMonitor:
    """Check |ΔBCE| at 10-evaluation intervals, three times consecutively."""

    threshold: float
    interval: int
    patience: int
    losses: list[float] = field(default_factory=list)
    objectives: list[float] = field(default_factory=list)
    check_indices: list[int] = field(default_factory=list)
    check_losses: list[float] = field(default_factory=list)
    stable_checks: int = 0

    def record(self, bce: float, objective: float) -> None:
        self.losses.append(float(bce))
        self.objectives.append(float(objective))
        count = len(self.losses)
        if count % self.interval != 0:
            return
        if self.check_losses:
            if abs(float(bce) - self.check_losses[-1]) < self.threshold:
                self.stable_checks += 1
            else:
                self.stable_checks = 0
        self.check_indices.append(count)
        self.check_losses.append(float(bce))
        if self.stable_checks >= self.patience:
            raise _StopOnStableBCE()


def fit_lra_vqc(
    X_train_encoded,
    y_train,
    lra: LRAVQCCircuit,
    config: LRAVQCConfig,
    *,
    estimator=None,
    chunk_size: int | None = None,
) -> LRATrainingResult:
    """Optimize on TRAIN only, with manuscript's 10×3 BCE early stopping.

    The zero-weight LR baseline is always included among candidate solutions.
    The selected weights minimize the *regularized training objective* among
    actually evaluated points, not necessarily SciPy's final proposed weights.
    """
    _validate_config(config)
    if config.evaluation_backend != lra.evaluation_backend:
        raise ValueError("LRA config/backend mismatch.")
    X = np.asarray(X_train_encoded, dtype=float)
    y = np.asarray(y_train).reshape(-1).astype(int)
    if X.ndim != 2 or not len(y) or len(X) != len(y) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Training data must be aligned and contain both classes.")
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite encoded training data.")
    cached = (
        prepare_lra_cached_evaluator(X, lra)
        if lra.evaluation_backend == "cached_state"
        else None
    )
    initial = np.zeros(lra.num_weights, dtype=float)

    def probabilities(weights):
        return lra_predict_probabilities(
            X,
            weights,
            lra,
            cached_evaluator=cached,
            estimator=estimator,
            chunk_size=chunk_size,
        )

    baseline_bce = float(log_loss(y, probabilities(initial), labels=[0, 1]))
    best = {"objective": baseline_bce, "bce": baseline_bce, "weights": initial.copy()}
    monitor = _EarlyStoppingMonitor(
        config.early_stopping_threshold,
        config.early_stopping_interval,
        config.early_stopping_patience,
    )

    def objective(weights):
        weights = np.asarray(weights, dtype=float)
        bce = float(log_loss(y, probabilities(weights), labels=[0, 1]))
        penalty = float(config.regularization_strength * np.dot(weights, weights))
        total = bce + penalty
        if total < best["objective"]:
            best.update(objective=total, bce=bce, weights=weights.copy())
        # The convergence check deliberately uses BCE, not penalized objective.
        try:
            monitor.record(bce, total)
        finally:
            if (
                config.verbose
                and len(monitor.losses) % config.early_stopping_interval == 0
            ):
                print(
                    f"LRA eval {len(monitor.losses)} | BCE {bce:.8f} | "
                    f"best objective {best['objective']:.8f}"
                )
        return total

    bounds = None
    if config.maximum_correction is not None:
        bounds = Bounds(
            -config.maximum_correction * np.ones(lra.num_weights),
            config.maximum_correction * np.ones(lra.num_weights),
        )
    result = None
    stopped_early = False
    try:
        result = minimize(
            fun=objective,
            x0=initial,
            method="COBYLA",
            bounds=bounds,
            tol=config.tolerance,
            options={"maxiter": config.maxiter},
        )
    except _StopOnStableBCE:
        stopped_early = True

    if stopped_early:
        success, reason, nit, message = (
            True,
            "bce_early_stopping",
            None,
            (
                f"|ΔBCE| < {config.early_stopping_threshold:g} for "
                f"{config.early_stopping_patience} consecutive comparisons, "
                f"checked every {config.early_stopping_interval} evaluations."
            ),
        )
    else:
        success = bool(result.success)
        nit = int(result.nit) if getattr(result, "nit", None) is not None else None
        message = str(result.message)
        reason = "optimizer_converged" if success else "optimizer_limit_or_failure"

    training = LRATrainingResult(
        initial_weights=initial,
        optimal_weights=best["weights"].copy(),
        baseline_bce=baseline_bce,
        final_loss=float(best["bce"]),
        best_objective=float(best["objective"]),
        loss_history=np.array(monitor.losses, dtype=float),
        objective_history=np.array(monitor.objectives, dtype=float),
        checkpoint_evaluations=np.array(monitor.check_indices, dtype=int),
        checkpoint_losses=np.array(monitor.check_losses, dtype=float),
        optimizer="cobyla",
        optimization_success=success,
        stopping_reason=reason,
        n_function_evaluations=len(monitor.losses),
        n_iterations=nit,
        optimization_message=message,
    )
    if config.verbose:
        print(f"LRA baseline BCE: {training.baseline_bce:.6f}")
        print(f"LRA selected BCE: {training.final_loss:.6f}")
        print(f"LRA stop reason:  {training.stopping_reason}")
    return training


def evaluate_lra_vqc(
    lra: LRAVQCCircuit,
    weights,
    X,
    y,
    formulas,
    *,
    subset: Literal["train", "val", "test"],
    sample_ids,
    estimator=None,
    chunk_size: int | None = None,
    verbose: bool = False,
) -> LRAEvaluation:
    """Evaluate one requested split; never trains or accesses other splits."""
    if subset not in ("train", "val", "test"):
        raise ValueError("subset must be 'train', 'val', or 'test'.")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).reshape(-1)
    formulas = np.asarray(formulas).reshape(-1)
    sample_ids = np.asarray(sample_ids)
    if (
        X.ndim != 2
        or len(X) == 0
        or not (len(X) == len(y) == len(formulas) == len(sample_ids))
    ):
        raise ValueError("Evaluation inputs have incompatible lengths.")
    if (
        sample_ids.ndim != 1
        or pd.isna(sample_ids).any()
        or not pd.Index(sample_ids).is_unique
    ):
        raise ValueError("Evaluation sample IDs must be unique and nonmissing.")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("Evaluation labels must be binary.")
    y = y.astype(int)
    scores = lra_predict_probabilities(
        X,
        weights,
        lra,
        estimator=estimator,
        chunk_size=chunk_size,
    )
    predicted = (scores >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y, predicted)),
        "bce": float(log_loss(y, scores, labels=[0, 1])),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else float("nan")
        ),
        "pr_auc": (
            float(average_precision_score(y, scores))
            if len(np.unique(y)) == 2
            else float("nan")
        ),
    }
    table = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "formula": formulas,
            "true_label": y,
            "pred_label": predicted,
            "prob_label_1": scores,
        }
    )
    table["correct"] = table["true_label"] == table["pred_label"]
    table = table.sort_values("prob_label_1").reset_index(drop=True)
    if verbose:
        print(f"LRA {subset}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    return LRAEvaluation(subset, predicted, scores, metrics, table)
