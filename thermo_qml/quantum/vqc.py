from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import ceil, log2
from typing import Literal

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import efficient_su2, zz_feature_map
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector
from qiskit_algorithms.optimizers import SPSA
from qiskit_algorithms.utils import algorithm_globals
from qiskit_machine_learning.circuit.library import raw_feature_vector
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from thermo_qml.quantum.common import (
    add_entanglement,
    entanglement_edges,
    l2_normalize_rows,
    make_z_observable,
    normalize_quantum_data,
)

EncodingType = Literal["angle", "zz", "dense_angle", "dense_zz", "amplitude"]

AnsatzType = Literal[
    "ry",
    "rx_ry",
    "ry_rx",
    "rz_ry_rx",
    "efficient_su2_rx_ry",
    "efficient_su2_rz_ry_rx",
]

EntanglementTopology = Literal["ring", "star"]
EntanglementGate = Literal["cx", "cz", "cry"]
EvaluationBackend = Literal["estimator", "cached_state"]
ObservableType = Literal["last_z", "all_z"]
OptimizerType = Literal["cobyla", "spsa"]

ALLOWED_ANSATZE = [
    "rx_ry",
    "ry_rx",
    "rz_ry_rx",
    "ry",
    "efficient_su2_rx_ry",
    "efficient_su2_rz_ry_rx",
]

ALLOWED_OBSERVABLES = [
    "last_z",
    "all_z",
    "specific_z",
]


@dataclass(frozen=True)
class VQCConfig:
    encoding: EncodingType = "amplitude"
    uniform_superposition: bool = False
    normalization_margin: float = 0.10
    clip_normalized: bool = False
    ansatz: AnsatzType = "rx_ry"
    num_ansatz_layers: int = 3
    ansatz_entanglement: bool = True
    ansatz_entanglement_topology: EntanglementTopology = "ring"
    ansatz_entanglement_gate: EntanglementGate = "cx"
    evaluation_backend: EvaluationBackend = "estimator"
    observable: ObservableType = "all_z"
    observable_qubit: int = 0
    optimizer: OptimizerType = "cobyla"
    maxiter: int = 500
    tolerance: float = 1e-6
    early_stopping: bool = False
    early_stopping_threshold: float = 1e-5
    early_stopping_interval: int = 10
    early_stopping_patience: int = 3
    random_state: int = 42
    verbose: bool = False


@dataclass(frozen=True)
class VQCEncoding:
    circuit: QuantumCircuit
    feature_parameters: ParameterVector
    num_features: int
    num_qubits: int
    encoding: EncodingType
    angle_factors: np.ndarray | None
    amplitude_block: QuantumCircuit | None


@dataclass(frozen=True)
class VQCAnsatz:
    circuit: QuantumCircuit
    weight_parameters: ParameterVector
    num_qubits: int
    ansatz: AnsatzType
    num_layers: int

    @property
    def num_weights(self) -> int:
        return len(self.weight_parameters)


@dataclass(frozen=True)
class VQCCircuit:
    circuit: QuantumCircuit
    observable: SparsePauliOp
    feature_parameters: ParameterVector
    weight_parameters: ParameterVector
    num_features: int
    num_qubits: int
    encoding: EncodingType
    angle_factors: np.ndarray | None

    # Precomputed parameter positions
    feature_indices: np.ndarray
    weight_indices: np.ndarray
    encoding_circuit: QuantumCircuit | None = None
    ansatz_circuit: QuantumCircuit | None = None
    evaluation_backend: EvaluationBackend = "estimator"

    @property
    def num_weights(self) -> int:
        return len(self.weight_parameters)


@dataclass
class VQCLossTracker:
    """Record losses and optionally stop after a rounded-loss plateau."""

    losses: list[float] = field(default_factory=list)
    evaluation_count: int = 0
    early_stopping: bool = False
    threshold: float = 1e-5
    patience: int = 3
    check_interval: int = 10
    unchanged_count: int = 0
    previous_checkpoint_loss: float | None = None
    stopped_early: bool = False
    stopping_message: str | None = None
    best_loss: float = np.inf
    best_weights: np.ndarray | None = None

    def record(
        self,
        loss: float,
        weights: np.ndarray,
        *,
        verbose: bool = False,
    ) -> None:
        loss = float(loss)
        weights = np.asarray(weights, dtype=float).reshape(-1)

        self.evaluation_count += 1

        if loss < self.best_loss:
            self.best_loss = loss
            self.best_weights = weights.copy()

        self.losses.append(loss)

        is_checkpoint = self.evaluation_count % self.check_interval == 0

        if verbose and (self.evaluation_count == 1 or is_checkpoint):
            print(f"Evaluation {self.evaluation_count:4d} | " f"BCE loss = {loss:.6f}")

        if not (self.early_stopping and is_checkpoint):
            return

        threshold = self.threshold
        if self.previous_checkpoint_loss is not None:
            change = abs(loss - self.previous_checkpoint_loss)
            if change < threshold:
                self.unchanged_count += 1
            else:
                self.unchanged_count = 0
        self.previous_checkpoint_loss = loss

        if self.unchanged_count >= self.patience:
            self.stopped_early = True
            self.stopping_message = (
                f"Early stopping: checkpoint-to-checkpoint BCE change < {threshold:.1e} "
                f"for {self.patience} consecutive comparison(s) "
                f"(checked every {self.check_interval} evaluations)."
            )
            if verbose:
                print(self.stopping_message)
            raise VQCEarlyStopping(self.stopping_message)


class VQCEarlyStopping(RuntimeError):
    """Internal signal used to terminate an optimizer cleanly."""


@dataclass(frozen=True)
class VQCTrainingResult:
    optimal_weights: np.ndarray
    initial_weights: np.ndarray

    final_loss: float
    loss_history: np.ndarray

    optimizer: OptimizerType
    optimization_success: bool | None

    n_function_evaluations: int
    n_iterations: int | None

    optimization_message: str | None
    stopped_early: bool = False


@dataclass(frozen=True)
class VQCResult:
    # Trained quantum model
    circuit: VQCCircuit
    training: VQCTrainingResult

    # Predictions and probabilities
    y_train_pred: np.ndarray
    y_train_score: np.ndarray
    y_val_pred: np.ndarray
    y_val_score: np.ndarray
    y_test_pred: np.ndarray
    y_test_score: np.ndarray

    # Training metrics
    train_accuracy: float
    train_bce: float
    train_roc_auc: float
    train_pr_auc: float

    # Validation metrics
    val_accuracy: float
    val_bce: float
    val_roc_auc: float
    val_pr_auc: float

    # Test metrics
    test_accuracy: float
    test_bce: float
    test_roc_auc: float
    test_pr_auc: float

    # Additional test metrics
    precision: float
    recall: float
    f1: float
    classification_report_text: str

    # Per-sample predictions
    predictions_train: pd.DataFrame
    predictions_val: pd.DataFrame
    predictions_test: pd.DataFrame


@dataclass(frozen=True)
class VQCEvaluation:
    """Predictions and metrics for one evaluated dataset split."""

    subset: str
    y_pred: np.ndarray
    y_score: np.ndarray
    metrics: dict[str, float]
    predictions: pd.DataFrame


def _vprint(verbose: bool, *args, **kwargs) -> None:
    """Print only when verbose=True."""
    if verbose:
        print(*args, **kwargs)


def normalize_vqc_data(
    X_train,
    X_val,
    X_test,
    config: VQCConfig,
):
    """
    Apply expanded min-max normalization to VQC inputs.

    Fit normalization using training data only.
    Encoding-specific transformations are handled separately.
    """
    return normalize_quantum_data(
        X_train,
        X_val,
        X_test,
        margin=config.normalization_margin,
        clip=config.clip_normalized,
        verbose=config.verbose,
    )


def build_vqc_encoder(num_features: int, config: VQCConfig):
    """Return encoder, feature parameters, feature-angle factors."""
    if num_features < 1:
        raise ValueError("num_features must be positive.")
    if config.encoding not in ("angle", "zz", "dense_angle", "dense_zz", "amplitude"):
        raise ValueError(f"Unknown encoding: {config.encoding}")
    if config.encoding in ("dense_angle", "dense_zz") and num_features % 2:
        raise ValueError("Dense encodings require an even number of features.")
    if config.encoding == "amplitude" and num_features < 2:
        raise ValueError("Current amplitude implementation requires >=2 features.")

    if config.encoding == "amplitude":
        num_qubits = ceil(log2(num_features))
    elif config.encoding in ("dense_angle", "dense_zz"):
        num_qubits = num_features // 2
    else:
        num_qubits = num_features

    circuit = QuantumCircuit(num_qubits)
    feature_vector = ParameterVector("Data", num_features)
    factors = None
    amplitude_block = None

    # The legacy notebook applies optional H layers to angle/ZZ variants only.
    if config.uniform_superposition and config.encoding in (
        "angle",
        "zz",
        "dense_angle",
    ):
        for q in range(num_qubits):
            circuit.h(q)

    # --------------------------------------------------
    # Angle encoding
    # --------------------------------------------------
    if config.encoding == "angle":
        for q in range(num_qubits):
            circuit.ry(feature_vector[q], q)
        factors = np.full(num_features, np.pi)

    # --------------------------------------------------
    # ZZ feature map
    # --------------------------------------------------
    elif config.encoding == "zz":
        zz_map = zz_feature_map(
            feature_dimension=num_qubits,
            reps=1,
            entanglement="linear",
            alpha=np.pi,
            parameter_prefix="Data",
        )
        zz_map = zz_map.assign_parameters(dict(zip(zz_map.parameters, feature_vector)))
        circuit.compose(zz_map, inplace=True)
        factors = np.full(num_features, np.pi)

    # --------------------------------------------------
    # Dense angle encoding
    # --------------------------------------------------
    elif config.encoding == "dense_angle":
        for q in range(num_qubits):
            circuit.ry(feature_vector[2 * q], q)
            circuit.rz(feature_vector[2 * q + 1], q)
        factors = np.tile([np.pi, 2.0 * np.pi], num_qubits)

    # --------------------------------------------------
    # Dense ZZ encoding
    # --------------------------------------------------
    elif config.encoding == "dense_zz":
        for first, prefix in ((0, "DataA"), (num_qubits, "DataB")):
            zz_map = zz_feature_map(
                feature_dimension=num_qubits,
                reps=1,
                entanglement="linear",
                alpha=2,
                parameter_prefix=prefix,
            )
            zz_map = zz_map.assign_parameters(
                dict(zip(zz_map.parameters, feature_vector[first : first + num_qubits]))
            )
            circuit.compose(zz_map, inplace=True)
            if first == 0:
                circuit.barrier()
        factors = np.full(num_features, np.pi)

    # --------------------------------------------------
    # Amplitude encoding
    # --------------------------------------------------
    elif config.encoding == "amplitude":
        amplitude_block = raw_feature_vector(2**num_qubits)
        mapping = {
            p: (feature_vector[i] if i < num_features else 0.0)
            for i, p in enumerate(amplitude_block.parameters)
        }
        circuit.compose(amplitude_block.assign_parameters(mapping), inplace=True)

    result = VQCEncoding(
        circuit=circuit,
        feature_parameters=feature_vector,
        num_features=num_features,
        num_qubits=num_qubits,
        encoding=config.encoding,
        angle_factors=factors,
        amplitude_block=amplitude_block,
    )

    if config.verbose:
        print("\n--- VQC ENCODING ---")
        print(f"Encoding:           {result.encoding}")
        print(f"Number of features: {result.num_features}")
        print(f"Number of qubits:   {result.num_qubits}")
        print(f"Circuit depth:      {result.circuit.depth()}")
        print(f"Circuit parameters: {result.circuit.num_parameters}")

    return result


def encode_vqc_data(
    X,
    encoding: VQCEncoding,
    verbose: bool = False,
) -> np.ndarray:
    """
    Prepare min-max normalized features for quantum encoding.

    - Amplitude: L2-normalize each sample.
    - Other encodings: apply the encoding-specific angle factors.

    The returned array has the same shape as X and is ready
    for binding to the feature parameters of the quantum circuit.
    """
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be two-dimensional.")

    if X.shape[1] != encoding.num_features:
        raise ValueError(
            f"Expected {encoding.num_features} features, " f"received {X.shape[1]}."
        )

    if not np.all(np.isfinite(X)):
        raise ValueError("Input contains non-finite values.")

    if encoding.encoding == "amplitude":
        X_encoded = l2_normalize_rows(X)
        if not np.allclose(
            np.linalg.norm(
                X_encoded,
                axis=1,
            ),
            1.0,
        ):
            raise RuntimeError(
                "Amplitude-encoded training samples are not L2-normalized."
            )

        _vprint(
            verbose,
            "Amplitude normalization check: passed",
        )

    else:
        if encoding.angle_factors is None:
            raise ValueError(
                "Angle factors are missing for " f"encoding {encoding.encoding!r}."
            )

        X_encoded = X * encoding.angle_factors

    return X_encoded


def build_vqc_ansatz(num_qubits: int, config: VQCConfig) -> VQCAnsatz:
    """Build independent rotation, connectivity and two-qubit-gate choices."""
    if num_qubits < 1 or config.num_ansatz_layers < 1:
        raise ValueError("At least one qubit and one ansatz layer required.")
    if config.ansatz not in ALLOWED_ANSATZE:
        raise ValueError(f"Unknown ansatz: {config.ansatz!r}")
    if config.ansatz_entanglement_topology not in ("ring", "star"):
        raise ValueError("Unknown entanglement topology.")
    if config.ansatz_entanglement_gate not in ("cx", "cz", "cry"):
        raise ValueError("Unknown entanglement gate.")
    if (
        config.ansatz_entanglement
        and config.ansatz_entanglement_topology == "star"
        and num_qubits < 2
    ):
        raise ValueError("Star entanglement requires two or more qubits.")

    efficient = config.ansatz.startswith("efficient_su2_")
    rotations = {
        "ry": ("ry",),
        "rx_ry": ("rx", "ry"),
        "ry_rx": ("ry", "rx"),
        "rz_ry_rx": ("rz", "ry", "rx"),
        "efficient_su2_rx_ry": ("rx", "ry"),
        "efficient_su2_rz_ry_rx": ("rz", "ry", "rx"),
    }[config.ansatz]
    layers = config.num_ansatz_layers
    edges = (
        entanglement_edges(num_qubits, config.ansatz_entanglement_topology)
        if config.ansatz_entanglement
        else []
    )
    cry_per_layer = (
        len(edges)
        if config.ansatz_entanglement and config.ansatz_entanglement_gate == "cry"
        else 0
    )
    rotation_count = len(rotations) * num_qubits
    weight_count = rotation_count * (layers + int(efficient)) + cry_per_layer * layers
    weights = ParameterVector("Weights", weight_count)
    circuit = QuantumCircuit(num_qubits)

    # The original Qiskit circular CX implementation retains its layout.
    if efficient and (
        not config.ansatz_entanglement
        or (
            config.ansatz_entanglement_topology == "ring"
            and config.ansatz_entanglement_gate == "cx"
        )
    ):
        original = efficient_su2(
            num_qubits=num_qubits,
            su2_gates=list(rotations),
            entanglement=("circular" if edges else []),
            reps=layers,
            skip_final_rotation_layer=False,
            parameter_prefix="Weights",
        )
        original = original.assign_parameters(dict(zip(original.parameters, weights)))
        circuit.compose(original, inplace=True)
    else:
        index = 0
        total_rotation_blocks = layers + int(efficient)
        for layer in range(total_rotation_blocks):
            for q in range(num_qubits):
                for gate in rotations:
                    getattr(circuit, gate)(weights[index], q)
                    index += 1
            if layer < layers and edges:
                angles = None
                if cry_per_layer:
                    angles = weights[index : index + cry_per_layer]
                    index += cry_per_layer
                add_entanglement(
                    circuit,
                    topology=config.ansatz_entanglement_topology,
                    gate=config.ansatz_entanglement_gate,
                    angles=angles,
                )
            if layer < total_rotation_blocks - 1:
                circuit.barrier()
        if index != weight_count:
            raise RuntimeError("Ansatz parameter allocation mismatch.")

    result = VQCAnsatz(
        circuit=circuit,
        weight_parameters=weights,
        num_qubits=num_qubits,
        ansatz=config.ansatz,
        num_layers=layers,
    )
    if config.verbose:
        print("\n--- VQC ANSATZ ---")
        print(f"Ansatz:             {result.ansatz}")
        print(f"Entanglement:       {config.ansatz_entanglement}")
        print(
            f"Topology / gate:    {config.ansatz_entanglement_topology} / {config.ansatz_entanglement_gate}"
        )
        print(f"Trainable weights:  {result.num_weights}")
        print(f"Circuit depth:      {result.circuit.depth()}")
    return result


def build_vqc_circuit(
    encoding: VQCEncoding,
    config: VQCConfig,
) -> VQCCircuit:
    """Construct the complete VQC from an existing encoder."""

    if encoding.encoding != config.encoding:
        raise ValueError("Encoding mismatch between VQCEncoding and VQCConfig.")
    if config.evaluation_backend not in ("estimator", "cached_state"):
        raise ValueError(f"Unknown evaluation backend: {config.evaluation_backend!r}")

    # 1. Build the variational ansatz
    ansatz = build_vqc_ansatz(
        num_qubits=encoding.num_qubits,
        config=config,
    )

    # 2. Compose feature map and ansatz
    circuit = encoding.circuit.copy()
    circuit.barrier()
    circuit.compose(ansatz.circuit, inplace=True)

    # 3. Construct observable
    if config.observable == "specific_z":
        observable = SparsePauliOp.from_sparse_list(
            [("Z", [config.observable_qubit], 1.0)],
            num_qubits=encoding.num_qubits,
        )
    else:
        observable = SparsePauliOp(
            make_z_observable(
                encoding.num_qubits,
                config.observable,
            )
        )

    # 4. Verify parameter consistency
    expected_parameters = set(encoding.feature_parameters) | set(
        ansatz.weight_parameters
    )

    if set(circuit.parameters) != expected_parameters:
        raise ValueError(
            "Circuit parameters do not match feature and " "weight parameters."
        )

    # 5. Compute the parameter mapping only once
    parameter_order = list(circuit.parameters)

    parameter_positions = {
        parameter: index for index, parameter in enumerate(parameter_order)
    }

    feature_indices = np.array(
        [parameter_positions[parameter] for parameter in encoding.feature_parameters],
        dtype=int,
    )

    weight_indices = np.array(
        [parameter_positions[parameter] for parameter in ansatz.weight_parameters],
        dtype=int,
    )

    # 6. Return complete circuit
    result = VQCCircuit(
        circuit=circuit,
        observable=observable,
        feature_parameters=encoding.feature_parameters,
        weight_parameters=ansatz.weight_parameters,
        num_features=encoding.num_features,
        num_qubits=encoding.num_qubits,
        encoding=encoding.encoding,
        angle_factors=encoding.angle_factors,
        feature_indices=feature_indices,
        weight_indices=weight_indices,
        encoding_circuit=encoding.circuit.copy(),
        ansatz_circuit=ansatz.circuit.copy(),
        evaluation_backend=config.evaluation_backend,
    )

    if config.verbose:
        print("\n--- VQC CIRCUIT ---")
        print(f"Encoding:          {config.encoding}")
        print(f"Ansatz:            {config.ansatz}")
        print(f"Observable:        {config.observable}")
        print(f"Number of qubits:  {result.num_qubits}")
        print(f"Input parameters:  {len(result.feature_parameters)}")
        print(f"Trainable weights: {len(result.weight_parameters)}")
        print(f"Circuit depth:     {result.circuit.depth()}")

    return result


def build_parameter_matrix(
    X: np.ndarray,
    weights: np.ndarray,
    vqc: VQCCircuit,
) -> np.ndarray:
    """
    Assemble encoding-ready features and trainable weights
    in the circuit's parameter order.

    Uses parameter indices precomputed during circuit
    construction to avoid repeated dictionary creation.
    """
    X = np.asarray(X, dtype=float)
    weights = np.asarray(weights, dtype=float).reshape(-1)

    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")

    if X.shape[1] != vqc.num_features:
        raise ValueError(
            f"Expected {vqc.num_features} features, " f"received {X.shape[1]}."
        )

    if weights.size != vqc.num_weights:
        raise ValueError(
            f"Expected {vqc.num_weights} weights, " f"received {weights.size}."
        )

    if not np.all(np.isfinite(X)):
        raise ValueError("X contains non-finite values.")

    if not np.all(np.isfinite(weights)):
        raise ValueError("Weights contain non-finite values.")

    parameter_matrix = np.empty(
        (X.shape[0], vqc.circuit.num_parameters),
        dtype=float,
    )

    parameter_matrix[:, vqc.feature_indices] = X
    parameter_matrix[:, vqc.weight_indices] = weights

    return parameter_matrix


@dataclass(frozen=True)
class CachedStateEvaluator:
    """Precomputed feature states for exact, batched noiseless evaluation.

    For each parameter vector, the small ansatz unitary is constructed once
    and applied to the full (n_samples, 2**num_qubits) state matrix.
    """

    states: np.ndarray
    ansatz_circuit: QuantumCircuit
    weight_parameters: ParameterVector
    observable_diagonal: np.ndarray

    def expectation_values(self, weights: np.ndarray) -> np.ndarray:
        weights = np.asarray(weights, dtype=float).reshape(-1)
        if (
            len(weights) != len(self.weight_parameters)
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Invalid or non-finite VQC weights.")
        bound = self.ansatz_circuit.assign_parameters(
            dict(zip(self.weight_parameters, weights)), inplace=False
        )
        # Once per optimizer evaluation, not once per training observation.
        unitary = Operator(bound).data
        evolved = self.states @ unitary.T
        expectations = np.abs(evolved) ** 2 @ self.observable_diagonal
        return np.asarray(expectations, dtype=float).reshape(-1)


def prepare_cached_state_evaluator(
    X: np.ndarray,
    vqc: VQCCircuit,
    *,
    max_unitary_qubits: int = 10,
) -> CachedStateEvaluator:
    """Cache the encoded states. Call once before optimization.

    The dense-unitary path is intended for small, noiseless statevectors;
    use the estimator backend for larger circuits or noisy hardware.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != vqc.num_features or not np.isfinite(X).all():
        raise ValueError("Invalid encoding-ready feature matrix.")
    if vqc.num_qubits > max_unitary_qubits:
        raise ValueError(
            f"cached_state uses a dense ansatz matrix and supports at most "
            f"{max_unitary_qubits} qubits; use the estimator backend instead."
        )
    if vqc.ansatz_circuit is None or vqc.encoding_circuit is None:
        raise ValueError("Rebuild VQC with build_vqc_circuit() to enable caching.")
    dimension = 1 << vqc.num_qubits
    if vqc.encoding == "amplitude":
        if X.shape[1] > dimension or not np.allclose(
            np.linalg.norm(X, axis=1), 1.0, rtol=1e-8, atol=1e-8
        ):
            raise ValueError(
                "Amplitude encoding needs normalized vectors within state dimension."
            )
        states = np.zeros((len(X), dimension), dtype=complex)
        states[:, : X.shape[1]] = X
    else:
        states = np.empty((len(X), dimension), dtype=complex)
        for i, sample in enumerate(X):
            bound_encoder = vqc.encoding_circuit.assign_parameters(
                dict(zip(vqc.feature_parameters, sample)), inplace=False
            )
            states[i] = Statevector.from_instruction(bound_encoder).data

    observable = vqc.observable.to_matrix()
    diagonal = np.diag(observable)
    if not np.allclose(observable, np.diag(diagonal), rtol=0, atol=1e-12):
        raise ValueError("cached_state currently supports diagonal observables only.")
    if not np.allclose(diagonal.imag, 0, rtol=0, atol=1e-12):
        raise ValueError("Observable must be Hermitian and real diagonal.")
    return CachedStateEvaluator(
        states=states,
        ansatz_circuit=vqc.ansatz_circuit,
        weight_parameters=vqc.weight_parameters,
        observable_diagonal=diagonal.real,
    )


def expectation_values(
    X: np.ndarray,
    weights: np.ndarray,
    vqc: VQCCircuit,
    estimator: StatevectorEstimator | None = None,
    chunk_size: int | None = None,
    *,
    backend: EvaluationBackend | None = None,
    cached_evaluator: CachedStateEvaluator | None = None,
) -> np.ndarray:
    """
    Evaluate VQC observable expectations for encoded samples.

    X must already have passed through encode_vqc_data().
    The estimator is created externally and can be reused.
    """
    active_backend = backend or vqc.evaluation_backend
    if active_backend not in ("estimator", "cached_state"):
        raise ValueError(f"Unknown evaluation backend: {active_backend!r}")
    if cached_evaluator is not None and active_backend != "cached_state":
        raise ValueError("cached_evaluator requires backend='cached_state'.")
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")

    if chunk_size is not None and chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    n_samples = len(X)

    if n_samples == 0:
        return np.empty(0, dtype=float)

    if active_backend == "cached_state":
        cache = cached_evaluator or prepare_cached_state_evaluator(X, vqc)
        if cache.states.shape[0] != n_samples:
            raise ValueError("Cached states do not match sample count.")
        return cache.expectation_values(weights)

    if estimator is None:
        estimator = StatevectorEstimator()

    if chunk_size is None:
        chunk_size = n_samples

    values = np.empty(n_samples, dtype=float)

    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)

        parameters = build_parameter_matrix(
            X[start:stop],
            weights,
            vqc,
        )

        pub = (
            vqc.circuit,
            vqc.observable,
            parameters,
        )

        result = estimator.run([pub]).result()

        chunk_values = np.asarray(
            result[0].data.evs,
            dtype=float,
        ).reshape(-1)

        if chunk_values.size != stop - start:
            raise RuntimeError(
                "Estimator returned an unexpected number " "of expectation values."
            )

        values[start:stop] = chunk_values

    if not np.all(np.isfinite(values)):
        raise ValueError("Estimator returned non-finite expectation values.")

    return values


def predict_probabilities(
    X: np.ndarray,
    weights: np.ndarray,
    vqc: VQCCircuit,
    estimator: StatevectorEstimator | None = None,
    chunk_size: int | None = None,
    *,
    backend: EvaluationBackend | None = None,
    cached_evaluator: CachedStateEvaluator | None = None,
) -> np.ndarray:
    """Predict class-1 probabilities from VQC expectations."""

    exp_values = expectation_values(
        X=X,
        weights=weights,
        vqc=vqc,
        estimator=estimator,
        chunk_size=chunk_size,
        backend=backend,
        cached_evaluator=cached_evaluator,
    )

    probabilities = (1.0 - exp_values) / 2.0

    return np.clip(
        probabilities,
        1e-10,
        1.0 - 1e-10,
    )


def initialize_vqc_weights(
    vqc: VQCCircuit,
    config: VQCConfig,
) -> np.ndarray:
    """Generate reproducible initial variational weights."""

    rng = np.random.default_rng(config.random_state)

    weights = rng.uniform(
        low=-np.pi,
        high=np.pi,
        size=vqc.num_weights,
    )

    _vprint(
        config.verbose,
        "\n--- VQC WEIGHT INITIALIZATION ---",
    )
    _vprint(config.verbose, f"Number of weights: {len(weights)}")
    _vprint(config.verbose, f"Random seed:       {config.random_state}")
    _vprint(config.verbose, "Initialization:    Uniform [-pi, pi]")

    return weights


def make_vqc_objective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    vqc: VQCCircuit,
    estimator: StatevectorEstimator | None,
    tracker: VQCLossTracker,
    *,
    chunk_size: int | None = None,
    verbose: bool = False,
    cached_evaluator: CachedStateEvaluator | None = None,
) -> Callable[[np.ndarray], float]:
    """
    Create a full-batch VQC training objective.

    X_train must already be encoding-ready.
    The returned function accepts only the weight vector.
    """
    X_train = np.asarray(X_train, dtype=float).copy()
    y_train = np.asarray(y_train).reshape(-1).copy()

    if X_train.ndim != 2:
        raise ValueError("X_train must be two-dimensional.")

    if X_train.shape[0] == 0:
        raise ValueError("Training data must not be empty.")

    if X_train.shape[0] != len(y_train):
        raise ValueError("Training features and labels must align.")

    if X_train.shape[1] != vqc.num_features:
        raise ValueError("Incorrect number of input features.")

    if not np.all(np.isfinite(X_train)):
        raise ValueError("Training features contain non-finite values.")

    if not np.all(np.isin(y_train, [0, 1])):
        raise ValueError("Training labels must be binary.")

    # Also cache once when users construct the objective directly, outside fit_vqc.
    if vqc.evaluation_backend == "cached_state" and cached_evaluator is None:
        cached_evaluator = prepare_cached_state_evaluator(X_train, vqc)

    def objective(weights: np.ndarray) -> float:
        probabilities = predict_probabilities(
            X=X_train,
            weights=weights,
            vqc=vqc,
            estimator=estimator,
            chunk_size=chunk_size,
            cached_evaluator=cached_evaluator,
        )

        loss = float(
            log_loss(
                y_train,
                probabilities,
                labels=[0, 1],
            )
        )

        tracker.record(loss, weights, verbose=verbose)

        return loss

    return objective


def fit_vqc(
    X_train: np.ndarray,
    y_train: np.ndarray,
    vqc: VQCCircuit,
    config: VQCConfig,
    *,
    estimator: StatevectorEstimator | None = None,
    chunk_size: int | None = None,
    initial_weights: np.ndarray | None = None,
) -> VQCTrainingResult:
    """
    Train the VQC using full-batch COBYLA or SPSA.

    Parameters
    ----------
    X_train:
        Training features already transformed with
        encode_vqc_data().
    y_train:
        Binary training labels.
    vqc:
        Constructed VQC circuit and observable.
    config:
        VQC optimization settings.
    estimator:
        Optional reusable StatevectorEstimator.
    chunk_size:
        Maximum number of observations per estimator call.
    initial_weights:
        Optional initial weight vector. When omitted, weights
        are generated using config.random_state.

    Returns
    -------
    VQCTrainingResult
        Optimized weights, loss history and optimizer metadata.
    """

    # --------------------------------------------------
    # 1. Validate configuration
    # --------------------------------------------------
    if config.optimizer not in ("cobyla", "spsa"):
        raise ValueError(f"Unknown VQC optimizer: {config.optimizer!r}")

    if config.maxiter < 1:
        raise ValueError("maxiter must be positive.")

    if config.tolerance <= 0:
        raise ValueError("tolerance must be positive.")
    if config.early_stopping_threshold < 0:
        raise ValueError("early_stopping_threshold must be non-negative.")
    if config.early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be positive.")
    if config.early_stopping_interval < 1:
        raise ValueError("early_stopping_interval must be positive.")
    if config.evaluation_backend != vqc.evaluation_backend:
        raise ValueError(
            "VQC model and configuration evaluation backends do not match."
        )
    if config.evaluation_backend not in ("estimator", "cached_state"):
        raise ValueError("Unknown evaluation backend.")

    # --------------------------------------------------
    # 2. Initialize estimator and weights
    # --------------------------------------------------
    if estimator is None and config.evaluation_backend == "estimator":
        estimator = StatevectorEstimator()

    if initial_weights is None:
        initial_weights = initialize_vqc_weights(
            vqc,
            config,
        )

    initial_weights = (
        np.asarray(
            initial_weights,
            dtype=float,
        )
        .reshape(-1)
        .copy()
    )

    if initial_weights.size != vqc.num_weights:
        raise ValueError(
            f"Expected {vqc.num_weights} initial weights, "
            f"received {initial_weights.size}."
        )

    if not np.all(np.isfinite(initial_weights)):
        raise ValueError("Initial weights must be finite.")

    # --------------------------------------------------
    # 3. Build objective and loss tracker
    # --------------------------------------------------
    tracker = VQCLossTracker(
        early_stopping=config.early_stopping,
        threshold=config.early_stopping_threshold,
        patience=config.early_stopping_patience,
        check_interval=config.early_stopping_interval,
    )
    cached_evaluator = (
        prepare_cached_state_evaluator(X_train, vqc)
        if config.evaluation_backend == "cached_state"
        else None
    )

    objective = make_vqc_objective(
        X_train=X_train,
        y_train=y_train,
        vqc=vqc,
        estimator=estimator,
        tracker=tracker,
        chunk_size=chunk_size,
        verbose=config.verbose,
        cached_evaluator=cached_evaluator,
    )

    _vprint(
        config.verbose,
        "\n--- VQC OPTIMIZATION ---",
    )
    _vprint(config.verbose, f"Backend:            {config.evaluation_backend}")
    _vprint(config.verbose, f"Optimizer:          {config.optimizer}")
    _vprint(config.verbose, f"Maximum iterations: {config.maxiter}")
    _vprint(config.verbose, f"Early stopping:     {config.early_stopping}")
    if config.early_stopping:
        _vprint(
            config.verbose,
            "Plateau criterion:  "
            f"|delta BCE| < {config.early_stopping_threshold}, "
            f"patience {config.early_stopping_patience}, "
            f"check every {config.early_stopping_interval} evaluations",
        )
    _vprint(config.verbose, f"Training samples:   {len(X_train)}")
    _vprint(config.verbose, f"Trainable weights:  {vqc.num_weights}")

    # --------------------------------------------------
    # 4. COBYLA
    # --------------------------------------------------
    optimization_result = None
    try:
        if config.optimizer == "cobyla":

            optimization_result = minimize(
                fun=objective,
                x0=initial_weights,
                method="COBYLA",
                tol=config.tolerance,
                options={
                    "maxiter": config.maxiter,
                },
            )

        # --------------------------------------------------
        # 5. SPSA
        # --------------------------------------------------
        else:
            # Reproduce random perturbations for the same seed.
            algorithm_globals.random_seed = config.random_state

            optimizer = SPSA(
                maxiter=config.maxiter,
                blocking=True,
                trust_region=True,
                resamplings=2,
                last_avg=10,
            )

            optimization_result = optimizer.minimize(
                fun=objective,
                x0=initial_weights,
            )
    except VQCEarlyStopping:
        # The tracker already contains the triggering loss and the best point.
        pass

    # --------------------------------------------------
    # 6. Extract optimization results
    # --------------------------------------------------
    if tracker.stopped_early:
        if tracker.best_weights is None or not np.isfinite(tracker.best_loss):
            raise RuntimeError(
                "Early stopping occurred before a valid loss was recorded."
            )
        optimal_weights = tracker.best_weights.copy()
        final_loss = float(tracker.best_loss)
        success = True
        n_iterations = None
        message = tracker.stopping_message
    else:
        if optimization_result is None:
            raise RuntimeError("The optimizer returned no result.")
        optimal_weights = np.asarray(
            optimization_result.x,
            dtype=float,
        ).copy()
        final_loss = float(optimization_result.fun)
        success = getattr(optimization_result, "success", None)
        n_iterations = getattr(optimization_result, "nit", None)
        message = getattr(optimization_result, "message", None)

    result = VQCTrainingResult(
        optimal_weights=optimal_weights,
        initial_weights=initial_weights,
        final_loss=final_loss,
        loss_history=np.asarray(
            tracker.losses,
            dtype=float,
        ),
        optimizer=config.optimizer,
        optimization_success=(bool(success) if success is not None else None),
        n_function_evaluations=tracker.evaluation_count,
        n_iterations=(int(n_iterations) if n_iterations is not None else None),
        optimization_message=(str(message) if message is not None else None),
        stopped_early=tracker.stopped_early,
    )

    # --------------------------------------------------
    # 7. Verbose summary
    # --------------------------------------------------
    _vprint(
        config.verbose,
        "\n--- VQC TRAINING RESULTS ---",
    )
    _vprint(config.verbose, f"Optimizer:            {result.optimizer}")
    _vprint(config.verbose, f"Final BCE loss:       {result.final_loss:.6f}")
    _vprint(
        config.verbose,
        f"Function evaluations: {result.n_function_evaluations}",
    )
    _vprint(
        config.verbose,
        f"Optimizer iterations: {result.n_iterations}",
    )
    _vprint(
        config.verbose,
        f"Optimization success: {result.optimization_success}",
    )
    _vprint(config.verbose, f"Stopped early:        {result.stopped_early}")
    if result.optimization_message:
        _vprint(config.verbose, f"Message:              {result.optimization_message}")

    return result


def evaluate_vqc(
    vqc: VQCCircuit,
    weights: np.ndarray,
    X,
    y,
    formulas,
    *,
    subset: str,
    estimator: StatevectorEstimator | None = None,
    chunk_size: int | None = None,
    verbose: bool = False,
) -> VQCEvaluation:
    """
    Evaluate a trained VQC on exactly one dataset subset.

    X must already have passed through encode_vqc_data().
    No fitting or weight optimization takes place here.
    """

    if subset not in {"train", "val", "test"}:
        raise ValueError("subset must be 'train', 'val', or 'test'.")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int).ravel()
    formulas = np.asarray(formulas).ravel()

    if X.ndim != 2:
        raise ValueError("X must be two-dimensional.")

    if not (len(X) == len(y) == len(formulas)):
        raise ValueError("X, y and formulas must have matching rows.")

    if len(X) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("Labels must be binary.")

    if estimator is None and vqc.evaluation_backend == "estimator":
        estimator = StatevectorEstimator()

    # 1. Evaluate probabilities
    y_score = predict_probabilities(
        X=X,
        weights=weights,
        vqc=vqc,
        estimator=estimator,
        chunk_size=chunk_size,
    )

    # 2. Predicted labels
    y_pred = (y_score >= 0.5).astype(int)

    # 3. Classification metrics
    metrics = {
        "accuracy": float(accuracy_score(y, y_pred)),
        "bce": float(log_loss(y, y_score, labels=[0, 1])),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
    }

    # ROC-AUC is undefined for a single-class subset.
    if np.unique(y).size == 2:
        metrics["roc_auc"] = float(roc_auc_score(y, y_score))
        metrics["pr_auc"] = float(average_precision_score(y, y_score))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    # 4. Per-sample prediction table
    predictions = pd.DataFrame(
        {
            "formula": formulas,
            "true_label": y,
            "pred_label": y_pred,
            "prob_label_1": y_score,
        }
    )

    predictions["correct"] = predictions["true_label"] == predictions["pred_label"]

    predictions = predictions.sort_values("prob_label_1").reset_index(drop=True)

    # 5. Reporting
    if verbose:
        print(f"\n--- VQC {subset.upper()} ---")
        print(f"Observations: {len(y)}")

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

    return VQCEvaluation(
        subset=subset,
        y_pred=y_pred,
        y_score=y_score,
        metrics=metrics,
        predictions=predictions,
    )
