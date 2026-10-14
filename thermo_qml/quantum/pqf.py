from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import combinations, product
from math import ceil, comb, log2
from typing import Literal

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from qiskit.circuit import ParameterVector, QuantumCircuit
from qiskit.circuit.library import zz_feature_map
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_machine_learning.circuit.library import raw_feature_vector
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EncodingType = Literal[
    "angle",  # Angle encoding: # qubits = # features
    "zz",  # ZZ feature map: # qubits = # features
    "dense_angle",  # Dense angle encoding: # qubits = # features / 2
    "dense_zz",  # Dense ZZ feature map: # qubits = # features / 2
    "amplitude",  # Amplitude encoding: # qubits = ceil( log2( # features ) )
]

ObservableType = Literal[
    "last_z",  # Z on qubit q=0, i.e. II...IZ
    "all_z",  # Z on all qubits, i.e. ZZ...ZZ
    "pauli_expansion",  # Complete Pauli expansion up to max_Pauli_weight (1 or 2), excluding the identity
]

ProjectedClassicalModel = Literal[
    "logistic_regression",
    "gradient_boosting",
]

ALLOWED_OBSERVABLES = [
    "last_z",
    "all_z",
    "pauli_expansion",
]


@dataclass(frozen=True)
class PQFConfig:
    encoding: EncodingType = "amplitude"

    normalization_margin: float = 0.10
    clip_normalized: bool = True

    observable: ObservableType = "pauli_expansion"
    max_pauli_weight: int = 2

    projected_classical_model: ProjectedClassicalModel = "logistic_regression"
    projected_max_iter: int = 1000

    random_state: int = 42
    verbose: bool = False

    projection_n_jobs: int = 1
    projection_chunk_size: int = 128


@dataclass(frozen=True)
class ExpandedMinMaxScaler:
    feature_min: np.ndarray
    feature_max: np.ndarray
    expanded_min: np.ndarray
    expanded_max: np.ndarray
    safe_expanded_range: np.ndarray
    clip_normalized: bool = False


@dataclass(frozen=True)
class PQFEncoding:
    circuit: QuantumCircuit
    feature_vector: ParameterVector
    num_features: int
    num_qubits: int
    X_train_encoded: np.ndarray
    X_val_encoded: np.ndarray
    X_test_encoded: np.ndarray
    amplitude_block: QuantumCircuit | None = None


@dataclass(frozen=True)
class PQFObservables:
    observables: list[SparsePauliOp]
    pauli_strings: list[str]
    layer_sizes: dict[int, int]


@dataclass(frozen=True)
class PQFResult:
    model: Pipeline

    # Predictions and scores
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

    # Per-sample predictions
    predictions_train: pd.DataFrame
    predictions_val: pd.DataFrame
    predictions_test: pd.DataFrame


def _vprint(verbose: bool, *args, **kwargs) -> None:
    """Print only when verbose=True."""
    if verbose:
        print(*args, **kwargs)


def normalize_pqf_data(
    X_train,
    X_val,
    X_test,
    config: PQFConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ExpandedMinMaxScaler]:
    """
    Normalize PQF inputs using training-set bounds expanded on both sides.

    The default config.normalization_margin=0.10 reproduces the notebook logic:
    the original feature range is expanded by 10% below and 10% above.
    """
    X_train_array = np.asarray(X_train, dtype=float)
    X_val_array = np.asarray(X_val, dtype=float)
    X_test_array = np.asarray(X_test, dtype=float)

    for name, X in (
        ("X_train", X_train_array),
        ("X_val", X_val_array),
        ("X_test", X_test_array),
    ):
        if X.ndim != 2:
            raise ValueError(f"{name} must be a two-dimensional array.")

        if X.shape[1] != X_train_array.shape[1]:
            raise ValueError(
                f"{name} has {X.shape[1]} features, "
                f"expected {X_train_array.shape[1]}."
            )

    if X_train_array.shape[0] == 0:
        raise ValueError("Training data cannot be empty.")

    feature_min = np.min(X_train_array, axis=0)
    feature_max = np.max(X_train_array, axis=0)

    feature_range = feature_max - feature_min

    expanded_min = feature_min - config.normalization_margin * feature_range
    expanded_max = feature_max + config.normalization_margin * feature_range
    expanded_range = expanded_max - expanded_min

    safe_expanded_range = np.where(
        np.isclose(expanded_range, 0.0),
        1.0,
        expanded_range,
    )

    X_train_normalized = (X_train_array - expanded_min) / safe_expanded_range

    X_val_normalized = (X_val_array - expanded_min) / safe_expanded_range

    X_test_normalized = (X_test_array - expanded_min) / safe_expanded_range

    n_train_outside = _count_values_outside_unit_interval(X_train_normalized)
    n_val_outside = _count_values_outside_unit_interval(X_val_normalized)
    n_test_outside = _count_values_outside_unit_interval(X_test_normalized)

    _vprint(
        config.verbose,
        "\n=== PQF NORMALIZATION ===",
    )
    _vprint(
        config.verbose,
        f"Normalization margin: {config.normalization_margin:.2f}",
    )
    _vprint(
        config.verbose,
        f"Values outside [0, 1] — train: {n_train_outside}, "
        f"val: {n_val_outside}, test: {n_test_outside}",
    )

    if config.clip_normalized:
        X_train_normalized = np.clip(X_train_normalized, 0.0, 1.0)
        X_val_normalized = np.clip(X_val_normalized, 0.0, 1.0)
        X_test_normalized = np.clip(X_test_normalized, 0.0, 1.0)

    scaler = ExpandedMinMaxScaler(
        feature_min=feature_min,
        feature_max=feature_max,
        expanded_min=expanded_min,
        expanded_max=expanded_max,
        safe_expanded_range=safe_expanded_range,
        clip_normalized=config.clip_normalized,
    )

    return (
        X_train_normalized,
        X_val_normalized,
        X_test_normalized,
        scaler,
    )


def _count_values_outside_unit_interval(X) -> int:
    """Count normalized values outside [0, 1]."""
    X = np.asarray(X, dtype=float)
    return int(np.sum((X < 0.0) | (X > 1.0)))


def build_pqf_encoder(
    X_train_normalized,
    X_val_normalized,
    X_test_normalized,
    config: PQFConfig,
) -> PQFEncoding:
    """
    Build the PQF quantum feature encoder and encode train/test inputs.
    """
    X_train_normalized = np.asarray(X_train_normalized, dtype=float)
    X_val_normalized = np.asarray(X_val_normalized, dtype=float)
    X_test_normalized = np.asarray(X_test_normalized, dtype=float)

    for name, X in (
        ("X_train", X_train_normalized),
        ("X_val", X_val_normalized),
        ("X_test", X_test_normalized),
    ):
        if X.ndim != 2:
            raise ValueError(f"{name} must be two-dimensional.")

        if X.shape[1] != X_train_normalized.shape[1]:
            raise ValueError(f"{name} has an unexpected feature count.")

    num_features = X_train_normalized.shape[1]

    if X_test_normalized.shape[1] != num_features:
        raise ValueError(
            "Training and test sets must have the same number of features."
        )

    amplitude_block = None

    # --------------------------------------------------
    # Angle encoding
    # --------------------------------------------------
    if config.encoding == "angle":
        num_qubits = num_features

        circuit = QuantumCircuit(num_qubits)
        feature_vector = ParameterVector("Data", length=num_features)

        for q in range(num_qubits):
            circuit.ry(feature_vector[q], q)

        X_train_encoded = X_train_normalized * np.pi
        X_val_encoded = X_val_normalized * np.pi
        X_test_encoded = X_test_normalized * np.pi

    # --------------------------------------------------
    # ZZ feature map
    # --------------------------------------------------
    elif config.encoding == "zz":
        num_qubits = num_features

        circuit = QuantumCircuit(num_qubits)
        feature_vector = ParameterVector("Data", length=num_features)

        zz_map = zz_feature_map(
            feature_dimension=num_qubits,
            reps=1,
            entanglement="linear",
            alpha=np.pi,
            parameter_prefix="Data",
        )

        zz_map = zz_map.assign_parameters(
            {
                parameter: feature_vector[q]
                for q, parameter in enumerate(zz_map.parameters)
            }
        )

        circuit.compose(zz_map, inplace=True)

        _add_ring_entanglement(circuit)

        X_train_encoded = X_train_normalized * np.pi
        X_val_encoded = X_val_normalized * np.pi
        X_test_encoded = X_test_normalized * np.pi

    # --------------------------------------------------
    # Dense angle encoding
    # --------------------------------------------------
    elif config.encoding == "dense_angle":
        if num_features % 2 != 0:
            raise ValueError(
                "Dense-angle encoding requires an even number of features."
            )

        num_qubits = num_features // 2

        circuit = QuantumCircuit(num_qubits)
        feature_vector = ParameterVector("Data", length=num_features)

        for q in range(num_qubits):
            circuit.rx(feature_vector[2 * q], q)
            circuit.ry(feature_vector[2 * q + 1], q)

        angle_factors = np.tile(
            [np.pi, 2.0 * np.pi],
            num_qubits,
        )

        X_train_encoded = X_train_normalized * angle_factors
        X_val_encoded = X_val_normalized * angle_factors
        X_test_encoded = X_test_normalized * angle_factors

    # --------------------------------------------------
    # Dense ZZ encoding
    # --------------------------------------------------
    elif config.encoding == "dense_zz":
        if num_features % 2 != 0:
            raise ValueError(
                "Dense ZZ feature map requires an even number of features."
            )

        num_qubits = num_features // 2

        circuit = QuantumCircuit(num_qubits)
        feature_vector = ParameterVector("Data", length=num_features)

        zz_map_first = zz_feature_map(
            feature_dimension=num_qubits,
            reps=1,
            entanglement="linear",
            alpha=2,
            parameter_prefix="DataA",
        )

        zz_map_first = zz_map_first.assign_parameters(
            {
                parameter: feature_vector[q]
                for q, parameter in enumerate(zz_map_first.parameters)
            }
        )

        circuit.compose(zz_map_first, inplace=True)
        circuit.barrier()

        zz_map_second = zz_feature_map(
            feature_dimension=num_qubits,
            reps=1,
            entanglement="linear",
            alpha=2,
            parameter_prefix="DataB",
        )

        zz_map_second = zz_map_second.assign_parameters(
            {
                parameter: feature_vector[num_qubits + q]
                for q, parameter in enumerate(zz_map_second.parameters)
            }
        )

        circuit.compose(zz_map_second, inplace=True)

        _add_ring_entanglement(circuit)

        angle_factors = np.tile(
            [np.pi, np.pi],
            num_qubits,
        )

        X_train_encoded = X_train_normalized * angle_factors
        X_val_encoded = X_val_normalized * angle_factors
        X_test_encoded = X_test_normalized * angle_factors

    # --------------------------------------------------
    # Amplitude encoding
    # --------------------------------------------------
    elif config.encoding == "amplitude":
        if num_features < 1:
            raise ValueError("At least one feature is required.")

        num_qubits = ceil(log2(num_features))
        num_amplitudes = 2**num_qubits

        circuit = QuantumCircuit(num_qubits)
        amplitude_block = raw_feature_vector(num_amplitudes)
        feature_vector = ParameterVector(
            "Data",
            length=num_features,
        )

        block_parameters = list(amplitude_block.parameters)

        parameter_mapping = {
            parameter: (feature_vector[index] if index < len(feature_vector) else 0.0)
            for index, parameter in enumerate(block_parameters)
        }

        amplitude_block = amplitude_block.assign_parameters(parameter_mapping)

        circuit.compose(
            amplitude_block,
            qubits=range(num_qubits),
            inplace=True,
        )

        X_train_encoded = _l2_normalize_rows(X_train_normalized)
        X_val_encoded = _l2_normalize_rows(X_val_normalized)
        X_test_encoded = _l2_normalize_rows(X_test_normalized)

        train_encoded_norms = np.linalg.norm(
            X_train_encoded,
            axis=1,
        )
        val_encoded_norms = np.linalg.norm(
            X_val_encoded,
            axis=1,
        )
        test_encoded_norms = np.linalg.norm(
            X_test_encoded,
            axis=1,
        )

        if not np.allclose(
            train_encoded_norms,
            1.0,
        ):
            raise RuntimeError(
                "Amplitude-encoded training samples " "are not L2-normalized."
            )
        if not np.allclose(val_encoded_norms, 1.0):
            raise RuntimeError(
                "Amplitude-encoded validation samples are not L2-normalized."
            )
        if not np.allclose(
            test_encoded_norms,
            1.0,
        ):
            raise RuntimeError(
                "Amplitude-encoded test samples " "are not L2-normalized."
            )

        _vprint(
            config.verbose,
            "Amplitude normalization check: passed",
        )

    else:
        raise ValueError(f"Unknown PQF encoding: {config.encoding!r}")

    circuit.barrier()

    _vprint(
        config.verbose,
        "\n=== PQF ENCODER ===",
    )

    _vprint(
        config.verbose,
        f"Encoding: {config.encoding}",
    )

    _vprint(
        config.verbose,
        f"Number of features: {num_features}",
    )

    _vprint(
        config.verbose,
        f"Number of qubits: {num_qubits}",
    )

    _vprint(
        config.verbose,
        f"Circuit parameters: {circuit.num_parameters}",
    )

    if circuit.num_parameters != num_features:
        raise RuntimeError(
            "Encoder parameter count does not match "
            "the number of input features: "
            f"{circuit.num_parameters} != {num_features}."
        )

    return PQFEncoding(
        circuit=circuit,
        feature_vector=feature_vector,
        num_features=num_features,
        num_qubits=num_qubits,
        X_train_encoded=X_train_encoded,
        X_val_encoded=X_val_encoded,
        X_test_encoded=X_test_encoded,
        amplitude_block=amplitude_block,
    )


def _add_ring_entanglement(circuit: QuantumCircuit) -> None:
    """
    Produce an additional CNOT entanglement pattern.
    """
    num_qubits = circuit.num_qubits

    if num_qubits == 2:
        circuit.cx(0, 1)

    elif num_qubits > 2:
        for q in range(num_qubits):
            circuit.cx(q, (q + 1) % num_qubits)


def _l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    """L2-normalize rows for amplitude encoding."""
    X = np.asarray(X, dtype=float)

    norms = np.linalg.norm(
        X,
        axis=1,
        keepdims=True,
    )

    if np.any(np.isclose(norms, 0.0)):
        raise ValueError("Amplitude encoding cannot be applied to a zero-norm sample.")

    return X / norms


def build_pqf_observables(
    num_qubits: int,
    config: PQFConfig,
) -> PQFObservables:
    """
    Build the observables used to generate projected quantum features.
    """
    if num_qubits < 1:
        raise ValueError("num_qubits must be at least 1.")

    _vprint(
        config.verbose,
        "\n=== PQF OBSERVABLES ===",
    )

    _vprint(
        config.verbose,
        f"Observable type: {config.observable}",
    )

    _vprint(
        config.verbose,
        f"Number of qubits: {num_qubits}",
    )

    if config.observable == "last_z":
        pauli_strings = ["I" * (num_qubits - 1) + "Z"]
        layer_sizes = {}

        _vprint(
            config.verbose,
            f"Observable: {pauli_strings[0]}",
        )

    elif config.observable == "all_z":
        pauli_strings = ["Z" * num_qubits]
        layer_sizes = {}

        _vprint(
            config.verbose,
            f"Observable: {pauli_strings[0]}",
        )

    elif config.observable == "pauli_expansion":
        if config.max_pauli_weight not in (1, 2):
            raise ValueError("max_pauli_weight must currently be 1 or 2.")

        pauli_axes = ("X", "Y", "Z")
        pauli_strings = []
        layer_sizes = {}

        for weight in range(
            1,
            min(config.max_pauli_weight, num_qubits) + 1,
        ):
            layer_strings = []

            for qubits in combinations(
                range(num_qubits),
                weight,
            ):
                for operators in product(
                    pauli_axes,
                    repeat=weight,
                ):
                    pauli_string = ["I"] * num_qubits

                    for qubit, operator in zip(
                        qubits,
                        operators,
                    ):
                        # Qiskit uses q=0 as the rightmost
                        # character in a Pauli string.
                        pauli_string[num_qubits - qubit - 1] = operator

                    layer_strings.append("".join(pauli_string))

            pauli_strings.extend(layer_strings)
            layer_sizes[weight] = len(layer_strings)

        expected_num_observables = sum(
            3**weight * comb(num_qubits, weight)
            for weight in range(
                1,
                min(config.max_pauli_weight, num_qubits) + 1,
            )
        )

        if len(pauli_strings) != expected_num_observables:
            raise RuntimeError(
                "Unexpected number of observables: "
                f"obtained {len(pauli_strings)}, "
                f"expected {expected_num_observables}."
            )

        _vprint(
            config.verbose,
            "Maximum Pauli weight:",
            config.max_pauli_weight,
        )

        for weight, size in layer_sizes.items():
            _vprint(
                config.verbose,
                f"Weight-{weight} observables: {size}",
            )

        _vprint(
            config.verbose,
            "Total number of observables:",
            len(pauli_strings),
        )

    else:
        raise ValueError(
            f"Unknown PQF observable: {config.observable!r}, Observable must be one of: {', '.join(ALLOWED_OBSERVABLES)}"
        )

    observables = [SparsePauliOp(pauli_string) for pauli_string in pauli_strings]

    return PQFObservables(
        observables=observables,
        pauli_strings=pauli_strings,
        layer_sizes=layer_sizes,
    )


def project_quantum_features_reference(
    X,
    *,
    circuit: QuantumCircuit,
    observables: list[SparsePauliOp],
    estimator: StatevectorEstimator | None = None,
    verbose=False,
    dataset_name="X",
) -> np.ndarray:
    """
    Compute one projected quantum feature per observable and sample.

    Returns
    -------
    np.ndarray
        Array with shape (num_samples, num_observables).
    """
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")

    if not observables:
        raise ValueError("At least one observable is required.")

    num_samples = X.shape[0]
    num_observables = len(observables)

    if X.shape[1] != circuit.num_parameters:
        raise ValueError(
            f"X contains {X.shape[1]} parameters per sample, "
            f"but the circuit expects "
            f"{circuit.num_parameters}."
        )

    if estimator is None:
        estimator = StatevectorEstimator()

    observable_array = [[observable] for observable in observables]

    pub = (
        circuit,
        observable_array,
        X,
    )

    result = estimator.run([pub]).result()[0]

    expectation_values = np.asarray(
        result.data.evs,
        dtype=float,
    )

    expected_shape = (
        num_observables,
        num_samples,
    )

    if expectation_values.shape != expected_shape:
        raise RuntimeError(
            "Unexpected Estimator output shape: "
            f"{expectation_values.shape}; "
            f"expected {expected_shape}."
        )

    projected_features = expectation_values.T

    _vprint(
        verbose,
        f"{dataset_name} encoded shape: {X.shape}",
    )

    _vprint(
        verbose,
        f"{dataset_name} projected shape: " f"{projected_features.shape}",
    )

    return projected_features


def _project_statevector_chunk(
    X_chunk: np.ndarray,
    circuit: QuantumCircuit,
    observables: list[SparsePauliOp],
    encoding: EncodingType | None,
) -> np.ndarray:
    """Project a chunk; construct each sample's state exactly once."""
    values = np.empty((len(X_chunk), len(observables)), dtype=float)
    amplitude = encoding == "amplitude"
    dimension = 1 << circuit.num_qubits

    for i, x in enumerate(X_chunk):
        if amplitude:
            # raw_feature_vector encodes normalized real inputs, zero-padded
            # to 2**num_qubits; no circuit simulation is necessary.
            state_data = np.zeros(dimension, dtype=complex)
            state_data[: len(x)] = x
            state = Statevector(state_data)
        else:
            bound = circuit.assign_parameters(x, inplace=False)
            state = Statevector.from_instruction(bound)

        for j, observable in enumerate(observables):
            values[i, j] = float(np.real(state.expectation_value(observable)))

    return values


def project_quantum_features(
    X,
    *,
    circuit: QuantumCircuit,
    observables: list[SparsePauliOp],
    estimator: StatevectorEstimator | None = None,
    verbose: bool = False,
    dataset_name: str = "X",
    encoding: EncodingType | None = None,
    n_jobs: int = 1,
    chunk_size: int = 128,
) -> np.ndarray:
    """Project samples to Pauli expectations, reusing one state per sample.

    Set encoding='amplitude' ONLY when X contains L2-normalized amplitude
    vectors built by build_pqf_encoder. Otherwise the circuit is simulated.
    Sample chunks are independently processed with joblib processes.

    The optional estimator argument is accepted for backward compatibility,
    but is not used. Use project_quantum_features_reference to compare against
    StatevectorEstimator's original broadcast implementation.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")
    if not observables:
        raise ValueError("At least one observable is required.")
    if X.shape[1] != circuit.num_parameters:
        raise ValueError(
            f"X contains {X.shape[1]} parameters per sample, "
            f"but the circuit expects {circuit.num_parameters}."
        )
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")
    if n_jobs == 0:
        raise ValueError("n_jobs must not be zero.")
    if encoding is not None and encoding not in (
        "angle",
        "zz",
        "dense_angle",
        "dense_zz",
        "amplitude",
    ):
        raise ValueError(f"Unsupported encoding: {encoding!r}")
    if any(op.num_qubits != circuit.num_qubits for op in observables):
        raise ValueError("Observable qubit count does not match the circuit.")
    if estimator is not None:
        warnings.warn(
            "The estimator argument is deprecated and ignored by the optimized "
            "projection; use project_quantum_features_reference for the "
            "original estimator calculation.",
            DeprecationWarning,
            stacklevel=2,
        )
    if encoding == "amplitude":
        if X.shape[1] > (1 << circuit.num_qubits):
            raise ValueError("Amplitude input exceeds the statevector dimension.")
        if not np.allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-10):
            raise ValueError("Amplitude inputs must be L2-normalized.")

    if not len(X):
        return np.empty((0, len(observables)), dtype=float)

    chunks = [X[i : i + chunk_size] for i in range(0, len(X), chunk_size)]
    if n_jobs == 1:
        results = [
            _project_statevector_chunk(chunk, circuit, observables, encoding)
            for chunk in chunks
        ]
    else:
        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_project_statevector_chunk)(chunk, circuit, observables, encoding)
            for chunk in chunks
        )

    projected = np.concatenate(results, axis=0)
    _vprint(verbose, f"{dataset_name} encoded shape: {X.shape}")
    _vprint(verbose, f"{dataset_name} projected shape: {projected.shape}")
    return projected


def make_projected_classifier(
    config: PQFConfig,
) -> Pipeline:
    """
    Create the classical classifier applied to projected quantum features.
    """
    _vprint(
        config.verbose,
        "\n=== PQF PROJECTED CLASSIFIER ===",
    )
    _vprint(
        config.verbose,
        f"Model: {config.projected_classical_model}",
    )

    if config.projected_classical_model == "logistic_regression":
        _vprint(
            config.verbose,
            f"Maximum iterations: {config.projected_max_iter}",
        )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=config.projected_max_iter,
                        random_state=config.random_state,
                    ),
                ),
            ]
        )

    if config.projected_classical_model == "gradient_boosting":
        return Pipeline(
            [
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=100,
                        learning_rate=0.05,
                        max_depth=3,
                        random_state=config.random_state,
                    ),
                ),
            ]
        )

    raise ValueError(
        f"Unknown projected classical model: {config.projected_classical_model!r}"
    )


def _evaluate(model, X, y, formulas):
    scores = model.predict_proba(X)[:, 1]
    predictions = (scores >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y, predictions),
        "bce": log_loss(y, scores, labels=[0, 1]),
        "roc_auc": roc_auc_score(y, scores),
        "pr_auc": average_precision_score(y, scores),
    }

    predictions_df = pd.DataFrame(
        {
            "formula": np.asarray(formulas),
            "true_label": y,
            "pred_label": predictions,
            "prob_label_1": scores,
        }
    )

    predictions_df["correct"] = (
        predictions_df["true_label"] == predictions_df["pred_label"]
    )

    return (
        predictions,
        scores,
        metrics,
        predictions_df.sort_values("prob_label_1").reset_index(drop=True),
    )


def fit_and_evaluate_projected_classifier(
    model: Pipeline,
    X_train_projected,
    X_val_projected,
    X_test_projected,
    y_train,
    y_val,
    y_test,
    formulas_train,
    formulas_val,
    formulas_test,
    config: PQFConfig,
) -> PQFResult:
    """
    Fit the classical classifier on projected quantum features
    and evaluate it on training and test data.
    """
    X_train_projected = np.asarray(X_train_projected, dtype=float)
    X_val_projected = np.asarray(X_val_projected, dtype=float)
    X_test_projected = np.asarray(X_test_projected, dtype=float)

    y_train = np.asarray(y_train, dtype=int).ravel()
    y_val = np.asarray(y_val, dtype=int).ravel()
    y_test = np.asarray(y_test, dtype=int).ravel()

    model.fit(X_train_projected, y_train)

    # --------------------------------------------------
    # Probabilities, predictions and metrics
    # --------------------------------------------------
    train_pred, train_score, train_metrics, train_df = _evaluate(
        model, X_train_projected, y_train, formulas_train
    )

    val_pred, val_score, val_metrics, val_df = _evaluate(
        model, X_val_projected, y_val, formulas_val
    )

    test_pred, test_score, test_metrics, test_df = _evaluate(
        model, X_test_projected, y_test, formulas_test
    )

    # --------------------------------------------------
    # Reporting
    # --------------------------------------------------
    _vprint(
        config.verbose,
        "\n--- PROJECTED QUANTUM FEATURE RESULTS ---",
    )
    _vprint(
        config.verbose,
        f"Training accuracy: {train_metrics['accuracy']:.4f}",
    )
    _vprint(
        config.verbose,
        f"Training BCE:      {train_metrics['bce']:.4f}",
    )
    _vprint(
        config.verbose,
        f"Training ROC-AUC:  {train_metrics['roc_auc']:.4f}",
    )
    _vprint(
        config.verbose,
        f"Training PR-AUC:   {train_metrics['pr_auc']:.4f}",
    )
    _vprint(
        config.verbose,
        f"Validation accuracy:     {val_metrics['accuracy']:.4f}",
    )
    _vprint(
        config.verbose,
        f"Validation BCE:          {val_metrics['bce']:.4f}",
    )
    _vprint(
        config.verbose,
        f"Validation ROC-AUC:      {val_metrics['roc_auc']:.4f}",
    )
    _vprint(
        config.verbose,
        f"Validation PR-AUC:       {val_metrics['pr_auc']:.4f}",
    )
    _vprint(
        config.verbose,
        f"Test accuracy:     {test_metrics['accuracy']:.4f}",
    )
    _vprint(
        config.verbose,
        f"Test BCE:          {test_metrics['bce']:.4f}",
    )
    _vprint(
        config.verbose,
        f"Test ROC-AUC:      {test_metrics['roc_auc']:.4f}",
    )
    _vprint(
        config.verbose,
        f"Test PR-AUC:       {test_metrics['pr_auc']:.4f}",
    )

    return PQFResult(
        model=model,
        y_train_pred=train_pred,
        y_train_score=train_score,
        y_val_pred=val_pred,
        y_val_score=val_score,
        y_test_pred=test_pred,
        y_test_score=test_score,
        train_accuracy=float(train_metrics["accuracy"]),
        train_bce=float(train_metrics["bce"]),
        train_roc_auc=float(train_metrics["roc_auc"]),
        train_pr_auc=float(train_metrics["pr_auc"]),
        val_accuracy=float(val_metrics["accuracy"]),
        val_bce=float(val_metrics["bce"]),
        val_roc_auc=float(val_metrics["roc_auc"]),
        val_pr_auc=float(val_metrics["pr_auc"]),
        test_accuracy=float(test_metrics["accuracy"]),
        test_bce=float(test_metrics["bce"]),
        test_roc_auc=float(test_metrics["roc_auc"]),
        test_pr_auc=float(test_metrics["pr_auc"]),
        precision=float(precision_score(y_test, test_pred)),
        recall=float(recall_score(y_test, test_pred)),
        f1=float(f1_score(y_test, test_pred)),
        predictions_train=train_df,
        predictions_val=val_df,
        predictions_test=test_df,
    )
