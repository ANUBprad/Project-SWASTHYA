"""Shared fixtures and artifact-inspection helpers for the SWASTHYA test suite.

The suite validates the contracts between each Streamlit application and the
serialized model artifacts it loads.  Artifact inspection is deliberately
lightweight:

* Keras ``.h5`` artifacts are read through their embedded HDF5 ``model_config``
  using h5py -- TensorFlow is never imported.
* scikit-learn artifacts are loaded with joblib.
* Streamlit applications are inspected with the ``ast`` module, so the modules
  are never executed and Streamlit is never imported.

All paths are resolved relative to this file, never the current working
directory.
"""

from __future__ import annotations

import ast
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


@dataclass(frozen=True)
class AppSpec:
    """A single Streamlit mini-application and the artifacts it depends on."""

    name: str
    directory: str
    models: tuple[str, ...]
    data: tuple[str, ...] = ()
    notebook: str | None = None
    requirements: str | None = None
    image_size: int | None = None
    declared_class_labels: str | None = None

    @property
    def path(self) -> Path:
        return REPO_ROOT / self.directory

    @property
    def app_file(self) -> Path:
        return self.path / "app.py"

    def resolve(self, *parts: str) -> Path:
        return self.path.joinpath(*parts)


APPS: dict[str, AppSpec] = {
    "blood": AppSpec(
        name="Blood Cancer",
        directory="Blood Cancer",
        models=("blood_cancer_detection_model.h5",),
        notebook="BloodDetection.ipynb",
        requirements="requirements.txt",
        image_size=224,
        declared_class_labels="class_names",
    ),
    "breast": AppSpec(
        name="Breast Cancer",
        directory="Breast Cancer",
        models=("tabular_model.joblib", "image_model.h5"),
        notebook="BreastPrediction.ipynb",
        requirements="requirements.txt",
        image_size=50,
    ),
    "cervical": AppSpec(
        name="Cervical Cancer",
        directory="Cervical Cancer",
        models=("cervical_cancer_model.pkl",),
        data=("cervical-cancer_csv.csv",),
        notebook="CervicalPrediction.ipynb",
        requirements="requirements.txt",
        declared_class_labels="default_data",
    ),
    "gastric": AppSpec(
        name="Gastric Cancer",
        directory="Gastric Cancer",
        models=("gastric_cancer_detection_model.h5",),
        notebook="GastricCancer.ipynb",
        requirements="requirements.txt",
        image_size=224,
        declared_class_labels="CLASS_NAMES",
    ),
    "lung": AppSpec(
        name="Lung Cancer",
        directory="Lung Cancer",
        models=("lung_tabular_model.joblib", "lung_image_model.h5"),
        requirements="requirements.txt",
        image_size=224,
    ),
    "colorectal_detection": AppSpec(
        name="Colorectal Cancer/Detection",
        directory="Colorectal Cancer/Detection",
        models=("colon_cancer_model_final.h5",),
        notebook="colondetection (1).ipynb",
        requirements="requirements.txt",
        image_size=224,
    ),
    "colorectal_prediction": AppSpec(
        name="Colorectal Cancer/Prediction",
        directory="Colorectal Cancer/Prediction",
        models=(
            "model_outputs/colorectal_global_model.pkl",
            "model_outputs/colorectal_global_scaler.pkl",
            "model_outputs/colorectal_global_features.pkl",
        ),
        data=("colorectal_cancer_dataset.csv",),
        notebook="Prediction.ipynb",
        requirements="requirements.txt",
    ),
}

IMAGE_APPS = ("blood", "gastric", "colorectal_detection")


# --------------------------------------------------------------------------- #
# Application source inspection (AST, never executed)
# --------------------------------------------------------------------------- #


def parse_module(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))


def _assigned(tree: ast.Module, name: str) -> list[ast.Assign]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    ]


def string_list(path: Path, name: str) -> list[str] | None:
    """Return a module-level ``name = ["a", "b"]`` literal without executing it."""
    for node in _assigned(tree := parse_module(path), name):
        value = node.value
        if isinstance(value, ast.List) and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) for e in value.elts
        ):
            return list(ast.literal_eval(value))
    del tree
    return None


def _string_keyed_dict_node(path: Path, name: str) -> ast.Dict | None:
    for node in _assigned(parse_module(path), name):
        value = node.value
        if (
            isinstance(value, ast.Dict)
            and value.keys
            and all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in value.keys)
        ):
            return value
    return None


def dict_keys(path: Path, name: str) -> list[str] | None:
    """Return the keys of a module-level ``name = {"k": <expr>, ...}`` literal.

    Values are intentionally ignored: in the Streamlit applications they are
    widget return values rather than literals.
    """
    node = _string_keyed_dict_node(path, name)
    return [k.value for k in node.keys] if node is not None else None


def literal_dict(path: Path, name: str) -> dict[str, Any] | None:
    """Return a string-keyed dict when the whole value is evaluable as a literal."""
    node = _string_keyed_dict_node(path, name)
    if node is None:
        return None
    try:
        return dict(ast.literal_eval(node))
    except (ValueError, TypeError, SyntaxError):
        return None


def int_constant(path: Path, name: str) -> int | None:
    for node in _assigned(parse_module(path), name):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, int):
            return int(node.value.value)
    return None


@dataclass(frozen=True)
class ConditionalLabels:
    """A ternary whose two branches are string labels, captured statically."""

    true_label: str
    false_label: str
    test_source: str
    true_expression: str
    false_expression: str
    lineno: int


@dataclass(frozen=True)
class ConditionalExpression:
    """A ``name = <when test> else <otherwise>`` expression, captured statically."""

    test_source: str
    true_expression: str
    false_expression: str
    lineno: int


def conditional_expression(path: Path, name: str) -> ConditionalExpression | None:
    for node in _assigned(parse_module(path), name):
        if isinstance(node.value, ast.IfExp):
            return ConditionalExpression(
                test_source=ast.unparse(node.value.test),
                true_expression=ast.unparse(node.value.body),
                false_expression=ast.unparse(node.value.orelse),
                lineno=node.lineno,
            )
    return None


def conditional_labels(path: Path, name: str) -> ConditionalLabels | None:
    """Extract a label ternary such as ``class_name = A if p < 0.5 else B``."""
    expression = conditional_expression(path, name)
    if expression is None:
        return None
    node = _assigned(parse_module(path), name)[0].value
    if not (
        isinstance(node.body, ast.Constant)
        and isinstance(node.orelse, ast.Constant)
    ):
        return None
    return ConditionalLabels(
        true_label=node.body.value,
        false_label=node.orelse.value,
        test_source=expression.test_source,
        true_expression=expression.true_expression,
        false_expression=expression.false_expression,
        lineno=expression.lineno,
    )


def enclosing_statement(tree: ast.Module, lineno: int) -> ast.stmt | None:
    """Return the smallest statement containing ``lineno`` (ASTs have no parents)."""
    best: ast.stmt | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        end = getattr(node, "end_lineno", node.lineno)
        if node.lineno <= lineno <= end:
            if best is None or (end - node.lineno) < (
                getattr(best, "end_lineno", best.lineno) - best.lineno
            ):
                best = node
    return best


def image_open_statement(path: Path) -> str | None:
    """Return the source of the statement that opens a user-uploaded image."""
    tree = parse_module(path)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "open"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "Image"
        ):
            statement = enclosing_statement(tree, node.lineno)
            return ast.unparse(statement) if statement else None
    return None


def call_keyword(path: Path, func_name: str, keyword: str) -> str | None:
    """Return the unparsed value of a keyword argument of the first matching call."""
    for node in ast.walk(parse_module(path)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "attr", None) or getattr(func, "id", None)
        if name == func_name:
            for kw in node.keywords:
                if kw.arg == keyword:
                    return ast.unparse(kw.value)
    return None


def imdecode_target(path: Path) -> str | None:
    """Return the variable a ``cv2.imdecode`` result is assigned to."""
    for node in ast.walk(parse_module(path)):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "imdecode"
            and isinstance(node.targets[0], ast.Name)
        ):
            return node.targets[0].id
    return None


def variables_compared_to_none(path: Path) -> set[str]:
    """Return the names that are explicitly compared against ``None``.

    Covers both ``if x is None`` and ``if x is not None``.  The distinction
    matters: an app may legitimately check that an *upload* is present while
    still failing to check that a *decoded array* is not ``None``.
    """
    names: set[str] = set()
    for node in ast.walk(parse_module(path)):
        if not (
            isinstance(node, ast.Compare)
            and any(
                isinstance(c, ast.Constant) and c.value is None for c in node.comparators
            )
        ):
            continue
        for operand in (node.left, *node.comparators):
            if isinstance(operand, ast.Constant) and operand.value is None:
                continue
            if isinstance(operand, ast.UnaryOp) and isinstance(operand.operand, ast.Name):
                names.add(operand.operand.id)
            elif isinstance(operand, ast.Name):
                names.add(operand.id)
    return names


def mentions(path: Path, *needles: str) -> bool:
    source = path.read_text(encoding="utf-8-sig")
    return any(needle in source for needle in needles)


# --------------------------------------------------------------------------- #
# Notebook inspection (JSON, never executed)
# --------------------------------------------------------------------------- #


def notebook_cells(path: Path, cell_type: str) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    return [
        "".join(cell.get("source", []))
        for cell in payload["cells"]
        if cell["cell_type"] == cell_type
    ]


def notebook_code(path: Path) -> str:
    return "\n".join(notebook_cells(path, "code"))


def notebook_output_text(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    chunks: list[str] = []
    for cell in payload["cells"]:
        for output in cell.get("outputs", []):
            chunks.append("".join(output.get("text", [])))
    return "\n".join(chunks)


def recorded_list(outputs: str, label: str) -> list[Any] | None:
    """Pull ``<label>: [<python repr of a list>]`` out of captured notebook output."""
    value = recorded_value(outputs, label)
    return value if isinstance(value, list) else None


def recorded_value(outputs: str, label: str) -> Any:
    """Pull ``<label>: <python literal>`` out of captured notebook output."""
    import re

    match = re.search(re.escape(label) + r"\s*:\s*(\{.*?\}|\[.*?\])", outputs, re.DOTALL)
    if not match:
        return None
    try:
        return ast.literal_eval(match.group(1))
    except (ValueError, SyntaxError):
        return None


# --------------------------------------------------------------------------- #
# Artifact inspection
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class KerasModelSummary:
    """Static description of a Keras model, read from the HDF5 ``model_config``."""

    model_class: str
    n_layers: int
    input_shape: tuple[int, ...] | None
    input_dtype: str
    output_units: int
    output_activation: str
    output_name: str

    @property
    def output_shape(self) -> tuple[int, ...]:
        return (self.output_units,)


def is_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX


def keras_model_summary(path: Path) -> KerasModelSummary:
    """Describe a Keras ``.h5`` artifact without importing TensorFlow."""
    with h5py.File(path, "r") as handle:
        raw = handle.attrs["model_config"]
    if isinstance(raw, (bytes, np.bytes_)):
        raw = raw.decode("utf-8")
    config = json.loads(raw)["config"]

    layers = config["layers"]
    first = layers[0]
    if first["class_name"] != "InputLayer":
        raise AssertionError(
            f"{path.name}: expected the first layer to be an InputLayer, "
            f"found {first['class_name']!r}"
        )

    batch_shape = first["config"].get("batch_shape") or first["config"].get(
        "batch_input_shape"
    )
    input_shape = tuple(batch_shape) if batch_shape else None

    last = layers[-1]
    last_config = last["config"]
    if last["class_name"] != "Dense":
        raise AssertionError(
            f"{path.name}: expected the final layer to be Dense, found "
            f"{last['class_name']!r}"
        )

    return KerasModelSummary(
        model_class=config.get("class_name") or "Functional",
        n_layers=len(layers),
        input_shape=input_shape,
        input_dtype=first["config"].get("dtype", "float32"),
        output_units=int(last_config["units"]),
        output_activation=last_config.get("activation", "linear"),
        output_name=last_config.get("name", ""),
    )


def load_joblib_artifact(path: Path) -> tuple[Any, list[str]]:
    """Load a serialized scikit-learn artifact.

    Returns the artifact together with any warnings raised during the load, so a
    test can assert on cross-version persistence without the load failing.
    """
    import joblib

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        artifact = joblib.load(path)
    return artifact, [str(w.message) for w in caught]


def artifact_missing(spec: AppSpec, *parts: str) -> pytest.skip.Exception:
    path = spec.resolve(*parts)
    return pytest.skip(
        f"cannot evaluate a serving contract without the artifact "
        f"'{'/'.join(parts)}' in {spec.directory!r} (missing: {path})"
    )


def require_artifact(spec: AppSpec, *parts: str) -> Path:
    """Return the artifact path, or skip because a dependent contract is unevaluable."""
    path = spec.resolve(*parts)
    if not path.is_file():
        raise artifact_missing(spec, *parts)
    return path


def pipeline_steps(model: Any) -> list[str]:
    steps = getattr(model, "named_steps", None)
    if steps is None:
        return []
    return list(steps.keys())


def classifier_leaf(model: Any) -> Any:
    """Return the final estimator of a Pipeline, or the model itself."""
    steps = getattr(model, "steps", None)
    return steps[-1][1] if steps else model


def preprocessor_column_groups(model: Any) -> dict[str, list[str]]:
    """Best-effort extraction of numeric/column transformer groups from a Pipeline."""
    groups: dict[str, list[str]] = {}
    for _, step in getattr(model, "steps", []) or []:
        transformers = getattr(step, "transformers", None)
        if not transformers:
            continue
        for _, transformer, columns in transformers:
            if columns is None:
                continue
            if isinstance(columns, (list, tuple)) and columns and isinstance(columns[0], str):
                groups[transformer] = list(columns)
    return groups


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def apps() -> dict[str, AppSpec]:
    return APPS


@pytest.fixture(scope="session")
def image_apps() -> tuple[str, ...]:
    return IMAGE_APPS


def parametrize_apps() -> Any:
    return pytest.mark.parametrize(
        "spec", list(APPS.values()), ids=[spec.name for spec in APPS.values()]
    )


def parametrize_image_apps() -> Any:
    specs = [APPS[key] for key in IMAGE_APPS]
    return pytest.mark.parametrize("spec", specs, ids=[spec.name for spec in specs])


__all__ = [name for name in dir() if not name.startswith("_")] + ["field", "Iterable"]
