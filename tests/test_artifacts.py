"""Test 1 -- presence and integrity of the artifacts each application serves.

Contract: every application must be able to load the artifacts its own source
references.  These tests only look at the filesystem; they never import the
applications and never load a model into a framework runtime.
"""

from __future__ import annotations

import ast

import pytest
from conftest import (
    APPS,
    REPO_ROOT,
    is_lfs_pointer,
    keras_model_summary,
    parametrize_apps,
)

pytestmark = pytest.mark.artifact

# Serialised models and datasets have a real lower bound; the feature manifest is
# a short list of column names and is legitimately a few hundred bytes.
MIN_ARTIFACT_BYTES = 1024
MIN_MANIFEST_BYTES = 64
MANIFEST_SUFFIX = "_features.pkl"

ARTIFACT_CASES = [
    (spec, part)
    for spec in APPS.values()
    for part in (*spec.models, *spec.data)
]
ARTIFACT_IDS = [f"{spec.name}/{part}" for spec, part in ARTIFACT_CASES]


@pytest.mark.parametrize("spec", list(APPS.values()), ids=[s.name for s in APPS.values()])
def test_application_module_exists_and_parses(spec):
    """Each application must ship a syntactically valid ``app.py``."""
    assert spec.app_file.is_file(), f"missing entry point: {spec.app_file}"
    ast.parse(spec.app_file.read_text(encoding="utf-8-sig"), filename=str(spec.app_file))


@pytest.mark.parametrize("spec", list(APPS.values()), ids=[s.name for s in APPS.values()])
def test_application_ships_its_requirements_file(spec):
    """Each application that declares dependencies must ship the requirements file."""
    if spec.requirements is None:
        pytest.skip(f"{spec.name} declares no requirements.txt")
    assert spec.resolve(spec.requirements).is_file(), (
        f"missing {spec.requirements} in {spec.directory!r}"
    )


@pytest.mark.parametrize(
    ("spec", "part"), ARTIFACT_CASES, ids=ARTIFACT_IDS
)
def test_required_artifact_exists(spec, part):
    """Every artifact required at serving time must be present on disk."""
    path = spec.resolve(part)
    assert path.is_file(), (
        f"{spec.name} requires '{part}' but it is not present at "
        f"{path.relative_to(REPO_ROOT)}. The application cannot start until it exists."
    )


@pytest.mark.parametrize(
    ("spec", "part"), ARTIFACT_CASES, ids=ARTIFACT_IDS
)
def test_artifact_is_materialised_not_a_git_lfs_pointer(spec, part):
    """A checkout without Git LFS leaves pointer stubs that cannot be loaded."""
    path = spec.resolve(part)
    if not path.is_file():
        pytest.skip(f"'{part}' is absent; covered by test_required_artifact_exists")
    assert not is_lfs_pointer(path), (
        f"'{part}' is an unresolved Git LFS pointer. Run 'git lfs pull' before "
        f"serving. Header: {path.read_bytes()[:120]!r}"
    )


@pytest.mark.parametrize(
    ("spec", "part"), ARTIFACT_CASES, ids=ARTIFACT_IDS
)
def test_artifact_is_not_truncated(spec, part):
    """Truncated downloads produce files that open but fail mid-load."""
    path = spec.resolve(part)
    if not path.is_file():
        pytest.skip(f"'{part}' is absent; covered by test_required_artifact_exists")
    floor = MIN_MANIFEST_BYTES if part.endswith(MANIFEST_SUFFIX) else MIN_ARTIFACT_BYTES
    size = path.stat().st_size
    assert size >= floor, (
        f"'{part}' is only {size} bytes, below the {floor} byte floor for this "
        f"artifact kind -- treat it as a truncated checkout"
    )


@pytest.mark.parametrize(
    ("spec", "part"),
    [(spec, part) for spec in APPS.values() for part in spec.models if part.endswith(".h5")],
    ids=[
        f"{spec.name}/{part}"
        for spec in APPS.values()
        for part in spec.models
        if part.endswith(".h5")
    ],
)
def test_keras_artifact_exposes_a_readable_model_config(spec, part):
    """A ``.h5`` must embed a parseable Keras model config.

    Inspecting the HDF5 ``model_config`` attribute proves the artifact is a real
    serialised graph without importing TensorFlow.
    """
    path = spec.resolve(part)
    if not path.is_file():
        pytest.skip(f"'{part}' is absent; covered by test_required_artifact_exists")
    summary = keras_model_summary(path)
    assert summary.n_layers > 1, f"'{part}' describes a trivial graph"
    assert summary.output_units >= 1, f"'{part}' has no output units"
    assert summary.output_activation in {
        "softmax",
        "sigmoid",
        "linear",
        "relu",
    }, f"'{part}' ends in an unexpected activation {summary.output_activation!r}"


def test_colorectal_prediction_model_outputs_directory_is_complete():
    """The model-output bundle must ship model, scaler and feature manifest together."""
    directory = APPS["colorectal_prediction"].resolve("model_outputs")
    assert directory.is_dir(), f"missing bundle directory {directory}"
    expected = {
        "colorectal_global_model.pkl",
        "colorectal_global_scaler.pkl",
        "colorectal_global_features.pkl",
    }
    present = {entry.name for entry in directory.iterdir() if entry.is_file()}
    assert expected <= present, f"bundle is missing {sorted(expected - present)}"
