"""Blood Cancer fail-safe regression tests.

These prove the *application* refuses to serve a prediction when the bundled
artifact cannot satisfy the class contract, and that a corrupt upload is
rejected before inference.

They are deliberately separate from the artifact contract test in
``test_model_contracts.py``:

* ``test_blood_declared_class_labels_match_model_output_width`` fails because
  the **shipped artifact is invalid**.  That failure must stay.
* The tests here pass because the **application detects** that invalidity and
  fails closed.

The Streamlit application is executed against stubbed ``streamlit`` and
``tensorflow`` modules, so the behaviour is observed end to end without a
running Streamlit server and without importing TensorFlow.
"""

from __future__ import annotations

import ast
import io
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from conftest import APPS, imdecode_target, string_list

BLOOD_SPEC = APPS["blood"]
BLOOD_APP = BLOOD_SPEC.app_file
BLOOD_DIR = BLOOD_SPEC.path

STREAMLIT_ATTRS = (
    "set_page_config",
    "title",
    "write",
    "error",
    "info",
    "warning",
    "success",
    "subheader",
    "caption",
    "markdown",
    "image",
    "stop",
    "file_uploader",
    "cache_resource",
)


class _StopExecution(Exception):
    """Mirrors the control-flow exception Streamlit's ``st.stop`` raises."""


class StreamlitStub:
    """Records every UI command so a test can assert on what was and was not shown."""

    def __init__(self, upload=None):
        self.calls: list[tuple[str, str]] = []
        self.upload = upload
        self.stopped = False

    def _log(self, name, *args):
        self.calls.append((name, " ".join(str(a) for a in args if a is not None)))

    def set_page_config(self, **kwargs):
        self._log("set_page_config")

    def title(self, *a):
        self._log("title", *a)

    def write(self, *a):
        self._log("write", *a)

    def error(self, *a, **k):
        self._log("error", *a)

    def info(self, *a, **k):
        self._log("info", *a)

    def warning(self, *a, **k):
        self._log("warning", *a)

    def success(self, *a, **k):
        self._log("success", *a)

    def subheader(self, *a):
        self._log("subheader", *a)

    def caption(self, *a):
        self._log("caption", *a)

    def markdown(self, *a):
        self._log("markdown", *a)

    def image(self, *a, **k):
        self._log("image", *a)

    def file_uploader(self, *a, **k):
        self._log("file_uploader", *a)
        return self.upload

    def cache_resource(self, func):
        return func

    def stop(self):
        self._log("stop")
        self.stopped = True
        raise _StopExecution()

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def text(self) -> str:
        return "\n".join(body for _, body in self.calls)


class FakeModel:
    """Stands in for a loaded Keras model, with a controllable output width."""

    def __init__(self, width=None, shape=None):
        if shape is not None:
            self.output_shape = shape
        elif width is not None:
            self.output_shape = (None, width)
        self.width = width
        self.predict_calls: list[tuple] = []

    def predict(self, batch, **kwargs):
        self.predict_calls.append(np.asarray(batch).shape)
        width = self.width or 1
        return np.array([[1.0] + [0.0] * (width - 1)])


class _Upload:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self):
        return self._payload


@pytest.fixture(scope="module")
def png_bytes() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (40, 30), (10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def run_blood_app(*, model=None, load_error=None, upload=None):
    """Execute the Blood application against stubbed streamlit/tensorflow modules."""
    streamlit = StreamlitStub(upload=upload)
    loaded_paths: list[str] = []

    class _Models:
        def load_model(self, path):
            loaded_paths.append(path)
            if load_error is not None:
                raise load_error
            return model

    tensorflow = types.ModuleType("tensorflow")
    tensorflow.keras = types.SimpleNamespace(models=_Models())

    streamlit_module = types.ModuleType("streamlit")
    for attribute in STREAMLIT_ATTRS:
        setattr(streamlit_module, attribute, getattr(streamlit, attribute))

    replaced = {"streamlit": streamlit_module, "tensorflow": tensorflow}
    saved = {name: sys.modules.get(name) for name in replaced}
    sys.modules.update(replaced)
    try:
        namespace = {
            "__file__": str(BLOOD_APP),
            "__name__": "blood_app_under_test",
            "__builtins__": __builtins__,
        }
        try:
            source = BLOOD_APP.read_text(encoding="utf-8-sig")
            exec(compile(source, str(BLOOD_APP), "exec"), namespace)  # noqa: S102
        except _StopExecution:
            pass
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return streamlit, loaded_paths, namespace


@pytest.fixture(scope="module")
def helpers():
    """The application's pure helper functions, for direct unit testing."""
    _, _, namespace = run_blood_app(model=FakeModel(width=1))
    return namespace


# --------------------------------------------------------------------------- #
# The class contract itself
# --------------------------------------------------------------------------- #


def test_class_contract_stays_a_four_class_specification():
    """The expected class list must not be trimmed to match a broken artifact."""
    declared = string_list(BLOOD_APP, "class_names")
    assert declared == [
        "Normal",
        "Early Cancer",
        "Intermediate Cancer",
        "Severe Cancer",
    ], f"the declared class contract changed to {declared!r}"


def test_contract_validation_runs_before_the_upload_surface():
    """The model must be resolved before a user can supply an image."""
    tree = ast.parse(BLOOD_APP.read_text(encoding="utf-8-sig"))
    validation = min(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "acquire_model"
    )
    uploader = min(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "file_uploader"
    )
    assert validation < uploader, (
        f"acquire_model() is at line {validation} but file_uploader() is at line "
        f"{uploader}; the contract must be settled before any upload is offered"
    )


def test_source_does_not_reshape_or_invent_a_verdict():
    """Guard against adapting the app to an invalid model instead of failing closed."""
    source = BLOOD_APP.read_text(encoding="utf-8-sig")
    for banned in ("reshape", "np.tile", "np.repeat", "np.ones", "np.full", "np.zeros"):
        assert banned not in source, (
            f"app.py uses {banned!r}. The invalid model must not be adapted into "
            f"looking like a {len(string_list(BLOOD_APP, 'class_names'))}-class model."
        )
    tree = ast.parse(source)
    bare_passes = [
        node.lineno for node in ast.walk(tree) if isinstance(node, ast.Pass)
    ]
    assert not bare_passes, (
        f"app.py has a bare 'pass' at line(s) {bare_passes}; a failure must surface "
        f"as a controlled error, not be swallowed"
    )


# --------------------------------------------------------------------------- #
# Output-width extraction
# --------------------------------------------------------------------------- #


class _Layer:
    def __init__(self, output_shape=None, units=None):
        self.output_shape = output_shape
        self.units = units


WIDTH_CASES = {
    "keras_tuple": ({"output_shape": (None, 4)}, 4),
    "keras_list": ({"output_shape": [None, 2]}, 2),
    "single_dimension": ({"output_shape": (4,)}, 4),
    "legacy_output_dim": ({"output_dim": 3}, 3),
    "final_layer_shape": ({"layers": [_Layer(output_shape=[None, 7])]}, 7),
    "final_layer_units": ({"layers": [_Layer(units=5)]}, 5),
    "bound": ({"output_shape": (None, 1)}, 1),
}


@pytest.mark.parametrize("attributes,expected", list(WIDTH_CASES.values()), ids=list(WIDTH_CASES))
def test_model_output_width_understands_keras_representations(helpers, attributes, expected):
    """TensorShape, tuple, list, legacy ``output_dim`` and final-layer fallbacks."""
    assert helpers["model_output_width"](types.SimpleNamespace(**attributes)) == expected


@pytest.mark.parametrize(
    "model",
    [
        FakeModel(shape=None),
        FakeModel(shape="nonsense"),
        FakeModel(shape=[(None, 4), (None, 2)]),
        FakeModel(shape=(None,)),
    ],
    ids=["absent", "garbage", "multi_output", "unbounded"],
)
def test_model_output_width_is_none_when_indeterminate(helpers, model):
    """An unreadable width must be reported, never guessed."""
    assert helpers["model_output_width"](model) is None


# --------------------------------------------------------------------------- #
# Contract validation
# --------------------------------------------------------------------------- #


def test_validate_class_contract_accepts_a_matching_width(helpers):
    expected = string_list(BLOOD_APP, "class_names")
    assert helpers["validate_class_contract"](FakeModel(width=4), expected) is None


@pytest.mark.parametrize("width", [1, 2, 5])
def test_validate_class_contract_rejects_a_mismatched_width(helpers, width):
    expected = string_list(BLOOD_APP, "class_names")
    problem = helpers["validate_class_contract"](FakeModel(width=width), expected)
    assert problem is not None, f"a width of {width} was accepted for {len(expected)} classes"
    assert str(width) in problem and str(len(expected)) in problem


def test_validate_class_contract_rejects_an_indeterminate_width(helpers):
    expected = string_list(BLOOD_APP, "class_names")
    problem = helpers["validate_class_contract"](FakeModel(shape=None), expected)
    assert problem is not None
    assert "could not be determined" in problem


# --------------------------------------------------------------------------- #
# Fail-closed behaviour
# --------------------------------------------------------------------------- #


def test_invalid_model_width_blocks_inference_entirely():
    """The bundled artifact's width of 1 must stop the app before any prediction."""
    model = FakeModel(width=1)
    streamlit, _, _ = run_blood_app(model=model, upload=_Upload(b"irrelevant"))

    assert "error" in streamlit.names(), "no error was shown to the user"
    assert streamlit.stopped, "the app did not stop after reporting the contract failure"
    assert "file_uploader" not in streamlit.names(), (
        "an upload surface was offered even though the model contract is invalid"
    )
    assert model.predict_calls == [], (
        f"inference ran despite an invalid contract: {model.predict_calls}"
    )


def test_invalid_contract_never_reports_a_class_or_confidence():
    """The old 'Normal at 100%' outcome must be unreachable."""
    streamlit, _, _ = run_blood_app(model=FakeModel(width=1), upload=_Upload(b"irrelevant"))
    text = streamlit.text()

    for forbidden in ("Predicted Class", "Confidence", "appears **normal**"):
        assert forbidden not in text, (
            f"the application still renders {forbidden!r} under an invalid model contract"
        )


def test_contract_error_names_the_mismatch_and_the_requirement():
    """The message must be specific enough to act on."""
    streamlit, _, _ = run_blood_app(model=FakeModel(width=1))
    text = streamlit.text()
    assert "1 output unit" in text
    assert "4" in text
    assert "Prediction disabled" in text
    for name in string_list(BLOOD_APP, "class_names"):
        assert name in text, f"the error never mentions the expected class {name!r}"


def test_load_failure_is_handled_as_a_controlled_error():
    """A missing/corrupt artifact must not surface a raw traceback."""
    streamlit, _, _ = run_blood_app(load_error=OSError("boom"), model=None)
    assert "error" in streamlit.names()
    assert streamlit.stopped
    assert "file_uploader" not in streamlit.names()
    assert "could not be loaded" in streamlit.text()


def test_load_failure_does_not_leak_filesystem_details():
    """Only the exception type is shown, never the resolved path."""
    streamlit, _, _ = run_blood_app(load_error=FileNotFoundError(r"C:\secret\path\model.h5"))
    text = streamlit.text()
    assert "FileNotFoundError" in text
    for leak in (r"C:\secret\path", "Traceback", str(BLOOD_DIR)):
        assert leak not in text, f"the error leaked {leak!r} to the UI"


# --------------------------------------------------------------------------- #
# Happy path still works
# --------------------------------------------------------------------------- #


def test_valid_model_contract_reaches_inference(png_bytes):
    """The guard must not simply disable the app unconditionally."""
    model = FakeModel(width=4)
    streamlit, _, _ = run_blood_app(model=model, upload=_Upload(png_bytes))

    assert "file_uploader" in streamlit.names()
    assert len(model.predict_calls) == 1, f"expected one inference, got {model.predict_calls}"
    assert model.predict_calls[0] == (1, 224, 224, 3), (
        f"inference received shape {model.predict_calls[0]}"
    )
    assert "Predicted Class" in streamlit.text()
    assert "Confidence" in streamlit.text()


# --------------------------------------------------------------------------- #
# Image decoding
# --------------------------------------------------------------------------- #


def test_corrupt_upload_is_rejected_before_preprocessing_or_inference():
    """``cv2.imdecode`` returning None must not reach the model."""
    model = FakeModel(width=4)
    streamlit, _, _ = run_blood_app(model=model, upload=_Upload(b"this is not an image"))

    assert model.predict_calls == [], (
        f"inference ran on an undecodable upload: {model.predict_calls}"
    )
    assert "image" not in streamlit.names(), "an undecodable upload was still rendered"
    assert "could not be decoded" in streamlit.text()


def test_corrupt_upload_is_rejected_even_when_the_contract_is_invalid():
    """Belt and braces: an invalid contract blocks everything regardless of input."""
    model = FakeModel(width=1)
    streamlit, _, _ = run_blood_app(model=model, upload=_Upload(b"not an image"))
    assert model.predict_calls == []
    assert "file_uploader" not in streamlit.names()


def test_decode_helper_returns_none_instead_of_raising():
    """The guard lives in the decode helper, so it is testable on its own."""
    helpers = run_blood_app(model=FakeModel(width=4))[2]
    assert helpers["decode_upload"](b"not an image") is None
    assert helpers["decode_upload"](b"") is None


def test_decoded_array_is_validated_before_colour_conversion():
    """The None check must sit between imdecode and cvtColor."""
    target = imdecode_target(BLOOD_APP)
    assert target is not None, "cv2.imdecode is no longer used"

    source = BLOOD_APP.read_text(encoding="utf-8-sig")
    guard = source.index(f"{target} is None")
    convert = source.index("COLOR_BGR2RGB")
    assert guard < convert, "the None check happens after the colour conversion"


# --------------------------------------------------------------------------- #
# Model path robustness
# --------------------------------------------------------------------------- #


def test_model_path_resolves_beside_the_application():
    _, _, namespace = run_blood_app(model=FakeModel(width=1))
    model_path = namespace["MODEL_PATH"]
    assert isinstance(model_path, Path)
    assert model_path.is_absolute(), f"MODEL_PATH {model_path} is not absolute"
    assert model_path == BLOOD_DIR / namespace["MODEL_FILENAME"]


def test_model_loading_is_independent_of_the_working_directory(tmp_path, png_bytes):
    """Launching from another directory must still find the bundled artifact."""
    previous = os.getcwd()
    os.chdir(tmp_path)
    try:
        _, loaded, _ = run_blood_app(model=FakeModel(width=4), upload=_Upload(png_bytes))
    finally:
        os.chdir(previous)

    assert loaded, "the model was never loaded"
    assert len(loaded) == 1
    assert Path(loaded[0]).is_absolute(), f"loaded a CWD-relative path: {loaded[0]}"
    assert Path(loaded[0]) == BLOOD_DIR / "blood_cancer_detection_model.h5"
    assert Path(loaded[0]).is_file(), "the resolved model path does not exist on disk"
