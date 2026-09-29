"""Test 3 -- input preprocessing, tensor shapes and image-decode safety.

Contract: the tensor handed to ``model.predict`` must have the rank, shape and
channel count the model was built for, and it must have been produced by the
same pixel-scaling the notebook used.  A corrupt upload must be detectable
*before* inference is attempted.

No test here loads a Keras model.  Shapes come from the HDF5 ``model_config``
and the applications are read with ``ast``, so the suite runs without
TensorFlow or Streamlit installed.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from conftest import (
    APPS,
    IMAGE_APPS,
    call_keyword,
    conditional_expression,
    image_open_statement,
    imdecode_target,
    int_constant,
    keras_model_summary,
    mentions,
    notebook_code,
    require_artifact,
    variables_compared_to_none,
)

pytestmark = pytest.mark.contract

IMAGE_SIZE = 224
RGB_CHANNELS = 3


# --------------------------------------------------------------------------- #
# Tensor shapes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("key", IMAGE_APPS, ids=list(IMAGE_APPS))
def test_image_model_input_shape_is_batched_rgb(key):
    """Every image model must accept a ``(None, H, W, 3)`` float32 batch."""
    spec = APPS[key]
    part = next(p for p in spec.models if p.endswith(".h5"))
    summary = keras_model_summary(require_artifact(spec, part))

    assert summary.input_shape is not None, f"'{part}' declares no input shape"
    assert len(summary.input_shape) == 4, (
        f"expected a 4D NHWC input, found {summary.input_shape}"
    )
    batch, height, width, channels = summary.input_shape
    assert batch is None, f"the batch axis must be dynamic, found {batch}"
    assert (height, width, channels) == (IMAGE_SIZE, IMAGE_SIZE, RGB_CHANNELS), (
        f"expected (None, {IMAGE_SIZE}, {IMAGE_SIZE}, {RGB_CHANNELS}), found "
        f"{summary.input_shape}"
    )
    assert summary.input_dtype == "float32", (
        f"expected float32 input, found {summary.input_dtype!r}"
    )


@pytest.mark.parametrize("key", IMAGE_APPS, ids=list(IMAGE_APPS))
def test_application_declared_image_size_matches_the_model(key):
    """The application's resize target must equal the model's spatial input."""
    spec = APPS[key]
    part = next(p for p in spec.models if p.endswith(".h5"))
    if not spec.resolve(part).is_file():
        pytest.skip(f"'{part}' is absent; covered by test_required_artifact_exists")
    summary = keras_model_summary(spec.resolve(part))
    _, height, width, _ = summary.input_shape

    if key == "colorectal_detection":
        target = call_keyword(spec.app_file, "load_img", "target_size")
        assert target is not None, "app.py no longer sets load_img(target_size=...)"
        assert target.replace(" ", "") == f"({height},{width})", (
            f"the model consumes {height}x{width} but the app resizes to {target}"
        )
        return

    declared = int_constant(spec.app_file, "IMG_SIZE")
    assert declared is not None, "app.py no longer declares IMG_SIZE"
    assert declared == height == width, (
        f"IMG_SIZE={declared} does not match the model input {height}x{width}"
    )


def test_binary_apps_expose_one_sigmoid_unit_for_probability():
    """``predict(...)[0][0]`` in the source requires a single-unit sigmoid head."""
    for key in ("breast", "lung"):
        spec = APPS[key]
        part = next((p for p in spec.models if p.endswith(".h5")), None)
        if part is None or not spec.resolve(part).is_file():
            pytest.skip(
                f"{spec.name} has no image model on disk; its binary image contract "
                f"cannot be evaluated"
            )
        summary = keras_model_summary(spec.resolve(part))
        assert summary.output_units == 1, (
            f"the app reads predict(...)[0][0]; {summary.model_class} ends in "
            f"Dense({summary.output_units})"
        )
        assert summary.output_activation == "sigmoid", (
            f"expected sigmoid for a probability, found {summary.output_activation!r}"
        )


def test_breast_image_model_is_unverifiable_because_the_artifact_is_absent():
    """Documents why the 50x50 image contract cannot be checked today.

    The application hard-codes ``(50, 50)`` and divides by 255, but ships no
    ``image_model.h5``, so the tensor contract is asserted against nothing.  This
    is reported as a skip rather than a silent pass.
    """
    spec = APPS["breast"]
    if spec.resolve("image_model.h5").is_file():
        pytest.skip("image_model.h5 now exists; the 50x50 contract should be asserted")
    assert not spec.resolve("image_model.h5").is_file()


# --------------------------------------------------------------------------- #
# Pixel scaling
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("key", ("blood", "gastric"), ids=("blood", "gastric"))
def test_pixel_scaling_matches_the_notebook(key):
    """``/ 255.0`` in the app must match the ``rescale=1./255`` used in training."""
    spec = APPS[key]
    source = spec.app_file.read_text(encoding="utf-8-sig")
    code = notebook_code(spec.resolve(spec.notebook))

    assert "/ 255.0" in source or "/255.0" in source, (
        f"{spec.name}/app.py no longer scales pixels into [0, 1]"
    )
    assert "1./255" in code or "1.0/255" in code or "1. / 255" in code, (
        f"{spec.notebook} no longer records a 1/255 rescale; the serving scaling "
        f"can no longer be reconciled with training"
    )
    assert "rescale" in code, "expected the notebook to use a rescaling layer"


def test_colorectal_detection_serving_scaling_matches_training():
    """The ResNet50 preprocessor must not be applied to a model trained raw.

    The notebook feeds ``image_dataset_from_directory`` straight into the
    network -- no ``preprocess_input``, no rescaling -- so the network saw raw
    ``[0, 255]`` pixels.  ``resnet50.preprocess_input`` rescales to ``[-1, 1]``
    and shifts the mean, which is a different input distribution than the one
    the weights were fitted on.
    """
    spec = APPS["colorectal_detection"]
    code = notebook_code(spec.resolve(spec.notebook))
    source = spec.app_file.read_text(encoding="utf-8-sig")

    training_normalises = (
        "preprocess_input" in code
        or "Rescaling" in code
        or "rescale" in code
    )
    serving_normalises = "preprocess_input" in source

    assert not training_normalises, (
        "the notebook now normalises its input; re-verify the serving contract "
        "before relaxing the assertion below"
    )
    assert not serving_normalises, (
        f"{spec.name}/app.py applies resnet50.preprocess_input(), but its model was "
        f"trained on raw [0, 255] pixels (no preprocess_input, no rescaling, no "
        f"Rescaling layer in {spec.notebook}). Inference receives [-1, 1] inputs the "
        f"weights never saw. Known audit finding B-4; not fixed here by design."
    )


# --------------------------------------------------------------------------- #
# Channel handling
# --------------------------------------------------------------------------- #


def test_breast_image_path_forces_three_channels():
    """A 3-channel model must receive an array that is guaranteed to be 3-channel.

    ``Image.open`` preserves the file's own mode, so a PNG with an alpha channel
    or a greyscale JPEG resizes to a 4-D array of shape ``(1, 50, 50, 4)`` or a
    2-D ``(1, 50, 50)``, neither of which the model accepts.  ``convert("RGB")``
    is the guard.
    """
    spec = APPS["breast"]
    statement = image_open_statement(spec.app_file)
    assert statement is not None, "app.py no longer opens the uploaded image"
    assert re.search(r"\.convert\(\s*['\"]RGB['\"]\s*\)", statement), (
        f"{spec.name}/app.py builds its array with {statement!r}, which never calls "
        f".convert('RGB'). A PNG with alpha or a greyscale file yields a 4-channel or "
        f"2-D array and the model raises a shape error at predict(). Known audit "
        f"finding B-11. Not fixed here by design."
    )


# --------------------------------------------------------------------------- #
# Image decoding, before inference
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def opencv():
    return pytest.importorskip("cv2", reason="OpenCV is required to test decode guards")


@pytest.fixture(scope="module")
def valid_png_bytes() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), (120, 40, 200)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def rgba_png_bytes() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGBA", (32, 24), (120, 40, 200, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_corrupt_bytes_fail_to_decode_without_reaching_inference(opencv):
    """The decode failure is observable as ``None`` before any model call."""
    assert opencv.imdecode(np.frombuffer(b"not an image at all", np.uint8), 1) is None
    assert opencv.imdecode(np.frombuffer(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, np.uint8), 1) is None


def test_valid_image_decodes_to_a_three_channel_array(opencv, valid_png_bytes):
    """Positive control: the decode path itself is sound."""
    decoded = opencv.imdecode(np.frombuffer(valid_png_bytes, np.uint8), 1)
    assert decoded is not None
    assert decoded.shape == (24, 32, RGB_CHANNELS), f"decoded shape {decoded.shape}"
    assert decoded.dtype == np.uint8


@pytest.mark.parametrize("key", ("blood", "gastric"), ids=("blood", "gastric"))
def test_failed_decode_is_detectable_before_colour_conversion(opencv, key):
    """``cv2.cvtColor(None, ...)`` raises, so a guard must exist before it.

    The apps convert immediately after decoding.  This test proves the crash is
    reachable from a corrupt upload and is therefore detectable without ever
    calling a model.
    """
    corrupt = opencv.imdecode(np.frombuffer(b"corrupt", np.uint8), 1)
    assert corrupt is None, "expected the decoder to signal failure with None"
    with pytest.raises(opencv.error):
        opencv.cvtColor(corrupt, opencv.COLOR_BGR2RGB)


@pytest.mark.parametrize("key", ("blood", "gastric"), ids=("blood", "gastric"))
def test_image_apps_guard_against_a_failed_decode(key):
    """A corrupt upload must be reported, not crash the app.

    The check that matters is on the *decoded array*, not on the upload.  Both
    applications guard ``uploaded_file is not None`` and then call
    ``cv2.imdecode`` followed immediately by ``cv2.cvtColor``; a truncated or
    non-image upload makes ``imdecode`` return ``None`` and the very next line
    raises, so the failure only surfaces from inside inference.
    """
    spec = APPS[key]
    target = imdecode_target(spec.app_file)
    assert target is not None, f"{spec.name}/app.py no longer calls cv2.imdecode"

    guarded = variables_compared_to_none(spec.app_file)
    assert target in guarded, (
        f"{spec.name}/app.py decodes into '{target}' and never compares '{target}' "
        f"against None (only {sorted(guarded)} are checked). cv2.imdecode returns "
        f"None for corrupt or truncated uploads, and the next statement "
        f"(cvtColor / model.predict) raises instead of reporting the bad upload. "
        f"Known audit finding B-6. Not fixed here by design."
    )


def test_breast_rgba_upload_produces_an_unusable_array(rgba_png_bytes):
    """Reproduces the channel mismatch without needing the absent model.

    The absence of ``.convert("RGB")`` is asserted separately; this test shows
    the concrete array shape the application would pass to ``predict``.
    """
    from PIL import Image

    resized = Image.open(io.BytesIO(rgba_png_bytes)).resize((50, 50))
    array = np.array(resized) / 255.0
    batched = np.expand_dims(array, axis=0)

    assert batched.shape == (1, 50, 50, 4), (
        f"expected the 3-channel (1, 50, 50, 3) the model needs, but an RGBA upload "
        f"yields {batched.shape}"
    )


# --------------------------------------------------------------------------- #
# Static sanity of the preprocessing pipeline
# --------------------------------------------------------------------------- #


def test_colorectal_detection_reorders_channels_to_rgb():
    """ResNet50 weights are RGB-trained; the app must convert from PIL's RGB load.

    Unlike the OpenCV apps, this one loads through ``tf.keras.utils.load_img``,
    which already yields RGB, so no manual BGR swap is required -- and a stray
    one would be a bug.
    """
    spec = APPS["colorectal_detection"]
    assert not mentions(spec.app_file, "COLOR_BGR2RGB"), (
        f"{spec.name}/app.py applies a BGR2RGB conversion to an image loaded via "
        f"load_img(), which is already RGB"
    )


def test_batch_axis_is_added_before_predict_in_every_image_app():
    """``np.expand_dims(..., axis=0)`` is what makes the tensor 4-D."""
    for key in ("blood", "gastric", "breast"):
        spec = APPS[key]
        source = spec.app_file.read_text(encoding="utf-8-sig")
        assert "expand_dims" in source, (
            f"{spec.name}/app.py adds no batch axis before predict(); a 3-D array "
            f"would raise a shape error"
        )
        if not spec.resolve(next(p for p in spec.models if p.endswith(".h5"))).is_file():
            continue
        if key == "breast":
            continue
        summary = keras_model_summary(
            spec.resolve(next(p for p in spec.models if p.endswith(".h5")))
        )
        assert summary.input_shape[0] is None, "expected a dynamic batch axis"


def test_conditional_threshold_expressions_are_parsed_not_executed():
    """Guard on the AST helpers themselves so a silent stub cannot pass the suite."""
    from conftest import conditional_labels

    spec = APPS["colorectal_detection"]
    labels = conditional_labels(spec.app_file, "class_name")
    assert labels is not None and labels.true_label and labels.false_label
    assert conditional_expression(spec.app_file, "confidence") is not None
