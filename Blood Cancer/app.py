"""Blood Cancer Detection -- single-image classifier with a fail-closed guard.

The bundled artifact (`blood_cancer_detection_model.h5`) does not satisfy the
four-class contract this application is configured for: it ends in a single
softmax unit, so a one-element softmax always evaluates to 1.0 and every upload
would previously be reported as ``Normal`` at 100% confidence.

Rather than reshaping, duplicating or relabelling the output to make the
artifact look usable, the application validates the model's output width
against the configured class list and refuses to run inference when they
disagree.  The class list is the specification and is deliberately *not*
trimmed to match the artifact.

`tests/test_blood_failsafe.py` exercises this behaviour without a Streamlit
server; `tests/test_model_contracts.py::test_blood_declared_class_labels_match_
model_output_width` continues to fail, because the shipped artifact is still
invalid.
"""

import streamlit as st

# 🧠 Must be the first Streamlit command
st.set_page_config(page_title="Blood Cancer Detection", page_icon="🩸", layout="centered")

import tensorflow as tf
import numpy as np
import cv2
from pathlib import Path

# --------------------------------------------------------------
# Application contract
# --------------------------------------------------------------
# The classes this application is built to serve.  This is the *expected*
# contract and is intentionally independent of whatever the bundled artifact
# contains: a one-unit output can never satisfy it, and the list must not be
# shortened to match a broken model.
class_names = ['Normal', 'Early Cancer', 'Intermediate Cancer', 'Severe Cancer']

MODEL_FILENAME = "blood_cancer_detection_model.h5"
# Resolved against this file so the app does not depend on the working directory.
MODEL_PATH = Path(__file__).resolve().parent / MODEL_FILENAME

IMG_SIZE = 224

MODEL_CONTRACT_ERROR = """🛑 **Prediction disabled — model contract not satisfied.**

The bundled model `{filename}` is incompatible with this application: {reason}.

A valid model must expose one output unit per configured class, so this
application requires an output width of **{expected}** for the class list
`{classes}`. When the widths disagree the application cannot know which output
unit corresponds to which class, so inference is not attempted at all.

This is a model integration problem, not a clinical finding. No prediction has
been made, and nothing on this page should be read as a result.

**To resolve:** retrain and replace the artifact with a genuine
{expected}-class model, then reload the application."""

INVALID_IMAGE_ERROR = """🖼️ **The uploaded file could not be decoded as an image.**

The file did not decode to pixel data, so it was rejected before any
preprocessing or inference. Please upload a valid JPG, JPEG or PNG image."""


# --------------------------------------------------------------
# Model contract validation
# --------------------------------------------------------------
def _normalise_output_shape(shape):
    """Flatten a Keras/TensorFlow output-shape representation into a tuple of dims.

    Accepts the representations Keras may hand back -- ``TensorShape``, tuple,
    list, and the list-of-shapes form used by multi-output models.  Returns
    ``None`` when the shape cannot be interpreted, which callers treat as a
    contract violation rather than as a pass.
    """
    if shape is None:
        return None
    if isinstance(shape, (list, tuple)) and len(shape) == 1 and isinstance(
        shape[0], (list, tuple)
    ):
        return _normalise_output_shape(shape[0])

    dims = []
    try:
        for dim in shape:
            if dim is None:
                dims.append(None)
                continue
            dims.append(int(dim))
    except (TypeError, ValueError):
        return None
    return tuple(dims) or None


def model_output_width(model):
    """Return the model's final output width, or ``None`` if it is indeterminate.

    Tries the public output-shape attributes first, then the final layer.  An
    indeterminate width returns ``None`` so that callers fail closed.
    """
    candidates = (
        getattr(model, "output_shape", None),
        getattr(model, "output_dim", None),
    )
    layers = getattr(model, "layers", None) or []
    final_layer = layers[-1] if layers else None
    if final_layer is not None:
        candidates += (
            getattr(final_layer, "output_shape", None),
            getattr(final_layer, "units", None),
        )

    for candidate in candidates:
        if candidate is None or isinstance(candidate, bool):
            continue
        if isinstance(candidate, int):
            return candidate
        dims = _normalise_output_shape(candidate)
        if dims and isinstance(dims[-1], int):
            return dims[-1]
    return None


def validate_class_contract(model, expected):
    """Return ``None`` when the model can serve ``expected``, else a reason string.

    A model is servable only when its output width is both determinable and
    equal to the number of configured classes.
    """
    width = model_output_width(model)
    if width is None:
        return (
            "its output width could not be determined, so agreement with the "
            "configured class list cannot be verified"
        )
    if width != len(expected):
        return (
            f"it exposes {width} output unit{'s' if width != 1 else ''} while this "
            f"application is configured for {len(expected)} classes"
        )
    return None


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(str(MODEL_PATH))


def acquire_model():
    """Return ``(model, problem)``; ``problem`` is ``None`` only if serving is safe.

    Load failures and contract violations are both collapsed into a controlled
    refusal.  Only the exception *type* is reported, so absolute paths and other
    filesystem detail do not reach the browser.
    """
    try:
        model = load_model()
    except Exception as exc:
        return None, f"it could not be loaded ({type(exc).__name__})"

    problem = validate_class_contract(model, class_names)
    if problem is not None:
        return None, problem
    return model, None


# --------------------------------------------------------------
# Image handling
# --------------------------------------------------------------
def decode_upload(blob):
    """Decode uploaded bytes to an RGB array, or return ``None`` if decoding fails.

    Two distinct failure modes are handled, both before any preprocessing:

    * an empty or absent payload, which ``cv2.imdecode`` rejects with an
      assertion rather than returning ``None``;
    * a non-image payload, for which ``cv2.imdecode`` returns ``None`` and the
      following ``cv2.cvtColor`` would otherwise raise.
    """
    if not blob:
        return None
    try:
        decoded = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    if decoded is None:
        return None
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def preprocess(img_rgb):
    """Resize, normalise and batch an RGB image for the model."""
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    return np.expand_dims(img_resized / 255.0, axis=0)


def predict(img, model=None):
    """Run inference on uploaded bytes.

    Returns ``(predictions, rgb_image)``.  A file that cannot be decoded yields
    ``(None, None)`` and the model is never called.
    """
    img_rgb = decode_upload(img.read() if hasattr(img, "read") else img)
    if img_rgb is None:
        return None, None
    return model.predict(preprocess(img_rgb)), img_rgb


# --------------------------------------------------------------
# Resolve the model before any prediction surface is offered
# --------------------------------------------------------------
model, model_problem = acquire_model()

# --------------------------------------------------------------
# Streamlit App UI
# --------------------------------------------------------------
st.title("🩸 Blood Cancer Detection")

if model_problem is not None:
    st.error(
        MODEL_CONTRACT_ERROR.format(
            filename=MODEL_FILENAME,
            reason=model_problem,
            expected=len(class_names),
            classes=", ".join(class_names),
        )
    )
    st.stop()

st.write("""
Upload a **microscopic image of a blood cell sample** to predict whether it indicates 
**normal cells** or possible **cancerous conditions**.  
The model analyzes features using a deep learning network trained on blood cell images.
""")

uploaded_file = st.file_uploader("📤 Choose a blood cell image...", type=["jpg", "jpeg", "png"])

# --------------------------------------------------------------
# Make Prediction
# --------------------------------------------------------------
if uploaded_file is not None:
    preds, display_img = predict(uploaded_file, model)

    if preds is None:
        st.error(INVALID_IMAGE_ERROR)
    else:
        pred_idx = int(np.argmax(preds))
        confidence = float(np.max(preds)) * 100
        predicted_class = class_names[pred_idx]

        # Display image
        st.image(display_img, caption="🧫 Uploaded Blood Sample", use_column_width=True)

        # Display result
        st.write("---")
        st.subheader(f"🧠 **Predicted Class:** {predicted_class}")
        st.write(f"🎯 **Confidence:** {confidence:.2f}%")
        st.write("---")

        # ----------------------------------------------------------
        # 🩺 Health guidance section
        if predicted_class == "Normal":
            st.success("✅ The sample appears **normal** with no visible signs of cancerous cells.")
            st.info("However, always consult a certified medical professional for confirmation.")
        else:
            st.error(f"⚠️ The model detected **{predicted_class.lower()}** characteristics.")
            st.warning("""
This may indicate the presence of abnormal or cancerous blood cells.
Please contact a qualified **hematologist or oncologist** for further diagnosis.
This AI prediction is only for **educational and research purposes**.
""")

# --------------------------------------------------------------
# Footer
# --------------------------------------------------------------
st.markdown("---")
st.caption("Part of **Project SWASTHYA** | Powered by TensorFlow & Streamlit | © 2025 Anubhav")
