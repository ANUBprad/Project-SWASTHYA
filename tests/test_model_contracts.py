"""Test 2 -- agreement between each application and the model artifacts it serves.

Two families of contract are covered:

* **Output dimension vs. declared labels** -- a model cannot expose more classes
  than its final layer has units.  The Blood Cancer application is currently
  broken here; the failure is intentionally preserved.
* **Colorectal Detection binary semantics** -- ``class 0 = colon_aca`` and
  ``class 1 = colon_n`` is an *established* contract derived from training.  The
  current ``< 0.5 -> cancer`` branch is consistent with it and must NOT be
  reversed; these tests exist to stop a future change from silently flipping it.
"""

from __future__ import annotations

import re

import pytest
from conftest import (
    APPS,
    classifier_leaf,
    conditional_expression,
    conditional_labels,
    dict_keys,
    keras_model_summary,
    literal_dict,
    load_joblib_artifact,
    notebook_output_text,
    pipeline_steps,
    recorded_list,
    recorded_value,
    require_artifact,
    string_list,
)

pytestmark = pytest.mark.contract

CANCER_CLASS = "colon_aca"
NORMAL_CLASS = "colon_n"
CANCER_CLASS_IDX = 0
NORMAL_CLASS_IDX = 1
EXPECTED_COLORECTAL_CLASSES = [CANCER_CLASS, NORMAL_CLASS]

# The Colourectal dataset stores Gender as single letters while the UI offers
# the long-form labels.  Mapping the UI label onto the stored token is a
# reconciliation of naming, not a relaxation of any assertion.
GENDER_UI_TO_DATASET = {"Female": "F", "Male": "M"}


# --------------------------------------------------------------------------- #
# Blood Cancer
# --------------------------------------------------------------------------- #


def test_blood_declared_class_labels_match_model_output_width():
    """The UI offers four labels, so the network must have four output units."""
    spec = APPS["blood"]
    summary = keras_model_summary(require_artifact(spec, "blood_cancer_detection_model.h5"))
    declared = string_list(spec.app_file, "class_names")

    assert declared, "app.py no longer declares 'class_names'"
    assert summary.output_units == len(declared), (
        f"Blood Cancer declares {len(declared)} class labels {declared} but "
        f"{summary.model_class} '{spec.name}' ends in a Dense({summary.output_units}, "
        f"'{summary.output_activation}') layer. A {summary.output_units}-unit softmax can "
        f"only ever emit index 0, so every upload is forced to "
        f"'{declared[0]}' with 100% confidence. Known audit finding B-1; fixing the "
        f"model is out of scope for the test foundation."
    )


def test_blood_recorded_training_structure_was_single_class():
    """Anchor the Blood contract to what training actually produced.

    The notebook recorded a one-class mapping, so there is no four-class
    contract to satisfy until the model is retrained.
    """
    spec = APPS["blood"]
    outputs = notebook_output_text(spec.resolve(spec.notebook))
    classes = recorded_value(outputs, "\U0001f4ca Classes")
    assert classes is not None, "notebook no longer records its discovered class mapping"
    assert len(classes) == 1, (
        f"expected a single recorded class, found {classes}. If the notebook was "
        f"retrained on a multi-class dataset this contract needs re-baselining."
    )


# --------------------------------------------------------------------------- #
# Gastric Cancer
# --------------------------------------------------------------------------- #


def test_gastric_declared_class_labels_match_model_output_width():
    """Eight histology classes require an eight-unit softmax."""
    spec = APPS["gastric"]
    summary = keras_model_summary(require_artifact(spec, "gastric_cancer_detection_model.h5"))
    declared = string_list(spec.app_file, "CLASS_NAMES")

    assert declared, "app.py no longer declares 'CLASS_NAMES'"
    assert summary.output_units == len(declared) == 8, (
        f"Gastric Cancer declares {len(declared)} labels but the model ends in "
        f"Dense({summary.output_units}). Declared: {declared}"
    )
    assert summary.output_activation == "softmax", (
        f"an 8-class head must be a softmax, found {summary.output_activation!r}"
    )
    assert declared == ["ADI", "DEB", "LYM", "MUC", "MUS", "NOR", "STR", "TUM"], (
        f"the label list is order-sensitive against the training class index and "
        f"must stay alphabetical, found {declared}"
    )


# --------------------------------------------------------------------------- #
# Colorectal Detection -- binary semantics
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def colorectal_detection_classes() -> list[str]:
    spec = APPS["colorectal_detection"]
    recorded = recorded_list(
        notebook_output_text(spec.resolve(spec.notebook)), "Class names"
    )
    assert recorded, (
        f"{spec.notebook} no longer records its training 'Class names'; the binary "
        f"class-index contract cannot be re-derived"
    )
    return recorded


def test_colorectal_detection_training_defined_the_two_classes(
    colorectal_detection_classes,
):
    """Training produced exactly ``['colon_aca', 'colon_n']``."""
    assert colorectal_detection_classes == EXPECTED_COLORECTAL_CLASSES


def test_colorectal_detection_class_index_semantics(colorectal_detection_classes):
    """``class 0 = colon_aca`` and ``class 1 = colon_n``.

    This is the index contract that the whole serving path depends on.  It is
    asserted explicitly so that a future refactor cannot quietly swap the
    meaning of index 0 and index 1.
    """
    assert colorectal_detection_classes[CANCER_CLASS_IDX] == CANCER_CLASS, (
        f"index {CANCER_CLASS_IDX} must be '{CANCER_CLASS}', found "
        f"{colorectal_detection_classes[CANCER_CLASS_IDX]!r}"
    )
    assert colorectal_detection_classes[NORMAL_CLASS_IDX] == NORMAL_CLASS, (
        f"index {NORMAL_CLASS_IDX} must be '{NORMAL_CLASS}', found "
        f"{colorectal_detection_classes[NORMAL_CLASS_IDX]!r}"
    )


def test_colorectal_detection_head_is_a_single_sigmoid(colorectal_detection_classes):
    """A one-unit sigmoid head means the output equals ``P(class 1)``."""
    spec = APPS["colorectal_detection"]
    summary = keras_model_summary(require_artifact(spec, "colon_cancer_model_final.h5"))
    assert len(colorectal_detection_classes) == 2, "expected a 2-class problem"
    assert summary.output_units == 1, (
        f"expected a single sigmoid unit, found Dense({summary.output_units})"
    )
    assert summary.output_activation == "sigmoid", (
        f"expected sigmoid so that the output is P(class 1); found "
        f"{summary.output_activation!r}"
    )


def test_colorectal_detection_app_does_not_reverse_the_class_labels(
    colorectal_detection_classes,
):
    """The current ``< 0.5 -> cancer`` behaviour must stay as it is.

    Reasoning encoded here, so the direction is auditable: the network emits a
    single sigmoid unit, therefore ``prediction == P(class 1) == P(colon_n) ==
    P(normal)``.  When ``prediction < 0.5`` the *most likely* class is class 0,
    i.e. ``colon_aca``, i.e. cancer.  The true branch must therefore be the
    cancer label.  Reversing the two branches would silently invert every
    verdict while still looking plausible in the UI.
    """
    spec = APPS["colorectal_detection"]
    labels = conditional_labels(spec.app_file, "class_name")
    assert labels is not None, "app.py no longer assigns labels through a ternary"

    assert labels.test_source == "prediction < 0.5", (
        f"the decision threshold moved to {labels.test_source!r}; the class-index "
        f"contract below assumes a 0.5 cut on P(class 1)"
    )
    assert "cancer" in labels.true_label.lower() and "normal" not in labels.true_label.lower(), (
        f"the 'prediction < 0.5' branch labels the sample {labels.true_label!r}, but "
        f"P(class {NORMAL_CLASS_IDX}) < 0.5 means class {CANCER_CLASS_IDX} "
        f"('{CANCER_CLASS}', cancer) is more likely. The branches are reversed."
    )
    assert "normal" in labels.false_label.lower(), (
        f"the 'prediction >= 0.5' branch labels the sample {labels.false_label!r}, but "
        f"P(class {NORMAL_CLASS_IDX}) >= 0.5 means class {NORMAL_CLASS_IDX} "
        f"('{NORMAL_CLASS}', normal) is more likely"
    )


def test_colorectal_detection_confidence_reports_the_shown_class(
    colorectal_detection_classes,
):
    """The displayed confidence must be the probability of the displayed class."""
    spec = APPS["colorectal_detection"]
    confidence = conditional_expression(spec.app_file, "confidence")
    assert confidence is not None, "app.py no longer computes confidence through a ternary"
    assert confidence.test_source == "prediction < 0.5", (
        f"confidence is gated on {confidence.test_source!r} but the label ternary "
        f"gates on 'prediction < 0.5'"
    )
    assert re.sub(r"\s+", "", confidence.true_expression) == "(1-prediction)*100", (
        f"the cancer branch must report 1 - prediction, i.e. P(class "
        f"{CANCER_CLASS_IDX}), found {confidence.true_expression!r}"
    )
    assert re.sub(r"\s+", "", confidence.false_expression) == "prediction*100", (
        f"the normal branch must report prediction, i.e. P(class "
        f"{NORMAL_CLASS_IDX}), found {confidence.false_expression!r}"
    )


# --------------------------------------------------------------------------- #
# Colorectal Prediction
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def colorectal_bundle() -> dict:
    spec = APPS["colorectal_prediction"]
    model, _ = load_joblib_artifact(
        require_artifact(spec, "model_outputs/colorectal_global_model.pkl")
    )
    scaler, _ = load_joblib_artifact(
        require_artifact(spec, "model_outputs/colorectal_global_scaler.pkl")
    )
    return {"model": model, "scaler": scaler}


def test_colorectal_prediction_artifact_bundle_exposes_expected_types(colorectal_bundle):
    """Model and scaler must be the estimator types the application assumes."""
    model = colorectal_bundle["model"]
    scaler = colorectal_bundle["scaler"]

    assert hasattr(model, "predict") and hasattr(model, "predict_proba"), (
        f"the application calls predict_proba(); {type(model).__name__} does not provide it"
    )
    assert hasattr(scaler, "transform"), (
        f"the application calls scaler.transform(); {type(scaler).__name__} does not provide it"
    )
    assert list(model.classes_) == [0, 1], (
        f"expected a binary target encoded 0/1, found {list(model.classes_)}"
    )


def test_colorectal_prediction_app_reads_the_saved_feature_manifest():
    """The 16 UI inputs must be the same features, in the same order, as training."""
    spec = APPS["colorectal_prediction"]
    saved = load_feature_manifest()
    collected = dict_keys(spec.app_file, "input_data")

    assert collected, "app.py no longer collects an 'input_data' dict"
    assert collected == saved, (
        f"the UI collects {len(collected)} features but "
        f"model_outputs/colorectal_global_features.pkl declares {len(saved)}. "
        f"missing={sorted(set(saved) - set(collected))} "
        f"unexpected={sorted(set(collected) - set(saved))}"
    )


def test_colorectal_prediction_scaler_and_model_agree_on_feature_count(
    colorectal_bundle,
):
    """Scaler and estimator must have been fitted on the same feature schema."""
    scaler = colorectal_bundle["scaler"]
    model = colorectal_bundle["model"]
    saved = load_feature_manifest()

    assert scaler.n_features_in_ == len(saved), (
        f"scaler was fitted on {scaler.n_features_in_} features, the feature manifest "
        f"declares {len(saved)}"
    )
    assert model.n_features_in_ == len(saved), (
        f"model expects {model.n_features_in_} features, the feature manifest "
        f"declares {len(saved)}"
    )
    assert list(scaler.feature_names_in_) == saved, (
        "the scaler's fitted feature order differs from the saved feature manifest"
    )


def test_colorectal_prediction_app_reindexes_by_the_manifest(colorectal_bundle):
    """A reordering before scaling is mandatory because the scaler is order-sensitive."""
    assert re.search(
        r"input_df\s*\[\s*feature_names\s*\]|input_df\s*=\s*input_df\s*\[\s*feature_names",
        APPS["colorectal_prediction"].app_file.read_text(encoding="utf-8-sig"),
    ), (
        "app.py must reorder the collected row with input_df[feature_names] before "
        "scaler.transform(); without it the scaler silently misaligns columns"
    )


def test_colorectal_prediction_target_semantics_survive_serialization(colorectal_bundle):
    """``prediction == 1`` must still mean survival after the round trip."""
    spec = APPS["colorectal_prediction"]
    labels = conditional_labels(spec.app_file, "result")
    assert labels is not None, "app.py no longer derives its verdict from a ternary"
    assert labels.test_source == "prediction == 1", (
        f"verdict is keyed on {labels.test_source!r}, expected 'prediction == 1' "
        f"because the fitted target encoding maps 1 -> 'Yes' (survives)"
    )
    assert "survives" in labels.true_label.lower(), (
        f"class 1 must render as the survival verdict, found {labels.true_label!r}"
    )
    assert "does not survive" in labels.false_label.lower(), (
        f"class 0 must render as the non-survival verdict, found {labels.false_label!r}"
    )


def test_colorectal_prediction_categorical_encodings_match_training(
    colorectal_bundle,
):
    """Hard-coded UI encodings must equal the ``LabelEncoder`` used in training.

    The application reconstructs the training encoding by hand in
    ``encoding_maps``.  That duplication is the defect this test pins down: the
    dictionary must agree with a real ``LabelEncoder`` fitted on the shipped
    dataset, or the model receives a different encoding than it was trained on.
    """
    spec = APPS["colorectal_prediction"]
    declared = literal_dict(spec.app_file, "encoding_maps")
    columns = string_list(spec.app_file, "categorical_columns")

    assert declared, "app.py no longer declares a literal 'encoding_maps' dictionary"
    assert columns, "app.py no longer declares 'categorical_columns'"

    expected = training_encodings(columns)
    aliases = {"Gender": GENDER_UI_TO_DATASET}
    mismatches: list[str] = []
    total = 0
    for column in columns:
        app_map = declared.get(column, {})
        truth = expected[column]
        translated = {aliases.get(column, {}).get(k, k): v for k, v in app_map.items()}
        total += len(truth)
        if set(translated) != set(truth):
            mismatches.append(
                f"{column}: keys {sorted(translated)} != dataset values {sorted(truth)}"
            )
            continue
        for value, code in sorted(translated.items()):
            if truth[value] != code:
                mismatches.append(f"{column}[{value!r}]: app {code} != training {truth[value]}")

    assert not mismatches, (
        f"{len(mismatches)} of {total} hard-coded category codes in {spec.name}/app.py "
        f"disagree with the LabelEncoder fitted on the shipped dataset:\n  "
        + "\n  ".join(mismatches)
        + "\nKnown audit finding B-2. Not fixed here by design."
    )


_FEATURE_MANIFEST_CACHE: list[str] | None = None
_ENCODING_CACHE: dict[str, dict[str, int]] | None = None


def load_feature_manifest() -> list[str]:
    global _FEATURE_MANIFEST_CACHE
    if _FEATURE_MANIFEST_CACHE is None:
        import pickle

        path = require_artifact(
            APPS["colorectal_prediction"],
            "model_outputs/colorectal_global_features.pkl",
        )
        with path.open("rb") as handle:
            _FEATURE_MANIFEST_CACHE = list(pickle.load(handle))
    return _FEATURE_MANIFEST_CACHE


def training_encodings(columns: list[str]) -> dict[str, dict[str, int]]:
    """Fit the same ``LabelEncoder`` mapping the notebook used, from the real data.

    ``LabelEncoder`` assigns codes in sorted order, so this re-derives the
    training mapping without re-running the model.
    """
    global _ENCODING_CACHE
    if _ENCODING_CACHE is not None:
        return _ENCODING_CACHE

    import pandas as pd

    spec = APPS["colorectal_prediction"]
    path = require_artifact(spec, "colorectal_cancer_dataset.csv")
    frame = pd.read_csv(path, usecols=columns)

    _ENCODING_CACHE = {
        column: {
            value: code for code, value in enumerate(sorted(frame[column].unique()))
        }
        for column in columns
    }
    return _ENCODING_CACHE


# --------------------------------------------------------------------------- #
# Breast Cancer
# --------------------------------------------------------------------------- #


def test_breast_bundle_exposes_the_keys_the_app_indexes():
    """The application reads ``bundle['model']``; the key set must contain it."""
    spec = APPS["breast"]
    bundle, _ = load_joblib_artifact(require_artifact(spec, "tabular_model.joblib"))

    assert isinstance(bundle, dict), (
        f"the app subscripts the artifact directly, so it must be a dict, found "
        f"{type(bundle).__name__}"
    )
    assert {"model", "features"} <= set(bundle), (
        f"bundle is missing {sorted({'model', 'features'} - set(bundle))}; "
        f"present keys: {sorted(bundle)}"
    )
    assert pipeline_steps(bundle["model"]) == ["preprocessor", "classifier"], (
        f"the app reads named_steps['preprocessor']; found {pipeline_steps(bundle['model'])}"
    )


def test_breast_feature_manifest_matches_preprocessor_columns():
    """``transformers_[0][2]`` is the app's CSV column contract."""
    spec = APPS["breast"]
    bundle, _ = load_joblib_artifact(require_artifact(spec, "tabular_model.joblib"))
    preprocessor = bundle["model"].named_steps["preprocessor"]

    columns = list(preprocessor.transformers_[0][2])
    assert columns == list(bundle["features"]), (
        "the saved feature list and the fitted preprocessor disagree"
    )
    assert len(columns) == 30, f"expected the 30 UCI WDBC features, found {len(columns)}"
    assert bundle["model"].n_features_in_ == 30, (
        f"model expects {bundle['model'].n_features_in_} features"
    )


def test_breast_positive_class_index_is_malignancy():
    """The app treats column 1 of ``predict_proba`` as malignant."""
    spec = APPS["breast"]
    bundle, _ = load_joblib_artifact(require_artifact(spec, "tabular_model.joblib"))
    classes = list(classifier_leaf(bundle["model"]).classes_)

    assert classes == [0, 1], f"expected 0/1 class labels, found {classes}"
    labels = conditional_labels(spec.app_file, "label")
    assert labels is not None and labels.test_source == "pred > 0.5", (
        f"the image verdict threshold changed to {labels and labels.test_source!r}"
    )


# --------------------------------------------------------------------------- #
# Cervical Cancer
# --------------------------------------------------------------------------- #


def test_cervical_pipeline_exposes_binary_structure():
    """A two-step preprocessor/classifier pipeline with a 0/1 target."""
    spec = APPS["cervical"]
    pipeline, _ = load_joblib_artifact(require_artifact(spec, "cervical_cancer_model.pkl"))

    assert pipeline_steps(pipeline) == ["preprocessor", "classifier"], (
        f"unexpected pipeline steps: {pipeline_steps(pipeline)}"
    )
    assert list(classifier_leaf(pipeline).classes_) == [0, 1], (
        f"expected 0/1 class labels, found {list(classifier_leaf(pipeline).classes_)}"
    )


def test_cervical_input_schema_matches_the_serialized_feature_names():
    """The 27 defaults the app collects must be the 27 fitted features."""
    spec = APPS["cervical"]
    pipeline, _ = load_joblib_artifact(require_artifact(spec, "cervical_cancer_model.pkl"))
    collected = dict_keys(spec.app_file, "default_data")

    assert collected, "app.py no longer declares a 'default_data' dict"
    assert sorted(collected) == sorted(pipeline.feature_names_in_), (
        f"the app collects {len(collected)} defaults but the pipeline was fitted on "
        f"{len(pipeline.feature_names_in_)} features; missing="
        f"{sorted(set(pipeline.feature_names_in_) - set(collected))}"
    )
    assert pipeline.n_features_in_ == len(collected), (
        f"pipeline expects {pipeline.n_features_in_} features, the app collects {len(collected)}"
    )


def test_cervical_input_schema_excludes_the_target_proxy_column():
    """``Dx:Cancer`` records a prior diagnosis and must not predict ``Biopsy``.

    A prior positive diagnosis implies a biopsy was already performed, so this
    column is a consequence of the label rather than a predictor of it.
    """
    spec = APPS["cervical"]
    collected = dict_keys(spec.app_file, "default_data")
    assert "Dx:Cancer" not in collected, (
        "'Dx:Cancer' (result of the diagnostic work-up) is used as an input to predict "
        "'Biopsy'. It is a target proxy: a positive prior diagnosis implies a biopsy "
        "already happened. Known audit finding; removal is out of scope here."
    )


# --------------------------------------------------------------------------- #
# Lung Cancer
# --------------------------------------------------------------------------- #


def test_lung_prediction_frame_excludes_the_target_column():
    """Every serving path must drop ``LUNG_CANCER`` before it reaches the model.

    ``default_data`` is a UI default map and legitimately holds the target so the
    defaults can be displayed; the contract is that no path feeds it to
    ``predict``.  The default path uses ``drop(columns=[...])`` and the manual
    path skips the key while rebuilding the row.
    """
    spec = APPS["lung"]
    source = spec.app_file.read_text(encoding="utf-8-sig")

    assert "LUNG_CANCER" in dict_keys(spec.app_file, "default_data"), (
        "'LUNG_CANCER' has disappeared from default_data; the target is expected "
        "to be present there and dropped at serving time"
    )
    assert re.search(
        r"drop\s*\(\s*columns\s*=\s*\[\s*['\"]LUNG_CANCER['\"]\s*\]", source
    ), "the default-input path no longer drops the 'LUNG_CANCER' target column"
    assert re.search(r"if\s+col\s*!=\s*['\"]LUNG_CANCER['\"]", source), (
        "the manual-input path no longer skips 'LUNG_CANCER' when rebuilding the row"
    )


@pytest.mark.parametrize("part", ["lung_tabular_model.joblib", "lung_image_model.h5"])
def test_lung_model_artifacts_are_evaluable(part):
    """Both Lung artifacts must be loadable and structurally sound."""
    spec = APPS["lung"]
    path = require_artifact(spec, part)
    if part.endswith(".joblib"):
        model, _ = load_joblib_artifact(path)
        assert hasattr(model, "predict"), f"{type(model).__name__} cannot predict"
    else:
        summary = keras_model_summary(path)
        assert summary.output_units >= 1
