"""Tests that the public ``biopsykit.signals`` namespaces expose their subpackages consistently.

Every check runs in a clean interpreter (no side effects of other tests or earlier imports).
"""

import os
import subprocess
import sys
import textwrap

import pytest

SIGNAL_MODALITIES = ["ecg", "eeg", "icg", "imu", "pep", "rsp"]
ECG_SUBPACKAGES = [
    "aggregation",
    "event_extraction",
    "hrv_extraction",
    "outlier_correction",
    "plotting",
    "preprocessing",
    "segmentation",
    "transformation",
]
# Simulates a missing optional backend: ``import mne`` raises ``ImportError`` if ``sys.modules["mne"]`` is ``None``.
BLOCK_MNE = 'import sys\nsys.modules["mne"] = None\n'


def _run(code, tmp_path, block_mne=False):
    code = textwrap.dedent(code).lstrip("\n")
    if block_mne:
        code = BLOCK_MNE + code
    env = {k: v for k, v in os.environ.items() if k != "PYTHONSTARTUP"}
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.mark.parametrize("name", SIGNAL_MODALITIES)
def test_signals_attribute_access_after_package_import(tmp_path, name):
    out = _run(
        f"""
        import biopsykit.signals as signals
        print(hasattr(signals, {name!r}), {name!r} in signals.__all__)
        """,
        tmp_path,
    )
    assert out == "True True"


def test_signals_all_lists_every_modality(tmp_path):
    out = _run("import biopsykit.signals as s\nprint(sorted(s.__all__))", tmp_path)
    assert out == str(SIGNAL_MODALITIES)


@pytest.mark.parametrize("name", ECG_SUBPACKAGES)
def test_ecg_attribute_access_after_package_import(tmp_path, name):
    out = _run(
        f"""
        import biopsykit.signals.ecg as ecg
        print(hasattr(ecg, {name!r}), {name!r} in ecg.__all__)
        """,
        tmp_path,
    )
    assert out == "True True"


def test_star_import_signals(tmp_path):
    out = _run(
        f"""
        from biopsykit.signals import *
        print(all(n in globals() for n in {SIGNAL_MODALITIES!r}), pep.PepExtraction.__name__)
        """,
        tmp_path,
    )
    assert out == "True PepExtraction"


def test_star_import_ecg(tmp_path):
    out = _run(
        f"""
        from biopsykit.signals.ecg import *
        print(all(n in globals() for n in {ECG_SUBPACKAGES!r}))
        print(aggregation.HeartRateAggregation.__name__, outlier_correction.RPeakOutlierCorrection.__name__)
        """,
        tmp_path,
    )
    assert out.splitlines() == ["True", "HeartRateAggregation RPeakOutlierCorrection"]


@pytest.mark.parametrize(
    "dotted",
    ["biopsykit.signals.pep", "biopsykit.signals.ecg.aggregation", "biopsykit.signals.ecg.outlier_correction"],
)
def test_dotted_import_then_attribute_access(tmp_path, dotted):
    parent, _, child = dotted.rpartition(".")
    out = _run(
        f"""
        import {dotted}
        import {parent} as parent
        print(hasattr(parent, {child!r}), {child!r} in parent.__all__)
        """,
        tmp_path,
    )
    assert out == "True True"


def test_aliased_import_from_package(tmp_path):
    out = _run(
        """
        from biopsykit.signals import pep
        from biopsykit.signals.ecg import aggregation as agg, outlier_correction as oc
        print(pep.PepExtraction.__name__, agg.HeartRateResampling.__name__, oc.RPeakOutlierDetectionChain.__name__)
        """,
        tmp_path,
    )
    assert out == "PepExtraction HeartRateResampling RPeakOutlierDetectionChain"


def test_signals_import_does_not_import_optional_backend(tmp_path):
    out = _run(
        """
        import sys
        import biopsykit.signals.ecg, biopsykit.signals.pep
        print("mne" in sys.modules)
        """,
        tmp_path,
    )
    assert out == "False"


def test_namespaces_import_without_optional_backend(tmp_path):
    out = _run(
        """
        import biopsykit.signals as signals
        import biopsykit.signals.ecg as ecg
        from biopsykit.signals import *
        from biopsykit.signals.ecg import *
        print(hasattr(signals, "pep"), hasattr(ecg, "aggregation"), hasattr(ecg, "outlier_correction"))
        """,
        tmp_path,
        block_mne=True,
    )
    assert out == "True True True"


def test_optional_backend_error_stays_lazy_in_eeg(tmp_path):
    """``EegProcessor`` still needs mne only when it is used, not when the namespace is imported."""
    out = _run(
        """
        import biopsykit.signals.eeg as eeg
        print(eeg.EegProcessor.__name__)
        """,
        tmp_path,
        block_mne=True,
    )
    assert out == "EegProcessor"
