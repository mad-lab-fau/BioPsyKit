import unittest
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest

from biopsykit.signals.ecg.event_extraction import QPeakExtractionMartinez2004Neurokit
from biopsykit.signals.ecg.segmentation._heartbeat_segmentation_neurokit import HeartbeatSegmentationNeurokit
from biopsykit.signals.icg.event_extraction import BPointExtractionForouzanfar2018, CPointExtractionScipyFindPeaks
from biopsykit.signals.icg.outlier_correction import OutlierCorrectionForouzanfar2018
from biopsykit.signals.pep import PepExtraction

TEST_FILE_PATH = Path(__file__).parent.joinpath("../test_data/pep")


@contextmanager
def does_not_raise():
    yield


class TestOutlierCorrectionForouzanfar2018:
    def _setup(self):
        # Sample ECG data
        self.ecg_data = pd.read_csv(TEST_FILE_PATH.joinpath("pep_test_ecg.csv"), index_col=0)
        self.icg_data = pd.read_csv(TEST_FILE_PATH.joinpath("pep_test_icg.csv"), index_col=0)
        self.sampling_rate_hz = 1000
        self.segmenter = HeartbeatSegmentationNeurokit()
        self.heartbeats = self.segmenter.extract(
            ecg=self.ecg_data, sampling_rate_hz=self.sampling_rate_hz
        ).heartbeat_list_
        self.c_point_algo = CPointExtractionScipyFindPeaks()
        self.c_points = self.c_point_algo.extract(
            icg=self.icg_data, heartbeats=self.heartbeats, sampling_rate_hz=self.sampling_rate_hz
        ).points_
        self.extract_algo = BPointExtractionForouzanfar2018()
        self.outlier_algo = OutlierCorrectionForouzanfar2018()

        self.b_points = self.extract_algo.extract(
            icg=self.icg_data,
            heartbeats=self.heartbeats,
            c_points=self.c_points,
            sampling_rate_hz=self.sampling_rate_hz,
        ).points_
        self.test_case = unittest.TestCase()

    def test_correct_outlier(self):
        self._setup()

        self.outlier_algo.correct_outlier(
            b_points=self.b_points, c_points=self.c_points, sampling_rate_hz=self.sampling_rate_hz
        )

        assert isinstance(self.outlier_algo.points_, pd.DataFrame)
        assert "b_point_sample" in self.outlier_algo.points_.columns
        assert "nan_reason" in self.outlier_algo.points_.columns

    @pytest.mark.parametrize(
        ("outlier_type"),
        [("middle")],
    )
    def test_regression_correct_outlier(self, outlier_type):
        self._setup()

        if outlier_type == "middle":
            b_points = self._get_b_point_outlier_middle()
        else:
            raise ValueError(f"Unknown outlier type: {outlier_type}")

        self.outlier_algo.correct_outlier(
            b_points=b_points, c_points=self.c_points, sampling_rate_hz=self.sampling_rate_hz
        )

        corrected_beats = (self.b_points - self.outlier_algo.points_)["b_point_sample"] != 0
        corrected_beats = self.b_points.index[corrected_beats]

        # symmetric thresholding with the scaled MAD (#95, Forouzanfar et al., 2018)
        self.test_case.assertListEqual(corrected_beats.tolist(), [1, 3, 5, 6, 7, 8])

        reference_corrected_beats = self._get_regression_reference()

        self._check_b_point_equal(reference_corrected_beats, self.outlier_algo.points_)

    @pytest.mark.parametrize(
        ("outlier_type", "expected_corrected_beats", "expected_b_point_5", "expected_mean_pep_ms"),
        [
            # unmodified B-points
            ("none", [1, 2, 3, 4, 5, 6, 7, 11], None, 86.93333333333334),
            # B-point of beat 5 100 samples too late (detected at 3791), not corrected before #95
            ("late", [2, 4, 5, 7], 3787, 91.73333333333333),
        ],
    )
    def test_regression_real_data(
        self, outlier_type, expected_corrected_beats, expected_b_point_5, expected_mean_pep_ms
    ):
        # pins the results on the PEP test data after #95 (symmetric detection with the scaled MAD)
        self._setup()
        b_points = self.b_points.copy()
        if outlier_type == "late":
            b_points.loc[b_points.index[5], "b_point_sample"] += 100

        result = self.outlier_algo.correct_outlier(
            b_points=b_points, c_points=self.c_points, sampling_rate_hz=self.sampling_rate_hz
        ).points_

        corrected_beats = b_points.index[(b_points["b_point_sample"] != result["b_point_sample"]).fillna(True)]
        assert corrected_beats.tolist() == expected_corrected_beats
        if expected_b_point_5 is not None:
            assert result.loc[5, "b_point_sample"] == expected_b_point_5

        q_peaks = (
            QPeakExtractionMartinez2004Neurokit()
            .extract(ecg=self.ecg_data, heartbeats=self.heartbeats, sampling_rate_hz=self.sampling_rate_hz)
            .points_
        )
        pep = (
            PepExtraction()
            .extract(
                heartbeats=self.heartbeats,
                q_peak_samples=q_peaks,
                b_point_samples=result[["b_point_sample", "nan_reason"]],
                sampling_rate_hz=self.sampling_rate_hz,
            )
            .pep_results_
        )
        assert pep["pep_ms"].astype(float).mean() == pytest.approx(expected_mean_pep_ms)

    def _get_b_point_outlier_middle(self):
        b_points = self.b_points
        # manually set some values to NaN to simulate outliers
        b_points.loc[b_points.index[5], "b_point_sample"] -= 100
        return b_points

    def _get_regression_reference(self):
        data = pd.read_csv(TEST_FILE_PATH.joinpath("pep_test_icg_outlier_correction_forouzanfar2018.csv"), index_col=0)
        data = data.astype({"b_point_sample": "Int64", "nan_reason": "object"})
        return data

    @staticmethod
    def _check_b_point_equal(reference_heartbeats, extracted_heartbeats):
        pd.testing.assert_frame_equal(reference_heartbeats, extracted_heartbeats)
