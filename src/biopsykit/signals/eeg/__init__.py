"""Module for EEG data analysis and visualization."""

from biopsykit.signals.eeg._band_power import DEFAULT_FREQ_BANDS, EegBandPower
from biopsykit.signals.eeg.eeg import EegProcessor

__all__ = ["DEFAULT_FREQ_BANDS", "EegBandPower", "EegProcessor"]
