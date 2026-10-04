import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, find_peaks


# ==========================================
# LOAD ECG
# ==========================================

def load_ecg(file_path):
    """
    Load ECG data from CSV or TXT.
    First numeric column is treated as ECG signal.
    """

    try:
        data = pd.read_csv(file_path)

    except Exception:
        data = pd.read_csv(
            file_path,
            header=None
        )

    numeric_columns = data.select_dtypes(
        include=[np.number]
    ).columns

    if len(numeric_columns) == 0:
        raise ValueError(
            "No numeric ECG signal found."
        )

    signal = data[
        numeric_columns[0]
    ].dropna().to_numpy(
        dtype=float
    )

    if len(signal) < 10:
        raise ValueError(
            "ECG signal contains too few samples."
        )

    return signal


# ==========================================
# ECG FILTERING
# ==========================================

def apply_filter(
    signal,
    sampling_rate,
    filter_type
):

    nyquist = 0.5 * sampling_rate


    # ORIGINAL
    if filter_type == "original":

        return signal


    # BAND-PASS
    if filter_type == "bandpass":

        lowcut = 0.5

        highcut = min(
            40.0,
            nyquist * 0.9
        )

        if highcut <= lowcut:

            return signal

        low = lowcut / nyquist
        high = highcut / nyquist

        b, a = butter(
            4,
            [low, high],
            btype="band"
        )

        return filtfilt(
            b,
            a,
            signal
        )


    # LOW-PASS
    elif filter_type == "lowpass":

        cutoff = min(
            40.0,
            nyquist * 0.9
        )

        b, a = butter(
            4,
            cutoff / nyquist,
            btype="low"
        )

        return filtfilt(
            b,
            a,
            signal
        )


    # HIGH-PASS
    elif filter_type == "highpass":

        cutoff = 0.5

        if cutoff >= nyquist:

            return signal

        b, a = butter(
            4,
            cutoff / nyquist,
            btype="high"
        )

        return filtfilt(
            b,
            a,
            signal
        )


    # 50 Hz NOTCH
    elif filter_type == "notch":

        notch_frequency = 50.0

        if notch_frequency >= nyquist:

            return signal

        quality_factor = 30

        b, a = iirnotch(
            notch_frequency / nyquist,
            quality_factor
        )

        return filtfilt(
            b,
            a,
            signal
        )


    return signal


# ==========================================
# DEFAULT BAND-PASS
# ==========================================

def bandpass_filter(
    signal,
    sampling_rate
):

    return apply_filter(
        signal,
        sampling_rate,
        "bandpass"
    )


# ==========================================
# HEART RATE
# ==========================================

def calculate_heart_rate(
    signal,
    sampling_rate
):

    filtered = bandpass_filter(
        signal,
        sampling_rate
    )

    minimum_distance = int(
        0.4 * sampling_rate
    )

    signal_std = np.std(
        filtered
    )

    peaks, _ = find_peaks(
        filtered,
        distance=minimum_distance,
        prominence=max(
            signal_std * 0.5,
            0.01
        )
    )

    if len(peaks) < 2:

        return None, peaks


    rr_intervals = (
        np.diff(peaks)
        / sampling_rate
    )


    valid_rr = rr_intervals[
        (rr_intervals >= 0.3)
        &
        (rr_intervals <= 2.0)
    ]


    if len(valid_rr) == 0:

        return None, peaks


    average_rr = np.mean(
        valid_rr
    )

    heart_rate = 60 / average_rr


    return heart_rate, peaks


# ==========================================
# FFT / FREQUENCY ANALYSIS
# ==========================================

def calculate_fft(
    signal,
    sampling_rate
):

    # Remove DC component

    signal = (
        signal
        - np.mean(signal)
    )

    n = len(signal)

    # FFT

    fft_values = np.fft.rfft(
        signal
    )

    # Frequency axis

    frequencies = np.fft.rfftfreq(
        n,
        d=1 / sampling_rate
    )

    # Magnitude

    magnitude = (
        np.abs(fft_values)
        / n
    )

    # Single-sided amplitude

    if len(magnitude) > 2:

        magnitude[1:-1] = (
            2
            * magnitude[1:-1]
        )

    return frequencies, magnitude


# ==========================================
# ECG FEATURE EXTRACTION
# ==========================================

def extract_ecg_features(
    signal,
    sampling_rate,
    filtered_signal,
    peaks
):
    """
    Extract basic numerical features
    from the ECG signal.
    """

    # --------------------------------------
    # Signal Duration
    # --------------------------------------

    duration = (
        len(signal)
        / sampling_rate
    )


    # --------------------------------------
    # Mean Amplitude
    # --------------------------------------

    mean_amplitude = np.mean(
        filtered_signal
    )


    # --------------------------------------
    # Maximum Amplitude
    # --------------------------------------

    max_amplitude = np.max(
        filtered_signal
    )


    # --------------------------------------
    # Minimum Amplitude
    # --------------------------------------

    min_amplitude = np.min(
        filtered_signal
    )


    # --------------------------------------
    # RMS
    # --------------------------------------

    rms = np.sqrt(
        np.mean(
            filtered_signal ** 2
        )
    )


    # --------------------------------------
    # Number of R Peaks
    # --------------------------------------

    number_of_peaks = len(
        peaks
    )


    # --------------------------------------
    # R-R Intervals
    # --------------------------------------

    if number_of_peaks >= 2:

        rr_intervals = (
            np.diff(peaks)
            / sampling_rate
        )

        valid_rr = rr_intervals[
            (rr_intervals >= 0.3)
            &
            (rr_intervals <= 2.0)
        ]

    else:

        valid_rr = np.array([])


    # --------------------------------------
    # Mean R-R Interval
    # --------------------------------------

    if len(valid_rr) > 0:

        mean_rr = np.mean(
            valid_rr
        )

    else:

        mean_rr = None


    # --------------------------------------
    # Return Features
    # --------------------------------------

    return {

        "duration":
            round(
                float(duration),
                2
            ),

        "number_of_peaks":
            int(number_of_peaks),

        "mean_amplitude":
            round(
                float(mean_amplitude),
                4
            ),

        "max_amplitude":
            round(
                float(max_amplitude),
                4
            ),

        "min_amplitude":
            round(
                float(min_amplitude),
                4
            ),

        "rms":
            round(
                float(rms),
                4
            ),

        "mean_rr":
            round(
                float(mean_rr),
                3
            )
            if mean_rr is not None
            else None
    }