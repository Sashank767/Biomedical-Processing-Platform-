from flask import Flask, render_template, request, jsonify, send_file
import os
import io
import base64
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib import colors
from datetime import datetime

from PIL import Image, ImageFilter, ImageEnhance, ImageOps

# Optional DICOM support
try:
    import pydicom
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False

# Signal processing
try:
    from scipy import signal
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


from mri_research import mri_research_bp
from mri_ai import mri_ai_bp

app = Flask(__name__)
app.register_blueprint(mri_research_bp)
app.register_blueprint(mri_ai_bp)


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024


# =========================================================
# GENERAL IMAGE HELPERS
# =========================================================

def image_to_base64(img):
    """Convert PIL image to browser-compatible base64."""

    buffer = io.BytesIO()

    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    img.save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return "data:image/png;base64," + encoded


def load_image(file):
    """Load normal image safely."""

    img = Image.open(file)

    return img.convert("L")


def save_processed_image(img, filename):
    """Save processed image."""

    path = os.path.join(
        RESULT_FOLDER,
        filename
    )

    img.save(path)

    return path


# =========================================================
# MRI IMAGE PROCESSING
# =========================================================

def process_image(img, method):
    """MRI image enhancement and basic image-processing operations."""
    method = (method or "original").lower().strip()

    if method in ["original", "none"]:
        return img

    if method in ["median", "median_filter", "median noise reduction"]:
        return img.filter(ImageFilter.MedianFilter(size=3))

    if method in ["gaussian", "gaussian smoothing"]:
        return img.filter(ImageFilter.GaussianBlur(radius=1.2))

    if method in ["enhance", "contrast", "contrast enhancement"]:
        return ImageEnhance.Contrast(img).enhance(1.5)

    if method in ["histogram", "histogram equalization", "equalization"]:
        return ImageOps.equalize(img)

    if method in ["autocontrast", "auto contrast"]:
        return ImageOps.autocontrast(img)

    if method in ["brightness", "bright"]:
        return ImageEnhance.Brightness(img).enhance(1.15)

    if method in ["sharpen", "image sharpening"]:
        return img.filter(ImageFilter.UnsharpMask(radius=2, percent=180, threshold=3))

    if method in ["detail", "detail enhancement"]:
        return img.filter(ImageFilter.DETAIL)

    if method in ["clahe", "local contrast", "local contrast enhancement"]:
        # Local contrast approximation using Pillow; this is not true CLAHE.
        return ImageOps.autocontrast(img, cutoff=1)

    if method in ["edge", "edge detection", "edges", "contour"]:
        return img.filter(ImageFilter.FIND_EDGES)

    if method == "emboss":
        return img.filter(ImageFilter.EMBOSS)

    if method in ["sobel", "laplacian"]:
        arr = np.asarray(img, dtype=np.float32)
        if method == "sobel":
            gx = np.zeros_like(arr)
            gy = np.zeros_like(arr)
            gx[:, 1:-1] = arr[:, 2:] - arr[:, :-2]
            gy[1:-1, :] = arr[2:, :] - arr[:-2, :]
            result = np.hypot(gx, gy)
        else:
            padded = np.pad(arr, 1, mode="edge")
            result = np.abs(
                padded[:-2, 1:-1] + padded[2:, 1:-1] +
                padded[1:-1, :-2] + padded[1:-1, 2:] -
                4 * padded[1:-1, 1:-1]
            )
        maximum = float(np.max(result))
        if maximum > 0:
            result = result * (255.0 / maximum)
        return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))

    if method in ["segment", "otsu", "otsu threshold", "threshold", "threshold segmentation"]:
        arr = np.asarray(img, dtype=np.uint8)
        hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
        total = arr.size
        sum_total = np.dot(np.arange(256), hist)
        sum_background = 0.0
        weight_background = 0.0
        best_variance = -1.0
        threshold = int(np.mean(arr))

        for value in range(256):
            weight_background += hist[value]
            if weight_background == 0:
                continue
            weight_foreground = total - weight_background
            if weight_foreground == 0:
                break
            sum_background += value * hist[value]
            mean_background = sum_background / weight_background
            mean_foreground = (sum_total - sum_background) / weight_foreground
            variance = weight_background * weight_foreground * (
                mean_background - mean_foreground
            ) ** 2
            if variance > best_variance:
                best_variance = variance
                threshold = value

        mask = np.where(arr >= threshold, 255, 0).astype(np.uint8)
        return Image.fromarray(mask)

    if method == "roi":
        # Demonstration ROI: central crop. Not an anatomical or tumor region.
        width, height = img.size
        left, top = width // 4, height // 4
        right, bottom = max(left + 1, 3 * width // 4), max(top + 1, 3 * height // 4)
        return img.crop((left, top, right, bottom))

    if method == "invert":
        return ImageOps.invert(img)

    if method == "posterize":
        return ImageOps.posterize(img, bits=4)

    if method == "solarize":
        return ImageOps.solarize(img, threshold=128)

    return img


def load_mri_file(file):
    """Load a standard image or a single-slice DICOM MRI file."""
    filename = (file.filename or "").lower()

    if filename.endswith((".dcm", ".dicom")):
        if not PYDICOM_AVAILABLE:
            raise ValueError("DICOM support is not installed. Run: pip install pydicom")

        file.stream.seek(0)
        ds = pydicom.dcmread(file.stream, force=True)

        if not hasattr(ds, "pixel_array"):
            raise ValueError("This DICOM file does not contain pixel data.")

        pixels = ds.pixel_array.astype(np.float32)

        # Apply DICOM rescale values when supplied. These are not CT HU for MRI.
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
        pixels = pixels * slope + intercept

        if pixels.ndim != 2:
            raise ValueError(
                "This first MRI version supports one 2D DICOM slice at a time. "
                "3D/multi-frame DICOM support will be added separately."
            )

        pixels = np.nan_to_num(pixels, nan=0.0, posinf=0.0, neginf=0.0)
        low, high = np.percentile(pixels, [1, 99])
        if high <= low:
            low, high = float(np.min(pixels)), float(np.max(pixels))
        if high <= low:
            normalized = np.zeros(pixels.shape, dtype=np.uint8)
        else:
            normalized = np.clip((pixels - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)

        metadata = {
            "patient_id": str(getattr(ds, "PatientID", "Not available")),
            "study_date": str(getattr(ds, "StudyDate", "Not available")),
            "modality": str(getattr(ds, "Modality", "Not available")),
            "description": str(getattr(ds, "StudyDescription", "Not available")),
            "manufacturer": str(getattr(ds, "Manufacturer", "Not available")),
            "rows": int(getattr(ds, "Rows", normalized.shape[0])),
            "columns": int(getattr(ds, "Columns", normalized.shape[1])),
            "format": "DICOM"
        }
        return Image.fromarray(normalized, mode="L"), metadata

    img = Image.open(file).convert("L")
    metadata = {
        "patient_id": "Not available",
        "study_date": "Not available",
        "modality": "Not available",
        "description": "Not available",
        "manufacturer": "Not available",
        "rows": int(img.height),
        "columns": int(img.width),
        "format": "Image"
    }
    return img, metadata


def handle_mri_request():
    file = (
        request.files.get("file")
        or request.files.get("image")
        or request.files.get("mri_file")
    )

    if file is None or file.filename == "":
        return jsonify({
            "success": False,
            "error": "Please upload an MRI image or DICOM file."
        }), 400

    try:
        original, metadata = load_mri_file(file)

        method = (
            request.form.get("method")
            or request.form.get("processing_method")
            or request.form.get("filter")
            or "original"
        )
        mri_type = request.form.get("mri_type", "Not specified").strip()

        processed = process_image(original, method)

        original_b64 = image_to_base64(original)
        processed_b64 = image_to_base64(processed)

        save_processed_image(processed, "processed_mri.png")

        width, height = original.size

        return jsonify({
            "success": True,
            "method": method,
            "processing": method,
            "mri_type": mri_type,
            "original_image": original_b64,
            "processed_image": processed_b64,
            "image": processed_b64,
            "result": processed_b64,
            "width": int(width),
            "height": int(height),
            "metadata": metadata,
            "download_url": "/download/mri"
        })

    except Exception as e:
        app.logger.exception("MRI processing failed")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


@app.route("/upload_mri", methods=["POST"])
@app.route("/process_mri", methods=["POST"])
@app.route("/analyze_mri", methods=["POST"])
@app.route("/api/mri", methods=["POST"])
def mri_process():
    return handle_mri_request()


@app.route("/download/mri")
def download_mri():
    path = os.path.join(RESULT_FOLDER, "processed_mri.png")
    if not os.path.exists(path):
        return "No processed MRI available.", 404

    return send_file(
        path,
        as_attachment=True,
        download_name="processed_mri.png"
    )
# =========================================================
# HOME / DASHBOARD
# =========================================================

@app.route("/")
def home():

    possible_templates = [
        "index.html",
        "dashboard.html",
        "home.html"
    ]

    for template in possible_templates:

        template_path = os.path.join(
            BASE_DIR,
            "templates",
            template
        )

        if os.path.exists(template_path):
            return render_template(template)

    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Biomedical Processing Platform</title>

        <style>
            body {
                font-family: Arial, sans-serif;
                background: #f4f7fb;
                padding: 40px;
            }

            .box {
                max-width: 800px;
                margin: auto;
                background: white;
                padding: 30px;
                border-radius: 15px;
                box-shadow: 0 5px 25px rgba(0,0,0,.08);
            }

            a {
                display: block;
                padding: 14px;
                margin: 10px 0;
                background: #16486b;
                color: white;
                text-decoration: none;
                border-radius: 8px;
            }
        </style>
    </head>

    <body>

        <div class="box">

            <h1>
                Biomedical Processing Platform
            </h1>

            <a href="/mri">
                MRI Analysis
            </a>

            <a href="/ct">
                CT Scan Analysis
            </a>

            <a href="/ecg">
                ECG Analysis
            </a>

            <a href="/eeg">
                EEG Analysis
            </a>

            <a href="/emg">
                EMG Analysis
            </a>

        </div>

    </body>
    </html>
    """


# =========================================================
# PAGE ROUTES
# =========================================================

@app.route("/mri")
@app.route("/mri.html")
def mri_page():
    return render_template("mri.html")


@app.route("/ct")
@app.route("/ct.html")
def ct_page():
    return render_template("ct.html")

@app.route("/xray")
@app.route("/xray.html")
def xray_page():
    return render_template("xray.html")



@app.route("/ultrasound")
@app.route("/ultrasound.html")
def ultrasound_page():
    return render_template("ultrasound.html")

@app.route("/ecg")
@app.route("/ecg.html")
def ecg_page():
    return render_template("ecg.html")

@app.route("/ppg")
@app.route("/ppg.html")
def ppg_page():
    return render_template("ppg.html")

@app.route("/eeg")
@app.route("/eeg.html")
def eeg_page():
    return render_template("eeg.html")


@app.route("/emg")
@app.route("/emg.html")
def emg_page():
    return render_template("emg.html")


# =========================================================
# HEALTH CHECK
# =========================================================

@app.route("/health")
def health():

    return jsonify({

        "status": "OK",

        "application":
            "Biomedical Processing Platform",

        "modules": [
            "MRI",
            "CT",
            "X-Ray",
            "Ultrasound",
            "ECG",
            "PPG",
            "EEG",
            "EMG"
        ]

    })


# =========================================================
# CT SCAN PROCESSING
# =========================================================

CT_WINDOWS = {

    "brain": {
        "level": 40,
        "width": 80
    },

    "lung": {
        "level": -600,
        "width": 1500
    },

    "bone": {
        "level": 300,
        "width": 1500
    },

    "abdomen": {
        "level": 40,
        "width": 400
    },

    "mediastinum": {
        "level": 50,
        "width": 350
    }

}


def normalize_to_uint8(arr):

    arr = np.asarray(
        arr,
        dtype=np.float32
    )

    arr_min = np.min(arr)
    arr_max = np.max(arr)

    if arr_max <= arr_min:

        return np.zeros(
            arr.shape,
            dtype=np.uint8
        )

    normalized = (
        (arr - arr_min) /
        (arr_max - arr_min)
    ) * 255

    return np.clip(
        normalized,
        0,
        255
    ).astype(np.uint8)


def load_ct_file(file):

    filename = (
        file.filename or ""
    ).lower()

    # -----------------------------------------
    # DICOM
    # -----------------------------------------

    if (
        filename.endswith(".dcm")
        or filename.endswith(".dicom")
    ):

        if not PYDICOM_AVAILABLE:

            raise ValueError(
                "DICOM support requires pydicom. "
                "Run: pip install pydicom"
            )

        file.seek(0)

        dataset = pydicom.dcmread(
            file,
            force=True
        )

        if not hasattr(
            dataset,
            "pixel_array"
        ):
            raise ValueError(
                "The DICOM file has no pixel data."
            )

        pixels = dataset.pixel_array.astype(
            np.float32
        )

        # Convert to HU when available
        slope = float(
            getattr(
                dataset,
                "RescaleSlope",
                1
            )
        )

        intercept = float(
            getattr(
                dataset,
                "RescaleIntercept",
                0
            )
        )

        pixels = (
            pixels * slope
        ) + intercept

        return (
            normalize_to_uint8(pixels),
            pixels
        )

    # -----------------------------------------
    # Normal image
    # -----------------------------------------

    img = Image.open(file).convert("L")

    pixels = np.asarray(
        img,
        dtype=np.float32
    )

    return (
        np.asarray(img),
        pixels
    )


def ct_window_image(
    hu_data,
    level,
    width
):

    lower = level - (
        width / 2
    )

    upper = level + (
        width / 2
    )

    clipped = np.clip(
        hu_data,
        lower,
        upper
    )

    result = (
        (clipped - lower) /
        (upper - lower)
    ) * 255

    return np.clip(
        result,
        0,
        255
    ).astype(np.uint8)


def process_ct(
    original_img,
    hu_data,
    method
):

    method = (
        method or "original"
    ).lower().strip()

    # Original
    if method in [
        "original",
        "none"
    ]:
        return original_img

    # -----------------------------------------
    # Clinical CT windows
    # -----------------------------------------

    if method in CT_WINDOWS:

        settings = CT_WINDOWS[method]

        result = ct_window_image(
            hu_data,
            settings["level"],
            settings["width"]
        )

        return Image.fromarray(
            result
        )

    # -----------------------------------------
    # Contrast
    # -----------------------------------------

    if method in [
        "contrast",
        "contrast enhancement"
    ]:

        img = Image.fromarray(
            normalize_to_uint8(
                hu_data
            )
        )

        enhancer = (
            ImageEnhance.Contrast(img)
        )

        return enhancer.enhance(
            1.6
        )

    # -----------------------------------------
    # Sharpen
    # -----------------------------------------

    if method == "sharpen":

        img = Image.fromarray(
            normalize_to_uint8(
                hu_data
            )
        )

        return img.filter(
            ImageFilter.UnsharpMask(
                radius=2,
                percent=180,
                threshold=3
            )
        )

    # -----------------------------------------
    # Median noise reduction
    # -----------------------------------------

    if method in [
        "median",
        "noise reduction"
    ]:

        img = Image.fromarray(
            normalize_to_uint8(
                hu_data
            )
        )

        return img.filter(
            ImageFilter.MedianFilter(
                size=3
            )
        )

    # -----------------------------------------
    # Edge detection
    # -----------------------------------------

    if method in [
        "edge",
        "edge detection"
    ]:

        img = Image.fromarray(
            normalize_to_uint8(
                hu_data
            )
        )

        return img.filter(
            ImageFilter.FIND_EDGES
        )

    # -----------------------------------------
    # Threshold / segmentation
    # -----------------------------------------

    if method in [
        "threshold",
        "segmentation"
    ]:

        arr = normalize_to_uint8(
            hu_data
        )

        threshold = np.mean(arr)

        result = np.where(
            arr >= threshold,
            255,
            0
        ).astype(np.uint8)

        return Image.fromarray(
            result
        )

    return Image.fromarray(
        normalize_to_uint8(
            hu_data
        )
    )


def handle_ct_request():

    file = (
        request.files.get("file")
        or request.files.get("image")
        or request.files.get("ct_file")
    )

    if file is None or file.filename == "":

        return jsonify({
            "success": False,
            "error":
                "Please upload a CT image or DICOM file."
        }), 400

    try:

        method = (
            request.form.get("method")
            or request.form.get(
                "processing_method"
            )
            or "original"
        )

        original_array, hu_data = (
            load_ct_file(file)
        )

        original_img = Image.fromarray(
            normalize_to_uint8(
                original_array
            )
        )

        processed_img = process_ct(
            original_img,
            hu_data,
            method
        )

        original_b64 = image_to_base64(
            original_img
        )

        processed_b64 = image_to_base64(
            processed_img
        )

        save_processed_image(
            processed_img,
            "processed_ct.png"
        )

        hu_min = float(
            np.min(hu_data)
        )

        hu_max = float(
            np.max(hu_data)
        )

        hu_mean = float(
            np.mean(hu_data)
        )

        height, width = (
            hu_data.shape[:2]
        )

        return jsonify({

            "success": True,

            "method": method,

            "original_image":
                original_b64,

            "processed_image":
                processed_b64,

            "image":
                processed_b64,

            "result":
                processed_b64,

            "width": int(width),

            "height": int(height),

            "minimum_hu":
                round(hu_min, 2),

            "maximum_hu":
                round(hu_max, 2),

            "mean_hu":
                round(hu_mean, 2),

            "download_url":
                "/download/ct"

        })

    except Exception as e:

        return jsonify({

            "success": False,

            "error": str(e)

        }), 500


@app.route(
    "/upload_ct",
    methods=["POST"]
)
@app.route(
    "/process_ct",
    methods=["POST"]
)
@app.route(
    "/analyze_ct",
    methods=["POST"]
)
@app.route(
    "/api/ct",
    methods=["POST"]
)
def ct_process():

    return handle_ct_request()


@app.route("/download/ct")
def download_ct():

    path = os.path.join(
        RESULT_FOLDER,
        "processed_ct.png"
    )

    if not os.path.exists(path):

        return (
            "No processed CT available.",
            404
        )

    return send_file(
        path,
        as_attachment=True,
        download_name="processed_ct.png"
    )


# =========================================================
# SIGNAL FILE READER
# =========================================================

def read_signal_file(file):
    import csv
    import io

    raw = file.read().decode("utf-8-sig", errors="ignore")
    rows = list(csv.reader(io.StringIO(raw)))

    if not rows:
        raise ValueError("The uploaded file is empty.")

    header = [cell.strip().lower() for cell in rows[0]]
    signal_column = None

    for name in ("emg", "signal", "amplitude", "value", "voltage"):
        if name in header:
            signal_column = header.index(name)
            break

    start_row = 1 if signal_column is not None else 0
    values = []

    for row in rows[start_row:]:
        if not row:
            continue

        if signal_column is not None:
            candidates = [row[signal_column]] if signal_column < len(row) else []
        else:
            candidates = row[:1]

        for item in candidates:
            try:
                value = float(item.strip())
                if np.isfinite(value):
                    values.append(value)
            except (ValueError, AttributeError):
                continue

    if not values:
        raise ValueError(
            "No numeric EMG signal found. Use a CSV with an 'emg' column."
        )

    return np.asarray(values, dtype=float)


# =========================================================
# SIGNAL FILTERING
# =========================================================

def filter_signal(
    data,
    fs,
    method
):

    if not SCIPY_AVAILABLE:
        return data

    method = (
        method or "original"
    ).lower()

    nyquist = fs / 2

    if nyquist <= 0:
        return data

    try:

        if method in [
            "band-pass",
            "bandpass"
        ]:

            low = 0.5 / nyquist

            high = min(
                40 / nyquist,
                0.99
            )

            if low >= high:
                return data

            b, a = signal.butter(
                4,
                [low, high],
                btype="band"
            )

        elif method in [
            "low-pass",
            "lowpass"
        ]:

            cutoff = min(
                40 / nyquist,
                0.99
            )

            b, a = signal.butter(
                4,
                cutoff,
                btype="low"
            )

        elif method in [
            "high-pass",
            "highpass"
        ]:

            cutoff = min(
                0.5 / nyquist,
                0.99
            )

            b, a = signal.butter(
                4,
                cutoff,
                btype="high"
            )

        elif method in [
            "50 hz notch",
            "notch",
            "50hz"
        ]:

            frequency = 50

            if frequency >= nyquist:
                return data

            b, a = signal.iirnotch(
                frequency / nyquist,
                30
            )

        else:

            return data

        return signal.filtfilt(
            b,
            a,
            data
        )

    except Exception:

        return data


def calculate_fft(
    data,
    fs
):

    if len(data) < 2:
        return [], []

    data = (
        data -
        np.mean(data)
    )

    frequencies = np.fft.rfftfreq(
        len(data),
        d=1 / fs
    )

    magnitude = np.abs(
        np.fft.rfft(data)
    )

    return (
        frequencies.tolist(),
        magnitude.tolist()
    )


def signal_features(
    data,
    fs
):

    data = np.asarray(
        data
    )

    if len(data) == 0:

        return {
            "minimum": 0,
            "maximum": 0,
            "mean": 0,
            "std": 0,
            "duration": 0
        }

    return {

        "minimum":
            round(
                float(np.min(data)),
                4
            ),

        "maximum":
            round(
                float(np.max(data)),
                4
            ),

        "mean":
            round(
                float(np.mean(data)),
                4
            ),

        "std":
            round(
                float(np.std(data)),
                4
            ),

        "duration":
            round(
                float(
                    len(data) / fs
                ),
                3
            )
    }


# =========================================================
# ECG
# =========================================================

def detect_ecg_r_peaks(signal_data, sampling_rate):
    """Pan-Tompkins-inspired educational QRS/R-peak detector; not clinical software."""
    values = np.asarray(signal_data, dtype=float).flatten()
    fs = float(sampling_rate)

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling rate must be a positive number.")
    if not np.all(np.isfinite(values)):
        raise ValueError("ECG signal contains non-finite values.")
    if len(values) < max(10, int(fs)):
        return {"r_peak_indices": [], "r_peak_times": [], "rr_intervals_ms": [],
                "heart_rate_bpm": None, "r_peak_count": 0}
    if not SCIPY_AVAILABLE:
        raise RuntimeError("ECG QRS detection requires SciPy. Install it with: pip install scipy")

    centered = values - np.median(values)
    nyquist = fs / 2.0
    low_hz, high_hz = 5.0, min(15.0, nyquist * 0.90)
    if high_hz <= low_hz:
        low_hz, high_hz = max(0.5, min(2.0, nyquist * 0.20)), nyquist * 0.90
    if high_hz <= low_hz:
        raise ValueError("Sampling rate is too low for ECG QRS detection.")

    sos = signal.butter(3, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    try:
        qrs_band = signal.sosfiltfilt(sos, centered)
    except ValueError:
        qrs_band = signal.sosfilt(sos, centered)

    derivative = np.diff(qrs_band, prepend=qrs_band[0]) * fs
    energy = derivative ** 2
    window = max(1, int(round(0.12 * fs)))
    integrated = np.convolve(energy, np.ones(window) / window, mode="same")

    if not np.any(integrated > 0) or not np.all(np.isfinite(integrated)):
        candidates = np.array([], dtype=int)
    else:
        med = float(np.median(integrated))
        mad = float(np.median(np.abs(integrated - med)))
        threshold = med + max(3.0 * mad, 0.15 * float(np.std(integrated)))
        candidates, _ = signal.find_peaks(
            integrated, height=threshold, distance=max(1, int(round(0.25 * fs)))
        )

    radius = max(1, int(round(0.08 * fs)))
    peaks = []
    for candidate in candidates:
        left, right = max(0, int(candidate) - radius), min(len(qrs_band), int(candidate) + radius + 1)
        if right <= left:
            continue
        refined = left + int(np.argmax(np.abs(qrs_band[left:right])))
        if not peaks or refined - peaks[-1] >= int(round(0.25 * fs)):
            peaks.append(refined)
        elif abs(qrs_band[refined]) > abs(qrs_band[peaks[-1]]):
            peaks[-1] = refined

    peaks = np.asarray(sorted(set(peaks)), dtype=int)
    rr = np.diff(peaks) / fs if len(peaks) >= 2 else np.array([])
    valid_rr = rr[(rr >= 0.25) & (rr <= 2.5)]
    bpm = float(60.0 / np.mean(valid_rr)) if len(valid_rr) else None
    return {
        "r_peak_indices": peaks.astype(int).tolist(),
        "r_peak_times": (peaks / fs).astype(float).tolist(),
        "rr_intervals_ms": (rr * 1000.0).round(2).astype(float).tolist(),
        "heart_rate_bpm": round(bpm, 1) if bpm is not None else None,
        "r_peak_count": int(len(peaks)),
    }


def handle_ecg_request():
    file = (
        request.files.get("file")
        or request.files.get("ecg_file")
        or request.files.get("signal")
    )
    if file is None or file.filename == "":
        return jsonify({"success": False, "error": "Please upload an ECG CSV/TXT file."}), 400

    try:
        fs = float(request.form.get("sampling_rate", request.form.get("fs", 250)))
        if not np.isfinite(fs) or fs <= 0:
            return jsonify({"success": False, "error": "Sampling rate must be a positive number."}), 400

        method = request.form.get("method") or request.form.get("filter") or "original"
        data = read_signal_file(file)
        raw_signal = np.asarray(data, dtype=float).flatten().copy()

        if len(raw_signal) < 2:
            return jsonify({"success": False, "error": "The uploaded ECG file must contain at least two numeric samples."}), 400
        if not np.all(np.isfinite(raw_signal)):
            return jsonify({"success": False, "error": "The ECG signal contains invalid numeric values."}), 400

        filtered = np.asarray(filter_signal(raw_signal, fs, method), dtype=float)
        if len(filtered) != len(raw_signal):
            raise ValueError("Filtering changed the number of ECG samples.")

        metrics = detect_ecg_r_peaks(filtered, fs)
        frequencies, magnitude = calculate_fft(filtered, fs)
        features = signal_features(filtered, fs)

        return jsonify({
            "success": True,
            "method": method,
            "sampling_rate": fs,
            "samples": int(len(filtered)),
            "signal": filtered.tolist(),
            "raw_signal": raw_signal.tolist(),
            "filtered_signal": filtered.tolist(),
            "time": (np.arange(len(filtered)) / fs).tolist(),
            "frequency": frequencies,
            "fft": magnitude,
            "features": features,
            "r_peak_indices": metrics["r_peak_indices"],
            "r_peak_times": metrics["r_peak_times"],
            "rr_intervals_ms": metrics["rr_intervals_ms"],
            "heart_rate_bpm": metrics["heart_rate_bpm"],
            "r_peak_count": metrics["r_peak_count"],
            "detector": "Pan-Tompkins-inspired QRS detector",
            "analysis_note": (
                "Educational signal-processing estimate only; not intended for clinical diagnosis. "
                "Validate against annotated ECG data before research or clinical use."
            )
        })
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        app.logger.exception("ECG processing failed")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route(
    "/upload_ecg",
    methods=["POST"]
)
@app.route(
    "/process_ecg",
    methods=["POST"]
)
@app.route(
    "/analyze_ecg",
    methods=["POST"]
)
@app.route(
    "/api/ecg",
    methods=["POST"]
)
def ecg_process():

    return handle_ecg_request()


@app.route(
    "/ecg/filter",
    methods=["POST"]
)
@app.route(
    "/filter_ecg",
    methods=["POST"]
)
def ecg_filter():

    return handle_ecg_request()



@app.route("/api/ecg/report", methods=["POST"])
def ecg_report():
    """Create an educational ECG analysis PDF from submitted analysis metrics."""
    try:
        payload = request.get_json(silent=True) or {}
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4,
                                rightMargin=42, leftMargin=42,
                                topMargin=42, bottomMargin=42)
        styles = getSampleStyleSheet()
        story = [
            Paragraph("ECG Analysis Report", styles["Title"]),
            Spacer(1, 10),
            Paragraph("Generated: " + datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                      styles["Normal"]),
            Spacer(1, 16)
        ]
        rows = [
            ["Parameter", "Result"],
            ["Sampling rate", f'{payload.get("sampling_rate", "N/A")} Hz'],
            ["Number of samples", str(payload.get("samples", "N/A"))],
            ["Duration", f'{payload.get("duration", "N/A")} seconds'],
            ["Detected R peaks", str(payload.get("r_peak_count", "N/A"))],
            ["Estimated heart rate", f'{payload.get("heart_rate_bpm", "N/A")} BPM'],
            ["Mean RR interval", f'{payload.get("mean_rr_ms", "N/A")} ms'],
            ["RR variability (CV)", f'{payload.get("rr_cv_percent", "N/A")} %'],
            ["Signal quality", str(payload.get("quality", "Not assessed"))],
            ["Educational rhythm screen", str(payload.get("rhythm_screen", "Not assessed"))],
        ]
        table = Table(rows, colWidths=[220, 260])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123f63")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5df")),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.extend([table, Spacer(1, 18),
            Paragraph("Important note", styles["Heading2"]),
            Paragraph("This report is generated by an educational signal-processing tool. "
                      "Heart-rate and rhythm-screening values are estimates, may be affected "
                      "by signal quality and peak-detection errors, and must not be used for "
                      "clinical diagnosis or treatment decisions.", styles["BodyText"])
        ])
        doc.build(story)
        buffer.seek(0)
        return send_file(buffer, mimetype="application/pdf", as_attachment=True,
                         download_name="ECG_Analysis_Report.pdf")
    except Exception as exc:
        app.logger.exception("ECG report generation failed")
        return jsonify({"success": False, "error": str(exc)}), 500


# =========================================================
# EEG
# =========================================================

def handle_eeg_request():

    file = (
        request.files.get("file")
        or request.files.get("eeg_file")
        or request.files.get("signal")
    )

    if file is None or file.filename == "":

        return jsonify({
            "success": False,
            "error":
                "Please upload an EEG CSV/TXT file."
        }), 400

    try:

        fs = float(
            request.form.get(
                "sampling_rate",
                request.form.get(
                    "fs",
                    250
                )
            )
        )

        if not np.isfinite(fs) or fs <= 0:
            return jsonify({
                "success": False,
                "error": "Sampling rate must be a positive number."
            }), 400

        method = (
            request.form.get("method")
            or request.form.get("filter")
            or "original"
        )

        data = read_signal_file(
            file
        )

        filtered = filter_signal(
            data,
            fs,
            method
        )

        frequencies, magnitude = (
            calculate_fft(
                filtered,
                fs
            )
        )

        bands = {}

        if (
            SCIPY_AVAILABLE
            and len(filtered) > 1
        ):

            freqs = np.asarray(
                frequencies
            )

            power = (
                np.asarray(magnitude)
                ** 2
            )

            eeg_bands = {

                "Delta": (
                    0.5,
                    4
                ),

                "Theta": (
                    4,
                    8
                ),

                "Alpha": (
                    8,
                    13
                ),

                "Beta": (
                    13,
                    30
                ),

                "Gamma": (
                    30,
                    45
                )

            }

            for name, (
                low,
                high
            ) in eeg_bands.items():

                mask = (
                    (freqs >= low)
                    &
                    (freqs < high)
                )

                bands[name] = round(

                    float(
                        np.mean(
                            power[mask]
                        )
                    )
                    if np.any(mask)
                    else 0,

                    4
                )

        return jsonify({

            "success": True,

            "method": method,

            "sampling_rate": fs,

            "samples":
                len(filtered),

            "signal":
                filtered.tolist(),

            "filtered_signal":
                filtered.tolist(),

            "time":
                (
                    np.arange(
                        len(filtered)
                    ) / fs
                ).tolist(),

            "frequency":
                frequencies,

            "fft":
                magnitude,

            "bands":
                bands,

            "features":
                signal_features(
                    filtered,
                    fs
                )

        })

    except Exception as e:

        return jsonify({

            "success": False,

            "error": str(e)

        }), 500


@app.route(
    "/upload_eeg",
    methods=["POST"]
)
@app.route(
    "/process_eeg",
    methods=["POST"]
)
@app.route(
    "/analyze_eeg",
    methods=["POST"]
)
@app.route(
    "/api/eeg",
    methods=["POST"]
)
def eeg_process():

    return handle_eeg_request()


# =========================================================
# EMG
# =========================================================

def handle_emg_request():

    file = (
        request.files.get("file")
        or request.files.get("emg_file")
        or request.files.get("signal")
    )

    if file is None or file.filename == "":

        return jsonify({
            "success": False,
            "error":
                "Please upload an EMG CSV/TXT file."
        }), 400

    try:

        fs = float(
            request.form.get(
                "sampling_rate",
                request.form.get(
                    "fs",
                    1000
                )
            )
        )

        method = (
            request.form.get("method")
            or request.form.get("filter")
            or "band-pass"
        )

        data = read_signal_file(
            file
        )

        raw_signal = np.asarray(data, dtype=float).flatten().copy()

        filtered = filter_signal(
            raw_signal,
            fs,
            method
        )

        # Full-wave rectification
        rectified = np.abs(
            filtered
        )

        # Envelope
        if (
            SCIPY_AVAILABLE
            and len(rectified) > 5
        ):

            window = max(
                3,
                int(fs * 0.05)
            )

            window = min(
                window,
                len(rectified)
            )

            kernel = (
                np.ones(window)
                / window
            )

            envelope = np.convolve(
                rectified,
                kernel,
                mode="same"
            )

        else:

            envelope = rectified

        frequencies, magnitude = (
            calculate_fft(
                filtered,
                fs
            )
        )

        features = signal_features(
            filtered,
            fs
        )

        features.update({

            "rms": round(

                float(
                    np.sqrt(
                        np.mean(
                            filtered ** 2
                        )
                    )
                ),

                4
            ),

            "mean_absolute_value":
                round(

                    float(
                        np.mean(
                            np.abs(
                                filtered
                            )
                        )
                    ),

                    4
                )

        })

        return jsonify({

            "success": True,

            "method": method,

            "sampling_rate": fs,

            "samples":
                len(filtered),

            "signal":
                filtered.tolist(),

            "raw_signal":
                raw_signal.tolist(),

            "filtered_signal":
                filtered.tolist(),

            "rectified_signal":
                rectified.tolist(),

            "envelope":
                envelope.tolist(),

            "time":
                (
                    np.arange(
                        len(filtered)
                    ) / fs
                ).tolist(),

            "frequency":
                frequencies,

            "fft":
                magnitude,

            "features":
                features

        })

    except Exception as e:

        return jsonify({

            "success": False,

            "error": str(e)

        }), 500



@app.route("/generate_emg_report", methods=["POST"])
def generate_emg_report():
    from flask import current_app

    try:
        payload = request.get_json(silent=True) or {}
        features = payload.get("features") or {}

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40,
        )
        styles = getSampleStyleSheet()
        story = [
            Paragraph("EMG Signal Analysis Report", styles["Title"]),
            Spacer(1, 12),
            Paragraph(
                "Generated: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                styles["Normal"],
            ),
            Spacer(1, 12),
        ]

        rows = [
            ["Parameter", "Value"],
            ["Sampling rate (Hz)", str(payload.get("sampling_rate", "Not provided"))],
            ["Number of samples", str(payload.get("samples", "Not provided"))],
            ["Filter method", str(payload.get("method", "Not provided"))],
        ]

        for key, value in features.items():
            if isinstance(value, (str, int, float, bool)):
                rows.append([str(key).replace("_", " ").title(), str(value)])

        table = Table(rows, colWidths=[230, 260], repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(table)
        story.append(Spacer(1, 14))

        # Generate an EMG waveform graph for the PDF report.
        raw_signal = payload.get("signal") or []
        if isinstance(raw_signal, list) and len(raw_signal) > 1:
            try:
                signal_array = np.asarray(raw_signal, dtype=float)
                signal_array = signal_array[np.isfinite(signal_array)]

                if len(signal_array) > 1:
                    fs = float(payload.get("sampling_rate") or 1000)
                    if not np.isfinite(fs) or fs <= 0:
                        fs = 1000.0

                    step = max(1, len(signal_array) // 2000)
                    plotted_signal = signal_array[::step]
                    time_axis = np.arange(len(plotted_signal)) * step / fs

                    fig, ax = plt.subplots(figsize=(7.2, 3.0))
                    ax.plot(time_axis, plotted_signal, linewidth=0.7)
                    ax.set_title("EMG Waveform")
                    ax.set_xlabel("Time (s)")
                    ax.set_ylabel("Amplitude")
                    ax.grid(True, alpha=0.3)
                    fig.tight_layout()

                    plot_buffer = io.BytesIO()
                    fig.savefig(plot_buffer, format="png", dpi=150)
                    plt.close(fig)
                    plot_buffer.seek(0)

                    story.append(Paragraph("EMG Waveform", styles["Heading2"]))
                    story.append(RLImage(plot_buffer, width=500, height=208))
                    story.append(Spacer(1, 14))
            except (ValueError, TypeError, OverflowError):
                current_app.logger.warning("Could not create EMG waveform plot")

        # Raw versus filtered EMG comparison graph.
        raw_values = payload.get("raw_signal") or []
        filtered_values = payload.get("signal") or []

        if (
            isinstance(raw_values, list)
            and isinstance(filtered_values, list)
            and len(raw_values) > 1
            and len(filtered_values) > 1
        ):
            try:
                raw_array = np.asarray(raw_values, dtype=float)
                filtered_array = np.asarray(filtered_values, dtype=float)

                count = min(len(raw_array), len(filtered_array))
                raw_array = raw_array[:count]
                filtered_array = filtered_array[:count]

                valid = np.isfinite(raw_array) & np.isfinite(filtered_array)
                raw_array = raw_array[valid]
                filtered_array = filtered_array[valid]

                if len(raw_array) > 1:
                    fs = float(payload.get("sampling_rate") or 1000)
                    if not np.isfinite(fs) or fs <= 0:
                        fs = 1000.0

                    step = max(1, len(raw_array) // 2000)
                    time_axis = np.arange(0, len(raw_array), step)[:2000] / fs
                    raw_plot = raw_array[::step][:2000]
                    filtered_plot = filtered_array[::step][:2000]

                    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.5), sharex=True)
                    axes[0].plot(time_axis[:len(raw_plot)], raw_plot, linewidth=0.7)
                    axes[0].set_title("Raw EMG Signal")
                    axes[0].set_ylabel("Amplitude")
                    axes[0].grid(True, alpha=0.3)

                    axes[1].plot(time_axis[:len(filtered_plot)], filtered_plot, linewidth=0.7)
                    axes[1].set_title("Filtered EMG Signal")
                    axes[1].set_xlabel("Time (s)")
                    axes[1].set_ylabel("Amplitude")
                    axes[1].grid(True, alpha=0.3)

                    fig.tight_layout()
                    comparison_buffer = io.BytesIO()
                    fig.savefig(comparison_buffer, format="png", dpi=150)
                    plt.close(fig)
                    comparison_buffer.seek(0)

                    story.append(Paragraph(
                        "Raw vs Filtered EMG Comparison",
                        styles["Heading2"],
                    ))
                    story.append(RLImage(comparison_buffer, width=500, height=312))
                    story.append(Spacer(1, 14))

                    # Overlay graph: raw and filtered signals on the same axes.
                    fig, ax = plt.subplots(figsize=(7.2, 3.2))
                    overlay_time = np.arange(len(raw_plot)) * step / fs

                    ax.plot(
                        overlay_time,
                        raw_plot,
                        linewidth=0.7,
                        label="Raw EMG",
                        alpha=0.7,
                    )
                    ax.plot(
                        overlay_time,
                        filtered_plot,
                        linewidth=0.8,
                        label="Filtered EMG",
                        alpha=0.9,
                    )
                    ax.set_title("Raw vs Filtered EMG Overlay")
                    ax.set_xlabel("Time (s)")
                    ax.set_ylabel("Amplitude")
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    fig.tight_layout()

                    overlay_buffer = io.BytesIO()
                    fig.savefig(overlay_buffer, format="png", dpi=150)
                    plt.close(fig)
                    overlay_buffer.seek(0)

                    story.append(Paragraph(
                        "Overlay Comparison",
                        styles["Heading2"],
                    ))
                    story.append(RLImage(overlay_buffer, width=500, height=222))
                    story.append(Spacer(1, 14))

                    # Difference signal: raw minus filtered.
                    difference_plot = raw_plot - filtered_plot
                    difference_rms = float(np.sqrt(np.mean(difference_plot ** 2)))
                    difference_max = float(np.max(np.abs(difference_plot)))
                    difference_mean = float(np.mean(difference_plot))

                    fig, ax = plt.subplots(figsize=(7.2, 3.0))
                    ax.plot(
                        overlay_time,
                        difference_plot,
                        linewidth=0.7,
                        label="Raw - Filtered",
                    )
                    ax.axhline(0, linewidth=0.8, linestyle="--")
                    ax.set_title("EMG Difference Signal")
                    ax.set_xlabel("Time (s)")
                    ax.set_ylabel("Amplitude Difference")
                    ax.grid(True, alpha=0.3)
                    ax.legend()
                    fig.tight_layout()

                    difference_buffer = io.BytesIO()
                    fig.savefig(difference_buffer, format="png", dpi=150)
                    plt.close(fig)
                    difference_buffer.seek(0)

                    story.append(Paragraph(
                        "Raw - Filtered Difference",
                        styles["Heading2"],
                    ))
                    story.append(RLImage(difference_buffer, width=500, height=208))
                    story.append(Spacer(1, 8))

                    difference_table = [
                        ["Difference Metric", "Value"],
                        ["Difference RMS", f"{difference_rms:.6f}"],
                        ["Maximum Absolute Difference", f"{difference_max:.6f}"],
                        ["Mean Difference", f"{difference_mean:.6f}"],
                    ]
                    diff_table = Table(difference_table, colWidths=[250, 180])
                    diff_table.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]))
                    story.append(diff_table)
                    story.append(Spacer(1, 14))

                    # Frequency-domain comparison using FFT.
                    if len(raw_array) > 1 and len(filtered_array) > 1:
                        raw_fft_signal = raw_array - np.mean(raw_array)
                        filtered_fft_signal = filtered_array - np.mean(filtered_array)

                        fft_freq = np.fft.rfftfreq(count, d=1.0 / fs)
                        raw_magnitude = np.abs(np.fft.rfft(raw_fft_signal))
                        filtered_magnitude = np.abs(np.fft.rfft(filtered_fft_signal))

                        # Normalize magnitudes to make the spectra easier to compare.
                        raw_magnitude = raw_magnitude / max(count, 1)
                        filtered_magnitude = filtered_magnitude / max(count, 1)

                        max_frequency = min(fs / 2.0, 500.0)
                        frequency_mask = fft_freq <= max_frequency

                        fig, ax = plt.subplots(figsize=(7.2, 3.2))
                        ax.plot(
                            fft_freq[frequency_mask],
                            raw_magnitude[frequency_mask],
                            linewidth=0.8,
                            label="Raw EMG",
                            alpha=0.8,
                        )
                        ax.plot(
                            fft_freq[frequency_mask],
                            filtered_magnitude[frequency_mask],
                            linewidth=0.8,
                            label="Filtered EMG",
                            alpha=0.9,
                        )
                        ax.set_title("Raw vs Filtered EMG Frequency Spectrum")
                        ax.set_xlabel("Frequency (Hz)")
                        ax.set_ylabel("Magnitude")
                        ax.legend()
                        ax.grid(True, alpha=0.3)
                        fig.tight_layout()

                        fft_buffer = io.BytesIO()
                        fig.savefig(fft_buffer, format="png", dpi=150)
                        plt.close(fig)
                        fft_buffer.seek(0)

                        story.append(Paragraph(
                            "Frequency-Domain Comparison (FFT)",
                            styles["Heading2"],
                        ))
                        story.append(RLImage(fft_buffer, width=500, height=222))
                        story.append(Spacer(1, 14))

            except (ValueError, TypeError, OverflowError):
                current_app.logger.warning("Could not create raw/filtered EMG comparison plot")

        story.append(Paragraph(
            "Educational signal-processing output only; not intended for clinical diagnosis.",
            styles["Italic"],
        ))

        doc.build(story)
        buffer.seek(0)

        return send_file(
            buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name="EMG_Analysis_Report.pdf",
        )

    except Exception:
        current_app.logger.exception("Failed to generate EMG PDF report")
        return jsonify({
            "success": False,
            "error": "Could not generate the EMG PDF report. Please analyze the signal again and retry.",
        }), 500

@app.route(
    "/upload_emg",
    methods=["POST"]
)
@app.route(
    "/process_emg",
    methods=["POST"]
)
@app.route(
    "/analyze_emg",
    methods=["POST"]
)
@app.route(
    "/api/emg",
    methods=["POST"]
)
def emg_process():

    return handle_emg_request()

# =========================================================
# PPG SIGNAL PROCESSING
# =========================================================

def load_ppg_signal(file):

    filename = file.filename.lower()

    data = file.read()

    if filename.endswith(".csv"):

        text = data.decode(
            "utf-8",
            errors="ignore"
        )

        lines = text.splitlines()

        values = []

        for line in lines:

            line = line.strip()

            if not line:
                continue

            # Handle CSV rows
            parts = line.replace(
                ";", ","
            ).split(",")

            # Take the last numeric value
            found = False

            for part in reversed(parts):

                try:

                    value = float(
                        part.strip()
                    )

                    values.append(value)

                    found = True

                    break

                except ValueError:

                    continue

            if not found:
                continue

        if not values:

            raise ValueError(
                "No numeric PPG values found in CSV."
            )

        return np.array(
            values,
            dtype=np.float64
        )

    # TXT / DAT
    text = data.decode(
        "utf-8",
        errors="ignore"
    )

    values = []

    for line in text.splitlines():

        for part in line.replace(
            ",", " "
        ).split():

            try:

                values.append(
                    float(part)
                )

            except ValueError:

                continue

    if not values:

        raise ValueError(
            "No numeric PPG values found."
        )

    return np.array(
        values,
        dtype=np.float64
    )


def calculate_ppg_heart_rate(
    signal_data,
    sampling_rate
):

    if len(signal_data) < 10:

        return 0

    signal_data = np.asarray(
        signal_data,
        dtype=float
    )

    # Normalize
    signal_data = (
        signal_data -
        np.mean(signal_data)
    )

    std = np.std(
        signal_data
    )

    if std > 0:

        signal_data = (
            signal_data / std
        )

    # Peak detection
    if SCIPY_AVAILABLE:

        distance = max(
            int(
                sampling_rate * 0.4
            ),
            1
        )

        prominence = max(
            np.std(signal_data) * 0.3,
            0.1
        )

        peaks, _ = signal.find_peaks(
            signal_data,
            distance=distance,
            prominence=prominence
        )

    else:

        peaks = []

        for i in range(
            1,
            len(signal_data) - 1
        ):

            if (
                signal_data[i]
                > signal_data[i - 1]
                and
                signal_data[i]
                > signal_data[i + 1]
            ):

                peaks.append(i)

    if len(peaks) < 2:

        return 0

    intervals = np.diff(
        peaks
    ) / sampling_rate

    intervals = intervals[
        (intervals > 0.3) &
        (intervals < 2.0)
    ]

    if len(intervals) == 0:

        return 0

    bpm = 60 / np.mean(
        intervals
    )

    return round(
        float(bpm),
        1
    )


def process_ppg_signal(
    signal_data,
    method,
    sampling_rate=100
):

    signal_data = np.asarray(
        signal_data,
        dtype=float
    )

    method = (
        method or "original"
    ).lower().strip()

    # Original
    if method == "original":

        return signal_data

    # Normalize
    if method == "normalize":

        minimum = np.min(
            signal_data
        )

        maximum = np.max(
            signal_data
        )

        if maximum == minimum:

            return np.zeros_like(
                signal_data
            )

        return (
            signal_data - minimum
        ) / (
            maximum - minimum
        )

    # Detect PPG peaks.
    # Keep the complete waveform; peak indices are returned separately by the API.
    if method == "peaks":
        return signal_data

    # Filtering
    if method in [
        "filter",
        "filtered"
    ]:

        if SCIPY_AVAILABLE:

            b, a = signal.butter(
                3,
                [0.5, min(8.0, sampling_rate * 0.45)],
                btype="bandpass",
                fs=sampling_rate
            )

            return signal.filtfilt(
                b,
                a,
                signal_data
            )

        return signal_data

    # Smoothing
    if method == "smooth":

        window = 5

        if len(signal_data) < window:

            return signal_data

        kernel = np.ones(
            window
        ) / window

        return np.convolve(
            signal_data,
            kernel,
            mode="same"
        )

    return signal_data




def detect_ppg_peaks(signal_data, sampling_rate):
    """Return sample indices of prominent PPG peaks."""
    values = np.asarray(signal_data, dtype=float).flatten()

    if len(values) < 3 or not np.all(np.isfinite(values)):
        return []

    if SCIPY_AVAILABLE:
        centered = values - np.median(values)
        prominence = max(float(np.std(centered)) * 0.3, 1e-9)
        distance = max(int(sampling_rate * 0.4), 1)

        peaks, _ = signal.find_peaks(
            centered,
            distance=distance,
            prominence=prominence
        )
        return peaks.astype(int).tolist()

    peaks = []
    for i in range(1, len(values) - 1):
        if values[i] > values[i - 1] and values[i] > values[i + 1]:
            if not peaks or i - peaks[-1] >= int(sampling_rate * 0.4):
                peaks.append(i)

    return peaks

@app.route(
    "/upload_ppg",
    methods=["POST"]
)
@app.route(
    "/process_ppg",
    methods=["POST"]
)
@app.route(
    "/analyze_ppg",
    methods=["POST"]
)
@app.route(
    "/api/ppg",
    methods=["POST"]
)
def ppg_process():

    try:

        file = (
            request.files.get("file")
        )

        if file is None:

            return jsonify({

                "success": False,

                "error":
                    "Please upload a PPG CSV or TXT file."

            }), 400

        ppg_data = load_ppg_signal(
            file
        )

        method = (
            request.form.get(
                "method"
            )
            or "original"
        )

        sampling_rate = float(
            request.form.get("sampling_rate", 125)
        )

        if not np.isfinite(sampling_rate) or sampling_rate <= 0:
            return jsonify({
                "success": False,
                "error": "Sampling rate must be a positive number."
            }), 400

        processed = process_ppg_signal(
            ppg_data,
            method,
            sampling_rate=sampling_rate
        )

        # Detect peaks on the actual processed waveform.
        peak_indices = detect_ppg_peaks(
            processed,
            sampling_rate
        )

        # Calculate heart rate from detected peak intervals.
        if len(peak_indices) >= 2:
            intervals = np.diff(peak_indices) / sampling_rate
            intervals = intervals[(intervals > 0.3) & (intervals < 2.0)]
            heart_rate = round(float(60 / np.mean(intervals)), 1) if len(intervals) else 0
        else:
            heart_rate = 0

        return jsonify({

            "success": True,

            "signal":
                processed.tolist(),

            "peak_indices":
                peak_indices,

            "heart_rate":
                heart_rate,

            "sampling_rate":
                sampling_rate,

            "minimum":
                round(
                    float(
                        np.min(
                            processed
                        )
                    ),
                    4
                ),

            "maximum":
                round(
                    float(
                        np.max(
                            processed
                        )
                    ),
                    4
                ),

            "samples":
                int(
                    len(processed)
                )

        })

    except Exception as e:

        return jsonify({

            "success": False,

            "error":
                str(e)
        }), 500


@app.route("/download/ppg/report", methods=["POST"])
def download_ppg_report():
    try:
        payload = request.get_json(silent=True) or {}
        values = np.asarray(payload.get("signal", []), dtype=float).flatten()

        if values.size == 0:
            return jsonify({
                "success": False,
                "error": "No processed PPG signal was provided."
            }), 400

        if not np.all(np.isfinite(values)):
            return jsonify({
                "success": False,
                "error": "The PPG signal contains invalid values."
            }), 400

        sampling_rate = float(payload.get("sampling_rate", 100))
        if not np.isfinite(sampling_rate) or sampling_rate <= 0:
            return jsonify({
                "success": False,
                "error": "Sampling rate must be a positive number."
            }), 400

        heart_rate = payload.get("heart_rate", "Not available")
        minimum = float(np.min(values))
        maximum = float(np.max(values))
        duration = len(values) / sampling_rate

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            title="PPG Signal Analysis Report"
        )
        styles = getSampleStyleSheet()
        story = [
            Paragraph("PPG Signal Analysis Report", styles["Title"]),
            Spacer(1, 12),
            Paragraph(
                "Photoplethysmography (PPG) signal processing summary",
                styles["Normal"]
            ),
            Spacer(1, 14),
        ]

        table_data = [
            ["Parameter", "Value"],
            ["Samples", str(len(values))],
            ["Sampling rate", f"{sampling_rate:g} Hz"],
            ["Duration", f"{duration:.3f} seconds"],
            ["Heart rate estimate", f"{heart_rate} BPM"],
            ["Minimum signal value", f"{minimum:.6g}"],
            ["Maximum signal value", f"{maximum:.6g}"],
            ["Report generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ]

        table = Table(table_data, colWidths=[200, 250])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123b5d")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.extend([table, Spacer(1, 18)])

        figure, axis = plt.subplots(figsize=(8, 3.2))
        time_values = np.arange(len(values)) / sampling_rate
        axis.plot(time_values, values, linewidth=0.8)
        axis.set_title("Processed PPG Waveform")
        axis.set_xlabel("Time (seconds)")
        axis.set_ylabel("Signal amplitude")
        axis.grid(True, alpha=0.3)
        figure.tight_layout()

        graph_buffer = io.BytesIO()
        figure.savefig(graph_buffer, format="png", dpi=150)
        plt.close(figure)
        graph_buffer.seek(0)

        story.append(RLImage(graph_buffer, width=480, height=192))
        story.extend([
            Spacer(1, 14),
            Paragraph(
                "Educational analysis only. This report is not a medical "
                "diagnosis and should not be used alone for clinical decisions.",
                styles["Italic"]
            ),
        ])

        doc.build(story)
        buffer.seek(0)

        return send_file(
            buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name="PPG_Analysis_Report.pdf"
        )

    except (TypeError, ValueError) as exc:
        return jsonify({
            "success": False,
            "error": f"Invalid PPG report data: {exc}"
        }), 400
    except Exception:
        app.logger.exception("Failed to generate PPG PDF report")
        return jsonify({
            "success": False,
            "error": "Could not generate the PPG PDF report."
        }), 500


# =========================================================
# X-RAY IMAGE PROCESSING
# =========================================================

def load_xray_file(file):

    filename = file.filename.lower()

    data = file.read()

    # -----------------------------------------
    # DICOM X-RAY
    # -----------------------------------------

    if filename.endswith(".dcm"):

        if not PYDICOM_AVAILABLE:

            raise ValueError(
                "pydicom is required for DICOM files."
            )

        dataset = pydicom.dcmread(
            io.BytesIO(data)
        )

        array = dataset.pixel_array.astype(
            np.float32
        )

        # Apply Rescale Slope / Intercept
        slope = float(
            getattr(
                dataset,
                "RescaleSlope",
                1
            )
        )

        intercept = float(
            getattr(
                dataset,
                "RescaleIntercept",
                0
            )
        )

        array = (
            array * slope
        ) + intercept

        return array

    # -----------------------------------------
    # NORMAL IMAGE
    # PNG / JPG / JPEG / TIFF / BMP
    # -----------------------------------------

    image = Image.open(
        io.BytesIO(data)
    )

    image = ImageOps.grayscale(
        image
    )

    return np.asarray(
        image,
        dtype=np.float32
    )


def process_xray_image(
    array,
    method
):

    method = (
        method or "original"
    ).lower().strip()

    # Convert to 8-bit image
    normalized = normalize_to_uint8(
        array
    )

    # -----------------------------------------
    # ORIGINAL
    # -----------------------------------------

    if method in [
        "original",
        "none"
    ]:

        result = normalized

    # -----------------------------------------
    # GRAYSCALE
    # -----------------------------------------

    elif method == "grayscale":

        result = normalized

    # -----------------------------------------
    # CONTRAST ENHANCEMENT
    # -----------------------------------------

    elif method == "contrast":

        image = Image.fromarray(
            normalized
        )

        enhancer = ImageEnhance.Contrast(
            image
        )

        result = np.asarray(
            enhancer.enhance(
                1.6
            ),
            dtype=np.uint8
        )

    # -----------------------------------------
    # NOISE REDUCTION
    # -----------------------------------------

    elif method in [
        "denoise",
        "noise reduction"
    ]:

        image = Image.fromarray(
            normalized
        )

        image = image.filter(
            ImageFilter.MedianFilter(
                size=3
            )
        )

        result = np.asarray(
            image,
            dtype=np.uint8
        )

    # -----------------------------------------
    # SHARPEN
    # -----------------------------------------

    elif method == "sharpen":

        image = Image.fromarray(
            normalized
        )

        image = image.filter(
            ImageFilter.UnsharpMask(
                radius=2,
                percent=180,
                threshold=3
            )
        )

        result = np.asarray(
            image,
            dtype=np.uint8
        )

    # -----------------------------------------
    # EDGE DETECTION
    # -----------------------------------------

    elif method in [
        "edge",
        "edge detection"
    ]:

        image = Image.fromarray(
            normalized
        )

        image = image.filter(
            ImageFilter.FIND_EDGES
        )

        result = np.asarray(
            image,
            dtype=np.uint8
        )

    # -----------------------------------------
    # THRESHOLD / SEGMENTATION
    # -----------------------------------------

    elif method in [
        "threshold",
        "segmentation"
    ]:

        threshold = np.mean(
            normalized
        )

        result = np.where(
            normalized >= threshold,
            255,
            0
        ).astype(
            np.uint8
        )

    else:

        result = normalized

    return Image.fromarray(
        result
    )


def handle_xray_request():

    file = (
        request.files.get("file")
        or request.files.get("image")
        or request.files.get("xray_file")
    )

    if (
        file is None
        or file.filename == ""
    ):

        return jsonify({

            "success": False,

            "error":
                "Please upload an X-Ray image."

        }), 400

    try:

        method = (
            request.form.get(
                "method"
            )
            or "original"
        )

        # Load X-Ray
        array = load_xray_file(
            file
        )

        # Original image
        original_image = Image.fromarray(
            normalize_to_uint8(
                array
            )
        )

        # Process image
        processed_image = process_xray_image(
            array,
            method
        )

        # Convert to Base64
        original_b64 = image_to_base64(
            original_image
        )

        processed_b64 = image_to_base64(
            processed_image
        )

        # Save result
        save_processed_image(
            processed_image,
            "processed_xray.png"
        )

        # Image information
        height, width = (
            array.shape[:2]
        )

        minimum = float(
            np.min(array)
        )

        maximum = float(
            np.max(array)
        )

        mean = float(
            np.mean(array)
        )

        return jsonify({

            "success": True,

            "method":
                method,

            "original_image":
                original_b64,

            "processed_image":
                processed_b64,

            "image":
                processed_b64,

            "result":
                processed_b64,

            "width":
                int(width),

            "height":
                int(height),

            "minimum":
                round(
                    minimum,
                    2
                ),

            "maximum":
                round(
                    maximum,
                    2
                ),

            "mean":
                round(
                    mean,
                    2
                ),

            "download_url":
                "/download/xray"

        })

    except Exception as e:

        return jsonify({

            "success": False,

            "error":
                str(e)

        }), 500


# =========================================================
# X-RAY API ROUTES
# =========================================================

@app.route(
    "/upload_xray",
    methods=["POST"]
)
@app.route(
    "/process_xray",
    methods=["POST"]
)
@app.route(
    "/analyze_xray",
    methods=["POST"]
)
@app.route(
    "/api/xray",
    methods=["POST"]
)
def xray_process():

    return handle_xray_request()


# =========================================================
# X-RAY DOWNLOAD
# =========================================================

@app.route(
    "/download/xray"
)
def download_xray():

    path = os.path.join(
        RESULT_FOLDER,
        "processed_xray.png"
    )

    if not os.path.exists(
        path
    ):

        return (
            "No processed X-Ray available.",
            404
        )

    return send_file(
        path,
        as_attachment=True,
        download_name="processed_xray.png"
    )


# =========================================================
# ULTRASOUND IMAGE PROCESSING
# =========================================================

def process_ultrasound(img, method):

    method = (
        method or "original"
    ).lower().strip()

    if method in ["original", "none"]:
        return img

    if method in [
        "contrast",
        "contrast enhancement"
    ]:
        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(1.6)

    if method in [
        "denoise",
        "median",
        "noise reduction",
        "speckle reduction"
    ]:
        return img.filter(
            ImageFilter.MedianFilter(size=3)
        )

    if method in ["sharpen", "image sharpening"]:
        return img.filter(
            ImageFilter.UnsharpMask(
                radius=2,
                percent=180,
                threshold=3
            )
        )

    if method in [
        "edge",
        "edge detection",
        "edges"
    ]:
        return img.filter(
            ImageFilter.FIND_EDGES
        )

    if method in [
        "threshold",
        "segmentation",
        "threshold / segmentation"
    ]:
        arr = np.array(img)
        threshold = float(np.mean(arr))
        result = np.where(
            arr >= threshold,
            255,
            0
        ).astype(np.uint8)
        return Image.fromarray(result)

    return img


def handle_ultrasound_request():

    file = (
        request.files.get("file")
        or request.files.get("image")
        or request.files.get("ultrasound_file")
    )

    if file is None or file.filename == "":
        return jsonify({
            "success": False,
            "error":
                "Please upload an ultrasound image."
        }), 400

    try:

        method = (
            request.form.get("method")
            or request.form.get("processing_method")
            or "original"
        )

        filename = (file.filename or "").lower()
        selected_frame = max(0, int(request.form.get("frame_index", 0) or 0))
        frame_count = 1
        dicom_metadata = {}

        # DICOM (single-frame and multiframe ultrasound)
        if filename.endswith((".dcm", ".dicom")) or file.mimetype in ("application/dicom", "application/dicom+json"):
            if not PYDICOM_AVAILABLE:
                raise ValueError("DICOM support requires pydicom. Install it with: pip install pydicom")
            file.seek(0)
            ds = pydicom.dcmread(file, force=True)
            if not hasattr(ds, "pixel_array"):
                raise ValueError("DICOM file contains no image PixelData.")
            pixels = np.asarray(ds.pixel_array)
            frame_count = int(getattr(ds, "NumberOfFrames", 1) or 1)
            if frame_count > 1:
                if selected_frame >= frame_count:
                    selected_frame = frame_count - 1
                pixels = pixels[selected_frame]
            else:
                selected_frame = 0
            # Ultrasound may be grayscale or RGB/YBR; convert to grayscale for existing filters.
            if pixels.ndim == 3 and pixels.shape[-1] in (3, 4):
                pixels = np.asarray(Image.fromarray(pixels.astype(np.uint8)).convert("L"))
            elif pixels.ndim > 2:
                pixels = np.squeeze(pixels)
                if pixels.ndim != 2:
                    raise ValueError("Unsupported DICOM pixel layout: " + str(pixels.shape))
            pixels = np.asarray(pixels, dtype=np.float32)
            finite = pixels[np.isfinite(pixels)]
            if finite.size == 0:
                raise ValueError("DICOM frame has no valid pixel values.")
            lo, hi = np.percentile(finite, [1, 99])
            if hi <= lo:
                lo, hi = float(np.min(finite)), float(np.max(finite))
            if hi <= lo:
                display = np.zeros(pixels.shape, dtype=np.uint8)
            else:
                display = np.clip((pixels - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
            original = Image.fromarray(display, mode="L")
            # Generate compact, browser-friendly previews for cine playback and frame thumbnails.
            cine_frames = []
            if frame_count > 1:
                all_pixels = np.asarray(ds.pixel_array)
                for frame_no in range(frame_count):
                    frame_pixels = np.asarray(all_pixels[frame_no])
                    if frame_pixels.ndim == 3 and frame_pixels.shape[-1] in (3, 4):
                        frame_pixels = np.asarray(Image.fromarray(frame_pixels.astype(np.uint8)).convert("L"))
                    elif frame_pixels.ndim > 2:
                        frame_pixels = np.squeeze(frame_pixels)
                    frame_pixels = np.asarray(frame_pixels, dtype=np.float32)
                    frame_finite = frame_pixels[np.isfinite(frame_pixels)]
                    if frame_finite.size == 0:
                        continue
                    f_lo, f_hi = np.percentile(frame_finite, [1, 99])
                    if f_hi <= f_lo:
                        f_lo, f_hi = float(np.min(frame_pixels)), float(np.max(frame_pixels))
                    if f_hi <= f_lo:
                        f_display = np.zeros(frame_pixels.shape, dtype=np.uint8)
                    else:
                        f_display = np.clip((frame_pixels - f_lo) * 255.0 / (f_hi - f_lo), 0, 255).astype(np.uint8)
                    f_img = Image.fromarray(f_display, mode="L")
                    f_img.thumbnail((420, 420))
                    cine_frames.append(image_to_base64(f_img))
            else:
                cine_frames = [image_to_base64(original)]
            dicom_metadata = {
                "modality": str(getattr(ds, "Modality", "US")),
                "manufacturer": str(getattr(ds, "Manufacturer", "Unknown")),
                "model": str(getattr(ds, "ManufacturerModelName", "Unknown")),
                "frames": frame_count,
                "frame_index": selected_frame
            }
        else:
            original = load_image(file)

        processed = process_ultrasound(original, method)

        original_b64 = image_to_base64(
            original
        )

        processed_b64 = image_to_base64(
            processed
        )

        save_processed_image(
            processed,
            "processed_ultrasound.png"
        )

        width, height = original.size

        arr = np.asarray(original, dtype=np.float32)

        return jsonify({
            "success": True,
            "method": method,
            "original_image": original_b64,
            "processed_image": processed_b64,
            "image": processed_b64,
            "result": processed_b64,
            "width": int(width),
            "height": int(height),
            "minimum": round(float(np.min(arr)), 2),
            "maximum": round(float(np.max(arr)), 2),
            "mean": round(float(np.mean(arr)), 2),
            "frame_count": int(frame_count),
            "frame_index": int(selected_frame),
            "cine_frames": cine_frames,
            "dicom_metadata": dicom_metadata,
            "download_url": "/download/ultrasound"
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# =========================================================
# ULTRASOUND API ROUTES
# =========================================================

@app.route(
    "/upload_ultrasound",
    methods=["POST"]
)
@app.route(
    "/process_ultrasound",
    methods=["POST"]
)
@app.route(
    "/analyze_ultrasound",
    methods=["POST"]
)
@app.route(
    "/api/ultrasound",
    methods=["POST"]
)
def ultrasound_process():

    return handle_ultrasound_request()


# =========================================================
# ULTRASOUND DOWNLOAD
# =========================================================

@app.route("/download/ultrasound")
def download_ultrasound():

    path = os.path.join(
        RESULT_FOLDER,
        "processed_ultrasound.png"
    )

    if not os.path.exists(path):
        return (
            "No processed ultrasound available.",
            404
        )

    return send_file(
        path,
        as_attachment=True,
        download_name="processed_ultrasound.png"
    )


# =========================================================
# ERROR HANDLING
# =========================================================

@app.errorhandler(404)
def not_found(error):

    if (
        request.path.startswith("/api/")
        or request.method == "POST"
    ):

        return jsonify({

            "success": False,

            "error":
                "Requested URL was not found.",

            "path":
                request.path

        }), 404

    return """
    <h2>Page not found</h2>

    <p>
        The requested page does not exist.
    </p>

    <p>
        <a href="/">
            Back to Dashboard
        </a>
    </p>
    """, 404


@app.errorhandler(413)
def too_large(error):

    return jsonify({

        "success": False,

        "error":
            "Uploaded file is too large. "
            "Maximum size is 100 MB."

    }), 413


@app.errorhandler(500)
def server_error(error):

    return jsonify({

        "success": False,

        "error":
            "Internal server error."

    }), 500


# =========================================================
# START SERVER
# =========================================================

if __name__ == "__main__":

    print("=" * 60)

    print(
        " Biomedical Processing Platform"
    )

    print("=" * 60)

    print(" MRI   : /mri")
    print(" CT    : /ct")
    print(" X-Ray : /xray")
    print(" US    : /ultrasound")
    print(" ECG   : /ecg")
    print(" EEG   : /eeg")
    print(" EMG   : /emg")
    print(" Health: /health")

    print("=" * 60)

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=True
    )
