from flask import Flask, render_template, request, jsonify, send_file
import os
import io
import base64
import numpy as np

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


app = Flask(__name__)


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

    method = (
        method or "original"
    ).lower().strip()

    if method in ["original", "none"]:
        return img

    if method in [
        "median",
        "median_filter",
        "median noise reduction"
    ]:
        return img.filter(
            ImageFilter.MedianFilter(size=3)
        )

    if method in [
        "sharpen",
        "image sharpening"
    ]:
        return img.filter(
            ImageFilter.UnsharpMask(
                radius=2,
                percent=180,
                threshold=3
            )
        )

    if method in [
        "contrast",
        "contrast enhancement"
    ]:
        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(1.5)

    if method in [
        "brightness",
        "bright"
    ]:
        enhancer = ImageEnhance.Brightness(img)
        return enhancer.enhance(1.15)

    if method in [
        "histogram",
        "histogram equalization",
        "equalization"
    ]:
        return ImageOps.equalize(img)

    if method in [
        "invert",
        "negative"
    ]:
        return ImageOps.invert(img)

    if method in [
        "edge",
        "edge detection",
        "edges"
    ]:
        return img.filter(
            ImageFilter.FIND_EDGES
        )

    if method == "emboss":
        return img.filter(
            ImageFilter.EMBOSS
        )

    if method in [
        "detail",
        "detail enhancement"
    ]:
        return img.filter(
            ImageFilter.DETAIL
        )

    if method in [
        "smooth",
        "smoothing"
    ]:
        return img.filter(
            ImageFilter.SMOOTH
        )

    if method in [
        "threshold",
        "threshold segmentation"
    ]:
        arr = np.array(img)

        threshold = np.mean(arr)

        result = np.where(
            arr >= threshold,
            255,
            0
        ).astype(np.uint8)

        return Image.fromarray(result)

    if method in [
        "otsu",
        "otsu threshold"
    ]:
        arr = np.array(img)

        histogram = np.bincount(
            arr.flatten(),
            minlength=256
        )

        total = arr.size

        sum_total = np.dot(
            np.arange(256),
            histogram
        )

        sum_background = 0
        weight_background = 0

        max_variance = 0
        threshold = 0

        for t in range(256):

            weight_background += histogram[t]

            if weight_background == 0:
                continue

            weight_foreground = (
                total - weight_background
            )

            if weight_foreground == 0:
                break

            sum_background += (
                t * histogram[t]
            )

            mean_background = (
                sum_background /
                weight_background
            )

            mean_foreground = (
                sum_total -
                sum_background
            ) / weight_foreground

            variance = (
                weight_background *
                weight_foreground *
                (
                    mean_background -
                    mean_foreground
                ) ** 2
            )

            if variance > max_variance:
                max_variance = variance
                threshold = t

        result = np.where(
            arr >= threshold,
            255,
            0
        ).astype(np.uint8)

        return Image.fromarray(result)

    if method in [
        "local contrast",
        "local contrast enhancement"
    ]:
        enhancer = ImageEnhance.Contrast(img)

        result = enhancer.enhance(1.8)

        enhancer2 = ImageEnhance.Sharpness(result)

        return enhancer2.enhance(1.4)

    return img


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
# MRI PROCESSING
# =========================================================

def handle_mri_request():

    file = (
        request.files.get("file")
        or request.files.get("image")
        or request.files.get("mri_file")
    )

    if file is None or file.filename == "":

        return jsonify({
            "success": False,
            "error":
                "Please upload an MRI image."
        }), 400

    try:

        original = load_image(file)

        method = (
            request.form.get("method")
            or request.form.get(
                "processing_method"
            )
            or request.form.get("filter")
            or "original"
        )

        processed = process_image(
            original,
            method
        )

        original_b64 = image_to_base64(
            original
        )

        processed_b64 = image_to_base64(
            processed
        )

        save_processed_image(
            processed,
            "processed_mri.png"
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

            "download_url":
                "/download/mri"

        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route(
    "/upload_mri",
    methods=["POST"]
)
@app.route(
    "/process_mri",
    methods=["POST"]
)
@app.route(
    "/analyze_mri",
    methods=["POST"]
)
@app.route(
    "/api/mri",
    methods=["POST"]
)
def mri_process():

    return handle_mri_request()


@app.route("/download/mri")
def download_mri():

    path = os.path.join(
        RESULT_FOLDER,
        "processed_mri.png"
    )

    if not os.path.exists(path):
        return (
            "No processed MRI available.",
            404
        )

    return send_file(
        path,
        as_attachment=True,
        download_name="processed_mri.png"
    )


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

    raw = file.read().decode(
        "utf-8",
        errors="ignore"
    )

    values = []

    for line in raw.splitlines():

        line = line.strip()

        if not line:
            continue

        line = line.replace(
            ",",
            " "
        )

        line = line.replace(
            ";",
            " "
        )

        parts = line.split()

        numeric = []

        for p in parts:

            try:
                numeric.append(
                    float(p)
                )

            except ValueError:
                pass

        if numeric:

            values.append(
                numeric[0]
            )

    if not values:

        raise ValueError(
            "No numeric signal data found."
        )

    return np.asarray(
        values,
        dtype=float
    )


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

def handle_ecg_request():

    file = (
        request.files.get("file")
        or request.files.get("ecg_file")
        or request.files.get("signal")
    )

    if file is None or file.filename == "":

        return jsonify({
            "success": False,
            "error":
                "Please upload an ECG CSV/TXT file."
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

        features = signal_features(
            filtered,
            fs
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

            "features":
                features

        })

    except Exception as e:

        return jsonify({

            "success": False,

            "error": str(e)

        }), 500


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

        filtered = filter_signal(
            data,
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
    method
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

    # Filtering
    if method in [
        "filter",
        "filtered"
    ]:

        if SCIPY_AVAILABLE:

            b, a = signal.butter(
                3,
                [0.5, 8],
                btype="bandpass",
                fs=100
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

        processed = process_ppg_signal(
            ppg_data,
            method
        )

        # Default sampling rate
        sampling_rate = float(
            request.form.get(
                "sampling_rate",
                100
            )
        )

        heart_rate = (
            calculate_ppg_heart_rate(
                processed,
                sampling_rate
            )
        )

        return jsonify({

            "success": True,

            "signal":
                processed.tolist(),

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

        original = load_image(file)

        processed = process_ultrasound(
            original,
            method
        )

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
            "Maximum size is 50 MB."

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
        port=5000,
        debug=True
    )
