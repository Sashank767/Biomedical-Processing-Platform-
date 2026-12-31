
import os
import uuid
import numpy as np
import SimpleITK as sitk
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy import ndimage

from flask import Blueprint, request, jsonify, render_template_string, send_from_directory
from werkzeug.utils import secure_filename



mri_ai_bp = Blueprint("mri_ai", __name__, url_prefix="/mri-ai")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_DIR = os.path.join(BASE_DIR, "mri_ai_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED = {".nii", ".nii.gz"}


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Brain Tumor Segmentation</title>

<style>
body {
    background: #101827;
    color: #eaf0fa;
    font-family: Arial, sans-serif;
    margin: 0;
    padding: 30px;
}

.card {
    max-width: 1100px;
    margin: auto;
    background: #1b293d;
    padding: 28px;
    border-radius: 14px;
}

h1 {
    color: #61d8ff;
}

label {
    display: block;
    margin-top: 18px;
}

input {
    margin-top: 8px;
    width: 100%;
    padding: 10px;
    background: #263750;
    color: white;
    box-sizing: border-box;
}

button {
    margin-top: 25px;
    background: #00a9d6;
    color: white;
    border: 0;
    padding: 14px 24px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 16px;
}

button:hover {
    background: #008bb5;
}

#status {
    margin-top: 20px;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    line-height: 1.6;
}

.note {
    color: #ffc978;
    font-size: 14px;
}

.visualization {
    margin-top: 30px;
}

.visualization img {
    width: 100%;
    height: auto;
    border-radius: 12px;
    border: 1px solid #33445e;
    background: #101827;
}

.result-info {
    margin-top: 20px;
    padding: 15px;
    background: #263750;
    border-radius: 10px;
    line-height: 1.7;
}

@media(max-width: 600px) {
    body {
        padding: 10px;
    }

    .card {
        padding: 15px;
    }
}
</style>
</head>

<body>
<div class="card">

<h1>AI Brain Tumor Segmentation</h1>

<p>
Upload four registered MRI NIfTI volumes from the same patient.
</p>

<p class="note">
Research prototype only. Not for clinical diagnosis.
</p>

<form id="form">

<label>
T1 MRI
<input type="file" name="t1" accept=".nii,.nii.gz" required>
</label>

<label>
T1ce MRI
<input type="file" name="t1ce" accept=".nii,.nii.gz" required>
</label>

<label>
T2 MRI
<input type="file" name="t2" accept=".nii,.nii.gz" required>
</label>

<label>
FLAIR MRI
<input type="file" name="flair" accept=".nii,.nii.gz" required>
</label>

<button type="submit" id="runButton">
Run AI Segmentation
</button>

</form>

<div id="status"></div>

<div class="visualization">

<h2>AI Tumor Segmentation Result</h2>

<p>
Original MRI, AI-predicted tumor overlay, and segmentation mask.
</p>

<img id="resultImage"
     style="display:none"
     alt="AI tumor segmentation visualization">

<div id="resultInfo" class="result-info" style="display:none"></div>

</div>

</div>

<script>

document.getElementById("form").addEventListener("submit", async e => {

    e.preventDefault();

    const status = document.getElementById("status");
    const resultImage = document.getElementById("resultImage");
    const resultInfo = document.getElementById("resultInfo");
    const runButton = document.getElementById("runButton");

    resultImage.style.display = "none";
    resultInfo.style.display = "none";

    status.textContent =
        "Uploading MRI volumes and running AI... Please wait.";

    runButton.disabled = true;
    runButton.textContent = "Processing MRI...";

    try {

        const r = await fetch("/mri-ai/segment", {
            method: "POST",
            body: new FormData(e.target)
        });

        const d = await r.json();

        if (!r.ok) {
            throw new Error(d.error || "Segmentation failed");
        }

        status.textContent =
            "AI segmentation completed successfully.";

        if (d.visualization_url) {

            resultImage.onload = () => {
                resultImage.style.display = "block";
            };

            resultImage.onerror = () => {
                status.textContent =
                    "Segmentation completed, but visualization failed to load.";
            };

            resultImage.src = d.visualization_url + "?t=" + Date.now();
        }

        resultInfo.innerHTML =
            "<b>Result:</b> " + d.result + "<br>" +
            "<b>Axial Slice:</b> " + d.visualization_slice + "<br>" +
            "<b>Whole Tumor Voxels:</b> " +
            d.voxel_counts.whole_tumor_voxels + "<br>" +
            "<b>Class 1:</b> " + d.voxel_counts.class_1 + "<br>" +
            "<b>Class 2:</b> " + d.voxel_counts.class_2 + "<br>" +
            "<b>Class 3:</b> " + d.voxel_counts.class_3 + "<br>" +
            "<a style='color:#61d8ff' href='" +
            d.mask_download + "' download>Download NIfTI Tumor Mask</a>";

        resultInfo.style.display = "block";

    } catch (err) {

        status.textContent = "Error: " + err.message;

    } finally {

        runButton.disabled = false;
        runButton.textContent = "Run AI Segmentation";

    }

});

</script>

</body>
</html>
"""


def create_visualization(flair_path, prediction):

    flair_image = sitk.ReadImage(flair_path)
    flair_array = sitk.GetArrayFromImage(flair_image).astype(np.float32)

    prediction = np.asarray(prediction)

    if flair_array.shape != prediction.shape:
        raise ValueError(
            f"FLAIR and prediction shape mismatch: "
            f"{flair_array.shape} vs {prediction.shape}"
        )

    # Find axial slice containing the most predicted tumor voxels
    tumor_slices = np.count_nonzero(
        prediction > 0,
        axis=(1, 2)
    )

    slice_index = int(np.argmax(tumor_slices))

    flair_slice = flair_array[slice_index]
    mask_slice = prediction[slice_index]

    # MRI intensity normalization for better contrast
    nonzero = flair_slice[flair_slice > 0]

    if nonzero.size > 0:

        low, high = np.percentile(nonzero, [2, 98])

    else:

        low, high = 0, 1

    if high > low:

        display_mri = np.clip(
            (flair_slice - low) / (high - low),
            0,
            1
        )

    else:

        display_mri = flair_slice

    # Approximate foreground region for visualization only
    if nonzero.size > 0:

        threshold = max(
            float(np.percentile(nonzero, 10)),
            1e-6
        )

        brain_region = flair_slice > threshold

    else:

        brain_region = np.zeros_like(flair_slice, dtype=bool)

    brain_region = ndimage.binary_fill_holes(brain_region)

    brain_region = ndimage.binary_closing(
        brain_region,
        structure=np.ones((5, 5))
    )

    # Remove very small isolated components from displayed mask only
    clean_mask = np.zeros_like(mask_slice, dtype=np.uint8)

    for class_id in [1, 2, 3]:

        class_mask = (
            (mask_slice == class_id) &
            brain_region
        )

        labels, number = ndimage.label(class_mask)

        for component_id in range(1, number + 1):

            component = labels == component_id

            if np.count_nonzero(component) >= 8:

                clean_mask[component] = class_id

    # Color map for segmentation classes
    tumor_colors = {
        1: "#ff4b4b",
        2: "#ffd166",
        3: "#00e5a8"
    }

    # Create professional 3-panel visualization
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 6),
        dpi=200
    )

    fig.patch.set_facecolor("#101827")

    for ax in axes:

        ax.set_facecolor("#101827")
        ax.axis("off")

    # Panel 1: Original MRI
    axes[0].imshow(
        display_mri,
        cmap="gray",
        interpolation="bilinear"
    )

    axes[0].set_title(
        "ORIGINAL FLAIR MRI",
        color="white",
        fontsize=13,
        fontweight="bold",
        pad=12
    )

    # Panel 2: MRI with tumor overlay
    axes[1].imshow(
        display_mri,
        cmap="gray",
        interpolation="bilinear"
    )

    overlay_colors = np.zeros(
        (*clean_mask.shape, 4),
        dtype=np.float32
    )

    for class_id, color in tumor_colors.items():

        rgb = matplotlib.colors.to_rgb(color)

        overlay_colors[clean_mask == class_id, :3] = rgb

        overlay_colors[clean_mask == class_id, 3] = 0.70

    axes[1].imshow(
        overlay_colors,
        interpolation="nearest"
    )

    axes[1].set_title(
        "AI TUMOR OVERLAY",
        color="white",
        fontsize=13,
        fontweight="bold",
        pad=12
    )

    # Panel 3: Tumor mask with class colors
    mask_rgb = np.zeros(
        (*clean_mask.shape, 3),
        dtype=np.float32
    )

    for class_id, color in tumor_colors.items():

        rgb = matplotlib.colors.to_rgb(color)

        mask_rgb[clean_mask == class_id] = rgb

    axes[2].imshow(
        mask_rgb,
        interpolation="nearest"
    )

    axes[2].set_title(
        "PREDICTED TUMOR MASK",
        color="white",
        fontsize=13,
        fontweight="bold",
        pad=12
    )

    # Main title
    fig.suptitle(
        "AI-ASSISTED BRAIN MRI TUMOR SEGMENTATION",
        fontsize=17,
        fontweight="bold",
        color="#61d8ff"
    )

    # Legend
    legend_items = []

    for class_id, color in tumor_colors.items():

        legend_items.append(
            matplotlib.patches.Patch(
                color=color,
                label=f"Tumor Class {class_id}"
            )
        )

    fig.legend(
        handles=legend_items,
        loc="lower center",
        ncol=3,
        frameon=False,
        labelcolor="white",
        fontsize=10
    )

    fig.text(
        0.5,
        0.025,
        f"Axial Slice: {slice_index} | "
        "Research Prototype - Not for Clinical Diagnosis",
        ha="center",
        fontsize=10,
        color="#ffc978"
    )

    plt.tight_layout(
        rect=[0, 0.10, 1, 0.92]
    )

    visualization_name = (
        f"{uuid.uuid4().hex}_overlay.png"
    )

    visualization_path = os.path.join(
        UPLOAD_DIR,
        visualization_name
    )

    fig.savefig(
        visualization_path,
        dpi=250,
        bbox_inches="tight",
        facecolor=fig.get_facecolor()
    )

    plt.close(fig)

    return visualization_name, slice_index


@mri_ai_bp.route("/")
def index():

    return render_template_string(HTML)


@mri_ai_bp.route("/segment", methods=["POST"])
def segment():

    names = ["t1", "t1ce", "t2", "flair"]

    saved = {}

    try:

        for name in names:

            file = request.files.get(name)

            if not file or not file.filename:

                return jsonify(
                    error=f"Missing MRI file: {name}"
                ), 400

            filename = secure_filename(file.filename)

            lower = filename.lower()

            if not (
                lower.endswith(".nii")
                or lower.endswith(".nii.gz")
            ):

                return jsonify(
                    error=f"{name} must be a NIfTI file (.nii or .nii.gz)"
                ), 400

            path = os.path.join(
                UPLOAD_DIR,
                f"{uuid.uuid4().hex}_{filename}"
            )

            file.save(path)

            saved[name] = path

        # Existing AI inference logic preserved
        from ai_models.mri_tumor_segmentation.web_inference import predict_tumor
        prediction, output_image = predict_tumor(
            saved["t1"],
            saved["t1ce"],
            saved["t2"],
            saved["flair"]
        )

        output_path = os.path.join(
            UPLOAD_DIR,
            f"{uuid.uuid4().hex}_tumor_mask.nii.gz"
        )

        # Save original AI prediction mask
        sitk.WriteImage(
            output_image,
            output_path
        )

        counts = {
            "class_1": int(np.count_nonzero(prediction == 1)),
            "class_2": int(np.count_nonzero(prediction == 2)),
            "class_3": int(np.count_nonzero(prediction == 3)),
            "whole_tumor_voxels": int(np.count_nonzero(prediction > 0))
        }

        # Generate cleaned visualization only
        visualization_name, slice_index = create_visualization(
            saved["flair"],
            prediction
        )

        return jsonify(
            message="AI segmentation completed",
            result="Research prototype prediction; not a clinical diagnosis.",
            voxel_counts=counts,
            mask_download=f"/mri-ai/download/{os.path.basename(output_path)}",
            visualization_url=f"/mri-ai/visualization/{visualization_name}",
            visualization_slice=slice_index
        )

    except Exception as e:

        return jsonify(
            error=str(e)
        ), 500


@mri_ai_bp.route("/download/<filename>")
def download(filename):

    return send_from_directory(
        UPLOAD_DIR,
        filename,
        as_attachment=True
    )


@mri_ai_bp.route("/visualization/<filename>")
def visualization(filename):

    return send_from_directory(
        UPLOAD_DIR,
        filename
    )
