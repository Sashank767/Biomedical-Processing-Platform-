import numpy as np
import torch
import SimpleITK as sitk
from monai.networks.nets import UNet
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
CHECKPOINT = BASE / "ai_models/mri_tumor_segmentation/checkpoints/brats_unet_v2_best.pth"

DEVICE = torch.device("cpu")
PATCH_SIZE = 32
STEP_SIZE = 16

model = UNet(
    spatial_dims=3,
    in_channels=4,
    out_channels=4,
    channels=(8, 16, 32, 64),
    strides=(2, 2, 2),
    num_res_units=2,
).to(DEVICE)

checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


def load_mri(path):
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image).astype(np.float32)

    nonzero = array != 0
    if np.any(nonzero):
        mean = array[nonzero].mean()
        std = array[nonzero].std()
        array[nonzero] = (array[nonzero] - mean) / (std + 1e-8)

    return array, image


def predict_tumor(t1, t1ce, t2, flair):
    paths = [t1, t1ce, t2, flair]
    arrays = []
    reference_image = None

    for path in paths:
        array, image = load_mri(path)
        arrays.append(array)

        if reference_image is None:
            reference_image = image

    shapes = [arr.shape for arr in arrays]
    if len(set(shapes)) != 1:
        raise ValueError("All four MRI volumes must have the same dimensions.")

    volume = np.stack(arrays, axis=0)
    _, depth, height, width = volume.shape

    if min(depth, height, width) < PATCH_SIZE:
        raise ValueError("MRI volume is smaller than the required 32x32x32 patch.")

    probability_sum = np.zeros(
        (4, depth, height, width), dtype=np.float32
    )
    count_map = np.zeros(
        (depth, height, width), dtype=np.float32
    )

    starts_z = list(range(0, max(depth - PATCH_SIZE, 0) + 1, STEP_SIZE))
    starts_y = list(range(0, max(height - PATCH_SIZE, 0) + 1, STEP_SIZE))
    starts_x = list(range(0, max(width - PATCH_SIZE, 0) + 1, STEP_SIZE))

    if starts_z[-1] != depth - PATCH_SIZE:
        starts_z.append(depth - PATCH_SIZE)
    if starts_y[-1] != height - PATCH_SIZE:
        starts_y.append(height - PATCH_SIZE)
    if starts_x[-1] != width - PATCH_SIZE:
        starts_x.append(width - PATCH_SIZE)

    with torch.no_grad():
        for z in starts_z:
            for y in starts_y:
                for x in starts_x:
                    patch = volume[
                        :, z:z+PATCH_SIZE,
                        y:y+PATCH_SIZE,
                        x:x+PATCH_SIZE
                    ]

                    tensor = torch.from_numpy(
                        patch.copy()
                    ).unsqueeze(0).to(DEVICE)

                    logits = model(tensor)
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

                    probability_sum[
                        :, z:z+PATCH_SIZE,
                        y:y+PATCH_SIZE,
                        x:x+PATCH_SIZE
                    ] += probs

                    count_map[
                        z:z+PATCH_SIZE,
                        y:y+PATCH_SIZE,
                        x:x+PATCH_SIZE
                    ] += 1

    probability_sum /= np.maximum(count_map[np.newaxis, ...], 1)
    prediction = np.argmax(probability_sum, axis=0).astype(np.uint8)

    output_image = sitk.GetImageFromArray(prediction)
    output_image.CopyInformation(reference_image)

    return prediction, output_image