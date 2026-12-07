import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

LAB_DIR = Path(__file__).resolve().parent
SIZE = 96
CLASSES = ("Black", "Grade 1", "Premium")


def read_photo(path, size):
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        return ImageOps.fit(rgb, (size, size), method=Image.Resampling.BILINEAR)


def photo_features(path):
    photo = read_photo(path, SIZE)
    rgb = np.asarray(photo, dtype=np.float32) / 255
    hsv = np.asarray(photo.convert("HSV"), dtype=np.float32) / 255
    values = np.concatenate((rgb, hsv[..., 1:]), axis=2)
    center = values[20:76, 20:76]
    border = np.concatenate((
        rgb[:8].reshape(-1, 3), rgb[-8:].reshape(-1, 3),
        rgb[:, :8].reshape(-1, 3), rgb[:, -8:].reshape(-1, 3),
    ))
    background = np.median(border, axis=0)
    mask = np.linalg.norm(center[..., :3] - background, axis=2) > 0.18
    center_pixels = center.reshape(-1, 5)
    foreground_pixels = center[mask] if mask.sum() >= 24 else center_pixels

    features = {}
    channels = ("red", "green", "blue", "saturation", "brightness")
    for region, pixels in (("center", center_pixels), ("foreground", foreground_pixels)):
        summary = np.vstack((pixels.mean(axis=0), pixels.std(axis=0), np.quantile(
            pixels, (0.1, 0.5, 0.9), axis=0,
        )))
        for stat, row in zip(("mean", "sd", "p10", "p50", "p90"), summary):
            for channel, value in zip(channels, row):
                features[f"{region}_{channel}_{stat}"] = float(value)

    y, x = np.nonzero(mask)
    features["mask_fraction"] = float(mask.mean())
    features["mask_height"] = (float(np.ptp(y)) + 1) / mask.shape[0] if y.size else 0.0
    features["mask_width"] = (float(np.ptp(x)) + 1) / mask.shape[1] if x.size else 0.0

    gray = center[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    dy, dx = np.gradient(gray)
    magnitude = np.hypot(dx, dy)
    features["edge_mean"] = float(magnitude.mean())
    for q, value in zip((25, 75, 90), np.percentile(magnitude, (25, 75, 90))):
        features[f"edge_p{q}"] = float(value)
    return features


def compare_predictions(photo_path, bundle):
    values = pd.DataFrame([photo_features(photo_path)], columns=bundle["features"])
    rows = []
    for name, model in bundle["models"].items():
        predicted = model.predict(values)[0]
        probabilities = dict(zip(model.classes_, model.predict_proba(values)[0]))
        rows.append({
            "Модель": name,
            "Прогноз": predicted,
            "Імовірність прогнозу": f"{probabilities[predicted]:.1%}",
            **{label: f"{probabilities[label]:.1%}" for label in CLASSES},
        })
    return pd.DataFrame(rows).set_index("Модель")


def main():
    parser = argparse.ArgumentParser(description="Прогноз категорії родзинки з фотографії.")
    parser.add_argument(
        "photo", nargs="?", type=Path,
        default=LAB_DIR / "examples" / "RAISIN_GRADE1_121.jpg",
        help="Шлях до JPG. Типово використовується тестове фото Grade 1.",
    )
    args = parser.parse_args()
    try:
        bundle = joblib.load(LAB_DIR / "photo_models.joblib")
        results = compare_predictions(args.photo, bundle)
    except OSError as error:
        parser.error(str(error))
    print(args.photo.name)
    print(results.to_string())


if __name__ == "__main__":
    main()
