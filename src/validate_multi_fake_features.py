import numpy as np
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results/recent_datasets"

TEXT_FILE = RESULTS / "multi_fake_text_features.npz"
IMAGE_FILE = RESULTS / "multi_fake_image_features.npz"
METADATA_FILE = RESULTS / "multi_fake_feature_metadata.csv"


def main():

    print("=" * 65)
    print("MULTI-FAKE FEATURE VALIDATION")
    print("=" * 65)

    text_data = np.load(TEXT_FILE)

    image_data = np.load(IMAGE_FILE)

    text_features = text_data["features"]
    image_features = image_data["features"]

    text_ids = text_data["ids"]
    image_ids = image_data["ids"]

    metadata = pd.read_csv(
        METADATA_FILE,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 1. Shape verification
    # --------------------------------------------------------

    print("\nFEATURE SHAPES")

    print("Text:", text_features.shape)
    print("Image:", image_features.shape)

    assert text_features.shape == (105, 768)
    assert image_features.shape == (105, 512)

    # --------------------------------------------------------
    # 2. ID verification
    # --------------------------------------------------------

    print("\nID VERIFICATION")

    assert np.array_equal(text_ids, image_ids)

    assert np.array_equal(
        text_ids,
        metadata["ID"].to_numpy()
    )

    print("Text IDs match image IDs: YES")
    print("Feature IDs match metadata IDs: YES")

    # --------------------------------------------------------
    # 3. Numerical validation
    # --------------------------------------------------------

    print("\nNUMERICAL VALIDATION")

    print(
        "Text finite values:",
        np.isfinite(text_features).all()
    )

    print(
        "Image finite values:",
        np.isfinite(image_features).all()
    )

    print(
        "Text NaN count:",
        np.isnan(text_features).sum()
    )

    print(
        "Image NaN count:",
        np.isnan(image_features).sum()
    )

    print(
        "Text infinity count:",
        np.isinf(text_features).sum()
    )

    print(
        "Image infinity count:",
        np.isinf(image_features).sum()
    )

    assert np.isfinite(text_features).all()
    assert np.isfinite(image_features).all()

    # --------------------------------------------------------
    # 4. Feature statistics
    # --------------------------------------------------------

    print("\nFEATURE STATISTICS")

    print(
        "Text mean:",
        round(float(text_features.mean()), 6)
    )

    print(
        "Text standard deviation:",
        round(float(text_features.std()), 6)
    )

    print(
        "Image mean:",
        round(float(image_features.mean()), 6)
    )

    print(
        "Image standard deviation:",
        round(float(image_features.std()), 6)
    )

    # --------------------------------------------------------
    # 5. Label verification
    # --------------------------------------------------------

    print("\nLABEL DISTRIBUTION")

    print(
        metadata["Label"].value_counts().sort_index()
    )

    assert metadata["Label"].isin(
        [0, 1, 2, 3]
    ).all()

    # --------------------------------------------------------
    # 6. Final status
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("ALL FEATURE VALIDATION CHECKS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()