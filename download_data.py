
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FILE_NAME = "battery_cycle_level_dataset_CLEAN_FINAL.csv"
TARGET = DATA_DIR / FILE_NAME
KAGGLE_SLUG = "yashxss/nasa-battery-cycle-level-dataset"
KAGGLE_URL = f"https://www.kaggle.com/datasets/{KAGGLE_SLUG}"

sys.path.insert(0, str(ROOT / "src"))


def check_file(path):
    """Open the CSV with the project's own validation."""
    from load_data import load_data

    df = load_data(path)
    print(f"OK: {path.name} is valid ({df.shape[0]} rows, "
          f"{df['battery_id'].nunique()} batteries)")


def download_from_kaggle():
    """Try to fetch the file with kagglehub (needs: pip install kagglehub)."""
    try:
        import kagglehub
    except ImportError:
        return False, "kagglehub is not installed (pip install kagglehub)"

    try:
        folder = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    except Exception as e:  # network error, no Kaggle login, ...
        return False, f"Kaggle download failed: {e}"

    found = list(folder.rglob(FILE_NAME))
    if not found:
        return False, f"{FILE_NAME} not found in the downloaded dataset"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(found[0], TARGET)
    return True, ""


def main():
    if TARGET.exists():
        print(f"{TARGET} already exists, nothing to download.")
        check_file(TARGET)
        return

    print("Dataset not found, trying to download from Kaggle...")
    ok, reason = download_from_kaggle()
    if not ok:
        raise SystemExit(
            f"\n{reason}\n\n"
            "Manual fix:\n"
            f"  1. Open {KAGGLE_URL}\n"
            "  2. Click Download (a free Kaggle account is needed)\n"
            f"  3. Put {FILE_NAME} into the folder: {DATA_DIR}\n"
            "  4. Run this script again to check the file."
        )

    check_file(TARGET)


if __name__ == "__main__":
    main()