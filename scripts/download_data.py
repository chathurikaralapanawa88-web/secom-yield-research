import hashlib
import io
import urllib.request
import zipfile

from yieldpred import RAW_DIR

FILES = ["secom.data", "secom_labels.data"]

LEGACY_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/"
ZIP_URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def download_missing() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    missing = [
        name for name in FILES
        if not (RAW_DIR / name).exists()
    ]

    if not missing:
        return

    try:
        for name in missing:
            (RAW_DIR / name).write_bytes(fetch(LEGACY_URL + name))

    except OSError as error:
        print(f"Legacy URL failed ({error}); using {ZIP_URL}")

        with zipfile.ZipFile(io.BytesIO(fetch(ZIP_URL))) as archive:
            for name in missing:
                (RAW_DIR / name).write_bytes(archive.read(name))


def main() -> None:
    download_missing()

    for name in FILES:
        digest = hashlib.sha256(
            (RAW_DIR / name).read_bytes()
        ).hexdigest()

        print(f"{name}  sha256={digest}")


if __name__ == "__main__":
    main()
