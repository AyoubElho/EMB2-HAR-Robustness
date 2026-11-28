"""Download the official UCI archive without allowing zip path traversal."""
import argparse
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"

def extract_safely(z: zipfile.ZipFile, destination: Path):
    for member in z.infolist():
        target = (destination / member.filename).resolve()
        if not target.is_relative_to(destination):
            raise ValueError("Unsafe archive path: " + member.filename)
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
    z.extractall(destination)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("data/raw"))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "uci.zip"
        urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as z:
            extract_safely(z, destination)
        # The official download wraps the actual dataset zip inside another zip.
        inner = destination / "UCI HAR Dataset.zip"
        if inner.is_file():
            with zipfile.ZipFile(inner) as z:
                extract_safely(z, destination)
            inner.unlink()
        if not (destination / "UCI HAR Dataset" / "train" / "Inertial Signals").is_dir():
            raise FileNotFoundError("Unexpected UCI archive layout; inspect the extracted files")
    print(f"Downloaded to {destination / 'UCI HAR Dataset'}")

if __name__ == "__main__": main()
