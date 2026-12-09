"""Reproducible download and integrity verification script for the ATLAS Higgs ML Challenge dataset.

Official CERN Open Data Portal sources:
- Dataset (Record 328): https://opendata.cern.ch/record/328
  DOI: 10.7483/OPENDATA.ATLAS.ZBP2.M5T8
  License: Creative Commons Zero v1.0 Universal (CC0-1.0)
- Documentation (Record 329): https://opendata.cern.ch/record/329
  DOI: 10.7483/OPENDATA.ATLAS.MQ5J.GHXA
"""

from __future__ import annotations

import argparse
import gzip
import logging
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
MIN_REQUIRED_FREE_BYTES = 500 * 1024 * 1024  # 500 MB safety margin


@dataclass(frozen=True)
class RemoteArtifact:
    """Metadata for an official CERN Open Data artifact."""

    name: str
    url: str
    expected_size: int
    expected_adler32: str
    description: str


CERN_ARTIFACTS: tuple[RemoteArtifact, ...] = (
    RemoteArtifact(
        name="atlas-higgs-challenge-2014-v2.csv.gz",
        url="https://opendata.cern.ch/record/328/files/atlas-higgs-challenge-2014-v2.csv.gz",
        expected_size=65_630_848,
        expected_adler32="e4717bbe",
        description="Official ATLAS Higgs Boson ML Challenge 2014 dataset (v2, 818,238 events)",
    ),
    RemoteArtifact(
        name="atlas-higgs-challenge-2014.pdf",
        url="https://opendata.cern.ch/record/329/files/atlas-higgs-challenge-2014.pdf",
        expected_size=381_738,
        expected_adler32="da03684c",
        description="Official CERN Open Data documentation PDF (Record 329)",
    ),
)


def compute_adler32(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the lowercase 8-character hex Adler-32 checksum of a file."""
    checksum = 1
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            checksum = zlib.adler32(chunk, checksum)
    return f"{checksum & 0xFFFFFFFF:08x}"


def check_disk_space(target_dir: Path, required_bytes: int = MIN_REQUIRED_FREE_BYTES) -> None:
    """Verify sufficient free disk space is available before downloading."""
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    free_mb = usage.free / (1024 * 1024)
    logger.info("Available disk space at %s: %.2f MB", target_dir, free_mb)
    if usage.free < required_bytes:
        req_mb = required_bytes / (1024 * 1024)
        raise OSError(
            f"Insufficient disk space: {free_mb:.2f} MB free, at least {req_mb:.2f} MB required."
        )


def verify_artifact(file_path: Path, artifact: RemoteArtifact) -> bool:
    """Verify file existence, byte size, and Adler-32 checksum."""
    if not file_path.exists():
        return False
    actual_size = file_path.stat().st_size
    if actual_size != artifact.expected_size:
        logger.warning(
            "Size mismatch for %s: expected %d bytes, got %d bytes.",
            file_path.name,
            artifact.expected_size,
            actual_size,
        )
        return False
    actual_checksum = compute_adler32(file_path)
    if actual_checksum != artifact.expected_adler32:
        logger.warning(
            "Checksum mismatch for %s: expected adler32:%s, got adler32:%s.",
            file_path.name,
            artifact.expected_adler32,
            actual_checksum,
        )
        return False
    return True


def download_file(artifact: RemoteArtifact, destination: Path, timeout: int = 60) -> None:
    """Download a remote artifact safely via a system temporary file before placing in destination."""
    temp_dir = Path(tempfile.gettempdir())
    temp_path = temp_dir / f"{artifact.name}.{int(time.time())}.part"
    logger.info("Downloading %s (%s)...", artifact.name, artifact.description)
    logger.info("Source URL: %s", artifact.url)

    request = urllib.request.Request(
        artifact.url,
        headers={"User-Agent": "CERN-ATLAS-Higgs-ML-Portfolio/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, temp_path.open("wb") as out:
            total = response.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else artifact.expected_size
            downloaded = 0
            chunk_size = 1024 * 256
            while chunk := response.read(chunk_size):
                out.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0 and downloaded % (10 * 1024 * 1024) < chunk_size:
                    pct = min(100.0, 100.0 * downloaded / total_bytes)
                    logger.info("  Progress: %.1f%% (%d / %d bytes)", pct, downloaded, total_bytes)

        for attempt in range(5):
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(temp_path), str(destination))
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
    except Exception:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise


def inspect_csv_gz(csv_gz_path: Path) -> dict[str, object]:
    """Inspect header, row count, and sample rows of the gzipped CSV without modifying it."""
    with gzip.open(csv_gz_path, mode="rt", encoding="utf-8") as gz_file:
        header = gz_file.readline().strip().split(",")
        row_count = 0
        first_row = None
        for line in gz_file:
            if row_count == 0:
                first_row = line.strip().split(",")
            row_count += 1
    return {
        "num_columns": len(header),
        "columns": header,
        "num_rows": row_count,
        "first_row_sample": dict(zip(header[:6], first_row[:6])) if first_row else {},
    }


def print_manual_instructions(raw_dir: Path, artifacts: Iterable[RemoteArtifact]) -> None:
    """Print clear fallback instructions if automated download fails."""
    print("\n" + "=" * 72, file=sys.stderr)
    print("MANUAL DOWNLOAD INSTRUCTIONS", file=sys.stderr)
    print("=" * 72, file=sys.stderr)
    print(f"Place the official CERN Open Data files in:\n  {raw_dir}\n", file=sys.stderr)
    for art in artifacts:
        print(
            f"- {art.name}\n"
            f"  URL: {art.url}\n"
            f"  Expected size: {art.expected_size:,} bytes | Checksum: adler32:{art.expected_adler32}",
            file=sys.stderr,
        )
    print("\nAfter placing the files, re-run: python download_data.py --verify-only", file=sys.stderr)
    print("=" * 72 + "\n", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify the official ATLAS Higgs ML Challenge dataset from CERN Open Data."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory where raw CERN files are stored (default: data/raw/).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing files in data/raw/ without downloading.",
    )
    parser.add_argument(
        "--skip-docs",
        action="store_true",
        help="Skip downloading the official documentation PDF (Record 329).",
    )
    args = parser.parse_args()

    raw_dir: Path = args.raw_dir.resolve()
    artifacts = [
        art for art in CERN_ARTIFACTS
        if not (args.skip_docs and art.name.endswith(".pdf"))
    ]

    try:
        check_disk_space(raw_dir)
    except OSError as exc:
        logger.error("%s", exc)
        return 1

    for artifact in artifacts:
        dest = raw_dir / artifact.name
        if dest.exists():
            if verify_artifact(dest, artifact):
                logger.info(
                    "Verified existing unmodified file: %s (%d bytes, adler32:%s)",
                    dest.name,
                    artifact.expected_size,
                    artifact.expected_adler32,
                )
                continue
            logger.error(
                "Existing file %s failed integrity verification. Refusing to overwrite automatically. "
                "Remove or inspect the corrupted file manually before retrying.",
                dest,
            )
            print_manual_instructions(raw_dir, artifacts)
            return 1

        if args.verify_only:
            logger.error("Missing required file for verification: %s", dest)
            print_manual_instructions(raw_dir, artifacts)
            return 1

        try:
            download_file(artifact, dest)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.error("Failed to download %s: %s", artifact.name, exc)
            print_manual_instructions(raw_dir, artifacts)
            return 1

        if not verify_artifact(dest, artifact):
            logger.error("Downloaded file %s failed checksum/size verification.", dest)
            print_manual_instructions(raw_dir, artifacts)
            return 1
        logger.info(
            "Successfully downloaded and verified %s (%d bytes, adler32:%s)",
            dest.name,
            artifact.expected_size,
            artifact.expected_adler32,
        )

    dataset_path = raw_dir / "atlas-higgs-challenge-2014-v2.csv.gz"
    if dataset_path.exists():
        summary = inspect_csv_gz(dataset_path)
        logger.info(
            "Dataset structure check: %d rows x %d columns.",
            summary["num_rows"],
            summary["num_columns"],
        )
        logger.info("Columns: %s", ", ".join(summary["columns"]))  # type: ignore[arg-type]

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
