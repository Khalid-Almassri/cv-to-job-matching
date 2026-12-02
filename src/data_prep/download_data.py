"""Download the Kaggle datasets into ``data/raw`` via ``kagglehub``.

Both datasets are public; ``kagglehub`` downloads them anonymously into its
cache, and this script copies them into the project so all later stages read
from stable, project-relative paths.

ESCO cannot be fetched programmatically without the portal's download form;
download the "ESCO dataset - v1.2.x - classification - en - csv" bundle from
https://esco.ec.europa.eu/en/use-esco/download and unzip it into ``data/raw/esco``.

Usage:
    python -m src.data_prep.download_data [--config config/config.yaml] [--force]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.utils.common import resolve, setup


def copy_tree(src: Path, dst: Path, force: bool) -> None:
    """Copy ``src`` into ``dst`` (skips if ``dst`` exists unless ``force``)."""
    if dst.exists():
        if not force:
            return
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="Path to config.yaml")
    ap.add_argument("--force", action="store_true", help="Re-copy even if data/raw already has the files")
    args = ap.parse_args(argv)

    cfg, log = setup("download_data", args.config)
    import kagglehub

    raw = resolve(cfg["paths"]["raw_dir"])
    raw.mkdir(parents=True, exist_ok=True)
    targets = {
        cfg["datasets"]["kaggle"]["resumes"]: raw / "resume-dataset",
        cfg["datasets"]["kaggle"]["linkedin"]: raw / "linkedin-job-postings",
    }
    for handle, dst in targets.items():
        log.info("Fetching %s ...", handle)
        cache = Path(kagglehub.dataset_download(handle))
        copy_tree(cache, dst, args.force)
        log.info("  -> %s", dst)

    esco = resolve(cfg["paths"]["esco_dir"])
    if not esco.exists() or not any(esco.glob("*.csv")):
        log.warning("ESCO CSVs not found in %s - needed from Stage 3 on (see module docstring).", esco)


if __name__ == "__main__":
    main()
