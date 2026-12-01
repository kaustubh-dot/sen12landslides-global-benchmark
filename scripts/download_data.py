"""
Script to download and selectively extract the official harmonized Sentinel-2 dataset
from Hugging Face (paulhoehn/Sen12Landslides) required for the S12LS-LD benchmark.

Notes on Hugging Face caching:
  `hf_hub_download` stores downloaded files by default in the Hugging Face cache
  directory (~/.cache/huggingface/hub/datasets--paulhoehn--Sen12Landslides/...).
  If `--clean-cache` is enabled, each archive is deleted from the HF cache after
  its required members are safely extracted to conserve disk space.

Extraction security:
  Extraction uses Python 3.12's `filter="data"` policy to block path traversal,
  absolute paths, and unsafe filesystem operations.

Targeted extraction:
  Instead of unpacking all 13,628 patches across all inventories, this script reads
  the official `tasks/S12LS-LD/harmonized/s2/splits.json` and extracts ONLY the 4,988
  patches required by the official S12LS-LD benchmark.
"""
import os
import sys
import json
import tarfile
import argparse
from pathlib import Path
from collections import defaultdict
from huggingface_hub import HfApi, hf_hub_download

def parse_args():
    parser = argparse.ArgumentParser(description="Download & selectively extract harmonized S12LS-LD Sentinel-2 dataset.")
    parser.add_argument("--repo-id", type=str, default="paulhoehn/Sen12Landslides", help="Hugging Face dataset repository ID")
    parser.add_argument("--splits-path", type=str, default="tasks/S12LS-LD/harmonized/s2/splits.json", help="Path to official splits.json")
    parser.add_argument("--dest-dir", type=str, default="data/data_harmonized/s2", help="Target extraction directory")
    parser.add_argument("--clean-cache", action="store_true", help="Delete downloaded .tar.gz from HF cache after extraction")
    parser.add_argument("--dry-run", action="store_true", help="Inspect requirements and remote archives without downloading")
    return parser.parse_args()

def load_required_filenames(splits_path: Path) -> set[str]:
    """Load the exact set of required S2 NetCDF filenames from official splits.json."""
    if not splits_path.exists():
        raise FileNotFoundError(f"Splits file not found: {splits_path}")
    with open(splits_path, "r") as f:
        splits = json.load(f)

    required = set()
    for split_name, entries in splits.items():
        for entry in entries:
            if "s2" in entry and entry["s2"]:
                fname = Path(entry["s2"]).name
                required.add(fname)
    return required

def main():
    args = parse_args()
    splits_file = Path(args.splits_path)
    dest_path = Path(args.dest_dir)

    # 1. Load required S12LS-LD filenames
    required_files = load_required_filenames(splits_file)
    print(f"Loaded {len(required_files)} required Sentinel-2 filenames from {splits_file}.")
    if len(required_files) != 4988:
        print(f"WARNING: Expected exactly 4988 required files for S12LS-LD, found {len(required_files)}!")

    # 2. Query Hugging Face Hub metadata
    api = HfApi()
    print(f"\nQuerying Hugging Face repository '{args.repo_id}'...")
    repo_info = api.repo_info(repo_id=args.repo_id, repo_type="dataset", files_metadata=True)

    s2_parts = sorted([
        s for s in repo_info.siblings
        if s.rfilename.startswith("data_harmonized/s2/") and s.rfilename.endswith(".tar.gz")
    ], key=lambda x: x.rfilename)

    total_parts = len(s2_parts)
    total_bytes = sum(s.size for s in s2_parts if s.size is not None)

    print(f"Found {total_parts} Sentinel-2 harmonized archive parts.")
    print(f"Total remote compressed archive size: {total_bytes / (1024**3):.2f} GB ({total_bytes} bytes).")

    if args.dry_run:
        print("\n--- Dry Run: Target S12LS-LD Configuration ---")
        print(f"  Target extraction path: {dest_path.resolve()}")
        print(f"  Total required files: {len(required_files)}")
        print(f"  Sample required files: {sorted(list(required_files))[:5]}")
        print(f"  Number of archives to process: {total_parts}")
        print("  Dry-run complete. No files downloaded.")
        return

    dest_path.mkdir(parents=True, exist_ok=True)

    extracted_counts = defaultdict(int)
    total_extracted = 0
    duplicate_extractions = 0
    already_existing = 0

    print(f"\nBeginning download and targeted extraction into: {dest_path.resolve()}")
    for idx, s in enumerate(s2_parts, 1):
        filename = s.rfilename
        print(f"\n[{idx}/{total_parts}] Fetching {filename} ({s.size / (1024**2):.1f} MB)...")

        # Download archive (cached in ~/.cache/huggingface/hub by default)
        local_archive_str = hf_hub_download(
            repo_id=args.repo_id,
            filename=filename,
            repo_type="dataset"
        )
        local_archive = Path(local_archive_str)

        # Open archive and filter for required members only
        part_extracted = 0
        with tarfile.open(local_archive, "r:gz") as tar:
            members_to_extract = []
            for member in tar:
                fname = Path(member.name).name
                if fname in required_files:
                    extracted_counts[fname] += 1
                    if extracted_counts[fname] > 1:
                        duplicate_extractions += 1
                    target_file = dest_path / fname
                    if target_file.exists():
                        already_existing += 1
                    members_to_extract.append(member)

            if members_to_extract:
                # Python 3.12 safe extraction with data filter
                try:
                    tar.extractall(path=dest_path, members=members_to_extract, filter="data")
                except TypeError:
                    # Fallback for Python < 3.12 without filter argument
                    tar.extractall(path=dest_path, members=members_to_extract)
                part_extracted = len(members_to_extract)
                total_extracted += part_extracted

        print(f"  Extracted {part_extracted} required S12LS-LD members from part {idx} (Cumulative: {len(extracted_counts)}/{len(required_files)}).")

        # Optional: Clean archive from cache if requested
        if args.clean_cache and local_archive.exists():
            try:
                # If it's a symlink in HF cache snapshots, remove the target blob as well
                resolved = local_archive.resolve()
                local_archive.unlink(missing_ok=True)
                if resolved.exists() and resolved != local_archive:
                    resolved.unlink(missing_ok=True)
                print(f"  Cleaned archive from cache: {local_archive.name}")
            except Exception as e:
                print(f"  Warning: Could not remove cached archive: {e}")

    # 3. Post-extraction verification
    print("\n" + "=" * 60)
    print("EXTRACTION INTEGRITY VERIFICATION")
    print("=" * 60)
    missing_files = required_files - set(extracted_counts.keys())

    print(f"Required files:          {len(required_files)}")
    print(f"Extracted unique files:  {len(extracted_counts)}")
    print(f"Missing files:           {len(missing_files)}")
    print(f"Duplicate extractions:   {duplicate_extractions}")

    # Check on disk
    disk_files = set(p.name for p in dest_path.glob("*.nc"))
    disk_matches = required_files.intersection(disk_files)
    print(f"Present on disk in dest: {len(disk_matches)} / {len(required_files)}")

    if len(missing_files) > 0:
        print(f"ERROR: {len(missing_files)} required S12LS-LD files are missing!")
        sys.exit(1)
    elif len(extracted_counts) != 4988:
        print(f"ERROR: Extracted count ({len(extracted_counts)}) does not match expected 4988!")
        sys.exit(1)
    else:
        print("SUCCESS: Exactly 4,988 required S12LS-LD files verified and extracted.")

if __name__ == "__main__":
    main()
