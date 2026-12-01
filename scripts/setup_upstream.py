"""Install or verify the pinned upstream checkout and its recorded runtime patch."""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream/Sen12Landslides"
COMMIT = "590a726d804e9db6b967d0f34e41bbfd8400a1c0"
PATCH = ROOT / "patches/upstream_training.patch"


def git(*args, capture=False):
    return subprocess.run(
        ["git", "-C", str(UPSTREAM), *args], check=True,
        text=True, capture_output=capture,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify without changing files")
    args = parser.parse_args()
    if not UPSTREAM.exists():
        if args.check:
            raise SystemExit("Pinned upstream checkout is missing; run setup without --check.")
        UPSTREAM.parent.mkdir(exist_ok=True)
        subprocess.run([
            "git", "clone", "https://github.com/PaulH97/Sen12Landslides.git", str(UPSTREAM)
        ], check=True)
        git("checkout", "--detach", COMMIT)
    if git("rev-parse", "HEAD", capture=True).stdout.strip() != COMMIT:
        raise SystemExit("Existing upstream checkout has a different commit; preserve it and inspect it manually.")
    dirty = git("status", "--porcelain", capture=True).stdout
    if dirty:
        if git("diff", "--unified=0", capture=True).stdout != PATCH.read_text():
            raise SystemExit("Existing upstream changes differ from the recorded patch.")
        if any(line[3:] != "src/pipeline/train.py" for line in dirty.splitlines()):
            raise SystemExit("Unexpected upstream files have changed.")
    elif args.check:
        raise SystemExit("Runtime patch is missing; run setup without --check.")
    else:
        git("apply", "--unidiff-zero", str(PATCH))
    tasks = ROOT / "tasks"
    if tasks.is_symlink():
        if tasks.resolve() != UPSTREAM / "tasks":
            raise SystemExit("Existing tasks symlink points elsewhere.")
    elif tasks.exists():
        raise SystemExit("The tasks path already exists and is not the expected symlink.")
    elif args.check:
        raise SystemExit("Tasks symlink is missing.")
    else:
        tasks.symlink_to("upstream/Sen12Landslides/tasks", target_is_directory=True)
    print("Pinned upstream commit, runtime patch, and task symlink verified.")


if __name__ == "__main__":
    main()
