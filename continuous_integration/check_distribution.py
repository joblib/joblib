"""Check that wheels omit tests while source distributions retain them."""

import sys
import tarfile
import zipfile
from pathlib import Path


def main():
    dist = Path(sys.argv[1])
    wheels = list(dist.glob("*.whl"))
    sdists = list(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit("Expected one wheel and one source distribution")

    with zipfile.ZipFile(wheels[0]) as wheel:
        wheel_files = set(wheel.namelist())
    with tarfile.open(sdists[0]) as sdist:
        source_files = sdist.getnames()

    tests = [name for name in wheel_files if name.startswith("joblib/test/")]
    if tests:
        raise SystemExit(f"Wheel contains test files: {sorted(tests)}")
    if not any("/joblib/test/" in name for name in source_files):
        raise SystemExit("Source distribution is missing tests")
    for name in (
        "joblib/__init__.py",
        "joblib/parallel.py",
        "joblib/externals/loky/__init__.py",
    ):
        if name not in wheel_files:
            raise SystemExit(f"Wheel is missing {name}")
    print("Distribution contents verified")


if __name__ == "__main__":
    main()
