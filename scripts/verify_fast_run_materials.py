"""Verify every file in a delivery manifest and the optional archive checksum."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    for item in manifest["files"]:
        path = (root / item["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Manifest path escapes delivery: {item['path']}")
        if not path.is_file() or path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError(f"File checksum failed: {item['path']}")
    archive = root / "materials.zip"
    checksum = root / "materials.zip.sha256"
    if archive.exists() and checksum.exists() and digest(archive) != checksum.read_text().split()[0]:
        raise ValueError("Archive checksum failed")
    print(json.dumps({"files_verified": len(manifest["files"]), "status": manifest["status"],
                      "integrity_passed": True, "directory": str(root)}, indent=2))


if __name__ == "__main__":
    main()
