"""Create a deterministic, complete snapshot without changing raw evidence.

Run only after the study's source, reports, figures, and evidence are complete:
    python package_evidence.py --zip-out /tmp/COG_EXACT_PAYLOAD_TRANSFER_023_evidence.zip

The ZIP must be outside the repository (outside this study directory when
running from a restored copy without Git).  Fixed 128-KiB numbered parts
and a complete manifest are installed at evidence/archive-parts/.  Existing
different outputs are rejected, never overwritten.  To preserve a subsequent
revision, use a separate checkout and output location rather than replacing a
published archive.  ZIP timestamps, permissions, ordering, and compression
settings are fixed.  Reproducible compressed bytes require the same zlib build.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import re
import stat
import zipfile
import zlib

from restore_evidence import (
    HERE, PART_BYTES, SCHEMA, _install_files, _open_directory, _preflight_files,
    _read_relative, _safe_relative, git_blob_sha1, sha256, verify_bundle,
)


def excluded(relative: Path) -> bool:
    """Exclude caches and packaging/publication outputs at any nesting level."""
    if any(part in ("__pycache__", ".git", "archive-parts") for part in relative.parts):
        return True
    name = relative.name
    upper = name.upper()
    if upper in ("MANIFEST.JSON", "ARCHIVE_MANIFEST.JSON", "EVIDENCE_ARCHIVE_MANIFEST.JSON"):
        return True
    if "PUBLICATION" in upper:
        return True
    if name.lower().endswith((".pyc", ".pyo", ".zip", ".tmp")) or re.search(r"\.zip\.part\d+\Z", name, re.IGNORECASE):
        return True
    return False


def source_snapshot(root: Path) -> dict[str, bytes]:
    """Read a stable regular-file snapshot; do not follow directory symlinks."""
    root = Path(os.path.abspath(root))
    root_fd = _open_directory(root)
    contents = {}
    try:
        for directory, dirs, files in os.walk(root, followlinks=False):
            directory = Path(directory)
            kept_dirs = []
            for name in sorted(dirs):
                child = directory / name
                relative = child.relative_to(root)
                if excluded(relative):
                    continue
                if child.is_symlink():
                    raise ValueError(f"source directory symlink rejected: {relative}")
                kept_dirs.append(name)
            dirs[:] = kept_dirs
            for name in sorted(files):
                path = directory / name
                relative = path.relative_to(root)
                if excluded(relative):
                    continue
                archive_name = _safe_relative(relative.as_posix())
                before = path.lstat()
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError(f"source nonregular file rejected: {archive_name}")
                raw = _read_relative(root_fd, archive_name)
                after = path.lstat()
                if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                    raise RuntimeError(f"source changed during snapshot: {archive_name}")
                if len(raw) != before.st_size:
                    raise RuntimeError(f"source size changed during snapshot: {archive_name}")
                contents[archive_name] = raw
    finally:
        os.close(root_fd)
    if not contents:
        raise ValueError("refusing to package an empty study")
    return dict(sorted(contents.items()))


def archive_bytes(contents: dict[str, bytes]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, raw in sorted(contents.items()):
            _safe_relative(name)
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return output.getvalue()


def build_package(root: Path, zip_out: Path):
    root = Path(os.path.abspath(root))
    zip_out = Path(os.path.abspath(zip_out))
    repository = next((parent for parent in (root, *root.parents)
                       if (parent / ".git").exists()), root)
    if zip_out.is_relative_to(repository):
        raise ValueError("--zip-out must be outside the repository/study directory")
    if not zip_out.name.endswith(".zip"):
        raise ValueError("--zip-out must have a .zip suffix")
    contents = source_snapshot(root)
    packed = archive_bytes(contents)
    parts = []
    part_contents = {}
    for index, offset in enumerate(range(0, len(packed), PART_BYTES), 1):
        raw = packed[offset : offset + PART_BYTES]
        name = f"{zip_out.name}.part{index:04d}"
        parts.append({"name": name, "bytes": len(raw), "sha256": sha256(raw),
                      "git_blob_sha1": git_blob_sha1(raw)})
        part_contents[name] = raw
    manifest = {
        "schema": SCHEMA,
        "archive": {"name": zip_out.name, "bytes": len(packed), "sha256": sha256(packed),
                    "member_count": len(contents)},
        "part_bytes": PART_BYTES,
        "parts": parts,
        "members": [{"name": name, "bytes": len(raw), "sha256": sha256(raw)}
                    for name, raw in contents.items()],
        "zip_settings": {"compression": "deflate", "compression_level": 9,
                         "timestamp": "1980-01-01T00:00:00", "mode_octal": "100644",
                         "ordering": "lexicographic POSIX paths", "zlib_runtime": zlib.ZLIB_RUNTIME_VERSION},
        "exclusions": ["__pycache__", ".git", "archive-parts", "*.pyc", "*.pyo", "*.tmp",
                       "*.zip", "*.zip.partNNNN", "MANIFEST.json", "ARCHIVE_MANIFEST.json",
                       "EVIDENCE_ARCHIVE_MANIFEST.json", "filenames containing PUBLICATION"],
        "raw_sources_modified": False,
    }
    part_contents["MANIFEST.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    parts_dir = root / "evidence" / "archive-parts"
    # Preflight both destinations before creating either the ZIP or its parts.
    _preflight_files(zip_out.parent, {zip_out.name: packed})
    _preflight_files(parts_dir, part_contents)
    try:
        parts_fd = _open_directory(parts_dir)
    except FileNotFoundError:
        parts_fd = None
    if parts_fd is not None:
        try:
            extras = {name for name in os.listdir(parts_fd) if re.search(r"\.part\d+\Z", name)} - set(part_contents)
            if extras:
                raise ValueError("existing extra archive parts would make bundle coverage ambiguous")
        finally:
            os.close(parts_fd)
    _install_files(zip_out.parent, {zip_out.name: packed})
    _install_files(parts_dir, part_contents)
    verified, restored_manifest, verified_contents = verify_bundle(parts_dir)
    if verified != packed or restored_manifest != manifest or verified_contents != contents:
        raise RuntimeError("post-write package readback did not reproduce the snapshot")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-out", required=True, type=Path)
    args = parser.parse_args()
    try:
        manifest = build_package(HERE, args.zip_out)
        print(json.dumps({"status": "PACKAGED_AND_VERIFIED", **manifest["archive"],
                          "parts": len(manifest["parts"]), "raw_sources_modified": False}, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"Evidence packaging failed: {exc}\n")


if __name__ == "__main__":
    main()
