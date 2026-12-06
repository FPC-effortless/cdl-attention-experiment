"""Verify or restore the complete deterministic COG payload-diagnostic archive.

Default behavior verifies every part, archive identity, ZIP member, and CRC,
then restores files under this script's directory.  Existing files must be
byte-identical; mismatches, symlinks, and traversal paths are rejected.

Examples:
    python restore_evidence.py --verify-only
    python restore_evidence.py
    python restore_evidence.py --verify-only --zip-out /tmp/cog-payload.zip

``--verify-only`` does not install archive members.  An explicitly supplied
``--zip-out`` may still create the requested reconstructed ZIP, without
overwriting an existing different file.  Secure installation uses POSIX
directory descriptors, O_NOFOLLOW, and atomic no-overwrite hard links.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import uuid
import zipfile


HERE = Path(__file__).resolve().parent
PART_BYTES = 128 * 1024
SCHEMA = "cog_payload_transfer_023.evidence_archive.v1"
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_HEX40 = re.compile(r"[0-9a-f]{40}\Z")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def _safe_relative(name: str) -> str:
    if not isinstance(name, str) or not name or "\\" in name or "\0" in name:
        raise ValueError("archive names must be nonempty normalized POSIX relative paths")
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or path.as_posix() != name or any(part in (".", "..", "") for part in path.parts):
        raise ValueError(f"unsafe archive path: {name!r}")
    if any(part == ".git" for part in path.parts):
        raise ValueError("Git administrative paths cannot be restored")
    return name


def _dir_flags() -> int:
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise RuntimeError("secure evidence installation requires POSIX O_NOFOLLOW/O_DIRECTORY support")
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _open_directory(path: Path, *, create: bool = False) -> int:
    """Open every path component without following symlinks, returning an fd."""
    absolute = Path(os.path.abspath(path))
    current = os.open(absolute.anchor, _dir_flags())
    try:
        for component in absolute.parts[1:]:
            if create:
                try:
                    os.mkdir(component, 0o755, dir_fd=current)
                except FileExistsError:
                    pass
            following = os.open(component, _dir_flags(), dir_fd=current)
            os.close(current)
            current = following
        return current
    except BaseException:
        os.close(current)
        raise


def _parent_fd(root_fd: int, relative: str, *, create: bool = False):
    parts = PurePosixPath(_safe_relative(relative)).parts
    current = os.dup(root_fd)
    try:
        for component in parts[:-1]:
            if create:
                try:
                    os.mkdir(component, 0o755, dir_fd=current)
                except FileExistsError:
                    pass
            following = os.open(component, _dir_flags(), dir_fd=current)
            os.close(current)
            current = following
        return current, parts[-1]
    except BaseException:
        os.close(current)
        raise


def _read_leaf(parent_fd: int, name: str) -> bytes:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"expected a regular file: {name!r}")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            return stream.read()
    finally:
        os.close(fd)


def _read_relative(root_fd: int, relative: str) -> bytes:
    parent_fd, leaf = _parent_fd(root_fd, relative)
    try:
        return _read_leaf(parent_fd, leaf)
    finally:
        os.close(parent_fd)


def _read_existing(root_fd: int, relative: str):
    try:
        return _read_relative(root_fd, relative)
    except FileNotFoundError:
        return None


def _atomic_create(parent_fd: int, name: str, data: bytes) -> bool:
    """Create a complete file atomically; never replace an existing entry."""
    temporary = f".{name}.restore-{uuid.uuid4().hex}.tmp"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                 0o644, dir_fd=parent_fd)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(fd)
        try:
            os.link(temporary, name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd, follow_symlinks=False)
            return True
        except FileExistsError:
            if _read_leaf(parent_fd, name) != data:
                raise RuntimeError(f"refusing to replace a changed existing file: {name}")
            return False
    finally:
        os.close(fd)
        os.unlink(temporary, dir_fd=parent_fd)


def _preflight_files(root: Path, contents: dict[str, bytes]) -> None:
    """Check all existing destinations before creating any member files."""
    for name in contents:
        _safe_relative(name)
    try:
        root_fd = _open_directory(root)
    except FileNotFoundError:
        return
    try:
        for name, data in contents.items():
            existing = _read_existing(root_fd, name)
            if existing is not None and existing != data:
                raise RuntimeError(f"refusing to replace a changed existing file: {name}")
    finally:
        os.close(root_fd)


def _install_files(root: Path, contents: dict[str, bytes]) -> dict[str, int]:
    """Install verified data with all-destination preflight and no overwrites."""
    _preflight_files(root, contents)
    root_fd = _open_directory(root, create=True)
    created, identical = 0, 0
    try:
        for name, data in sorted(contents.items()):
            existing = _read_existing(root_fd, name)
            if existing is not None:
                if existing != data:
                    raise RuntimeError(f"destination changed after preflight: {name}")
                identical += 1
                continue
            parent_fd, leaf = _parent_fd(root_fd, name, create=True)
            try:
                if _atomic_create(parent_fd, leaf, data):
                    created += 1
                else:
                    identical += 1
            finally:
                os.close(parent_fd)
    finally:
        os.close(root_fd)
    return {"created": created, "already_identical": identical}


def _validate_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError("unsupported evidence manifest schema")
    archive = manifest["archive"]
    name = _safe_relative(archive["name"])
    if len(PurePosixPath(name).parts) != 1 or not name.endswith(".zip"):
        raise ValueError("archive name must be one ZIP basename")
    size = archive["bytes"]
    if type(size) is not int or size <= 0 or not _HEX64.fullmatch(archive["sha256"]):
        raise ValueError("invalid archive size or SHA-256")
    if manifest.get("part_bytes") != PART_BYTES:
        raise ValueError("expected fixed 128-KiB archive parts")
    parts = manifest["parts"]
    if len(parts) != (size + PART_BYTES - 1) // PART_BYTES:
        raise ValueError("part count does not match archive size")
    for index, part in enumerate(parts, 1):
        expected_name = f"{name}.part{index:04d}"
        expected_size = min(PART_BYTES, size - (index - 1) * PART_BYTES)
        if part["name"] != expected_name or part["bytes"] != expected_size:
            raise ValueError("noncontiguous part names or invalid part sizes")
        if not _HEX64.fullmatch(part["sha256"]) or not _HEX40.fullmatch(part["git_blob_sha1"]):
            raise ValueError("invalid part hash")
    members = manifest["members"]
    if len(members) != archive["member_count"]:
        raise ValueError("member count mismatch")
    names = []
    for member in members:
        names.append(_safe_relative(member["name"]))
        if type(member["bytes"]) is not int or member["bytes"] < 0 or not _HEX64.fullmatch(member["sha256"]):
            raise ValueError("invalid member size or SHA-256")
    if len(set(names)) != len(names):
        raise ValueError("duplicate manifest member names")
    return {member["name"]: member for member in members}


def verify_bundle(parts_dir: Path):
    """Read-only verification. Return archive bytes, manifest, and member bytes."""
    root_fd = _open_directory(parts_dir)
    try:
        manifest = json.loads(_read_leaf(root_fd, "MANIFEST.json"))
        expected_members = _validate_manifest(manifest)
        expected_parts = {part["name"] for part in manifest["parts"]}
        actual_parts = {name for name in os.listdir(root_fd) if re.search(r"\.part\d+\Z", name)}
        if actual_parts != expected_parts:
            raise ValueError("archive part coverage differs from manifest")
        buffers = []
        for part in manifest["parts"]:
            raw = _read_leaf(root_fd, part["name"])
            if len(raw) != part["bytes"] or sha256(raw) != part["sha256"] or git_blob_sha1(raw) != part["git_blob_sha1"]:
                raise ValueError(f"archive part identity mismatch: {part['name']}")
            buffers.append(raw)
    finally:
        os.close(root_fd)
    packed = b"".join(buffers)
    if len(packed) != manifest["archive"]["bytes"] or sha256(packed) != manifest["archive"]["sha256"]:
        raise ValueError("reconstructed archive identity mismatch")
    contents = {}
    with zipfile.ZipFile(io.BytesIO(packed), "r") as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)) or set(names) != set(expected_members):
            raise ValueError("ZIP member coverage differs from manifest")
        for info in infos:
            _safe_relative(info.filename)
            mode = info.external_attr >> 16
            file_type = stat.S_IFMT(mode)
            if info.is_dir() or stat.S_ISLNK(mode) or file_type not in (0, stat.S_IFREG):
                raise ValueError(f"nonregular ZIP member rejected: {info.filename}")
            if info.flag_bits & 1:
                raise ValueError("encrypted ZIP members are unsupported")
            expected = expected_members[info.filename]
            if info.file_size != expected["bytes"]:
                raise ValueError(f"ZIP member size mismatch: {info.filename}")
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"ZIP CRC failure: {bad_member}")
        for info in infos:
            raw = archive.read(info)
            expected = expected_members[info.filename]
            if len(raw) != expected["bytes"] or sha256(raw) != expected["sha256"]:
                raise ValueError(f"ZIP member hash mismatch: {info.filename}")
            contents[info.filename] = raw
    return packed, manifest, contents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-dir", type=Path, default=HERE / "evidence" / "archive-parts")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--zip-out", type=Path)
    args = parser.parse_args()
    try:
        packed, manifest, contents = verify_bundle(args.parts_dir)
        if not args.verify_only:
            _preflight_files(HERE, contents)
        if args.zip_out is not None:
            _preflight_files(args.zip_out.parent, {args.zip_out.name: packed})
        receipt = {"status": "VERIFIED", "archive_sha256": manifest["archive"]["sha256"],
                   "archive_bytes": len(packed), "parts": len(manifest["parts"]),
                   "members": len(contents), "crc": "PASS", "all_member_hashes": "PASS",
                   "verify_only": args.verify_only}
        if args.zip_out is not None:
            receipt["zip_output"] = _install_files(args.zip_out.parent, {args.zip_out.name: packed})
        if not args.verify_only:
            receipt["restoration"] = _install_files(HERE, contents)
        print(json.dumps(receipt, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"Evidence verification/restoration failed: {exc}\n")


if __name__ == "__main__":
    main()
