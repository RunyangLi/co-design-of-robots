#!/usr/bin/env python3
"""Download, verify and optionally restore the assets in migration/assets.json.

Python 3.8+, GitHub CLI (authenticated for a private repository), and zstd for
zstd-tar extraction are sufficient. No third-party Python packages are needed.
"""

import argparse
import contextlib
import fnmatch
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading


REPO_ROOT = Path(__file__).resolve().parents[1]
CHUNK = 4 * 1024 * 1024


class MigrationError(Exception):
    pass


def relative_path(value, label, allow_root=False, allow_parent=False):
    """Return a portable, normalized POSIX relative path without escaping root."""
    if not isinstance(value, str) or not value or "\x00" in value:
        raise MigrationError("Invalid {}: {!r}".format(label, value))
    if value.startswith("/") or "\\" in value or re.match(r"^[A-Za-z]:", value):
        raise MigrationError("Absolute or non-POSIX {}: {!r}".format(label, value))
    pieces = []
    for piece in value.split("/"):
        if piece in ("", "."):
            continue
        if piece == "..":
            if not allow_parent or not pieces:
                raise MigrationError("Parent traversal in {}: {!r}".format(label, value))
            pieces.pop()
        else:
            pieces.append(piece)
    if not pieces and not allow_root:
        raise MigrationError("Empty {}: {!r}".format(label, value))
    return "/".join(pieces)


def checksum(path):
    digest = hashlib.sha256()
    size = 0
    with open(str(path), "rb") as handle:
        while True:
            block = handle.read(CHUNK)
            if not block:
                break
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def verify_file(path, size, sha256):
    if path.is_symlink() or not path.is_file():
        raise MigrationError("Expected a regular file: {}".format(path))
    actual_size = path.stat().st_size
    if actual_size != size:
        raise MigrationError("Size mismatch for {}: expected {}, got {}".format(path, size, actual_size))
    actual_size, actual_hash = checksum(path)
    if actual_hash != sha256:
        raise MigrationError("SHA-256 mismatch for {}: expected {}, got {}".format(path, sha256, actual_hash))


def validate_hash_fields(record, size_key="bytes", hash_key="sha256"):
    size = record.get(size_key)
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise MigrationError("{} must be a nonnegative integer".format(size_key))
    digest = record.get(hash_key)
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise MigrationError("{} must be a lowercase SHA-256 hex digest".format(hash_key))


def load_manifest(path):
    with open(str(path), encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise MigrationError("Manifest must be a JSON object")
    if manifest.get("schema_version") != 1:
        raise MigrationError("Unsupported manifest schema_version (expected 1)")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", manifest.get("repository", "")):
        raise MigrationError("Invalid manifest repository; expected owner/repository")
    if not isinstance(manifest.get("release_tag"), str) or not manifest["release_tag"] or manifest["release_tag"].startswith("-"):
        raise MigrationError("Invalid manifest release_tag")
    if not isinstance(manifest.get("assets"), list) or not isinstance(manifest.get("archives", []), list):
        raise MigrationError("Manifest assets and archives must be lists")
    assets = {}
    for item in manifest["assets"]:
        if not isinstance(item, dict):
            raise MigrationError("Each asset must be a JSON object")
        name = item.get("name")
        if relative_path(name, "asset name") != name or "/" in name or name.startswith("-"):
            raise MigrationError("Asset name must be a plain filename: {!r}".format(name))
        if name in assets:
            raise MigrationError("Duplicate asset name: {}".format(name))
        validate_hash_fields(item)
        assets[name] = item
    if not assets:
        raise MigrationError("Manifest contains no assets")
    for archive in manifest.get("archives", []):
        if not isinstance(archive, dict):
            raise MigrationError("Each archive must be a JSON object")
        if archive.get("format") not in ("gzip-file", "gzip-tar", "zstd-tar"):
            raise MigrationError("Unsupported archive format: {!r}".format(archive.get("format")))
        parts = archive.get("parts")
        if not isinstance(parts, list) or not parts or any(not isinstance(p, str) or p not in assets for p in parts) or len(set(parts)) != len(parts):
            raise MigrationError("Archive parts must be a nonempty ordered list of distinct asset names")
        relative_path(archive.get("destination", "."), "archive destination", allow_root=True)
        if archive["format"] == "gzip-file":
            relative_path(archive.get("output"), "gzip output")
            validate_hash_fields(archive, "output_bytes", "output_sha256")
    return manifest, assets


def download_asset(asset, directory, repository, tag):
    target = directory / asset["name"]
    if os.path.lexists(str(target)):
        try:
            verify_file(target, asset["bytes"], asset["sha256"])
        except MigrationError as error:
            raise MigrationError("{}\nExisting download was kept. Move or remove it before retrying.".format(error))
        print("Verified existing {}".format(target), flush=True)
        return target
    if shutil.which("gh") is None:
        raise MigrationError("GitHub CLI 'gh' is required to download missing assets. Install it and run gh auth login.")
    # A fresh directory works with older gh versions that lack --clobber and
    # prevents an interrupted download from ever looking like a complete asset.
    with tempfile.TemporaryDirectory(prefix=".migration-partial-", dir=str(directory)) as staging:
        command = ["gh", "release", "download", tag, "--repo", repository,
                   "--dir", staging, "--pattern", asset["name"]]
        print("Downloading {} ({} bytes)".format(asset["name"], asset["bytes"]), flush=True)
        result = subprocess.run(command)
        if result.returncode:
            raise MigrationError("gh release download failed for {} (exit {}). Check gh auth status and repository access.".format(asset["name"], result.returncode))
        downloaded = Path(staging) / asset["name"]
        verify_file(downloaded, asset["bytes"], asset["sha256"])
        try:
            # Same filesystem; publish atomically without overwriting another
            # downloader's result or an existing, unchecked file.
            os.link(str(downloaded), str(target))
        except FileExistsError:
            verify_file(target, asset["bytes"], asset["sha256"])
    print("Verified {}".format(target), flush=True)
    return target


class PartsReader:
    """A forward-only file object joining split compressed bytes in order."""
    def __init__(self, paths):
        self.paths = iter(paths)
        self.current = None

    def read(self, size=-1):
        if size < 0:
            raise MigrationError("Unbounded reads are not supported for split archives")
        blocks = []
        remaining = size
        while remaining:
            if self.current is None:
                try:
                    self.current = open(str(next(self.paths)), "rb")
                except StopIteration:
                    break
            block = self.current.read(remaining)
            if block:
                blocks.append(block)
                remaining -= len(block)
            else:
                self.current.close()
                self.current = None
        return b"".join(blocks)

    def close(self):
        if self.current is not None:
            self.current.close()
            self.current = None


def drain(stream):
    while stream.read(CHUNK):
        pass


@contextlib.contextmanager
def decompressed_stream(paths, archive_format):
    if archive_format.startswith("gzip"):
        source = PartsReader(paths)
        try:
            with gzip.GzipFile(fileobj=source, mode="rb") as stream:
                yield stream
                drain(stream)  # also check gzip footer/CRC after tar EOF
        finally:
            source.close()
        return
    if shutil.which("zstd") is None:
        raise MigrationError("'zstd' is required for zstd-tar extraction. Install the system zstd command, then retry --extract.")
    errors = []
    with tempfile.TemporaryFile() as stderr:
        process = subprocess.Popen(["zstd", "--decompress", "--stdout", "--quiet"],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr)

        def feed():
            try:
                for path in paths:
                    with open(str(path), "rb") as source:
                        shutil.copyfileobj(source, process.stdin, CHUNK)
            except (OSError, ValueError) as error:
                errors.append(error)
            finally:
                try:
                    process.stdin.close()
                except (OSError, ValueError):
                    pass

        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
        succeeded = False
        try:
            yield process.stdout
            drain(process.stdout)
            code = process.wait()
            feeder.join()
            stderr.seek(0)
            detail = stderr.read(8192).decode("utf-8", errors="replace").strip()
            if code or errors:
                raise MigrationError("zstd decompression failed (exit {}): {} {}".format(code, detail, errors))
            succeeded = True
        finally:
            if not succeeded and process.poll() is None:
                process.terminate()
            process.stdout.close()
            process.wait()
            feeder.join()


def safe_existing_path(root, relative, leaf_type=None, create_parents=False):
    """Refuse filesystem symlinks in parents, including preexisting ones."""
    parts = relative.split("/") if relative else []
    current = root
    for part in parts[:-1]:
        current = current / part
        if os.path.lexists(str(current)):
            if current.is_symlink() or not current.is_dir():
                raise MigrationError("Extraction parent is not a real directory: {}".format(current))
        elif create_parents:
            current.mkdir()
    target = root.joinpath(*parts)
    if leaf_type and os.path.lexists(str(target)):
        if leaf_type == "directory":
            okay = target.is_dir() and not target.is_symlink()
        elif leaf_type == "symlink":
            okay = target.is_symlink()
        else:
            okay = target.is_file() and not target.is_symlink()
        if not okay:
            raise MigrationError("Existing extraction path has incompatible type: {}".format(target))
    return target


def destination_root(repository_root, value):
    relative = relative_path(value, "archive destination", allow_root=True)
    root = safe_existing_path(repository_root, relative, "directory", create_parents=True)
    root.mkdir(parents=True, exist_ok=True)
    return root


def scan_tar(paths, archive_format, root):
    entries = {}
    with decompressed_stream(paths, archive_format) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for member in archive:
                name = relative_path(member.name, "tar member", allow_root=member.isdir())
                if not name:  # The archive's '.' entry must not chmod the repo.
                    continue
                if member.isdir():
                    kind = "directory"
                elif member.isfile():
                    kind = "file"
                elif member.issym():
                    kind = "symlink"
                elif member.islnk():
                    kind = "hardlink"
                else:
                    raise MigrationError("Unsupported tar member type (devices/FIFOs forbidden): {}".format(name))
                if name in entries:
                    if kind == entries[name]["kind"] == "directory":
                        continue
                    raise MigrationError("Duplicate tar member: {}".format(name))
                entry = {"kind": kind, "member": member}
                if kind == "symlink":
                    # Symbolic links are relative to the containing directory.
                    parent = name.rpartition("/")[0]
                    link = member.linkname
                    if not isinstance(link, str) or not link or link.startswith("/") or "\\" in link or re.match(r"^[A-Za-z]:", link) or "\x00" in link:
                        raise MigrationError("Invalid symlink target: {!r}".format(link))
                    # Leading '../' safely walks the member's real directory
                    # parents. After a named component, '..' could instead
                    # traverse a symlink before walking out of destination;
                    # lexical normalization alone would hide that escape.
                    named_component = False
                    for piece in link.split("/"):
                        if piece == ".." and named_component:
                            raise MigrationError("Symlink target contains parent traversal after a named component: {!r}".format(link))
                        if piece not in ("", ".", ".."):
                            named_component = True
                    entry["target"] = relative_path((parent + "/" if parent else "") + link, "symlink target", allow_root=True, allow_parent=True)
                elif kind == "hardlink":
                    entry["target"] = relative_path(member.linkname, "hardlink target")
                entries[name] = entry
    for name, entry in entries.items():
        pieces = name.split("/")
        for index in range(1, len(pieces)):
            ancestor = "/".join(pieces[:index])
            if ancestor in entries and entries[ancestor]["kind"] != "directory":
                raise MigrationError("Tar member descends through a non-directory: {}".format(name))
        safe_existing_path(root, name, "file" if entry["kind"] == "hardlink" else entry["kind"])

    def resolve_link(name, chain=()):
        if name in chain:
            raise MigrationError("Cyclic archive link: {}".format(name))
        pieces = name.split("/") if name else []
        for index in range(1, len(pieces) + 1):
            prefix = "/".join(pieces[:index])
            entry = entries.get(prefix)
            if entry and entry["kind"] in ("symlink", "hardlink"):
                suffix = "/".join(pieces[index:])
                target = entry["target"] + (("/" + suffix) if suffix else "")
                return resolve_link(target, chain + (name,))
        # A safe lexical target must not reach an existing filesystem link that
        # points outside destination (even if it is absent from the archive).
        resolved = (root / name).resolve()
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            raise MigrationError("Link target escapes extraction destination: {}".format(name))
        return name

    for name, entry in entries.items():
        if entry["kind"] in ("symlink", "hardlink"):
            target = resolve_link(name)
            if entry["kind"] == "hardlink":
                if target not in entries or entries[target]["kind"] != "file":
                    raise MigrationError("Hardlink must target a regular file in this archive: {}".format(name))
                entry["resolved_target"] = target
    return entries


def apply_metadata(path, member):
    os.chmod(str(path), member.mode & 0o777)  # never restore setuid/setgid bits
    os.utime(str(path), (member.mtime, member.mtime))


def verify_same_content(existing, restored):
    if existing.stat().st_size != restored.stat().st_size or checksum(existing) != checksum(restored):
        raise MigrationError("Existing extracted file differs from the archive; kept unchanged: {}. Move it aside before restoring this snapshot.".format(existing))


def extract_tar(paths, archive_format, root):
    print("Checking tar members before extraction into {}".format(root), flush=True)
    entries = scan_tar(paths, archive_format, root)
    with decompressed_stream(paths, archive_format) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for member in archive:
                name = relative_path(member.name, "tar member", allow_root=member.isdir())
                if not name:
                    continue
                entry = entries[name]
                if member.isdir():
                    target = safe_existing_path(root, name, "directory", create_parents=True)
                    target.mkdir(exist_ok=True)
                elif member.isfile():
                    target = safe_existing_path(root, name, "file", create_parents=True)
                    descriptor, temporary = tempfile.mkstemp(prefix=".migration-extract-", dir=str(target.parent))
                    try:
                        with os.fdopen(descriptor, "wb") as output, archive.extractfile(member) as source:
                            shutil.copyfileobj(source, output, CHUNK)
                        if os.stat(temporary).st_size != member.size:
                            raise MigrationError("Truncated tar member: {}".format(name))
                        apply_metadata(Path(temporary), member)
                        if os.path.lexists(str(target)):
                            safe_existing_path(root, name, "file")
                            verify_same_content(target, Path(temporary))
                        else:
                            os.link(temporary, str(target))
                    finally:
                        if os.path.exists(temporary):
                            os.unlink(temporary)
    for kind in ("hardlink", "symlink"):
        for name, entry in entries.items():
            if entry["kind"] != kind:
                continue
            target = safe_existing_path(root, name, "file" if kind == "hardlink" else kind, create_parents=True)
            if os.path.lexists(str(target)):
                if kind == "hardlink":
                    source = safe_existing_path(root, entry["resolved_target"], "file")
                    verify_same_content(target, source)
                elif os.readlink(str(target)) != entry["member"].linkname:
                    raise MigrationError("Existing extracted symlink differs from the archive; kept unchanged: {}".format(target))
                continue
            # Both calls publish atomically and fail instead of overwriting an
            # unexpected file that appeared after the existence check.
            if kind == "hardlink":
                source = safe_existing_path(root, entry["resolved_target"], "file")
                os.link(str(source), str(target))
            else:
                os.symlink(entry["member"].linkname, str(target))
    for name in sorted(entries, key=lambda key: key.count("/"), reverse=True):
        entry = entries[name]
        if entry["kind"] == "directory":
            apply_metadata(root / name, entry["member"])
    print("Extracted {} tar members into {}".format(len(entries), root), flush=True)


def extract_gzip_file(paths, archive, root):
    target = safe_existing_path(root, relative_path(archive["output"], "gzip output"), "file", create_parents=True)
    if os.path.lexists(str(target)):
        verify_file(target, archive["output_bytes"], archive["output_sha256"])
        print("Verified existing extracted {}".format(target), flush=True)
        return
    descriptor, temporary = tempfile.mkstemp(prefix=".migration-extract-", dir=str(target.parent))
    try:
        with os.fdopen(descriptor, "wb") as output, decompressed_stream(paths, "gzip-file") as source:
            shutil.copyfileobj(source, output, CHUNK)
        verify_file(Path(temporary), archive["output_bytes"], archive["output_sha256"])
        os.link(temporary, str(target))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print("Extracted and verified {}".format(target), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "migration" / "assets.json")
    parser.add_argument("--download-dir", type=Path, default=REPO_ROOT / ".migration-downloads")
    parser.add_argument("--extract", action="store_true", help="After all selected assets verify, restore archives into the repository root")
    parser.add_argument("--only", nargs="+", action="append", metavar="NAME_OR_GLOB", help="Select asset names or quoted filename globs; repeatable")
    parser.add_argument("--list", action="store_true", help="List selected assets without network access or extraction")
    args = parser.parse_args(argv)
    manifest, assets = load_manifest(args.manifest)
    patterns = [pattern for group in (args.only or []) for pattern in group]
    for pattern in patterns:
        if not any(fnmatch.fnmatchcase(name, pattern) for name in assets):
            raise MigrationError("--only pattern matched no assets: {}".format(pattern))
    selected = {name: asset for name, asset in assets.items() if not patterns or any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)}
    archives = []
    for archive in manifest.get("archives", []):
        included = [part in selected for part in archive["parts"]]
        if any(included) and not all(included) and args.extract:
            raise MigrationError("--extract requires all parts of an archive; missing: {}".format(", ".join(part for part in archive["parts"] if part not in selected)))
        if all(included):
            archives.append(archive)
    if args.list:
        for name, asset in selected.items():
            print("{}\t{}\t{}".format(name, asset["bytes"], asset["sha256"]))
        print("{} assets, {} bytes; {} complete archives selected".format(len(selected), sum(item["bytes"] for item in selected.values()), len(archives)))
        return 0
    if args.extract and any(archive["format"] == "zstd-tar" for archive in archives) and shutil.which("zstd") is None:
        raise MigrationError("'zstd' is required for zstd-tar extraction. Install the system zstd command, then retry --extract.")
    directory = args.download_dir.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    downloaded = {}
    for name, asset in selected.items():
        downloaded[name] = download_asset(asset, directory, manifest["repository"], manifest["release_tag"])
    print("All {} selected assets verified.".format(len(downloaded)), flush=True)
    if args.extract:
        for archive in archives:
            paths = [downloaded[name] for name in archive["parts"]]
            root = destination_root(REPO_ROOT, archive.get("destination", "."))
            if archive["format"] == "gzip-file":
                extract_gzip_file(paths, archive, root)
            else:
                extract_tar(paths, archive["format"], root)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (MigrationError, OSError, EOFError, tarfile.TarError, ValueError) as error:
        print("error: {}".format(error), file=sys.stderr)
        sys.exit(1)
