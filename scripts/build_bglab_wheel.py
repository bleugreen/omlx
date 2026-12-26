#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

_UPSTREAM = {
    "0.8.9": (
        "7053ba8ec993290e17856c317e184a20a4a016f7",
        "2483ead24e549df4f30262b856c5433b15f6e4a0330f8b024879a1f47aac410d",
    ),
}
_WHEEL_TAG = "cp312-cp312-macosx_15_0_universal2"
_NATIVE_SUFFIXES = (".so", ".dylib", ".metallib")
_SMOKE_CODE = """
import math
import sys
from importlib.metadata import version
from pathlib import Path
from sysconfig import get_path

import mlx.core as mx

import omlx
from omlx.custom_kernels import native_kernel_status
from omlx.custom_kernels.attention import fast as attention_fast

installed = version("omlx")
location = Path(omlx.__file__).resolve()
site_packages = Path(get_path("platlib")).resolve()
print(f"omlx {installed}: {location}")
if installed != sys.argv[1] or not location.is_relative_to(site_packages):
    raise SystemExit("unexpected installed omlx version or import location")

for pkg, report in native_kernel_status().items():
    print(f"{pkg}: native_available={report['available']} import_error={report['import_error']}")
    if not report["available"]:
        raise SystemExit(f"native kernel missing from wheel: {pkg}")

mx.random.seed(3142)
q = mx.random.normal((1, 4, 1, 64)).astype(mx.float16)
k = mx.random.normal((1, 2, 128, 64)).astype(mx.float16)
v = mx.random.normal((1, 2, 128, 64)).astype(mx.float16)
if not attention_fast._ext.sdpa_decode_supported(q, k, v):
    raise SystemExit("sdpa_decode rejected the wheel smoke shape")
out = attention_fast.sdpa_decode(q, k, v, 64 ** -0.5)
ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=64 ** -0.5)
mx.eval(out, ref)
error = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
print(f"sdpa_decode: shape={out.shape} max_abs={error}")
if out.shape != ref.shape or not math.isfinite(error) or error >= 5e-3:
    raise SystemExit(f"sdpa_decode mismatch: max_abs={error}")
"""


def _git(*args: str) -> bytes:
    return subprocess.check_output(["git", "--no-replace-objects", *args])


def _commit(ref: str) -> str:
    return (
        _git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
        .decode()
        .strip()
    )


def _is_overlay(path: str) -> bool:
    return path.startswith("omlx/") and path.endswith(".py")


def _check_divergence(base: str, target: str) -> None:
    changed = _git(
        "diff",
        "--name-only",
        "-z",
        "--no-renames",
        "--no-relative",
        "--ignore-submodules=none",
        base,
        target,
        "--",
    )
    unsupported = [
        path
        for path in os.fsdecode(changed).split("\0")
        if (
            path in {"omlx", "apps/omlx-web"}
            or path.startswith(("omlx/", "apps/omlx-web/"))
        )
        and not _is_overlay(path)
    ]
    if unsupported:
        paths = "\n".join(f"  {path!r}" for path in unsupported)
        raise ValueError(
            f"Full native/web wheel build required for changed paths:\n{paths}"
        )


def _python_tree(commit: str) -> dict[str, tuple[bytes, int]]:
    files = {}
    entries = _git("ls-tree", "-r", "-z", "--full-tree", commit, "--", "omlx")
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        details, name = entry.split(b"\t", 1)
        path = os.fsdecode(name)
        if not _is_overlay(path):
            continue
        mode, _, oid = details.decode().split()
        if mode not in {"100644", "100755"}:
            raise ValueError(f"Expected a regular Python file in Git: {path!r}")
        files[path] = (_git("cat-file", "blob", oid), int(mode, 8) << 16)
    return files


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _zip_timestamp(commit: str) -> tuple[int, int, int, int, int, int]:
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch is None:
        epoch = _git("show", "-s", "--format=%ct", commit).decode().strip()
    # ZIP timestamps are limited to representable DOS dates.
    stamp = time.gmtime(min(max(int(epoch), 315532800), 4354819198))
    return (
        stamp.tm_year,
        stamp.tm_mon,
        stamp.tm_mday,
        stamp.tm_hour,
        stamp.tm_min,
        stamp.tm_sec,
    )


def _metadata(data: bytes, base: str, version: str) -> bytes:
    header, *body = re.split(rb"(\r?\n\r?\n)", data, maxsplit=1)
    header, count = re.subn(
        rb"(?m)^Version: " + re.escape(base.encode()) + rb"(?=\r?$)",
        f"Version: {version}".encode(),
        header,
    )
    if count != 1:
        raise ValueError(f"Expected exactly one Version: {base} in base wheel METADATA")
    return b"".join((header, *body))


def _build_wheel(
    base_wheel: Path,
    destination: Path,
    base: str,
    version: str,
    commit: str,
    python_files: dict[str, tuple[bytes, int]],
) -> None:
    timestamp = _zip_timestamp(commit)
    old_dist = f"omlx-{base}.dist-info/"
    new_dist = f"omlx-{version}.dist-info/"
    record_name = new_dist + "RECORD"

    with ZipFile(base_wheel) as upstream:
        files = {}
        native_paths = {}
        metadata = _metadata(upstream.read(old_dist + "METADATA"), base, version)
        for entry in upstream.infolist():
            name = entry.filename
            if _is_overlay(name) or name == old_dist + "RECORD":
                continue
            path = (
                new_dist + name.removeprefix(old_dist)
                if name.startswith(old_dist)
                else name
            )
            data = metadata if path == new_dist + "METADATA" else upstream.read(entry)
            files[path] = (data, entry.external_attr)
            if path.endswith(_NATIVE_SUFFIXES):
                native_paths[path] = name
        files.update(python_files)

        rows = io.StringIO(newline="")
        writer = csv.writer(rows, lineterminator="\n")
        for path in sorted(files.keys() | {record_name}):
            if path == record_name:
                writer.writerow((path, "", ""))
                continue
            data, _ = files[path]
            digest = (
                base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                .decode()
                .rstrip("=")
            )
            writer.writerow((path, f"sha256={digest}", len(data)))
        files[record_name] = (rows.getvalue().encode(), (stat.S_IFREG | 0o644) << 16)

        with ZipFile(destination, "w") as wheel:
            for path, (data, attrs) in sorted(files.items()):
                entry = ZipInfo(path, timestamp)
                entry.create_system = 3
                entry.external_attr = attrs
                wheel.writestr(entry, data, compress_type=ZIP_DEFLATED)

        with ZipFile(destination) as wheel:
            for path, original in native_paths.items():
                if wheel.read(path) != upstream.read(original):
                    raise ValueError(
                        f"Native payload changed while writing wheel: {path}"
                    )


def _smoke_test(
    wheel: Path, version: str, targets: list[Path], extras: list[Path]
) -> None:
    with tempfile.TemporaryDirectory(prefix="omlx-wheel-smoke-") as temp:
        root = Path(temp)
        venv = root / "venv"
        python = venv / "bin/python"
        subprocess.run(
            ["uv", "venv", "--python", "3.12", venv],
            cwd="/tmp",
            stdout=sys.stderr,
            check=True,
        )
        install = ["uv", "pip", "install", "--python", python]
        deps = ["pytest", "httpx"] if targets else []
        subprocess.run(
            [*install, wheel, *deps], cwd="/tmp", stdout=sys.stderr, check=True
        )
        if extras:
            subprocess.run(
                [*install, "--no-deps", *extras],
                cwd="/tmp",
                stdout=sys.stderr,
                check=True,
            )
        subprocess.run(
            [python, "-I", "-c", _SMOKE_CODE, version],
            cwd="/tmp",
            stdout=sys.stderr,
            check=True,
        )
        if targets:
            copies = []
            for index, target in enumerate(targets):
                copy = root / "tests" / str(index) / target.name
                copy.parent.mkdir(parents=True)
                shutil.copyfile(target, copy)
                copies.append(copy)
            subprocess.run(
                [
                    python,
                    "-I",
                    "-m",
                    "pytest",
                    "-q",
                    "--import-mode=importlib",
                    *copies,
                ],
                cwd="/tmp",
                stdout=sys.stderr,
                check=True,
            )


def main() -> None:
    """Build and optionally smoke-test a bglab overlay wheel."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--commit", default="HEAD", help="Target Git commit or ref")
    parser.add_argument(
        "--base-version", help="Override the version in omlx/_version.py"
    )
    parser.add_argument(
        "--base-ref", help="Override the pinned upstream commit or release tag"
    )
    parser.add_argument(
        "--base-wheel",
        type=Path,
        help="Use a local upstream wheel instead of downloading",
    )
    parser.add_argument(
        "--base-sha256", help="Override the pinned upstream wheel SHA-256"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    parser.add_argument("--json", action="store_true", help="Print the result as JSON")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Validate the built wheel with uv and Python 3.12 on macOS",
    )
    parser.add_argument(
        "--pytest-target", type=Path, action="extend", nargs="+", default=[]
    )
    parser.add_argument("--extra-pkg", type=Path, action="append", default=[])
    args = parser.parse_args()
    if not args.smoke_test and (args.pytest_target or args.extra_pkg):
        parser.error("--pytest-target and --extra-pkg require --smoke-test")

    try:
        commit = _commit(args.commit)
        base = args.base_version
        if base is None:
            source = _git("show", f"{commit}:omlx/_version.py")
            match = re.search(rb"""(?m)^__version__\s*=\s*["']([^"']+)["']""", source)
            if match is None:
                raise ValueError(
                    "Could not read __version__ from the committed omlx/_version.py"
                )
            base = match[1].decode("ascii")
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", base):
            raise ValueError(
                f"Expected a numeric upstream release version, got {base!r}"
            )
        pinned_ref, pinned_sha = _UPSTREAM.get(base, (f"refs/tags/v{base}", ""))
        expected = (args.base_sha256 or pinned_sha).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"Provide a valid --base-sha256 for upstream v{base}")

        _check_divergence(_commit(args.base_ref or pinned_ref), commit)
        python_files = _python_tree(commit)
        version = f"{base}+bglab.{commit[:8]}"
        output_dir = args.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"omlx-{version}-{_WHEEL_TAG}.whl"
        with tempfile.TemporaryDirectory(
            prefix=".bglab-wheel-", dir=output_dir
        ) as temp:
            base_wheel = args.base_wheel
            if base_wheel is None:
                filename = f"omlx-{base}-{_WHEEL_TAG}.whl"
                url = f"https://github.com/jundot/omlx/releases/download/v{base}/{filename}"
                base_wheel = Path(temp) / filename
                with (
                    urllib.request.urlopen(url, timeout=60) as response,
                    base_wheel.open("wb") as stream,
                ):
                    shutil.copyfileobj(response, stream)
            actual = _sha256(base_wheel)
            if actual != expected:
                raise ValueError(
                    f"Base wheel SHA-256 mismatch: expected {expected}, got {actual}"
                )
            candidate = Path(temp) / output.name
            _build_wheel(base_wheel, candidate, base, version, commit, python_files)
            candidate.replace(output)

        if args.smoke_test:
            targets = [target.resolve(strict=True) for target in args.pytest_target]
            extras = [pkg.resolve(strict=True) for pkg in args.extra_pkg]
            _smoke_test(output, version, targets, extras)
        result = dict(
            path=str(output),
            version=version,
            size=output.stat().st_size,
            sha256=_sha256(output),
        )
        if args.json:
            print(json.dumps(result))
        else:
            print(
                f"{output}\nVersion: {version}\nSize: {result['size']} bytes\nSHA-256: {result['sha256']}"
            )
    except (
        OSError,
        ValueError,
        KeyError,
        BadZipFile,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
