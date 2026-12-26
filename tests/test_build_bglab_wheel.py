# SPDX-License-Identifier: Apache-2.0

import base64
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/build_bglab_wheel.py"
_DIST = "omlx-0.8.9.dist-info/"
_ASSETS = {
    "omlx/custom_kernels/attention.so": b"\x00native",
    "omlx/custom_kernels/attention.metallib": b"\xffmetal",
    "omlx/custom_kernels/support.dylib": b"\x00dylib",
    "omlx_web/static/app.js": b"console.log('upstream');",
    "omlx_web/__init__.py": b"",
    "omlx/calibration.json": b"{}",
}
_METADATA = (
    b"Metadata-Version: 2.4\r\nName: omlx\r\nVersion: 0.8.9\r\n\r\nVersion: 0.8.9\r\n"
)


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


@pytest.fixture
def release(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Wheel Test")
    _git(repo, "config", "user.email", "wheel@example.invalid")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "omlx").mkdir()
    (repo / "omlx/_version.py").write_text('__version__ = "0.8.9"\n')
    (repo / "omlx/changed.py").write_text("upstream = True\n")
    (repo / "omlx/deleted.py").write_text("upstream = True\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Upstream")
    _git(repo, "tag", "v0.8.9")

    wheel = tmp_path / "upstream.whl"
    with ZipFile(wheel, "w") as upstream:
        for path, data in _ASSETS.items():
            upstream.writestr(path, data)
        for path in (repo / "omlx").glob("*.py"):
            upstream.write(path, path.relative_to(repo).as_posix())
        upstream.writestr(_DIST + "METADATA", _METADATA)
        upstream.writestr(_DIST + "WHEEL", "Wheel-Version: 1.0\n")
        upstream.writestr(_DIST + "RECORD", "old-record")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()

    (repo / "omlx/changed.py").write_text("fork = True\n")
    (repo / "omlx/deleted.py").unlink()
    (repo / "omlx/nested").mkdir()
    (repo / "omlx/nested/added.py").write_text("fork = True\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "Fork")
    return repo, wheel, digest, _git(repo, "rev-parse", "HEAD")


def _build(release, *args, env=None, cwd=None):
    repo, wheel, digest, _ = release
    return subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--json",
            "--base-ref",
            "v0.8.9",
            "--base-wheel",
            str(wheel),
            "--base-sha256",
            digest,
            *args,
        ],
        cwd=cwd or repo,
        env=env,
        capture_output=True,
        text=True,
    )


def test_build_uses_git_snapshot_and_writes_reproducible_wheel(release):
    repo, _, _, commit = release
    (repo / "omlx/changed.py").write_text("later_commit = True\n")
    _git(repo, "commit", "-am", "Move HEAD")
    (repo / "omlx/changed.py").write_text("dirty = True\n")
    (repo / "omlx/_version.py").write_text('__version__ = "999.9.9"\n')
    (repo / "omlx/untracked.py").write_text("untracked = True\n")
    env = {**os.environ, "SOURCE_DATE_EPOCH": "1704067200"}
    results = []
    for tz in ("UTC0", "PST8"):
        proc = _build(
            release, "--commit", commit, "--output-dir", tz, env={**env, "TZ": tz}
        )
        assert proc.returncode == 0, proc.stderr
        results.append(json.loads(proc.stdout))

    result, repeat = results
    version = f"0.8.9+bglab.{commit[:8]}"
    filename = f"omlx-{version}-cp312-cp312-macosx_15_0_universal2.whl"
    wheel = repo / "UTC0" / filename
    assert result == {
        "path": str(wheel.resolve()),
        "version": version,
        "size": wheel.stat().st_size,
        "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
    }
    assert repeat == {**result, "path": str((repo / "PST8" / filename).resolve())}
    dist = f"omlx-{version}.dist-info/"
    expected = {
        **_ASSETS,
        "omlx/_version.py": b'__version__ = "0.8.9"\n',
        "omlx/changed.py": b"fork = True\n",
        "omlx/nested/added.py": b"fork = True\n",
        dist
        + "METADATA": _METADATA.replace(
            b"Version: 0.8.9", f"Version: {version}".encode(), 1
        ),
        dist + "WHEEL": b"Wheel-Version: 1.0\n",
    }
    record = dist + "RECORD"
    with ZipFile(wheel) as archive:
        assert archive.namelist() == sorted([*expected, record])
        assert {member.date_time for member in archive.infolist()} == {
            (2024, 1, 1, 0, 0, 0)
        }
        assert {path: archive.read(path) for path in expected} == expected
        rows = list(csv.reader(io.StringIO(archive.read(record).decode())))
        assert [row[0] for row in rows] == archive.namelist()
        assert dict((path, (digest, size)) for path, digest, size in rows) == {
            **{
                path: (
                    "sha256="
                    + base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                    .decode()
                    .rstrip("="),
                    str(len(data)),
                )
                for path, data in expected.items()
            },
            record: ("", ""),
        }


def test_rejects_cached_wheel_with_wrong_checksum(release):
    repo, wheel, digest, _ = release
    wheel.write_bytes(b"not the verified upstream wheel")
    proc = _build(release)
    assert proc.returncode == 1
    assert f"Base wheel SHA-256 mismatch: expected {digest}" in proc.stderr
    assert list((repo / "dist").glob("*.whl")) == []


def test_refuses_native_and_web_divergence(release):
    repo, _, _, _ = release
    paths = (
        "omlx/custom_kernels/attention.cpp",
        "apps/omlx-web/omlx_web/__init__.py",
        "apps/omlx-web/omlx_web/static/app.js",
    )
    for name in paths:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fork")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Change files not covered by the overlay")
    _git(repo, "config", "diff.relative", "true")
    proc = _build(
        release,
        cwd=repo / "omlx/nested",
        env={**os.environ, "GIT_LITERAL_PATHSPECS": "1"},
    )
    assert proc.returncode == 1
    assert proc.stderr == (
        "error: Full native/web wheel build required for changed paths:\n"
        + "".join(f"  {path!r}\n" for path in sorted(paths))
    )
    assert not (repo / "dist").exists()
