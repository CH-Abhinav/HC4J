#!/usr/bin/env python3
"""Zero-dependency PEP 427 wheel builder for prebuilt ``hc4py`` platform wheels."""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import zipfile
from pathlib import Path

PLATFORM_TAGS: dict[str, tuple[str, str]] = {
    "windows-x86_64": ("win_amd64", "hc4j.dll"),
    "linux-x86_64": ("manylinux_2_17_x86_64", "libhc4j.so"),
    "linux-aarch64": ("manylinux_2_17_aarch64", "libhc4j.so"),
    "macos-aarch64": ("macosx_11_0_arm64", "libhc4j.dylib"),
    "macos-x86_64": ("macosx_10_15_x86_64", "libhc4j.dylib"),
}


def _load_pyproject(pyproject_path: Path) -> dict[str, object]:
    text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib

        data = tomllib.loads(text)
        project = data.get("project", {})
        if isinstance(project, dict):
            return project
    except ImportError:
        pass

    # Clean regex fallback for Python 3.10 without external tomli dependency.
    def _str_field(key: str, default: str) -> str:
        m = re.search(rf'^{re.escape(key)}\s*=\s*"([^"]+)"', text, re.MULTILINE)
        return m.group(1) if m else default

    return {
        "name": _str_field("name", "hc4py"),
        "version": _str_field("version", "0.1.0"),
        "description": _str_field(
            "description",
            "Zero-CUDA heterogeneous GPU tensor, Vulkan P2P collective, and exact convex scheduling SDK for Python",
        ),
        "requires-python": _str_field("requires-python", ">=3.10"),
        "keywords": ["gpu", "vulkan", "webgpu", "tensor", "llm", "collective", "hc4x"],
    }


def _record_digest(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={b64},{len(data)}"


def _write_zip_entry(
    zf: zipfile.ZipFile,
    arcname: str,
    data: bytes,
    records: list[str],
    executable: bool = False,
) -> None:
    mode = 0o755 if executable else 0o644
    info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = (0o100000 | mode) << 16
    zf.writestr(info, data)
    records.append(f"{arcname},{_record_digest(data)}")


def build_wheel(
    classifier: str,
    native_lib: Path,
    out_dir: Path,
    repo_root: Path | None = None,
) -> Path:
    if classifier not in PLATFORM_TAGS:
        raise ValueError(f"Unsupported classifier '{classifier}'. Expected one of: {sorted(PLATFORM_TAGS)}")
    if not native_lib.is_file():
        raise FileNotFoundError(f"Native shared library not found: {native_lib}")

    root = repo_root or Path(__file__).resolve().parent.parent
    py_root = root / "sdks" / "python"
    pkg_dir = py_root / "hc4py"
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"Python package directory not found: {pkg_dir}")

    meta = _load_pyproject(py_root / "pyproject.toml")
    name = str(meta.get("name", "hc4py"))
    version = str(meta.get("version", "0.1.0"))
    description = str(meta.get("description", ""))
    requires_python = str(meta.get("requires-python", ">=3.10"))
    keywords_raw = meta.get("keywords", [])
    keywords = ",".join(str(k) for k in keywords_raw) if isinstance(keywords_raw, list) else str(keywords_raw)

    platform_tag, canonical_lib_name = PLATFORM_TAGS[classifier]
    wheel_tag = f"py3-none-{platform_tag}"
    wheel_name = f"{name}-{version}-{wheel_tag}.whl"
    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = out_dir / wheel_name

    dist_info = f"{name}-{version}.dist-info"
    records: list[str] = []

    readme_path = py_root / "README.md"
    readme_body = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else f"# {name}\n\n{description}\n"
    license_path = root / "LICENSE"
    license_bytes = license_path.read_bytes() if license_path.is_file() else b"Apache-2.0\n"

    metadata_lines = [
        "Metadata-Version: 2.1",
        f"Name: {name}",
        f"Version: {version}",
        f"Summary: {description}",
        "Author: Abhinav Chinnala",
        "Author-email: chinnala.abhinav5@gmail.com",
        "License: Apache-2.0",
        f"Requires-Python: {requires_python}",
        f"Keywords: {keywords}",
        "Project-URL: Homepage, https://github.com/CH-Abhinav/HC4X",
        "Project-URL: Repository, https://github.com/CH-Abhinav/HC4X",
        "Project-URL: Issues, https://github.com/CH-Abhinav/HC4X/issues",
        "Project-URL: Changelog, https://github.com/CH-Abhinav/HC4X/blob/main/CHANGELOG.md",
        "Provides-Extra: numpy",
        'Requires-Dist: numpy>=1.24; extra == "numpy"',
        "Description-Content-Type: text/markdown",
        "",
        readme_body,
    ]
    metadata_bytes = "\n".join(metadata_lines).encode("utf-8")

    wheel_meta_bytes = (
        "Wheel-Version: 1.0\n"
        "Generator: hc4x-wheel-builder\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {wheel_tag}\n"
    ).encode("utf-8")

    with zipfile.ZipFile(wheel_path, "w") as zf:
        for src in sorted(pkg_dir.rglob("*")):
            if not src.is_file():
                continue
            if "__pycache__" in src.parts or src.suffix in (".pyc", ".pyo"):
                continue
            rel = src.relative_to(py_root).as_posix()
            _write_zip_entry(zf, rel, src.read_bytes(), records, executable=False)

        native_arc = f"{name}/_native/{classifier}/{canonical_lib_name}"
        _write_zip_entry(zf, native_arc, native_lib.read_bytes(), records, executable=True)

        _write_zip_entry(zf, f"{dist_info}/METADATA", metadata_bytes, records)
        _write_zip_entry(zf, f"{dist_info}/WHEEL", wheel_meta_bytes, records)
        _write_zip_entry(zf, f"{dist_info}/LICENSE", license_bytes, records)

        records.append(f"{dist_info}/RECORD,,")
        record_bytes = ("\n".join(records) + "\n").encode("utf-8")
        info = zipfile.ZipInfo(f"{dist_info}/RECORD", date_time=(2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = (0o100644) << 16
        zf.writestr(info, record_bytes)

    wheel_sha = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    (out_dir / f"{wheel_name}.sha256").write_text(f"{wheel_sha}  {wheel_name}\n", encoding="utf-8")
    return wheel_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build prebuilt platform-tagged PEP 427 wheel for hc4py")
    parser.add_argument("--classifier", required=True, choices=sorted(PLATFORM_TAGS.keys()))
    parser.add_argument("--native-lib", required=True, type=Path)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "sdks" / "python" / "dist",
    )
    args = parser.parse_args()

    wheel_path = build_wheel(args.classifier, args.native_lib, args.out_dir)
    size_mib = wheel_path.stat().st_size / (1024 * 1024)
    print(f"Built wheel: {wheel_path} ({wheel_path.stat().st_size} bytes / {size_mib:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
