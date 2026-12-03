# Copyright 2026 Abhinav Chinnala (chinnala.abhinav5@gmail.com)
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import hashlib
import os
import platform
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_hc4py_wheel  # noqa: E402
from hc4py._ffi.loader import loaded_library_path  # noqa: E402


def _current_classifier_and_tag() -> tuple[str, str]:
    sys_name = platform.system().lower()
    mach = platform.machine().lower()
    os_tag = "windows" if sys_name == "windows" else ("macos" if sys_name == "darwin" else "linux")
    arch = "aarch64" if mach in ("aarch64", "arm64") else "x86_64"
    cls = f"{os_tag}-{arch}"
    plat_tag, _ = build_hc4py_wheel.PLATFORM_TAGS[cls]
    return cls, plat_tag


class WheelPackagingTest(unittest.TestCase):
    def test_wheel_record_metadata_and_isolated_gpu_execution(self) -> None:
        classifier, plat_tag = _current_classifier_and_tag()
        native_lib = loaded_library_path()
        self.assertTrue(native_lib.is_file())

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "dist"
            unpack_dir = tmp_path / "unpacked"
            unpack_dir.mkdir(parents=True, exist_ok=True)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "build_hc4py_wheel.py"),
                    "--classifier",
                    classifier,
                    "--native-lib",
                    str(native_lib),
                    "--out-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Built wheel:", proc.stdout)

            wheels = list(out_dir.glob(f"hc4py-*-py3-none-{plat_tag}.whl"))
            self.assertEqual(len(wheels), 1)
            wheel_path = wheels[0]
            self.assertTrue((out_dir / f"{wheel_path.name}.sha256").is_file())

            with zipfile.ZipFile(wheel_path, "r") as zf:
                names = zf.namelist()
                dist_infos = [n.split("/")[0] for n in names if n.endswith("/WHEEL")]
                self.assertEqual(len(dist_infos), 1)
                dist_info = dist_infos[0]

                wheel_meta = zf.read(f"{dist_info}/WHEEL").decode("utf-8")
                self.assertIn("Root-Is-Purelib: false", wheel_meta)
                self.assertIn(f"Tag: py3-none-{plat_tag}", wheel_meta)

                record_lines = [
                    line for line in zf.read(f"{dist_info}/RECORD").decode("utf-8").splitlines() if line
                ]
                self.assertEqual(record_lines[-1], f"{dist_info}/RECORD,,")
                for entry in record_lines[:-1]:
                    arcname, digest_str, size_str = entry.split(",")
                    raw = zf.read(arcname)
                    self.assertEqual(len(raw), int(size_str), f"size mismatch for {arcname}")
                    expected_b64 = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
                    self.assertEqual(digest_str, f"sha256={expected_b64}", f"hash mismatch for {arcname}")

                zf.extractall(unpack_dir)

            env = {k: v for k, v in os.environ.items() if k not in ("HC4X_NATIVE_PATH", "HC4J_NATIVE_PATH")}
            env["PYTHONPATH"] = str(unpack_dir)

            isolated_code = (
                "from pathlib import Path; "
                "import sys; "
                "import hc4py; "
                "from hc4py._ffi.loader import loaded_library_path; "
                "p = loaded_library_path(); "
                "root = Path('.').resolve(); "
                "assert root in p.parents, f'Loaded outside unpacked wheel: {p}'; "
                "assert '_native' in p.parts, f'Expected _native dir in {p}'; "
                "info = hc4py.adapter_info(); "
                "assert info.name, 'empty adapter name'; "
                "a = hc4py.Tensor.from_list([1.0, 2.0, 3.0, 4.0], (2, 2)); "
                "b = hc4py.Tensor.from_list([10.0, 20.0, 30.0, 40.0], (2, 2)); "
                "c = (a + b).to_list(); "
                "a.close(); b.close(); "
                "assert c == [[11.0, 22.0], [33.0, 44.0]], c; "
                "print('ISOLATED_WHEEL_OK', p, info.name)"
            )
            isolated_run = subprocess.run(
                [sys.executable, "-c", isolated_code],
                cwd=str(unpack_dir),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("ISOLATED_WHEEL_OK", isolated_run.stdout)


if __name__ == "__main__":
    unittest.main()
