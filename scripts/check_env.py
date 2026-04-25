from __future__ import annotations

import importlib
import platform
import sys
from typing import Any


REQUIRED_MODULES = ("torch", "ultralytics", "sam2")
MIN_TORCH_VERSION = (2, 3, 1)


def _parse_version_tuple(version: str) -> tuple[int, int, int] | None:
    parts = version.split(".")
    if len(parts) < 3:
        return None
    try:
        major = int(parts[0])
        minor = int(parts[1])
        patch = int("".join(ch for ch in parts[2] if ch.isdigit()))
    except ValueError:
        return None
    return major, minor, patch


def _check_torch_cuda(torch_module: Any) -> list[str]:
    failures: list[str] = []
    version = str(getattr(torch_module, "__version__", "unknown"))
    parsed = _parse_version_tuple(version)
    if parsed is None:
        failures.append(f"torch: unable to parse version ({version})")
    elif parsed < MIN_TORCH_VERSION:
        failures.append(f"torch: version must be >= {'.'.join(str(x) for x in MIN_TORCH_VERSION)} (current={version})")

    if not bool(torch_module.cuda.is_available()):
        failures.append("torch: cuda is unavailable, SAM2 large requires GPU")
    return failures


def _check_sam2_extensions() -> str | None:
    try:
        importlib.import_module("sam2._C")
    except Exception as exc:  # noqa: BLE001
        return f"sam2._C: import failed ({exc!r}), run `python setup.py build_ext --inplace` in sam2 source"
    return "sam2._C: OK (native extension loaded)"


def main() -> int:
    print("[check_env] Python executable:", sys.executable)
    print("[check_env] Python version:", sys.version.split()[0])
    print("[check_env] Platform:", platform.platform())

    failed: list[str] = []
    imported: dict[str, Any] = {}
    for module_name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001
            result = f"{module_name}: {exc!r}"
            print("[check_env]", result)
            failed.append(result)
            continue
        imported[module_name] = module
        version = getattr(module, "__version__", "unknown")
        result = f"{module_name}: OK (version={version})"
        if result is None:
            failed.append(f"{module_name}: unknown error")
            continue
        print("[check_env]", result)
        if "OK" not in result:
            failed.append(result)

    torch_module = imported.get("torch")
    if torch_module is not None:
        for item in _check_torch_cuda(torch_module):
            print("[check_env]", item)
            failed.append(item)

    ext_result = _check_sam2_extensions()
    if ext_result is not None:
        if "OK" in ext_result:
            print("[check_env]", ext_result)
        else:
            print("[check_env]", ext_result)
            failed.append(ext_result)

    if failed:
        print("\n[check_env] FAILED: missing or broken dependencies detected:")
        for item in failed:
            print(f"  - {item}")
        print("[check_env] Please install/fix dependencies before startup.")
        return 1

    print("\n[check_env] PASS: all required dependencies are importable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
