from __future__ import annotations

import importlib
import platform
import sys


REQUIRED_MODULES = ("torch", "ultralytics", "sam2")


def _check_module(module_name: str) -> str | None:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001
        return f"{module_name}: {exc!r}"
    version = getattr(module, "__version__", "unknown")
    return f"{module_name}: OK (version={version})"


def main() -> int:
    print("[check_env] Python executable:", sys.executable)
    print("[check_env] Python version:", sys.version.split()[0])
    print("[check_env] Platform:", platform.platform())

    failed: list[str] = []
    for module_name in REQUIRED_MODULES:
        result = _check_module(module_name)
        if result is None:
            failed.append(f"{module_name}: unknown error")
            continue
        print("[check_env]", result)
        if "OK" not in result:
            failed.append(result)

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
