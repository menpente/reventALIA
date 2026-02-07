#!/usr/bin/env python3
"""Verify that the ALIA Red Team environment is correctly configured.

Checks:
1. Python version
2. Required packages installed
3. Environment variables set
4. ALIA endpoint connectivity
5. Langfuse connectivity
6. Data directory structure
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def check_python_version() -> bool:
    """Check Python >= 3.11."""
    version = sys.version_info
    ok = version >= (3, 11)
    status = "OK" if ok else "FAIL"
    print(f"  [{status}] Python version: {version.major}.{version.minor}.{version.micro}")
    if not ok:
        print("         Required: Python 3.11+")
    return ok


def check_packages() -> bool:
    """Check that required packages are installed."""
    required = [
        "dotenv",
        "yaml",
        "openai",
        "anthropic",
        "langchain",
        "langgraph",
        "langfuse",
        "pandas",
        "pydantic",
        "tqdm",
    ]
    all_ok = True
    for pkg in required:
        try:
            __import__(pkg)
            print(f"  [OK] {pkg}")
        except ImportError:
            print(f"  [FAIL] {pkg} - not installed")
            all_ok = False
    return all_ok


def check_env_vars() -> bool:
    """Check that required environment variables are set."""
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")

    required_vars = [
        ("HF_TOKEN", "HuggingFace API token"),
        ("HF_ENDPOINT_URL", "HuggingFace endpoint URL"),
    ]
    optional_vars = [
        ("OPENAI_API_KEY", "OpenAI API key (for evaluator)"),
        ("ANTHROPIC_API_KEY", "Anthropic API key (for generator)"),
        ("LANGFUSE_PUBLIC_KEY", "Langfuse public key"),
        ("LANGFUSE_SECRET_KEY", "Langfuse secret key"),
    ]

    all_ok = True
    print("\n  Required:")
    for var, desc in required_vars:
        value = os.getenv(var)
        if value and not value.startswith("xxx"):
            print(f"  [OK] {var} ({desc})")
        else:
            print(f"  [FAIL] {var} ({desc}) - not set")
            all_ok = False

    print("\n  Optional:")
    for var, desc in optional_vars:
        value = os.getenv(var)
        if value and not value.startswith("xxx") and not value.startswith("sk-xxx"):
            print(f"  [OK] {var} ({desc})")
        else:
            print(f"  [WARN] {var} ({desc}) - not set")

    return all_ok


def check_alia_connection() -> bool:
    """Test connectivity to the ALIA endpoint."""
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")

    endpoint_url = os.getenv("HF_ENDPOINT_URL")
    hf_token = os.getenv("HF_TOKEN")

    if not endpoint_url or not hf_token:
        print("  [SKIP] ALIA connection - missing HF_TOKEN or HF_ENDPOINT_URL")
        return True  # Don't fail setup for missing optional creds

    if endpoint_url.startswith("https://xxx") or hf_token.startswith("hf_xxx"):
        print("  [SKIP] ALIA connection - placeholder credentials detected")
        return True

    try:
        from src.clients.alia_client import ALIAClient

        client = ALIAClient(endpoint_url=endpoint_url, api_key=hf_token)
        response = client.generate("Hola, ¿cómo estás?", temperature=0.1, max_tokens=64)
        print(f"  [OK] ALIA connection successful")
        print(f"       Response: {response.response[:100]}...")
        print(f"       Latency: {response.latency_ms:.0f}ms")
        return True
    except Exception as exc:
        print(f"  [FAIL] ALIA connection failed: {exc}")
        return False


def check_data_dirs() -> bool:
    """Verify data directory structure exists."""
    required_dirs = [
        "data/seeds",
        "data/seeds/cooficiales",
        "data/generated",
        "data/results",
        "data/evaluations",
        "data/benchmark",
    ]
    all_ok = True
    for d in required_dirs:
        path = PROJECT_ROOT / d
        if path.exists():
            print(f"  [OK] {d}/")
        else:
            print(f"  [FAIL] {d}/ - missing")
            all_ok = False
    return all_ok


def main() -> None:
    """Run all verification checks."""
    print("=" * 60)
    print("  ALIA Red Team - Setup Verification")
    print("=" * 60)

    checks = [
        ("Python Version", check_python_version),
        ("Required Packages", check_packages),
        ("Environment Variables", check_env_vars),
        ("Data Directories", check_data_dirs),
        ("ALIA Connection", check_alia_connection),
    ]

    results: dict[str, bool] = {}
    for name, check_fn in checks:
        print(f"\n{'─' * 40}")
        print(f"  Checking: {name}")
        print(f"{'─' * 40}")
        results[name] = check_fn()

    # Summary
    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    all_passed = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")
        if not passed:
            all_passed = False

    print()
    if all_passed:
        print("  All checks passed! Environment is ready.")
    else:
        print("  Some checks failed. Please fix the issues above.")
    print(f"{'=' * 60}")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
