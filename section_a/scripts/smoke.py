import asyncio
import sys
from collections.abc import Awaitable, Callable


def run_smoke(check: Callable[[], Awaitable[None]]) -> None:
    try:
        asyncio.run(check())
    except Exception:  # noqa: BLE001 - Keep provider payloads out of console errors.
        print("Smoke check failed. Check configuration and case traces.", file=sys.stderr)
        raise SystemExit(1) from None
