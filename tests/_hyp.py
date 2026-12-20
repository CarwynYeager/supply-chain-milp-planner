import os

from hypothesis import settings


def ex(n: int) -> int:
    prof = os.environ.get("HYPOTHESIS_PROFILE") or getattr(settings, "_current_profile", "default")
    if prof == "dev":
        return min(4, max(2, n // 5))
    return n
