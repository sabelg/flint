"""Shared MAX device discovery for optional engine acceleration."""

from max.gpu.host import DeviceContext


def try_create_max_context() -> Optional[DeviceContext[]]:
    """Attempt to initialize a persistent MAX GPU `DeviceContext` (returns `None` when no GPU is present)."""
    try:
        return DeviceContext()
    except:
        return None
