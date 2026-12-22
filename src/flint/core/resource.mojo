"""Engine & Gameplay Singleton Resource Trait (`flint.core.resource`).

Lives in `flint.core` so foundational subsystems (`core.cvars`, `audio.speech`, `ui.overlays`)
implement `Resource` without creating an upward import edge into `flint.ecs`.
"""


trait Resource(Movable, Deinitable):
    """Trait implemented by engine and gameplay singleton resources."""
    comptime RESOURCE_ID: UInt64
