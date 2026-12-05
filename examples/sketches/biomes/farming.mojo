"""Wheat content from Biomes' data-snapshot-2026-05-16 Bikkie tray.

The 2026-05-16 seed record specifies growth, drops and required soil.
At ill-inc/biomes-game revision 669da235, plant_ticker_spec.ts splits a
basic plant's growth into two equal phases and growth.ts in shared/asset_defs
encodes the visual growth byte. A new plant starts fully watered. Only count
sunlit, watered growth time. Fertilizer, crossbreeding and buffs are separate
systems. Original content license is in art/LICENSE-Biomes.txt.
"""

comptime SWITCH_GRASS = 16777220
comptime TILLED_SOIL = 77
comptime WHEAT_BUSH = 16777234
comptime WHEAT_SEED_ITEM = UInt64(1534621126189364)
comptime WHEAT_ITEM = UInt64(4647276549161506)
comptime WHEAT_GROW_MS = 7_200_000
comptime WHEAT_PHASE_MS = WHEAT_GROW_MS // 2
comptime WHEAT_WATER_INTERVAL_MS = 86_400_000
comptime WHEAT_DEATH_MS = 432_000_000


def wheat_growth_byte(grown_ms: Int) -> Int:
    """Original 1..4 visual growth value, including the final preharvest stage."""
    var elapsed = min(max(0, grown_ms), WHEAT_GROW_MS)
    var percent_ceiling = (100 * elapsed + WHEAT_GROW_MS - 1) // WHEAT_GROW_MS
    return 1 + percent_ceiling // 33


def wheat_harvest(grown_ms: Int, seed_roll: Float32) -> Tuple[Int, Int]:
    """Wheat and seeds for a living crop, with a uniform [0,1) non-crossbreed roll."""
    if grown_ms < WHEAT_GROW_MS:
        return (0, 1)
    return (1, Int(seed_roll <= Float32(.20)))
