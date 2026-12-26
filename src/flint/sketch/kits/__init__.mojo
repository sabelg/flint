"""Opt-in Heavy Domain Kits for Sub-Second Hot-Reloadable Guest Sketches (`flint.sketch.kits`).

Heavy procedural, physics, rendering, and ecology imports are intentionally kept out of
`flint.sketch.guest` so lightweight `.so` sketches compile in sub-second time. Import only
the specific kit your sketch needs:
- `flint.sketch.kits.procedural` (`add_sdf`, `add_terrain_field`, `add_wfc_settlement`, `add_wfc_settlement_on_terrain`, `add_world_recipe`)
- `flint.sketch.kits.physics` (`add_cloth`, `update_cloth`, `add_rope`, `update_rope`, `add_xpbd_cloth`, `update_xpbd_cloth`, `add_xpbd_rope`, `update_xpbd_rope`)
- `flint.sketch.kits.render` (`add_image_effect`, `set_stylized_lookdev`, `add_gaussian_splats`)
- `flint.sketch.kits.ecology` (`set_foliage_field`, `update_foliage_tramples`, `clear_foliage_field`, `bind_foliage_to_terrain_field`, `scatter_biome`)
"""
