# Surface photography

The sky panorama and linear lighting probe are two exposures of [Belfast Sunset (Pure Sky)](https://polyhaven.com/a/belfast_sunset_puresky). Their azimuth is aligned to the evening light in the port. The visible panorama uses the upper hemisphere. The lighting probe includes a lower hemisphere colored by the salt flats.

The plaster, stonework, tiles and joinery combine [Plastered Wall 02](https://polyhaven.com/a/plastered_wall_02), [White Sandstone Bricks 03](https://polyhaven.com/a/white_sandstone_bricks_03), [Ceramic Roof 01](https://polyhaven.com/a/ceramic_roof_01) and [Weathered Planks](https://polyhaven.com/a/weathered_planks). The arched windows, shutters, voussoirs, cornices and glazed recesses are authored into the facade atlas. Its matching normal map combines these shapes with the original tangent-space scans.

The evaporite polygons combine an authored periodic salt-ridge field with the smaller fissures in [Mud Cracked Dry 03](https://polyhaven.com/a/mud_cracked_dry_03). Poly Haven distributes the source photography and surface maps under [CC0](https://polyhaven.com/license).

The finished images ship in the source archive. To reproduce them, run `python3 surfaces.py` with NumPy, Pillow and curl installed. The script checks each downloaded source file against its pinned checksum and caches it locally. Use `--cache DIR` to choose that directory.

The market and bridge use [Cobblestone Floor 08](https://polyhaven.com/a/cobblestone_floor_08); the wharves use [Weathered Planks](https://polyhaven.com/a/weathered_planks). The courtyard foliage uses the two broadleaf views from Flint’s Three Rivers bake of [Jacaranda Tree](https://polyhaven.com/a/jacaranda_tree). These source assets are CC0.

The distant topography adapts actual Badwater Basin elevation samples for the fictional port. The included mesh can be regenerated with `escarpment.py`. [Mapzen terrain tiles and source credits](https://github.com/tilezen/joerd/blob/master/docs/attribution.md). [Harbor resident credits](people/CREDITS.md).
