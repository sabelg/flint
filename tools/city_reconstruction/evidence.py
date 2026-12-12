"""Ground metric sites, street context and local or public references in one district frame."""

import collections
import hashlib
from functools import lru_cache
from io import BytesIO
import json
import math
import re
import subprocess
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from .building import area, inside, number, validate_rings


def retrieve(url):
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise ValueError("expected HTTP(S) evidence URL")
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "FlintCityReconstruction/1.0 (https://github.com/sabelg/flint)"
        },
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        data = response.read(24 * 1024 * 1024 + 1)
    if len(data) > 24 * 1024 * 1024:
        raise ValueError("reference exceeds 24 MiB")
    return data


def osm_address(query, span):
    endpoint = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": query, "format": "jsonv2", "limit": 1}
    )
    hits = json.loads(retrieve(endpoint))
    if not hits:
        raise ValueError("could not resolve this address")
    lat, lon = float(hits[0]["lat"]), float(hits[0]["lon"])
    dlat = span / (2 * 111320)
    dlon = dlat / max(0.001, math.cos(math.radians(lat)))
    result = osm_bbox([lon - dlon, lat - dlat, lon + dlon, lat + dlat])
    result["geocoding"] = {
        "query": query,
        "match": hits[0]["display_name"],
        "source": endpoint,
    }
    return result


def osm_bbox(bbox):
    west, south, east, north = bbox
    if not -180 <= west < east <= 180 or not -90 <= south < north <= 90:
        raise ValueError("invalid W,S,E,N bounds")
    url = "https://api.openstreetmap.org/api/0.6/map?bbox=" + ",".join(map(str, bbox))
    root = ET.fromstring(retrieve(url))
    points = {
        n.get("id"): [float(n.get("lon")), float(n.get("lat"))]
        for n in root.findall("node")
    }
    features = []

    def add(uid, p, kind, coords):
        features.append(
            {
                "type": "Feature",
                "id": uid,
                "properties": p,
                "geometry": {"type": kind, "coordinates": coords},
            }
        )

    ways = {w.get("id"): w for w in root.findall("way")}

    def tags(e):
        return {t.get("k"): t.get("v") for t in e.findall("tag")}

    def refs(w):
        return [n.get("ref") for n in w.findall("nd")]

    def loops(chains):
        result = []
        while chains:
            ring = chains.pop()
            while ring[0] != ring[-1]:
                found = False
                for i, c in enumerate(chains):
                    if ring[-1] in (c[0], c[-1]):
                        if c[-1] == ring[-1]:
                            c = c[::-1]
                        ring += c[1:]
                        chains.pop(i)
                        found = True
                        break
                if not found:
                    raise ValueError(
                        "incomplete OSM building relation at bounding-box edge"
                    )
            result.append([points[k] for k in ring])
        return result

    members = set()
    for rel in root.findall("relation"):
        t = tags(rel)
        if not t.get("building") or t.get("type") != "multipolygon":
            continue
        boundaries = collections.defaultdict(list)
        for m in rel.findall("member"):
            if m.get("type") != "way":
                continue
            wid = m.get("ref")
            if wid not in ways:
                raise ValueError(
                    "OSM relation incomplete. Enlarge the supplied bounds."
                )
            members.add(wid)
            boundaries[m.get("role") or "outer"].append(refs(ways[wid]))
        outer = loops(boundaries["outer"])
        holes = loops(boundaries["inner"])
        add(
            "relation-" + rel.get("id"),
            t,
            "MultiPolygon",
            [[o, *[h for h in holes if inside(h[0], o)]] for o in outer],
        )
    for wid, w in ways.items():
        coords = [points[k] for k in refs(w)]
        t = tags(w)
        if (
            t.get("building")
            and wid not in members
            and len(coords) > 3
            and coords[0] == coords[-1]
        ):
            add("way-" + wid, t, "Polygon", [coords])
        elif t.get("highway") and len(coords) > 1:
            add("road-" + wid, t, "LineString", coords)
    for n in root.findall("node"):
        t = tags(n)
        if t.get("highway") == "street_lamp" or t.get("amenity") == "bench":
            add("fixture-" + n.get("id"), t, "Point", points[n.get("id")])
    return {
        "type": "FeatureCollection",
        "source": url,
        "attribution": "© OpenStreetMap contributors, ODbL",
        "features": features,
    }


def ground(data, mode, compiler, tmp):
    if data.get("type") != "FeatureCollection":
        raise ValueError("expected a GeoJSON FeatureCollection")
    features = []
    points = []
    seen = set()

    def point(raw):
        x, y = raw[:2]
        if mode == "wgs84":
            number(x, -180, 180, "longitude")
            number(y, -90, 90, "latitude")
        else:
            number(x, -1e7, 1e7, "east")
            number(y, -1e7, 1e7, "south")
        points.append([x, y])
        return len(points) - 1

    for i, f in enumerate(data["features"]):
        g = f.get("geometry") or {}
        kind = g.get("type")
        co = g.get("coordinates")
        p = f.get("properties") or {}
        id0 = str(f.get("id", p.get("id", f"building-{i}")))
        if kind not in ("Polygon", "MultiPolygon", "LineString", "Point"):
            continue
        polygons = co if kind == "MultiPolygon" else [co]
        for j, coords in enumerate(polygons):
            uid = id0 if len(polygons) == 1 else f"{id0}-{j + 1}"
            if uid in seen:
                raise ValueError("duplicate feature ID " + uid)
            seen.add(uid)
            if kind in ("Polygon", "MultiPolygon"):
                if (
                    p.get("building") == "no"
                    or any(k in p for k in ("landuse", "natural", "leisure"))
                    and "building" not in p
                ):
                    continue
                if not coords:
                    raise ValueError("empty footprint " + uid)
                loc = [[point(v) for v in ring] for ring in coords]
                typ = "building"
            elif kind == "LineString":
                if "highway" not in p and p.get("kind") != "road":
                    continue
                loc = [point(v) for v in coords]
                typ = "road"
            else:
                if (
                    p.get("highway") != "street_lamp"
                    and p.get("amenity") != "bench"
                    and p.get("kind") not in ("bench", "street_lamp")
                ):
                    continue
                loc = point(coords)
                typ = "fixture"
            features.append((uid, p, loc, typ))
    if not points:
        raise ValueError("no features found")
    origin = points[0] if mode == "wgs84" else [0, 0]
    geographic = points if mode == "wgs84" else None
    if mode == "wgs84":
        source = tmp / "coordinates.json"
        source.write_text(json.dumps({"origin": origin, "points": points}))
        points = json.loads(subprocess.check_output([compiler, "project", source]))
    buildings = []
    context = []
    for uid, p, loc, typ in features:
        if typ != "building":
            context.append(
                {
                    "id": uid,
                    "kind": typ,
                    "points": [points[k] for k in loc]
                    if typ == "road"
                    else [points[loc]],
                    "tags": p,
                }
            )
            continue
        rings = []
        for indices in loc:
            ring = []
            for k in indices:
                if not ring or points[k] != ring[-1]:
                    ring.append(points[k])
            if len(ring) > 1 and ring[-1] == ring[0]:
                ring.pop()
            if len(ring) < 3 or abs(area(ring)) < 0.15:
                raise ValueError("degenerate footprint " + uid)
            if (area(ring) > 0) == (not rings):
                ring.reverse()
            rings.append(ring)
        validate_rings(rings)
        ht = p.get("measuredHeight", p.get("height"))
        lv = p.get("building:levels", p.get("levels", p.get("storeysAboveGround")))
        if ht is not None:
            match = re.fullmatch(r"\s*([\d.]+)\s*(m|ft)?\s*", str(ht))
            if not match:
                raise ValueError(f"unknown height units for {uid}: {ht}")
            height = float(match[1]) * (0.3048 if match[2] == "ft" else 1)
        else:
            height = 3.5 * float(lv or 3)
        levels = int(lv) if lv is not None else max(1, round(height / 3.5))
        number(levels, 1, 300, "levels")
        number(height, 2.25, 1500, "height")
        if lv is not None and float(lv) != levels:
            raise ValueError("nonintegral storeys " + uid)
        buildings.append(
            {
                "id": uid,
                "name": str(p.get("name", uid)),
                "usage": p.get("usage", p.get("building", "urban")),
                "rings": rings,
                "height": height,
                "levels": levels,
                "tags": p,
                "provenance": {
                    "height": "tag" if ht is not None else "estimated",
                    "levels": "tag" if lv is not None else "estimated",
                    "source": data.get("source", "input GeoJSON"),
                },
            }
        )
        if geographic is not None:
            longs, lats = zip(*(geographic[k] for k in loc[0]))
            buildings[-1]["geographic_bounds"] = [
                min(longs),
                min(lats),
                max(longs),
                max(lats),
            ]
    if not buildings:
        raise ValueError("no building footprints")
    return buildings, context, origin


@lru_cache(maxsize=128)
def tile_bytes(url):
    return retrieve(url)


def aerial_reference(service, spec, folder):
    from PIL import Image

    service = service.rstrip("/")
    metadata = json.loads(tile_bytes(service + "?f=json"))
    info = metadata.get("tileInfo", {})
    if (
        info.get("spatialReference", {}).get(
            "latestWkid", info.get("spatialReference", {}).get("wkid")
        )
        not in (3857, 102100, 102113)
        or info.get("cols") != 256
        or info.get("rows") != 256
    ):
        raise ValueError("expected a Web Mercator 256-pixel aerial tile service")
    west, south, east, north = spec["geographic_bounds"]

    def merc(lon, lat):
        return (
            lon / 360 + 0.5,
            0.5 - math.asinh(math.tan(math.radians(lat))) / (2 * math.pi),
        )

    x0, y0 = merc(west, north)
    x1, y1 = merc(east, south)
    levels = [
        v for v in info["lods"] if max(x1 - x0, y1 - y0) * 256 * (2 ** v["level"]) < 750
    ]
    if not levels:
        raise ValueError("aerial tile service lacks a suitable zoom level")
    level = max(v["level"] for v in levels)
    pixels = 256 * 2**level
    cx, cy = (x0 + x1) * pixels / 2, (y0 + y1) * pixels / 2
    size = max(32, round(max(x1 - x0, y1 - y0) * pixels * 1.2))
    x, y = round(cx - size / 2), round(cy - size / 2)
    img = Image.new("RGB", (size, size))
    urls = []
    for row in range(y // 256, (y + size - 1) // 256 + 1):
        for col in range(x // 256, (x + size - 1) // 256 + 1):
            url = f"{service}/tile/{level}/{row}/{col}"
            with Image.open(BytesIO(tile_bytes(url))) as tile:
                img.paste(tile, (col * 256 - x, row * 256 - y))
            urls.append(url)
    dest = folder / "aerial.png"
    img.save(dest)
    xs, zs = zip(*spec["rings"][0])
    tx, tz = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2
    return {
        "kind": "aerial",
        "file": str(dest),
        "source": service,
        "tiles": urls,
        "attribution": metadata.get("copyrightText", ""),
        "registration": "approximate local orthographic",
        "camera": {
            "eye": [tx, spec["height"] + 100, tz],
            "target": [tx, 0, tz],
            "fov": 45,
            "ortho_height": size
            * 40075016.686
            * math.cos(math.radians((north + south) / 2))
            / pixels,
        },
    }


def references(spec, items, base, folder, online, aerial_service=None):
    result = []
    if not isinstance(items, list):
        raise ValueError("expected evidence records keyed by feature ID")
    items = list(items)
    if aerial_service and "geographic_bounds" in spec:
        items.append(aerial_reference(aerial_service, spec, folder))
    qid = spec["tags"].get("wikidata", "")
    if online and re.fullmatch(r"Q\d+", qid):
        url = f"https://www.wikidata.org/wiki/Special:EntityData/{qid}.json"
        entity = json.loads(retrieve(url))["entities"][qid]
        items.append(
            {
                "kind": "fact",
                "source": url,
                "text": entity.get("descriptions", {}).get("en", {}).get("value", qid),
            }
        )
        photos = entity.get("claims", {}).get("P18", [])
        if photos:
            name = photos[0]["mainsnak"].get("datavalue", {}).get("value")
            if name:
                items.append(
                    {
                        "kind": "photo",
                        "source": "https://commons.wikimedia.org/wiki/Special:FilePath/"
                        + urllib.parse.quote(name)
                        + "?width=900",
                    }
                )
    for i, e in enumerate(items):
        e = dict(e)
        if e.get("kind") not in ("street", "aerial", "fact", "map", "photo"):
            raise ValueError("invalid evidence kind")
        if (
            e.get("file")
            or online
            and e.get("source", "").startswith(("http://", "https://"))
            and e["kind"] != "fact"
        ):
            raw = (
                (base / e["file"]).read_bytes()
                if e.get("file")
                else retrieve(e["source"])
            )
            from PIL import Image
            from io import BytesIO

            name = f"reference-{i}.png"
            with Image.open(BytesIO(raw)) as img:
                img.thumbnail((1600, 1600))
                img.convert("RGB").save(folder / name)
            e.update(file=name, sha256=hashlib.sha256(raw).hexdigest())
        if "camera" in e:
            cam = e["camera"]
            for k in ("eye", "target"):
                if len(cam[k]) != 3 or not all(math.isfinite(n) for n in cam[k]):
                    raise ValueError("invalid reference pose")
            number(cam["fov"], 5, 150, "vertical FOV")
        result.append(e)
    return result
