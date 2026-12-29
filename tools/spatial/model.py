"""Persistent spatial entity model for Flint Spatial.

A project is a tree of physical entities (terrain, plants, roads, buildings,
later walls and furniture). Each entity has an immutable UUID, a stable
human-readable code, versions with representations, and observations that tie
it to source photographs. Reconstructed facts are never overwritten by the
user: corrections and design changes are stored as separate layers.

Storage is one SQLite file per project. Nothing here is specific to farms.
"""

import json
import sqlite3
import time
import uuid
from pathlib import Path

MATURITY = (
    "detected_candidate",
    "spatially_registered",
    "instance_segmented",
    "preliminary_geometry",
    "independently_reconstructed",
    "visually_refined",
    "manually_reviewed",
    "measurement_validated",
)

# The five scene states. Only "reconstructed" is written by pipelines.
LAYERS = ("captured", "reconstructed", "corrected", "proposed", "ai_alternative")

# Category -> code prefix. Lemon trees carry their row in the code.
PREFIX = {
    "terrain": "TERRAIN",
    "lemon_tree": "LEMON",
    "tree": "TREE",
    "shrub": "SHRUB",
    "ground_vegetation": "VEG",
    "rock": "ROCK",
    "road": "ROAD",
    "path": "PATH",
    "fence": "FENCE",
    "fence_post": "POST",
    "building": "BUILDING",
    "wall": "WALL",
    "irrigation": "IRRIG",
    "drainage": "DRAIN",
    "plant": "PLANT",
    "pole": "POLE",
    "vehicle": "VEHICLE",
    "group": "GROUP",
    "object": "OBJECT",
}

# Fields a user may correct without touching the reconstruction record.
CORRECTABLE = {"name", "category", "row", "row_index", "notes", "review"}

EDIT_OPS = {"hide", "show", "move", "rotate", "scale", "remove", "restore", "duplicate", "replace", "add"}

SCHEMA = """
create table if not exists project(key text primary key, value text);
create table if not exists session(
  id text primary key, device text, captured text, source text, manifest text, notes text);
create table if not exists photo(
  id text primary key, session text, file text, sha256 text, width int, height int,
  meta text, pose text);
create table if not exists entity(
  uuid text primary key, code text unique, name text, category text, parent text,
  position text, geo text, orientation text, bounds text, attrs text,
  detection_confidence real, reconstruction_confidence real,
  maturity text, needs_capture int default 0, measurement_validity text,
  capture_date text, version int default 1, created real);
create table if not exists observation(
  entity text, photo text, x real, y real, radius real, distance real, score real,
  mask text, source text default 'projection', version int default 1,
  primary key(entity, photo));
create table if not exists representation(
  entity text, version int, kind text, path text, meta text, created real,
  primary key(entity, version, kind));
create table if not exists correction(
  entity text, field text, value text, at real, primary key(entity, field));
create table if not exists proposal(
  name text primary key, layer text, ops text, updated real);
create table if not exists counter(prefix text primary key, n int);
"""


def _j(value):
    return json.dumps(value, separators=(",", ":")) if value is not None else None


class Scene:
    def __init__(self, path):
        self.path = Path(path)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.commit()
        self.db.close()

    # Project ---------------------------------------------------------------
    def set(self, key, value):
        self.db.execute("insert or replace into project values(?,?)", (key, _j(value)))
        self.db.commit()

    def get(self, key, default=None):
        row = self.db.execute("select value from project where key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    # Captures --------------------------------------------------------------
    def add_session(self, session, device, captured, source, manifest, notes=""):
        self.db.execute(
            "insert or replace into session values(?,?,?,?,?,?)",
            (session, device, captured, source, manifest, notes),
        )
        self.db.commit()

    def add_photo(self, session, file, sha256, width, height, meta=None, pose=None):
        photo = f"{session}/{file}"
        self.db.execute(
            "insert into photo values(?,?,?,?,?,?,?,?) on conflict(id) do update set "
            "sha256=excluded.sha256, width=excluded.width, height=excluded.height, "
            "meta=excluded.meta, pose=coalesce(excluded.pose, photo.pose)",
            (photo, session, file, sha256, width, height, _j(meta), _j(pose)),
        )
        return photo

    def photos(self):
        out = []
        for row in self.db.execute("select * from photo order by id"):
            item = dict(row)
            item["meta"] = json.loads(item["meta"] or "null")
            item["pose"] = json.loads(item["pose"] or "null")
            out.append(item)
        return out

    # Entities --------------------------------------------------------------
    def mint(self, category, row=None):
        """Next free code for a category. Codes are never reused or renumbered."""
        prefix = PREFIX.get(category, "OBJECT")
        if category == "lemon_tree":
            prefix = f"LEMON-R{row:02d}-T" if row is not None else "LEMON-RXX-T"
        n = self.db.execute("select n from counter where prefix=?", (prefix,)).fetchone()
        n = (n[0] if n else 0) + 1
        self.db.execute("insert or replace into counter values(?,?)", (prefix, n))
        return f"{prefix}{n:03d}" if prefix.endswith("-T") else f"{prefix}-{n:03d}"

    def add_entity(self, category, position, *, parent=None, name=None, code=None, row=None, **fields):
        ident = str(uuid.uuid4())
        code = code or self.mint(category, row)
        attrs = dict(fields.pop("attrs", {}) or {})
        if row is not None:
            attrs.setdefault("row", row)
        maturity = fields.pop("maturity", "detected_candidate")
        if maturity not in MATURITY:
            raise ValueError(f"Unknown maturity {maturity}")
        self.db.execute(
            "insert into entity(uuid,code,name,category,parent,position,geo,orientation,bounds,"
            "attrs,detection_confidence,reconstruction_confidence,maturity,needs_capture,"
            "measurement_validity,capture_date,version,created) values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                ident,
                code,
                name or code,
                category,
                parent,
                _j(position),
                _j(fields.pop("geo", None)),
                _j(fields.pop("orientation", [0, 0, 0])),
                _j(fields.pop("bounds", None)),
                _j(attrs),
                fields.pop("detection_confidence", None),
                fields.pop("reconstruction_confidence", None),
                maturity,
                int(fields.pop("needs_capture", False)),
                fields.pop("measurement_validity", "unvalidated"),
                fields.pop("capture_date", None),
                1,
                time.time(),
            ),
        )
        if fields:
            raise TypeError(f"Unknown entity fields: {sorted(fields)}")
        return ident

    def update_entity(self, ident, **fields):
        """Pipeline-side update of reconstructed facts. Identity fields are refused."""
        if {"uuid", "code"} & set(fields):
            raise ValueError("uuid and code are immutable")
        for key, value in fields.items():
            if key in ("position", "geo", "orientation", "bounds", "attrs"):
                value = _j(value)
            self.db.execute(f"update entity set {key}=? where uuid=?", (value, ident))

    def entity(self, ident, corrected=True):
        row = self.db.execute("select * from entity where uuid=? or code=?", (ident, ident)).fetchone()
        if not row:
            raise KeyError(ident)
        item = dict(row)
        for key in ("position", "geo", "orientation", "bounds", "attrs"):
            item[key] = json.loads(item[key]) if item[key] else None
        item["needs_capture"] = bool(item["needs_capture"])
        item["reconstructed"] = {"name": item["name"], "category": item["category"]}
        item["corrections"] = {}
        if corrected:
            for fix in self.db.execute("select field,value from correction where entity=?", (item["uuid"],)):
                value = json.loads(fix["value"])
                item["corrections"][fix["field"]] = value
                if fix["field"] in ("name", "category"):
                    item[fix["field"]] = value
                else:
                    item["attrs"] = {**(item["attrs"] or {}), fix["field"]: value}
        if item["corrections"].get("review") == "confirmed" and item["maturity"] != "measurement_validated":
            item["maturity"] = "manually_reviewed"
        return item

    def entities(self, corrected=True):
        ids = [r[0] for r in self.db.execute("select uuid from entity order by code")]
        return [self.entity(i, corrected) for i in ids]

    # User corrections (layer: corrected) -------------------------------------
    def correct(self, ident, field, value):
        if field not in CORRECTABLE:
            raise ValueError(f"{field} cannot be corrected; allowed: {sorted(CORRECTABLE)}")
        ident = self.entity(ident)["uuid"]
        if value is None:
            self.db.execute("delete from correction where entity=? and field=?", (ident, field))
        else:
            self.db.execute(
                "insert or replace into correction values(?,?,?,?)", (ident, field, _j(value), time.time())
            )
        self.db.commit()

    # Observations ------------------------------------------------------------
    def observe(self, ident, photo, x, y, radius=None, distance=None, score=None, mask=None, source="projection"):
        if not self.db.execute("select 1 from photo where id=?", (photo,)).fetchone():
            raise KeyError(f"Unknown photo {photo}")
        version = self.db.execute("select version from entity where uuid=?", (ident,)).fetchone()[0]
        self.db.execute(
            "insert or replace into observation values(?,?,?,?,?,?,?,?,?,?)",
            (ident, photo, x, y, radius, distance, score, mask, source, version),
        )

    def observations(self, ident):
        rows = self.db.execute(
            "select o.*, p.file, p.session, p.width, p.height from observation o join photo p on p.id=o.photo "
            "where o.entity=? order by o.score desc",
            (ident,),
        )
        return [dict(r) for r in rows]

    # Versions ----------------------------------------------------------------
    def add_representation(self, ident, kind, path, meta=None, version=None):
        if version is None:
            version = self.db.execute("select version from entity where uuid=?", (ident,)).fetchone()[0]
        self.db.execute(
            "insert or replace into representation values(?,?,?,?,?,?)",
            (ident, version, kind, str(path), _j(meta), time.time()),
        )

    def new_version(self, ident, reason):
        """Start a new reconstruction version of one entity; older ones stay."""
        ident = self.entity(ident)["uuid"]
        self.db.execute("update entity set version=version+1 where uuid=?", (ident,))
        version = self.db.execute("select version from entity where uuid=?", (ident,)).fetchone()[0]
        self.add_representation(ident, "note", "", {"reason": reason}, version)
        self.db.commit()
        return version

    def representations(self, ident):
        rows = self.db.execute(
            "select version,kind,path,meta,created from representation where entity=? order by version,kind",
            (ident,),
        )
        return [{**dict(r), "meta": json.loads(r["meta"] or "null")} for r in rows]

    def attach_photos(self, ident, session, photos, reason="manual association"):
        """Tie photographs from a later capture to an existing entity.

        Creates a new entity version and leaves every other entity untouched.
        `photos` is a list of (file, sha256, width, height).
        """
        ident = self.entity(ident)["uuid"]
        version = self.new_version(ident, reason)
        for file, sha, width, height in photos:
            photo = self.add_photo(session, file, sha, width, height)
            self.db.execute(
                "insert or replace into observation values(?,?,?,?,?,?,?,?,?,?)",
                (ident, photo, None, None, None, None, None, None, "manual", version),
            )
        self.db.commit()
        return version

    # Proposals (layers: proposed, ai_alternative) ----------------------------
    def save_proposal(self, name, ops, layer="proposed"):
        if layer not in ("proposed", "ai_alternative"):
            raise ValueError("Proposals live in the proposed or ai_alternative layer")
        known = {r[0] for r in self.db.execute("select uuid from entity")}
        for op in ops:
            if op.get("op") not in EDIT_OPS:
                raise ValueError(f"Unknown operation {op.get('op')}")
            if op["op"] != "add" and op.get("entity") not in known:
                raise KeyError(f"Unknown entity {op.get('entity')}")
        self.db.execute("insert or replace into proposal values(?,?,?,?)", (name, layer, _j(ops), time.time()))
        self.db.commit()

    def proposal(self, name):
        row = self.db.execute("select * from proposal where name=?", (name,)).fetchone()
        if not row:
            raise KeyError(name)
        return {"name": row["name"], "layer": row["layer"], "ops": json.loads(row["ops"]), "updated": row["updated"]}

    def proposals(self):
        return [r[0] for r in self.db.execute("select name from proposal order by name")]

    def delete_proposal(self, name):
        self.db.execute("delete from proposal where name=?", (name,))
        self.db.commit()


def apply_ops(entities, ops):
    """Resolve a proposal against the reconstructed scene without modifying it.

    Returns {uuid: state} with visible, position, orientation, origin.
    """
    state = {
        e["uuid"]: {
            "visible": True,
            "removed": False,
            "position": list(e["position"]),
            "orientation": list(e["orientation"] or [0, 0, 0]),
            "origin": "reconstructed",
        }
        for e in entities
    }
    for op in ops:
        kind = op["op"]
        if kind == "add":
            state[op["id"]] = {
                "visible": True,
                "removed": False,
                "position": list(op["position"]),
                "orientation": list(op.get("orientation", [0, 0, 0])),
                "origin": "proposed",
                "category": op.get("category", "object"),
            }
            continue
        item = state[op["entity"]]
        if kind == "hide":
            item["visible"] = False
        elif kind == "show":
            item["visible"] = True
        elif kind == "remove":
            item["removed"], item["visible"] = True, False
        elif kind == "restore":
            item["removed"], item["visible"] = False, True
        elif kind == "move":
            item["position"] = list(op["position"])
        elif kind == "rotate":
            item["orientation"] = list(op["orientation"])
        elif kind == "duplicate":
            state[op["id"]] = {**item, "position": list(op["position"]), "origin": "proposed", "copy_of": op["entity"]}
        elif kind == "replace":
            item["replaced_by"] = op.get("with")
    return state
