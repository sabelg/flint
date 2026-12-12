"""A local journal for provider adapters with idempotent submission keys."""
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

from acvd.scene import Scene


def durable(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def write_json(path, obj):
    durable(path, (json.dumps(obj, indent=2, allow_nan=False)+"\n").encode())


def run_json(command, payload=None):
    run = subprocess.run(command, input=json.dumps(payload), capture_output=True, text=True, timeout=180)
    if run.returncode:
        raise ValueError(run.stderr.strip() or f"{command[0]} exited {run.returncode}")
    return json.loads(run.stdout)


def normalize(path):
    if not path.is_file() or path.stat().st_size > 128*1024*1024:
        raise ValueError("Expected an embedded GLB under 128 MiB")
    scene = Scene.read(path)
    if any("uri" in image for image in scene.doc.get("images", [])):
        raise ValueError("Embed the prop textures in the GLB")
    bounds = run_json(["node", Path(__file__).with_name("measure.mjs"), path])
    low, high = bounds["low"], bounds["high"]
    width, height, depth = [b-a for a,b in zip(low,high)]
    if min(width,height,depth) <= 0:
        raise ValueError("Expected a solid prop with positive dimensions in metres")
    root = scene.doc["scenes"][scene.doc.get("scene",0)]
    scene.doc["nodes"].append({"children":root["nodes"],"translation":[-(low[0]+high[0])/2,-low[1],-(low[2]+high[2])/2]})
    root["nodes"] = [len(scene.doc["nodes"])-1]
    return scene.encode(), math.hypot(width,depth)/2, height


def identity(provider, asset):
    spec = {k:asset[k] for k in ("id","asset","variant","prompt","referenceHashes") if k in asset}
    key = hashlib.sha256(json.dumps([provider,spec],sort_keys=True).encode()).hexdigest()
    return key, spec


def cached_entry(folder, record):
    spec = record["asset"]
    model = folder/"model.glb"
    if hashlib.sha256(model.read_bytes()).hexdigest()!=record["sha256"]:
        raise ValueError(f"Cached GLB checksum mismatch for {record['job_id']}")
    entry = dict(id=spec["id"],family=spec["asset"],variant=spec["variant"],label=spec["id"].replace("-"," ").title(),
                 mesh=f"assets/{record['key']}.glb",source="provider-cache",footprint=record["footprint"],
                 height=record["height"],provider=record["provider"],job=record["job_id"],sha256=record["sha256"])
    return entry,model


def cached(missing, cache, provider):
    found = []
    for asset in missing:
        key,_ = identity(provider,asset)
        folder = cache/key
        path = folder/"job.json"
        if path.is_file():
            record = json.loads(path.read_text())
            if record["state"]=="ready":
                found.append(cached_entry(folder,record))
    return found


def provider_quote(adapter, payload):
    quote = run_json([adapter,"quote"],payload)
    credits = quote["credits"]
    if type(credits) not in (int,float) or not math.isfinite(credits) or credits < 0:
        raise ValueError("Invalid provider quote")
    if quote.get("idempotent") is not True:
        raise ValueError("Provider must guarantee idempotent submission for the supplied key")
    return credits


def resolve(missing, cache, provider, adapter, cap, wait_seconds, references=None):
    cache.mkdir(parents=True, exist_ok=True)
    completed = []
    with contextlib.ExitStack() as stack:
        tasks = []
        # Lock all jobs in stable order across concurrent builds using overlapping requests.
        for asset in sorted(missing, key=lambda a:a["id"]):
            key,spec = identity(provider,asset)
            folder = cache/key
            folder.mkdir(exist_ok=True)
            lock = stack.enter_context((folder/"job.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
            journal = folder/"job.json"
            record = json.loads(journal.read_text()) if journal.exists() else {}
            payload = dict(key=key,provider=provider,asset=spec,output_path=str(folder/"incoming.glb"))
            if references:
                payload["references"] = references
            tasks.append((folder,record,payload))

        def call(verb, payload):
            if not adapter:
                raise ValueError("A missing asset needs --adapter and --provider, or a completed cached job")
            return run_json([adapter,verb],payload)

        reserved = 0
        for folder, record, payload in tasks:
            if record.get("state") == "ready":
                continue
            if "credits" not in record:
                if not adapter: raise ValueError("A missing asset needs a provider adapter")
                credits = provider_quote(adapter,payload)
                record.update(credits=credits, state="quoted", key=payload["key"], provider=provider, asset=payload["asset"])
            reserved += record["credits"]
        if reserved > cap:
            raise ValueError(f"Pending jobs require {reserved} credits, above the {cap} credit limit")
        for folder, record, _ in tasks:
            if record.get("state")=="quoted":
                write_json(folder/"job.json",record)
        for folder, record, payload in tasks:
            journal, model = folder/"job.json", folder/"model.glb"
            if record.get("state") != "ready":
                write_json(journal,record)
                if "job_id" not in record:
                    record["state"]="submitting"
                    write_json(journal,record)
                    job = call("lookup",payload)["job_id"]
                    if job is None:
                        job = call("submit",dict(payload,max_credits=record["credits"]))["job_id"]
                    if not isinstance(job,str) or not job.strip():
                        raise ValueError("Adapter returned an invalid job ID")
                    record.update(state="submitted",job_id=job)
                    write_json(journal,record)
                deadline = time.monotonic()+wait_seconds
                while True:
                    delivery = call("collect",dict(payload,job_id=record["job_id"]))
                    remaining = deadline-time.monotonic()
                    if delivery.get("status") not in ("pending","running","queued") or remaining <= 0:
                        break
                    time.sleep(min(2,remaining))
                if delivery.get("status") != "ready":
                    raise ValueError(f"Job {record['job_id']} is {delivery.get('status','unknown')}. Rerun the build to resume.")
                incoming = Path(payload["output_path"])
                data, radius, height = normalize(incoming)
                durable(model,data)
                record.update(state="ready",sha256=hashlib.sha256(data).hexdigest(),footprint=radius,height=height)
                write_json(journal,record)
                incoming.unlink(missing_ok=True)
            completed.append(cached_entry(folder,record))
    return completed
