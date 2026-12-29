"""Local acceptance test for a new, authorized fixture. Uses the real Studio socket."""

import hashlib
import http.client
import json
import socket
import sys
import time
from pathlib import Path
from urllib.parse import urlencode


class Local(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect(sys.argv[1])


def request(path, data=None, expected=200):
    conn = Local("127.0.0.1:8765")
    conn.request(
        "GET" if data is None else "POST",
        path,
        data,
        headers={"Origin": "http://127.0.0.1:8765", "X-Flight": "1"},
    )
    r = conn.getresponse()
    result = r.read()
    conn.close()
    assert r.status == expected, (r.status, result[:256])
    return result


def test():
    flight = request("/new", b"").decode()
    print(flight, flush=True)

    def current():
        return next(x for x in json.loads(request("/flights")) if x["key"] == flight)

    for f in sorted(Path(sys.argv[2]).iterdir()):
        if not f.is_file():
            continue
        with f.open("rb") as video:
            total = f.stat().st_size
            while video.tell() < total:
                offset = video.tell()
                data = video.read(8 * 1024**2)
                url = (
                    "/upload/"
                    + flight
                    + "?"
                    + urlencode(
                        {
                            "name": f.name,
                            "total": total,
                            "offset": offset,
                            "digest": hashlib.sha256(data).hexdigest(),
                        }
                    )
                )
                request(url, b"", 202)
                request(url, data)
                request(url, b"")
                if offset + len(data) < total:
                    assert current()["pending"]
                    request("/build/" + flight, b"", 409)
    assert not current()["pending"]
    request("/build/" + flight, b"")
    request("/cancel/" + flight, b"")
    for _ in range(45):
        if current()["state"] == "Cancelled":
            break
        time.sleep(1)
    assert current()["state"] == "Cancelled", current()
    request("/build/" + flight, b"")
    print(
        "Verified chunk replays, incomplete build rejection, cancellation and resubmission",
        flush=True,
    )


if __name__ == "__main__":
    test()
