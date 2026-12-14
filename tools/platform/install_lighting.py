"""Install the two identified renderer environments from supplied, checksum-verified files."""

import argparse
import hashlib
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import store

ENVIRONMENTS = {
    "daylight.hdr": "fd94c84997b8a3c353b62c2125a9b44e19509956986a126e472684432a02d798",
    "studio-small-09.hdr": "e7cfda5f4e98e623db12b8bfd0184e048488e4855d9c83e2751fb44a32e80c45",
    "alder-river.hdr": "4e1d7448c00415a04c333e83c2309999347fe3ef637d133ea2b54026b02f31a5",
}


def install(name, path, root=None):
    folder = (store.ROOT if root is None else root) / "lighting"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            with path.open("rb") as stream:
                shutil.copyfileobj(stream, tmp)
            tmp.flush()
            with temp.open("rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != ENVIRONMENTS[name]
                ):
                    raise ValueError("Unexpected environment digest")
            os.replace(temp, folder / name)
        finally:
            temp.unlink(missing_ok=True)


def copy_environments(source, destination):
    for name in ENVIRONMENTS:
        asset = source / "lighting" / name
        if asset.exists():
            install(name, asset, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", choices=ENVIRONMENTS)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    install(args.environment, args.file)
