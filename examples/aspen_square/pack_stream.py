"""Package the current standalone streaming site without archived asset versions."""
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile


def package(out: Path):
    web = out / 'stream'
    manifest = json.loads((out / 'delivery.json').read_text())
    html = (web / 'index.html').read_text()
    shell, = re.findall(r"fetch\('(hotel\.[a-f0-9]{12}\.bin)'\)", html)
    catalog, = re.findall(r"const roomCatalog=(\{.*?\});", html)
    if json.loads(catalog) != manifest['rooms'] or len(manifest['rooms']) != 100:
        raise ValueError('stale or incomplete catalog')
    names = ['index.html', 'walking-test.html', shell]
    if (web / shell).stat().st_size != manifest['shell']:
        raise ValueError('incorrect shell length')
    for key, row in manifest['rooms'].items():
        name = row['url']
        if not key.isdigit() or name != f"detail-{key}.{row['sha256'][:12]}.bin":
            raise ValueError('unexpected room filename')
        blob = (web / name).read_bytes()
        if len(blob) != row['bytes'] or hashlib.sha256(blob).hexdigest() != row['sha256']:
            raise ValueError('corrupt page ' + key)
        names.append(name)
    if hashlib.sha256((web / shell).read_bytes()).hexdigest()[:12] != shell.split('.')[1]:
        raise ValueError('stale shell')
    destination = out / 'Aspen-Square-v37-stream.zip'
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in names:
            archive.write(web / name, name)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() or archive.namelist() != names:
            raise ValueError('stream package failed integrity check')
    print(destination, len(names), 'files', destination.stat().st_size, 'bytes')


if __name__ == '__main__':
    package(Path(sys.argv[1]))
