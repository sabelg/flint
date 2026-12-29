"""Read the v6 instance directory emitted by kit.Set.write. Positions are byte offsets."""
import struct


def instance_spans(source):
    data = source.read_bytes()
    if struct.unpack_from('<3I',data)!=(0x4153504E,6,len(data)-12):
        raise ValueError("expected the v6 hotel format")
    pos = 24
    def count():
        nonlocal pos
        result, = struct.unpack_from('<I',data,pos)
        pos += 4
        return result
    for i in range(5):
        entries = count()
        if i==1:
            rooms = entries
        pos += entries * 24
    pos += rooms * 4
    beds = count()
    pos += beds * 28
    if count()!=39:
        raise ValueError("unexpected mesh catalog")
    arrays = []
    for _ in range(38):  # final mesh is the separately encoded terrain
        vertices,indices = count(),count()
        pos += vertices*24 + indices*4
        n = count()
        if n>10:
            arrays.append((pos,n,60))
        pos += n*60
    return arrays
