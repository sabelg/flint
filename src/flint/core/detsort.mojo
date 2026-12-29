"""Our own stable sort, heap and hash for simulation code (package 0.12).

The standard library's sort is not promised to be stable or to stay the same
between versions, its hash is seeded per process, and iterating a hash map
visits entries in an order that depends on capacity and insertion history. Any
of those in the simulation would make two machines (or two runs) disagree, so
simulation code uses these instead (docs/DETERMINISM.md):

- `stable_order(keys)` / `stable_order_into(keys, order, scratch)`: the indices
  of `keys` in ascending order, equal keys in their original order (a bottom-up
  merge sort, O(n log n), no recursion, zero-allocation scratch reuse).
- `f32_to_sortable_u32` / `f64_to_sortable_u64`: IEEE-754 total-order bijections
  so float keys sort and heap-order identically across platforms with canonical NaNs.
- `MinHeap[KeyT, ValT]`: a generic binary heap of (key, value) whose ties pop in
  push order, so a flood fill or an event queue visits cells in one fixed order.
- `mix64` and `hash_words`: a fixed integer hash (splitmix64's finaliser) for
  hashing positions or ids into buckets; buckets are iterated by index, never
  by a map's own order.
"""
from std.memory import bitcast


@always_inline
def f32_to_sortable_u32(value: Float32) -> UInt32:
    """IEEE-754 total-order mapping from `Float32` to ascending `UInt32` (canonicalizes NaN)."""
    var bits = UInt32(0x7FC00000) if value != value else bitcast[DType.uint32](value)
    var mask = UInt32(0xFFFFFFFF) if (bits & UInt32(0x80000000)) != 0 else UInt32(0x80000000)
    return bits ^ mask


@always_inline
def sortable_u32_to_f32(key: UInt32) -> Float32:
    """Inverse of `f32_to_sortable_u32`."""
    var mask = UInt32(0x80000000) if (key & UInt32(0x80000000)) != 0 else UInt32(0xFFFFFFFF)
    return bitcast[DType.float32](key ^ mask)


@always_inline
def f64_to_sortable_u64(value: Float64) -> UInt64:
    """IEEE-754 total-order mapping from `Float64` to ascending `UInt64` (canonicalizes NaN)."""
    var bits = UInt64(0x7FF8000000000000) if value != value else bitcast[DType.uint64](value)
    var mask = UInt64(0xFFFFFFFFFFFFFFFF) if (bits & UInt64(0x8000000000000000)) != 0 else UInt64(0x8000000000000000)
    return bits ^ mask


@always_inline
def sortable_u64_to_f64(key: UInt64) -> Float64:
    """Inverse of `f64_to_sortable_u64`."""
    var mask = UInt64(0x8000000000000000) if (key & UInt64(0x8000000000000000)) != 0 else UInt64(0xFFFFFFFFFFFFFFFF)
    return bitcast[DType.float64](key ^ mask)


def stable_order_into[KeyT: Comparable & Copyable](
    keys: List[KeyT], mut order: List[Int], mut scratch: List[Int]
):
    """Scratch-reusing bottom-up stable merge sort into `order` (zero allocation once sized)."""
    var count = len(keys)
    order.clear()
    for index in range(count):
        order.append(index)
    if count < 2:
        return
    if len(scratch) < count:
        scratch.resize(count, 0)
    var width = 1
    while width < count:
        var start = 0
        while start < count:
            var middle = min(start + width, count)
            var end = min(start + 2 * width, count)
            var left = start
            var right = middle
            var out = start
            while left < middle and right < end:
                # `<=` takes the left (earlier) one on a tie: stable.
                if keys[order[left]] <= keys[order[right]]:
                    scratch[out] = order[left]
                    left += 1
                else:
                    scratch[out] = order[right]
                    right += 1
                out += 1
            while left < middle:
                scratch[out] = order[left]
                left += 1
                out += 1
            while right < end:
                scratch[out] = order[right]
                right += 1
                out += 1
            start = end
        for index in range(count):
            order[index] = scratch[index]
        width *= 2


def stable_order_f32_into(
    keys: List[Float32],
    mut order: List[Int],
    mut scratch: List[Int],
    mut encoded_keys: List[UInt32],
):
    """Scratch-reusing stable sort for `Float32` keys using IEEE-754 total order (`f32_to_sortable_u32`)."""
    encoded_keys.clear()
    for i in range(len(keys)):
        encoded_keys.append(f32_to_sortable_u32(keys[i]))
    stable_order_into(encoded_keys, order, scratch)


def stable_order_f64_into(
    keys: List[Float64],
    mut order: List[Int],
    mut scratch: List[Int],
    mut encoded_keys: List[UInt64],
):
    """Scratch-reusing stable sort for `Float64` keys using IEEE-754 total order (`f64_to_sortable_u64`)."""
    encoded_keys.clear()
    for i in range(len(keys)):
        encoded_keys.append(f64_to_sortable_u64(keys[i]))
    stable_order_into(encoded_keys, order, scratch)


def stable_order(keys: List[Int]) -> List[Int]:
    """Indices that visit `keys` in ascending order; ties keep their order."""
    var order = List[Int](capacity=len(keys))
    var scratch = List[Int](capacity=len(keys))
    stable_order_into(keys, order, scratch)
    return order^


def stable_order_f32(keys: List[Float32]) -> List[Int]:
    """Indices that visit `Float32` keys in ascending IEEE-754 total order; ties keep their order."""
    var order = List[Int](capacity=len(keys))
    var scratch = List[Int](capacity=len(keys))
    var encoded = List[UInt32](capacity=len(keys))
    stable_order_f32_into(keys, order, scratch, encoded)
    return order^


def stable_order_f64(keys: List[Float64]) -> List[Int]:
    """Indices that visit `Float64` keys in ascending IEEE-754 total order; ties keep their order."""
    var order = List[Int](capacity=len(keys))
    var scratch = List[Int](capacity=len(keys))
    var encoded = List[UInt64](capacity=len(keys))
    stable_order_f64_into(keys, order, scratch, encoded)
    return order^


def stable_sort(mut values: List[Int]):
    """Sorts integers ascending (equal integers are indistinguishable)."""
    var order = stable_order(values)
    var sorted = List[Int](capacity=len(values))
    for index in order:
        sorted.append(values[index])
    values = sorted^


struct HeapEntry[
    KeyT: Comparable & Copyable & Deinitable = Int,
    ValT: Copyable & Deinitable = Int,
](Copyable, Movable):
    var key: Self.KeyT
    var sequence: Int  # push order: ties pop first-in first-out
    var value: Self.ValT

    def __init__(out self, key: Self.KeyT, sequence: Int, value: Self.ValT):
        self.key = key.copy()
        self.sequence = sequence
        self.value = value.copy()

    def __init__(out self, *, copy: Self):
        self.key = copy.key.copy()
        self.sequence = copy.sequence
        self.value = copy.value.copy()

    @always_inline
    def before(self, other: Self) -> Bool:
        if self.key < other.key:
            return True
        if other.key < self.key:
            return False
        return self.sequence < other.sequence


struct MinHeap[
    KeyT: Comparable & Copyable & Deinitable = Int,
    ValT: Copyable & Deinitable = Int,
](Copyable, Movable, Sized):
    """Smallest key first; equal keys in the order they were pushed."""
    var entries: List[HeapEntry[Self.KeyT, Self.ValT]]
    var pushed: Int

    def __init__(out self):
        self.entries = List[HeapEntry[Self.KeyT, Self.ValT]]()
        self.pushed = 0

    def __init__(out self, capacity: Int):
        self.entries = List[HeapEntry[Self.KeyT, Self.ValT]](capacity=capacity)
        self.pushed = 0

    def __init__(out self, *, copy: Self):
        self.entries = copy.entries.copy()
        self.pushed = copy.pushed

    def __len__(self) -> Int:
        return len(self.entries)

    def clear(mut self):
        self.entries.clear()
        self.pushed = 0

    def push(mut self, key: Self.KeyT, value: Self.ValT):
        self.entries.append(HeapEntry[Self.KeyT, Self.ValT](key, self.pushed, value))
        self.pushed += 1
        var at = len(self.entries) - 1
        while at > 0:
            var parent = (at - 1) // 2
            if not self.entries[at].before(self.entries[parent]):
                break
            var swap = self.entries[at].copy()
            self.entries[at] = self.entries[parent].copy()
            self.entries[parent] = swap^
            at = parent

    def peek(self) -> HeapEntry[Self.KeyT, Self.ValT]:
        return self.entries[0].copy()

    def pop(mut self) -> HeapEntry[Self.KeyT, Self.ValT]:
        """The smallest entry. The heap must not be empty."""
        var top = self.entries[0].copy()
        var last = self.entries.pop()
        var count = len(self.entries)
        if count == 0:
            return top^
        self.entries[0] = last^
        var at = 0
        while True:
            var left = at * 2 + 1
            if left >= count:
                break
            var child = left
            var right = left + 1
            if right < count and self.entries[right].before(self.entries[left]):
                child = right
            if not self.entries[child].before(self.entries[at]):
                break
            var swap = self.entries[at].copy()
            self.entries[at] = self.entries[child].copy()
            self.entries[child] = swap^
            at = child
        return top^


@always_inline
def mix64(value: UInt64) -> UInt64:
    """`splitmix64`'s finaliser: a fixed, well-mixed 64-bit hash of a word."""
    var z = value + 0x9E3779B97F4A7C15
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def hash_words(words: List[Int]) -> UInt64:
    """A fixed hash of a sequence of integers (cell coordinates, ids)."""
    var value = UInt64(0x51ED270B27A0F1C3)
    for word in words:
        value = mix64(value ^ UInt64(word))
    return value
