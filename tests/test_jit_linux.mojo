"""Linux regression for the getrandom ABI across the VM, platform and network modules."""
from std.testing import assert_true, assert_equal
from flint.platform.os import make_secure_temp_path
from flint.net.kex import fill_secure_random
from flint.wasm_jit.exec_mem import WasmJitExecMemory

def main() raises:
    var bytes = List[UInt8]()
    assert_true(fill_secure_random(bytes, 16))
    assert_equal(len(bytes), 16)
    assert_true(make_secure_temp_path() != make_secure_temp_path())
    var mapping = WasmJitExecMemory()
    var code: List[UInt8] = [0xC0, 0x03, 0x5F, 0xD6]
    for _ in range(64):
        assert_true(mapping.map_and_seal(code))
        assert_true(mapping.executable)
        assert_true(mapping.base_addr != 0)
        mapping.release()
        assert_equal(mapping.base_addr, 0)
    print("PASS combined Linux entropy and W^X mapping lifecycle")
