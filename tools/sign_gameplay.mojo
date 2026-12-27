"""Sign the finalized Linux gameplay plugin and emit the player trust pin."""

from std.sys import argv
from flint.app.hot_reload import (
    HotReloadTrustPolicy,
    _hr_hex_decode,
    _hr_hex_encode,
    resolve_effective_plugin_pubkey,
    sign_hot_reload_library,
)
from flint.net.kex import ed25519_public_key, secure_random_bytes


def main() raises:
    var args = argv()
    if len(args) != 3:
        raise Error("Expected gameplay library and project root")
    var path = String(args[1])
    var root = String(args[2])
    var configured = resolve_effective_plugin_pubkey("", root, release_mode=True)
    if configured.byte_length() > 0:
        # Keep the project's external signing workflow. Never replace its key.
        var key = _hr_hex_decode(configured)
        if not key[0] or len(key[1]) != 32:
            raise Error("Invalid project gameplay public key")
        print("external", _hr_hex_encode(key[1]))
        return

    # The default scaffold has no publisher key. Use a one-bundle keypair
    # and pin only the public key in the player. The seed never leaves here.
    var seed = secure_random_bytes(32)
    var pin = _hr_hex_encode(ed25519_public_key(seed))
    if not sign_hot_reload_library(path, _hr_hex_encode(seed)):
        raise Error("Could not sign packaged gameplay library")
    var policy = HotReloadTrustPolicy.release_default(root, pin)
    var result = policy.verify_staged_signature(path, path)
    if not result[0]:
        raise Error(result[1])
    print("bundle", pin)
