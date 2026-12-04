"""Persistent typed prop slots, independent of the browser callback's scratch slots."""
from std.ffi import external_call
from flint.sketch.prop_physics import PropBody, PROP_WORDS, PROP_SLOTS

def load_prop(slot: Int, fallback: PropBody) -> PropBody:
    if slot<0 or slot>=PROP_SLOTS: return fallback.copy()
    var ptr = external_call["flint_prop_words",Pointer[Float32,MutAnyOrigin]]().unsafe_offset(slot*PROP_WORDS)
    if ptr[unsafe_offset=9]<=0: return fallback.copy()
    var data = Array[Float32,PROP_WORDS](fill=0)
    for k in range(PROP_WORDS): data[k]=ptr[unsafe_offset=k]
    return PropBody.restore(data)

def store_prop(slot: Int, body: PropBody):
    if slot<0 or slot>=PROP_SLOTS: return
    var ptr = external_call["flint_prop_words",Pointer[Float32,MutAnyOrigin]]().unsafe_offset(slot*PROP_WORDS)
    var data = body.words()
    for k in range(PROP_WORDS): ptr[unsafe_offset=k]=data[k]
