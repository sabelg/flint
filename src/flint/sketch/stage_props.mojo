"""Prop handles backed by the stage's persistent frame state, including hot reloads."""
from flint.sketch.prop_physics import PropBody, PROP_WORDS, PROP_SLOTS


trait StagePropStore:
    def state_get(self, name: String, default: Float32 = 0.0) -> Float32: ...
    def state_set(mut self, name: String, value: Float32): ...

    def load_prop(self, slot: Int, fallback: PropBody) -> PropBody:
        if slot < 0 or slot >= PROP_SLOTS:
            return fallback.copy()
        var prefix = "__flint_prop/" + String(slot) + "/"
        if self.state_get(prefix + "9") <= 0:
            return fallback.copy()
        var data = Array[Float32, PROP_WORDS](fill=0)
        for k in range(PROP_WORDS):
            data[k] = self.state_get(prefix + String(k))
        return PropBody.restore(data)

    def store_prop(mut self, slot: Int, body: PropBody):
        if slot < 0 or slot >= PROP_SLOTS:
            return
        var prefix = "__flint_prop/" + String(slot) + "/"
        var data = body.words()
        for k in range(PROP_WORDS):
            self.state_set(prefix + String(k), data[k])
