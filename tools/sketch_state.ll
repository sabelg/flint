; Mojo 1.2 has no mutable module globals. Reserve the browser API's state in
; the Wasm module's own linear memory without a native runtime or allocator.
@slots = internal global [256 x float] zeroinitializer, align 16

define ptr @flint_state_slots() {
  ret ptr @slots
}

; Separate from the existing sketch scratch slots. Each body owns 16 f32 words.
@prop_words = internal global [512 x float] zeroinitializer, align 16

define ptr @flint_prop_words() {
  ret ptr @prop_words
}

; Optional zeroed scratch space for larger simulations. Dead-stripped when unused.
@persistent_bytes = internal global [524288 x i8] zeroinitializer, align 16
define ptr @flint_persistent_bytes() {
  ret ptr @persistent_bytes
}
