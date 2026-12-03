; Mojo 1.2 has no mutable module globals. Reserve the browser API's state in
; the Wasm module's own linear memory without a native runtime or allocator.
@slots = internal global [256 x float] zeroinitializer, align 16

define ptr @flint_state_slots() {
  ret ptr @slots
}
