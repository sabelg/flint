; The C library functions that Mojo's standard library and LLVM call from a
; browser module. Mojo rejects a module that both declares and exports the C
; names its own library uses, so these are LLVM IR.

; Text output has nowhere to go: accept what `print` and abort reports send.
define i32 @write(i32 %fd, ptr %data, i32 %size) {
  ret i32 %size
}
define i32 @dup(i32 %fd) {
  ret i32 %fd
}
define i32 @fdopen(i32 %fd, ptr %mode) {
  ret i32 1
}
define i32 @close(i32 %fd) {
  ret i32 0
}
define i32 @fflush(i32 %file) {
  ret i32 0
}
define i32 @fclose(i32 %file) {
  ret i32 0
}
define i32 @KGEN_CompilerRT_fprintf(i32 %file, ptr %format, ...) {
  ret i32 0
}

; C fmin: a NaN operand loses against a number.
define double @fmin(double %a, double %b) {
  %r = call double @llvm.minimum.f64(double %a, double %b)
  %a_nan = fcmp uno double %a, %a
  %b_nan = fcmp uno double %b, %b
  %x = select i1 %b_nan, double %a, double %r
  %y = select i1 %a_nan, double %b, double %x
  ret double %y
}
declare double @llvm.minimum.f64(double, double)

; C fmax: a NaN operand loses against a number.
define double @fmax(double %a, double %b) {
  %r = call double @llvm.maximum.f64(double %a, double %b)
  %a_nan = fcmp uno double %a, %a
  %b_nan = fcmp uno double %b, %b
  %x = select i1 %b_nan, double %a, double %r
  %y = select i1 %a_nan, double %b, double %x
  ret double %y
}
declare double @llvm.maximum.f64(double, double)

; fminf and fmaxf: the same for float.
declare float @llvm.minimum.f32(float, float)
declare float @llvm.maximum.f32(float, float)
define float @fminf(float %a, float %b) {
  %r = call float @llvm.minimum.f32(float %a, float %b)
  %a_nan = fcmp uno float %a, %a
  %b_nan = fcmp uno float %b, %b
  %x = select i1 %b_nan, float %a, float %r
  %y = select i1 %a_nan, float %b, float %x
  ret float %y
}

define float @fmaxf(float %a, float %b) {
  %r = call float @llvm.maximum.f32(float %a, float %b)
  %a_nan = fcmp uno float %a, %a
  %b_nan = fcmp uno float %b, %b
  %x = select i1 %b_nan, float %a, float %r
  %y = select i1 %a_nan, float %b, float %x
  ret float %y
}
