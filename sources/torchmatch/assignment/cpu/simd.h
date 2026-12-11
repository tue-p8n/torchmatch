// Selects the AVX2 code paths of the Jonker kernels.
//
// They are compiled when the translation unit targets AVX2 (-mavx2) and the
// compiler is GCC or Clang, which provide the __builtin_cpu_supports check
// around each path. Other compilers (MSVC) keep the scalar paths.
#pragma once

#if defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__))
#define TORCHMATCH_AVX2 1
#endif
