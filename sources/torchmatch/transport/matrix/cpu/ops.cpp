// Stable-ABI schema registration for the transport C++ extension.

#include <torch/csrc/stable/library.h>

// Source digest this binary was compiled from. The build passes it as
// -DTORCHMATCH_SOURCE_DIGEST=sha256_<hex>, and the Python loader reads the
// marked string before loading so stale binaries are never registered.
#ifndef TORCHMATCH_SOURCE_DIGEST
#define TORCHMATCH_SOURCE_DIGEST unstamped
#endif
#define TORCHMATCH_DIGEST_STR_(x) #x
#define TORCHMATCH_DIGEST_STR(x) TORCHMATCH_DIGEST_STR_(x)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((used)) static const char
#else
__declspec(dllexport) extern const char
#endif
    torchmatch_transport_cpu_source_digest[] =
        "torchmatch-source-digest:" TORCHMATCH_DIGEST_STR(TORCHMATCH_SOURCE_DIGEST);

STABLE_TORCH_LIBRARY_FRAGMENT(transport, m) {
    m.def("exact_emd(Tensor cost, Tensor? mask=None, Tensor? a=None, "
          "Tensor? b=None) -> Tensor");
}
