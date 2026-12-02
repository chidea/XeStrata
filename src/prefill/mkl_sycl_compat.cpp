// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

// oneMKL's SYCL libraries are linked against Intel's own SYCL runtime, and four of its host functions
// are ones the intel/llvm runtime no longer exports: upstream made them inline (or dropped them), so
// libsycl carries no symbol for them.  oneMath loads MKL's backend with dlopen, and a dlopened
// library resolves its references in the process's global scope, which holds the executable and the
// libraries it links - so the engine cannot load MKL's backend until it offers those four names
// itself.  Each definition below carries MKL's mangled name and the body upstream's header has, so
// MKL gets what it was linked for; the engine's own code never calls them.
//
// The names are the whole gap as measured on 2026-12-02 with oneMKL 2026.2
// (/opt/intel/oneapi/mkl/2026.2/lib) and the intel/llvm libsycl the engine links: of MKL's SYCL
// libraries' 210 undefined SYCL symbols, exactly these four are missing from the engine's libsycl and
// none is missing from Intel's.  A oneMKL that needs more than these says so in the same dlopen
// message; add its symbol here in the same shape.

#include <cstddef>
#include <exception>
#include <iostream>

#include <sycl/sycl.hpp>

namespace sycl {
inline namespace _V1 {
namespace detail {

// sycl::detail::defaultAsyncHandler: the asynchronous error handler MKL gives its queues.
void xestrata_default_async_handler(const exception_list& Exceptions)
    __asm__("_ZN4sycl3_V16detail19defaultAsyncHandlerENS0_14exception_listE");
void xestrata_default_async_handler(const exception_list& Exceptions) {
  std::cerr << "Default async_handler caught exceptions:";
  for (auto& EIt : Exceptions) {
    try {
      if (EIt) std::rethrow_exception(EIt);
    } catch (const std::exception& E) {
      std::cerr << "\n\t" << E.what();
    }
  }
  std::cerr << "\n" << std::flush;
  std::terminate();
}

// sycl::detail::reportAdjustedRange: the notice a parallel_for prints when the runtime narrowed its
// range.  Upstream removed the function; this keeps the words Intel's runtime printed for it.
void xestrata_report_adjusted_range(std::size_t Dim, std::size_t Adjusted)
    __asm__("_ZN4sycl3_V16detail19reportAdjustedRangeEimm");
void xestrata_report_adjusted_range(std::size_t Dim, std::size_t Adjusted) {
  std::cerr << "parallel_for range adjusted at dim " << Dim << " to " << Adjusted
            << "\n" << std::flush;
}

namespace half_impl {

// sycl::detail::half_impl::operator<<: the FP16 value written to a stream.  The header has it as an
// inline friend of the class, which emits no symbol.
std::ostream& xestrata_half_stream(std::ostream& O, const half& H)
    __asm__("_ZN4sycl3_V16detail9half_impllsERSoRKNS2_4halfE");
std::ostream& xestrata_half_stream(std::ostream& O, const half& H) {
  return O << static_cast<float>(H);
}

}  // namespace half_impl
}  // namespace detail

namespace ext {
namespace oneapi {

// sycl::ext::oneapi::operator<<: the BF16 value written to a stream, the same inline friend.
std::ostream& xestrata_bfloat16_stream(std::ostream& O, const bfloat16& B)
    __asm__("_ZN4sycl3_V13ext6oneapilsERSoRKNS2_8bfloat16E");
std::ostream& xestrata_bfloat16_stream(std::ostream& O, const bfloat16& B) {
  return O << static_cast<float>(B);
}

}  // namespace oneapi
}  // namespace ext
}  // namespace _V1
}  // namespace sycl
