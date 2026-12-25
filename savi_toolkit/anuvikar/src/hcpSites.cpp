// HD-008. Nearest ideal HCP sites and jump measurements on unwrapped crops.
// No global state or atom identifiers. All buffers belong to the caller.
#include <AddOffset.hpp>
#include <siteJump.hpp>
#include <cmath>
#include <cstddef>
#include <limits>

extern "C" int pyHcpSiteVersion() { return 1; }

// x is relative to the registered AddOffset origin. Use sixths to undo
// AddOffset's 4-decimal output convention without moving the assigned site.
extern "C" int pyHcpSiteKeys(size_t n, const double *x, double a, double c, int *out) {
  if (!x || !out || !(a > 0) || !(c > 0) || !std::isfinite(a + c)) return 0;
  try {
    avi::AddOffset assign(a, "hcp", {{0., 0., 0.}}, c);
    for (size_t i = 0; i < n; ++i) {
      avi::Coords p{{x[i*3], x[i*3+1], x[i*3+2]}};
      for (double v : p)
        if (!std::isfinite(v) || std::fabs(v) > 10000 * std::min(a, c)) return 0;
      const auto site = std::get<0>(assign(p));
      for (int t = 0; t < 3; ++t) out[3*i+t] = int(std::round(6*site[t]));
    }
    return 1;
  } catch (...) {
    return 0;
  }
}

// Each input (z,ux,uy,uz) is a singly occupied site inside an open
// cylinder. Return three (N+, N-, Jx, Jy, Jz) records in order of depth.
extern "C" int pyHcpSiteJump(size_t n, const double *rows, double h,
                               double band, double *result) {
  if (!result || (n && !rows) || !(h > 0) || !(band > 0 && band <= 0.5)) return 0;
  avi::SiteJump acc;
  for (size_t i = 0; i < n; ++i) {
    auto r = rows + 4*i;
    acc.add({{r[1],r[2],r[3]}}, r[0], h, band);
  }
  for (int d = 0; d < 3; ++d) {
    const auto j = acc.meanDifference(d);
    result[5*d] = acc.nP[d];
    result[5*d+1] = acc.nM[d];
    std::copy(j.begin(), j.end(), result + 5*d+2);
  }
  return 1;
}
