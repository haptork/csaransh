/*!
 * @file
 * HCP partial-mode field measurements inside AnuVikar. See hcpField.hpp.
 *
 * Every numerical step names the Python reference function it reproduces, so
 * the two can be compared line by line. Deliberate differences from the
 * reference are only these, and only in window mode (mode 1):
 *  - evaluation is restricted to windows (exact inside each window interior);
 *  - an axis covered completely by a window is treated periodically when
 *    clustering phase events, so no seam exclusion is needed (the reference
 *    excludes events within 3a of the box faces because it clusters without
 *    periodicity);
 *  - spans are reported in the window's unwrapped frame (callers wrap them);
 *  - basal stacking columns are cut at the window's z range when the window
 *    does not cover the whole periodic z axis.
 * Mode 0 reproduces the whole-box reference including its seam handling.
 * */
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <tuple>
#include <unordered_map>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <hcpField.hpp>
#include <symmetricEigen3.hpp>

#include <xyz2defects.hpp>

namespace {

using cd = std::complex<double>;
using A3 = std::array<double, 3>;
using L3 = std::array<long, 3>;
using B3 = std::array<bool, 3>;
const double PI = 3.141592653589793;

thread_local avi::HcpFieldSettings gSettings;

// numpy float remainder (npy_divmod)
double pymod(double x, double m) {
  double r = std::fmod(x, m);
  if (r != 0.0) {
    if ((m < 0) != (r < 0)) r += m;
  } else {
    r = std::copysign(0.0, m);
  }
  return r;
}
long imod(long x, long m) {
  long r = x % m;
  return r < 0 ? r + m : r;
}
long fdiv(long x, long m) { return (x - imod(x, m)) / m; }
double roundTo(double x, double scale) { return std::nearbyint(x * scale) / scale; }
bool isclose(double x, double y, double rtol, double atol = 1e-8) {
  return std::fabs(x - y) <= atol + rtol * std::fabs(y);
}
double angleOf(const cd &z) { return std::atan2(z.imag(), z.real()); }
double argStep(const cd &next, const cd &prev) { return angleOf(next * std::conj(prev)); }

// ---------------------------------------------------------------- JSON ----
struct Json {
  std::ostringstream o;
  Json() { o << std::setprecision(17); }
  void num(double x) {
    if (!std::isfinite(x)) o << "null";
    else o << x;
  }
  void vec(const A3 &v) {
    o << "[";
    num(v[0]); o << ", "; num(v[1]); o << ", "; num(v[2]);
    o << "]";
  }
  template <class T> void ivec(const T &v) {
    o << "[";
    for (size_t i = 0; i < v.size(); i++) o << (i ? ", " : "") << v[i];
    o << "]";
  }
  void dvec(const std::vector<double> &v) {
    o << "[";
    for (size_t i = 0; i < v.size(); i++) { if (i) o << ", "; num(v[i]); }
    o << "]";
  }
  void pts(const std::vector<A3> &v) {
    o << "[";
    for (size_t i = 0; i < v.size(); i++) { if (i) o << ", "; vec(v[i]); }
    o << "]";
  }
};

// ----------------------------------------------------------- cell list ----
// Positions wrapped into [0, L) of one frame; visit() returns periodic images
// inside an unwrapped Cartesian range of that frame.
struct CellList {
  A3 L{}, cs{};
  L3 nc{{1, 1, 1}};
  std::vector<A3> p;
  std::vector<long> start;
  std::vector<int> order;
  void build(const std::vector<A3> &pos, const A3 &L_, double target) {
    p = pos;
    L = L_;
    for (int d = 0; d < 3; d++) {
      nc[d] = std::max(1L, (long)std::floor(L[d] / target));
      cs[d] = L[d] / nc[d];
    }
    const long ncell = nc[0] * nc[1] * nc[2];
    std::vector<long> cellOf(p.size());
    start.assign(ncell + 1, 0);
    for (size_t i = 0; i < p.size(); i++) {
      long c[3];
      for (int d = 0; d < 3; d++)
        c[d] = std::min(nc[d] - 1, std::max(0L, (long)std::floor(p[i][d] / cs[d])));
      cellOf[i] = (c[0] * nc[1] + c[1]) * nc[2] + c[2];
      start[cellOf[i] + 1]++;
    }
    for (long c = 0; c < ncell; c++) start[c + 1] += start[c];
    order.assign(p.size(), 0);
    std::vector<long> fill(start.begin(), start.end() - 1);
    for (size_t i = 0; i < p.size(); i++) order[fill[cellOf[i]]++] = (int)i;
  }
  // f(index, image position); full axes visit every atom once without shift.
  template <class F> void visit(const A3 &lo, const A3 &hi, const B3 &full, F f) const {
    long c0[3], c1[3];
    B3 whole = full;
    for (int d = 0; d < 3; d++) {
      if (!whole[d] && hi[d] - lo[d] >= L[d]) whole[d] = true;
      if (whole[d]) { c0[d] = 0; c1[d] = nc[d] - 1; }
      else { c0[d] = (long)std::floor(lo[d] / cs[d]); c1[d] = (long)std::floor(hi[d] / cs[d]); }
    }
    for (long a = c0[0]; a <= c1[0]; a++)
      for (long b = c0[1]; b <= c1[1]; b++)
        for (long c = c0[2]; c <= c1[2]; c++) {
          const long cell = (imod(a, nc[0]) * nc[1] + imod(b, nc[1])) * nc[2] + imod(c, nc[2]);
          const A3 sh{{whole[0] ? 0.0 : L[0] * fdiv(a, nc[0]), whole[1] ? 0.0 : L[1] * fdiv(b, nc[1]),
                       whole[2] ? 0.0 : L[2] * fdiv(c, nc[2])}};
          for (long k = start[cell]; k < start[cell + 1]; k++) {
            const int i = order[k];
            const A3 x{{p[i][0] + sh[0], p[i][1] + sh[1], p[i][2] + sh[2]}};
            bool in = true;
            for (int d = 0; d < 3; d++)
              if (!whole[d] && (x[d] < lo[d] || x[d] > hi[d])) in = false;
            if (in) f(i, x);
          }
        }
  }
};

// --------------------------------------------- scipy.ndimage equivalents ----
// scipy.ndimage._gaussian_kernel1d (order 0, truncate 4)
std::vector<double> gaussKernel(double sd) {
  const int r = (int)(4.0 * sd + 0.5);
  std::vector<double> w(2 * r + 1);
  double s = 0;
  const double s2 = sd * sd;
  for (int k = -r; k <= r; k++) {
    w[k + r] = std::exp(-0.5 / s2 * (double)(k * k));
    s += w[k + r];
  }
  for (auto &x : w) x /= s;
  return w;
}
int kernelRadius(double sd) { return (int)(4.0 * sd + 0.5); }

// A window of the global periodic grid used by the reference: dims nodes per
// axis, spacing h, node i at (i + shift) h. Local index i maps to global lo+i.
struct WGrid {
  L3 dims{}, lo{}, n{};
  A3 h{};
  double shift{0};
  B3 full{};
  size_t size() const { return (size_t)(n[0] * n[1] * n[2]); }
  size_t at(long i, long j, long k) const { return (size_t)((i * n[1] + j) * n[2] + k); }
};

// correlate1d along one axis; wrap on full axes, nearest otherwise
template <class T> void smoothAxis(std::vector<T> &a, const WGrid &g, int axis, const std::vector<double> &w) {
  const int r = (int)(w.size() / 2);
  const long n = g.n[axis];
  std::vector<T> line(n), out(n);
  const long other[2] = {axis == 0 ? 1 : 0, axis == 2 ? 1 : 2};
  for (long i = 0; i < g.n[other[0]]; i++)
    for (long j = 0; j < g.n[other[1]]; j++) {
      auto idx = [&](long t) {
        L3 c;
        c[axis] = t;
        c[other[0]] = i;
        c[other[1]] = j;
        return g.at(c[0], c[1], c[2]);
      };
      for (long t = 0; t < n; t++) line[t] = a[idx(t)];
      for (long t = 0; t < n; t++) {
        T s = T(0);
        for (int k = -r; k <= r; k++) {
          long q = t + k;
          if (g.full[axis]) q = imod(q, n);
          else q = std::min(n - 1, std::max(0L, q));
          s += w[k + r] * line[q];
        }
        out[t] = s;
      }
      for (long t = 0; t < n; t++) a[idx(t)] = out[t];
    }
}

// map_coordinates(order=1, mode='grid-wrap') at global grid coordinates x
template <class Getter> cd interp(const WGrid &g, const A3 &x, Getter get) {
  long i0[3];
  double t[3];
  for (int d = 0; d < 3; d++) {
    const double f = std::floor(x[d]);
    i0[d] = (long)f;
    t[d] = x[d] - f;
  }
  cd v(0, 0);
  for (int b0 = 0; b0 < 2; b0++)
    for (int b1 = 0; b1 < 2; b1++)
      for (int b2 = 0; b2 < 2; b2++) {
        const int bits[3] = {b0, b1, b2};
        double wgt = 1;
        long li[3];
        for (int d = 0; d < 3; d++) {
          wgt *= bits[d] ? t[d] : 1 - t[d];
          long gi = i0[d] + bits[d];
          if (g.full[d]) li[d] = imod(gi, g.dims[d]);
          else li[d] = std::min(g.n[d] - 1, std::max(0L, gi - g.lo[d]));
        }
        if (wgt == 0) continue;
        v += wgt * get(g.at(li[0], li[1], li[2]));
      }
  return v;
}

// Cloud-in-cell deposit of ncomp complex fields (the reference's prep/fields).
// wave(i, out) fills components 1..ncomp-1 for atom i; component 0 is 1.
template <class Wave>
void deposit(const CellList &cl, const WGrid &g, int ncomp, Wave wave, std::vector<std::vector<cd>> &dep) {
  dep.assign(ncomp, std::vector<cd>(g.size(), cd(0, 0)));
  A3 lo, hi;
  for (int d = 0; d < 3; d++) {
    lo[d] = (g.lo[d] - 1 + g.shift) * g.h[d] - g.h[d];
    hi[d] = (g.lo[d] + g.n[d] + g.shift) * g.h[d] + g.h[d];
  }
  std::vector<cd> wv(ncomp);
  cl.visit(lo, hi, g.full, [&](int i, const A3 &) {
    const A3 &p = cl.p[i];
    long ij[3];
    double fr[3];
    for (int d = 0; d < 3; d++) {
      const double q = pymod(p[d] / g.h[d] - g.shift, (double)g.dims[d]);
      const double f = std::floor(q);
      ij[d] = (long)f;
      fr[d] = q - f;
    }
    wave(i, wv);
    for (int b0 = 0; b0 < 2; b0++)
      for (int b1 = 0; b1 < 2; b1++)
        for (int b2 = 0; b2 < 2; b2++) {
          const int bits[3] = {b0, b1, b2};
          long li[3];
          bool in = true;
          for (int d = 0; d < 3; d++) {
            const long k = imod(ij[d] + bits[d], g.dims[d]);
            if (g.full[d]) li[d] = k;
            else {
              li[d] = imod(k - g.lo[d], g.dims[d]);
              if (li[d] >= g.n[d]) in = false;
            }
          }
          if (!in) continue;
          const double w = ((bits[0] ? fr[0] : 1 - fr[0]) * (bits[1] ? fr[1] : 1 - fr[1])) *
                           (bits[2] ? fr[2] : 1 - fr[2]);
          const size_t at = g.at(li[0], li[1], li[2]);
          dep[0][at] += w;
          for (int m = 1; m < ncomp; m++) dep[m][at] += w * wv[m];
        }
  });
}

// --------------------------------------------------------------- windows ----
struct Seed {
  A3 x; // absolute Cartesian
  int cluster;
};

struct Window {
  A3 lo{}, hi{}; // absolute Cartesian, unwrapped
  B3 full{};
  int grown{0};
  std::vector<int> seeds;
};

// Circular interval union on period P (start s, length len < P) -> false if full.
bool unionInterval(double &s0, double &e0, double s1, double e1, double P, double origin) {
  // bring both starts into [origin, origin + P)
  auto norm = [&](double &s, double &e) {
    const double k = std::floor((s - origin) / P);
    s -= k * P;
    e -= k * P;
  };
  norm(s0, e0);
  norm(s1, e1);
  double best = std::numeric_limits<double>::infinity(), bs = 0, be = 0;
  for (int m = -1; m <= 1; m++) {
    const double a = s1 + m * P, b = e1 + m * P;
    if (a <= e0 && s0 <= b) {
      const double ns = std::min(s0, a), ne = std::max(e0, b);
      if (ne - ns < best) { best = ne - ns; bs = ns; be = ne; }
    }
  }
  if (!std::isfinite(best)) return true; // disjoint: caller checks overlap first
  s0 = bs;
  e0 = be;
  return e0 - s0 < P;
}
bool overlap1(double s0, double e0, double s1, double e1, double P) {
  for (int m = -2; m <= 2; m++)
    if (s1 + m * P < e0 && s0 < e1 + m * P) return true;
  return false;
}
bool overlaps(const Window &a, const Window &b, const A3 &L) {
  for (int d = 0; d < 3; d++)
    if (!a.full[d] && !b.full[d] && !overlap1(a.lo[d], a.hi[d], b.lo[d], b.hi[d], L[d])) return false;
  return true;
}
void mergeInto(Window &a, const Window &b, const A3 &L, const A3 &boxMin) {
  for (int d = 0; d < 3; d++) {
    if (a.full[d] || b.full[d]) { a.full[d] = true; continue; }
    if (!unionInterval(a.lo[d], a.hi[d], b.lo[d], b.hi[d], L[d], boxMin[d])) a.full[d] = true;
  }
  for (int d = 0; d < 3; d++)
    if (a.full[d]) { a.lo[d] = boxMin[d]; a.hi[d] = boxMin[d] + L[d]; }
  a.grown = std::max(a.grown, b.grown);
  a.seeds.insert(a.seeds.end(), b.seeds.begin(), b.seeds.end());
}
void mergeAll(std::vector<Window> &w, const A3 &L, const A3 &boxMin) {
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t i = 0; i < w.size() && !changed; i++)
      for (size_t j = i + 1; j < w.size() && !changed; j++)
        if (overlaps(w[i], w[j], L)) {
          mergeInto(w[i], w[j], L, boxMin);
          w.erase(w.begin() + j);
          changed = true;
        }
  }
}

// Seeds -> blocks -> separable dilation by `margin` -> periodic components ->
// circular bounding intervals.
std::vector<Window> seedWindows(const std::vector<Seed> &seeds, const A3 &L, const A3 &boxMin,
                                double block, double margin) {
  std::vector<Window> out;
  if (seeds.empty()) return out;
  L3 nb;
  A3 bs;
  for (int d = 0; d < 3; d++) {
    nb[d] = std::max(1L, (long)std::floor(L[d] / block));
    bs[d] = L[d] / nb[d];
  }
  const size_t nTot = (size_t)(nb[0] * nb[1] * nb[2]);
  auto at = [&](long i, long j, long k) { return (size_t)((i * nb[1] + j) * nb[2] + k); };
  std::vector<int> owner(nTot, -1);
  std::vector<unsigned char> mark(nTot, 0);
  for (size_t s = 0; s < seeds.size(); s++) {
    long c[3];
    for (int d = 0; d < 3; d++)
      c[d] = std::min(nb[d] - 1, (long)std::floor(pymod(seeds[s].x[d] - boxMin[d], L[d]) / bs[d]));
    mark[at(c[0], c[1], c[2])] = 1;
    owner[at(c[0], c[1], c[2])] = (int)s;
  }
  // separable periodic max filter
  for (int axis = 0; axis < 3; axis++) {
    const long r = (long)std::ceil(margin / bs[axis]);
    if (2 * r + 1 >= nb[axis]) {
      // whole axis
      const long other[2] = {axis == 0 ? 1 : 0, axis == 2 ? 1 : 2};
      for (long i = 0; i < nb[other[0]]; i++)
        for (long j = 0; j < nb[other[1]]; j++) {
          bool any = false;
          L3 c;
          c[other[0]] = i;
          c[other[1]] = j;
          for (long t = 0; t < nb[axis]; t++) { c[axis] = t; any |= mark[at(c[0], c[1], c[2])] != 0; }
          for (long t = 0; t < nb[axis]; t++) { c[axis] = t; mark[at(c[0], c[1], c[2])] = any; }
        }
      continue;
    }
    std::vector<unsigned char> nxt(nTot, 0);
    for (size_t q = 0; q < nTot; q++) {
      if (!mark[q]) continue;
      long c[3] = {(long)(q / (nb[1] * nb[2])), (long)((q / nb[2]) % nb[1]), (long)(q % nb[2])};
      for (long t = -r; t <= r; t++) {
        long e[3] = {c[0], c[1], c[2]};
        e[axis] = imod(e[axis] + t, nb[axis]);
        nxt[at(e[0], e[1], e[2])] = 1;
      }
    }
    mark.swap(nxt);
  }
  // components (6-connectivity, periodic)
  std::vector<int> label(nTot, -1);
  int nl = 0;
  for (size_t q0 = 0; q0 < nTot; q0++) {
    if (!mark[q0] || label[q0] >= 0) continue;
    std::vector<size_t> members;
    std::deque<size_t> queue{q0};
    label[q0] = nl;
    while (!queue.empty()) {
      const size_t q = queue.front();
      queue.pop_front();
      members.push_back(q);
      long c[3] = {(long)(q / (nb[1] * nb[2])), (long)((q / nb[2]) % nb[1]), (long)(q % nb[2])};
      for (int d = 0; d < 3; d++)
        for (int s = -1; s <= 1; s += 2) {
          long e[3] = {c[0], c[1], c[2]};
          e[d] = imod(e[d] + s, nb[d]);
          const size_t r = at(e[0], e[1], e[2]);
          if (mark[r] && label[r] < 0) { label[r] = nl; queue.push_back(r); }
        }
    }
    Window w;
    for (int d = 0; d < 3; d++) {
      std::vector<unsigned char> occ(nb[d], 0);
      for (size_t q : members) {
        long c[3] = {(long)(q / (nb[1] * nb[2])), (long)((q / nb[2]) % nb[1]), (long)(q % nb[2])};
        occ[c[d]] = 1;
      }
      // largest circular gap
      long bestLen = 0, bestEnd = 0, run = 0;
      for (long t = 0; t < 2 * nb[d]; t++) {
        if (!occ[t % nb[d]]) {
          run++;
          if (run > bestLen && run <= nb[d]) { bestLen = run; bestEnd = t; }
        } else run = 0;
      }
      if (bestLen == 0) {
        w.full[d] = true;
        w.lo[d] = boxMin[d];
        w.hi[d] = boxMin[d] + L[d];
      } else {
        const long s = bestEnd + 1; // first occupied after the gap
        const long len = nb[d] - bestLen;
        w.lo[d] = boxMin[d] + s * bs[d];
        w.hi[d] = boxMin[d] + (s + len) * bs[d];
        if (w.lo[d] >= boxMin[d] + L[d]) { w.lo[d] -= L[d]; w.hi[d] -= L[d]; }
      }
    }
    out.push_back(w);
    nl++;
  }
  // assign seeds to the component of their block
  for (size_t s = 0; s < seeds.size(); s++) {
    long c[3];
    for (int d = 0; d < 3; d++)
      c[d] = std::min(nb[d] - 1, (long)std::floor(pymod(seeds[s].x[d] - boxMin[d], L[d]) / bs[d]));
    out[label[at(c[0], c[1], c[2])]].seeds.push_back((int)s);
  }
  return out;
}

WGrid gridFor(const Window &w, const A3 &frameOrigin, const L3 &dims, const A3 &h, double shift) {
  WGrid g;
  g.dims = dims;
  g.h = h;
  g.shift = shift;
  for (int d = 0; d < 3; d++) {
    if (w.full[d]) { g.full[d] = true; g.lo[d] = 0; g.n[d] = dims[d]; continue; }
    const long lo = (long)std::floor((w.lo[d] - frameOrigin[d]) / h[d] - shift);
    const long hi = (long)std::ceil((w.hi[d] - frameOrigin[d]) / h[d] - shift);
    if (hi - lo >= dims[d]) { g.full[d] = true; g.lo[d] = 0; g.n[d] = dims[d]; }
    else { g.lo[d] = lo; g.n[d] = hi - lo; }
  }
  return g;
}

// Per-axis margins: field exact for local i in [r, n-r); an event (uses i+1)
// in [r, n-r-1); detection interior further inside by rc cells.
struct Margins {
  L3 r{}, rc{};
};
// 0: not exact, 1: band, 2: interior. side: -1 low, +1 high (band only)
int regionOf(const WGrid &g, const Margins &m, int d, long i, int &side) {
  side = 0;
  if (g.full[d]) return 2;
  if (i < m.r[d] || i >= g.n[d] - m.r[d] - 1) return 0;
  if (i < m.r[d] + m.rc[d]) { side = -1; return 1; }
  if (i >= g.n[d] - m.r[d] - 1 - m.rc[d]) { side = 1; return 1; }
  return 2;
}

struct Flags {
  std::array<std::array<bool, 2>, 3> f{};
  bool any() const {
    for (auto &a : f) if (a[0] || a[1]) return true;
    return false;
  }
  void set(int d, int side) { f[d][side < 0 ? 0 : 1] = true; }
  void merge(const Flags &o) {
    for (int d = 0; d < 3; d++) for (int s = 0; s < 2; s++) f[d][s] = f[d][s] || o.f[d][s];
  }
};

// Connected components of event cells in one slice, in the reference's node
// order (raster order of the remaining axes, lower axis outer). Neighbours are
// pairs within `radius` Angstrom; periodic on axes flagged periodic.
struct SliceComp {
  std::vector<std::array<double, 2>> uv; // unwrapped global (u, v) index of members, node order
};
std::vector<SliceComp> sliceComponents(const std::vector<std::array<long, 2>> &cells, // local (iu, iv)
                                       long nu, long nv, bool periodicU, bool periodicV,
                                       double hu, double hv, double radius, bool eightConn) {
  std::vector<int> grid((size_t)(nu * nv), -1);
  for (size_t e = 0; e < cells.size(); e++) grid[(size_t)(cells[e][0] * nv + cells[e][1])] = (int)e;
  std::vector<std::array<long, 2>> offs;
  if (eightConn) {
    for (long a = -1; a <= 1; a++)
      for (long b = -1; b <= 1; b++)
        if (a || b) offs.push_back({{a, b}});
  } else {
    const long ru = (long)std::floor(radius / hu) + 1, rv = (long)std::floor(radius / hv) + 1;
    for (long a = -ru; a <= ru; a++)
      for (long b = -rv; b <= rv; b++) {
        if (!a && !b) continue;
        const double du = a * hu, dv = b * hv;
        if (du * du + dv * dv <= radius * radius) offs.push_back({{a, b}});
      }
  }
  std::vector<int> label(cells.size(), -1);
  std::vector<std::array<long, 2>> unwrapped(cells.size());
  int nl = 0;
  for (size_t e0 = 0; e0 < cells.size(); e0++) {
    if (label[e0] >= 0) continue;
    label[e0] = nl;
    unwrapped[e0] = cells[e0];
    std::deque<size_t> q{e0};
    while (!q.empty()) {
      const size_t e = q.front();
      q.pop_front();
      for (const auto &o : offs) {
        long a = cells[e][0] + o[0], b = cells[e][1] + o[1];
        if (periodicU) a = imod(a, nu);
        else if (a < 0 || a >= nu) continue;
        if (periodicV) b = imod(b, nv);
        else if (b < 0 || b >= nv) continue;
        const int f = grid[(size_t)(a * nv + b)];
        if (f < 0 || label[f] >= 0) continue;
        label[f] = nl;
        unwrapped[f] = {{unwrapped[e][0] + o[0], unwrapped[e][1] + o[1]}};
        q.push_back(f);
      }
    }
    nl++;
  }
  std::vector<SliceComp> comps(nl);
  for (size_t e = 0; e < cells.size(); e++)
    comps[label[e]].uv.push_back({{(double)unwrapped[e][0], (double)unwrapped[e][1]}});
  return comps;
}

// -------------------------------------------------- basal / axial phase ----
struct PRec {
  int axis;
  long slice;
  A3 pos;
  std::string kind;
  std::array<int, 4> w;
  A3 b;
  std::vector<double> radii;
  double ampMin, stepMax;
  int window;
};

struct PhaseGeom {
  A3 unit;
  double a;
  L3 dims;
  A3 h;
  std::array<A3, 4> G;
  std::array<A3, 3> primitive;
};

// Grid nodes per axis. Reference ("box"): ceil(L / (a/3)), so the spacing
// depends on the box length. "lattice": a whole number of nodes per crystal
// repeat, ceil(unit / (a/3)) per cell, so node positions relative to the
// lattice do not depend on how many cells the box holds.
// In lattice mode the in-plane counts per cell are even, so the C-centring
// translation (a/2, sqrt(3)a/2, 0) of the orthohexagonal cell is a whole
// number of nodes: every lattice translation then maps the grid onto itself
// and the result does not depend on which lattice site anchors it.
long gridDims(double L, double unitLen, double a, bool lattice, int axis) {
  if (!lattice) return (long)std::ceil(L / (a / 3));
  const long cells = std::max(1L, std::lround(L / unitLen));
  long per = (long)std::ceil(unitLen / (a / 3) - 1e-9);
  if (axis < 2 && per % 2) per++;
  return cells * per;
}

PhaseGeom phaseGeom(const A3 &L, const A3 &unit, bool lattice) {
  PhaseGeom pg;
  pg.unit = unit;
  pg.a = unit[0];
  for (int d = 0; d < 3; d++) {
    pg.dims[d] = gridDims(L[d], unit[d], unit[0], lattice, d);
    pg.h[d] = L[d] / pg.dims[d];
  }
  const double A = unit[0] / 2, B = unit[1] / 6, D = unit[1] / 3, E = unit[2] / 2;
  pg.primitive = {{A3{{A, B, 0}}, A3{{0, D, 0}}, A3{{0, 0, E}}}};
  // basis = inv(primitive).T
  const A3 b0{{1 / A, 0, 0}}, b1{{-B / (A * D), 1 / D, 0}}, b2{{0, 0, 1 / E}};
  for (int d = 0; d < 3; d++) {
    pg.G[0][d] = 2 * PI * b0[d];
    pg.G[1][d] = 2 * PI * b1[d];
    pg.G[2][d] = 2 * PI * (b0[d] + b1[d]);
    pg.G[3][d] = 2 * PI * b2[d];
  }
  return pg;
}

std::string classify(const std::array<int, 4> &w, const A3 &b, double a, bool axial) {
  std::string kind = "other";
  const double nb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
  if (w[3] == 0 && isclose(nb, a / std::sqrt(3.0), 0.005)) kind = "basal_partial";
  if (w[3] == 0 && isclose(nb, a, 0.005)) kind = "a";
  if (axial && w[3]) {
    const double lateral = std::sqrt(b[0] * b[0] + b[1] * b[1]);
    if (std::abs(w[3]) == 1) {
      if (isclose(lateral, 0, 1e-5)) kind = "c/2";
      else if (isclose(lateral, a / std::sqrt(3.0), 0.005)) kind = "c/2+p";
    } else if (std::abs(w[3]) == 2) {
      if (isclose(lateral, 0, 1e-5)) kind = "c";
      else if (isclose(lateral, a, 0.005)) kind = "c+a";
    }
  }
  return kind;
}

// The reference's phase_scan on one window for one (shift, width), both the
// basal (axial=false) and the axial event sets. Returns band flags.
Flags phaseScanWindow(const CellList &cl, const PhaseGeom &pg, const Window &win, int wi,
                      double shift, double sigma, bool oracle, std::vector<PRec> &basal,
                      std::vector<PRec> *axial, size_t &gridPoints, const A3 &frameOrigin) {
  Flags flags;
  WGrid g = gridFor(win, frameOrigin, pg.dims, pg.h, shift);
  gridPoints += g.size();
  const double a = pg.a;
  std::vector<std::vector<cd>> f;
  deposit(cl, g, 5,
          [&](int i, std::vector<cd> &wv) {
            const A3 &p = cl.p[i];
            for (int j = 0; j < 4; j++)
              wv[j + 1] = std::exp(cd(0, p[0] * pg.G[j][0] + p[1] * pg.G[j][1] + p[2] * pg.G[j][2]));
          },
          f);
  Margins m;
  for (int d = 0; d < 3; d++) {
    const double sd = sigma * a / pg.h[d];
    const auto w = gaussKernel(sd);
    m.r[d] = kernelRadius(sd);
    m.rc[d] = (long)std::ceil(2.25 * a / pg.h[d]) + 2;
    for (auto &comp : f) smoothAxis(comp, g, d, w);
  }
  const size_t N = g.size();
  for (size_t q = 0; q < N; q++) {
    const double den = std::max(f[0][q].real(), 1e-12);
    for (int j = 1; j < 5; j++) f[j][q] /= den;
  }
  auto field = [&](int comp) { return [&f, comp](size_t q) { return f[comp + 1][q]; }; };
  // phase steps along each axis (the reference's du / dv arrays)
  std::array<std::array<std::vector<double>, 4>, 3> S;
  for (int d = 0; d < 3; d++)
    for (int comp = 0; comp < 4; comp++) {
      auto &s = S[d][comp];
      s.assign(N, 0.0);
      const auto &F = f[comp + 1];
      for (long i = 0; i < g.n[0]; i++)
        for (long j = 0; j < g.n[1]; j++)
          for (long k = 0; k < g.n[2]; k++) {
            L3 e{{i, j, k}};
            e[d] += 1;
            if (e[d] >= g.n[d]) {
              if (!g.full[d]) continue;
              e[d] = 0;
            }
            s[g.at(i, j, k)] = argStep(F[g.at(e[0], e[1], e[2])], F[g.at(i, j, k)]);
          }
    }
  // events
  const int nPts = 64;
  std::vector<double> theta(nPts);
  for (int i = 0; i < nPts; i++) theta[i] = i * (2 * PI / nPts);
  for (int axis = 0; axis < 3; axis++) {
    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
    const int d1 = std::min(u, v), d2 = std::max(u, v);
    for (long k = 0; k < g.n[axis]; k++) {
      int side;
      const int rk = regionOf(g, m, axis, k, side);
      if (rk == 0) continue;
      std::vector<std::array<long, 2>> evB, evA; // (local u, local v)
      for (long i1 = 0; i1 < g.n[d1]; i1++)
        for (long i2 = 0; i2 < g.n[d2]; i2++) {
          L3 c;
          c[axis] = k;
          c[d1] = i1;
          c[d2] = i2;
          int s1, s2;
          const int r1 = regionOf(g, m, d1, i1, s1), r2 = regionOf(g, m, d2, i2, s2);
          if (!r1 || !r2) continue;
          auto idx = [&](long du, long dv) {
            L3 e = c;
            e[u] += du;
            e[v] += dv;
            if (g.full[u]) e[u] = imod(e[u], g.n[u]);
            if (g.full[v]) e[v] = imod(e[v], g.n[v]);
            return g.at(e[0], e[1], e[2]);
          };
          const size_t q00 = idx(0, 0), q10 = idx(1, 0), q01 = idx(0, 1), q11 = idx(1, 1);
          bool eb = false, ea = false;
          (void)q11;
          for (int comp = 0; comp < 4; comp++) {
            const double curl = S[u][comp][q00] + S[v][comp][q10] - S[u][comp][q01] - S[v][comp][q00];
            if (std::fabs(curl) > PI) {
              ea = true;
              if (comp < 3) eb = true;
            }
          }
          if (!(axial ? ea : eb)) continue;
          if (rk == 1 || r1 == 1 || r2 == 1) {
            if (rk == 1) flags.set(axis, side);
            if (r1 == 1) flags.set(d1, s1);
            if (r2 == 1) flags.set(d2, s2);
            continue;
          }
          const std::array<long, 2> cuv{{c[u], c[v]}};
          if (axial) evA.push_back(cuv);
          if (eb) evB.push_back(cuv);
        }
      for (int mode = 0; mode < (axial ? 2 : 1); mode++) {
        const auto &ev = mode == 0 ? evB : evA;
        if (ev.empty()) continue;
        const bool perU = g.full[u] && !oracle, perV = g.full[v] && !oracle;
        auto comps = sliceComponents(ev, g.n[u], g.n[v], perU, perV, pg.h[u], pg.h[v], 1.15 * a, false);
        for (const auto &cp : comps) {
          A3 loc;
          loc[axis] = (double)(g.lo[axis] + k);
          double su = 0, sv = 0;
          for (const auto &e : cp.uv) {
            su += ((e[0] + g.lo[u]) + 0.5) * pg.h[u];
            sv += ((e[1] + g.lo[v]) + 0.5) * pg.h[v];
          }
          loc[u] = su / cp.uv.size() / pg.h[u];
          loc[v] = sv / cp.uv.size() / pg.h[v];
          if (g.full[u] && !oracle) loc[u] = pymod(loc[u], (double)pg.dims[u]);
          if (g.full[v] && !oracle) loc[v] = pymod(loc[v], (double)pg.dims[v]);
          if (oracle) {
            bool seam = false;
            for (int d : {u, v})
              if (loc[d] * pg.h[d] < 3 * a || (pg.dims[d] - loc[d]) * pg.h[d] < 3 * a) seam = true;
            if (seam) continue;
          }
          std::vector<std::pair<double, std::array<int, 4>>> meas;
          double ampMin = std::numeric_limits<double>::infinity(), stepMax = 0;
          for (double radius : {1.25, 1.75, 2.25}) {
            std::array<std::vector<cd>, 4> vals;
            for (int comp = 0; comp < 4; comp++) vals[comp].resize(nPts);
            for (int t = 0; t < nPts; t++) {
              A3 x = loc;
              x[u] += a * radius * std::cos(theta[t]) / pg.h[u];
              x[v] += a * radius * std::sin(theta[t]) / pg.h[v];
              for (int comp = 0; comp < 4; comp++) vals[comp][t] = interp(g, x, field(comp));
            }
            std::array<int, 4> w;
            double minAbs = std::numeric_limits<double>::infinity(), maxStep = 0;
            for (int comp = 0; comp < 4; comp++) {
              double s = 0;
              for (int t = 0; t < nPts; t++) {
                const double st = argStep(vals[comp][(t + 1) % nPts], vals[comp][t]);
                s += st;
                maxStep = std::max(maxStep, std::fabs(st));
                minAbs = std::min(minAbs, std::abs(vals[comp][t]));
              }
              w[comp] = (int)std::nearbyint(s / (2 * PI));
            }
            const bool valid = w[2] == w[0] + w[1] && minAbs > 0.12 && maxStep < 1.2;
            if (valid && (w[0] || w[1] || w[2] || w[3])) {
              meas.push_back({radius, w});
              ampMin = std::min(ampMin, minAbs);
              stepMax = std::max(stepMax, maxStep);
            }
          }
          if (meas.size() < 2) continue;
          bool same = true;
          for (const auto &mm : meas) same = same && mm.second == meas[0].second;
          if (!same) continue;
          PRec rec;
          rec.axis = axis;
          rec.slice = g.lo[axis] + k;
          rec.w = meas[0].second;
          for (int d = 0; d < 3; d++)
            rec.b[d] = rec.w[0] * pg.primitive[0][d] + rec.w[1] * pg.primitive[1][d] +
                       rec.w[3] * pg.primitive[2][d];
          rec.kind = classify(rec.w, rec.b, a, mode == 1);
          for (int d = 0; d < 3; d++) {
            rec.pos[d] = roundTo((loc[d] + shift) * pg.h[d], 1000);
            rec.b[d] = roundTo(rec.b[d], 10000);
          }
          for (const auto &mm : meas) rec.radii.push_back(mm.first);
          rec.ampMin = ampMin;
          rec.stepMax = stepMax;
          rec.window = wi;
          (mode == 0 ? basal : *axial).push_back(rec);
        }
      }
    }
  }
  return flags;
}

struct Track {
  int axis;
  std::string kind;
  std::array<int, 4> w;
  A3 b;
  double span;
  std::vector<A3> points;
  std::vector<long> slices;
  std::vector<double> ampMin, stepMax;
  std::vector<std::vector<double>> radii;
  std::vector<std::array<double, 3>> support; // nearest match in the other settings
  int window;
};

double dist(const A3 &x, const A3 &y) {
  const double a = x[0] - y[0], b = x[1] - y[1], c = x[2] - y[2];
  return std::sqrt(a * a + b * b + c * c);
}

// The reference's tracks(): settings order (0.5,0) (0.5,.5) (0.7,0) (0.7,.5)
using Sixths = std::array<int, 3>;
using Waves = std::array<cd, 6>;
const std::array<Sixths, 6> rimReflections{{
    {{2, 0, 0}}, {{1, 3, 0}}, {{1, -3, 0}}, {{0, 0, 2}}, {{2, 0, -2}}, {{-2, 0, -2}}
}};

struct RimPhase {
  const CellList &atoms;
  const A3 &unit;
  std::unordered_map<int, Waves> cache;

  std::array<Waves, 2> sample(const A3 &q) {
    const double a = unit[0];
    A3 lo, hi;
    for (int d = 0; d < 3; ++d) {
      lo[d] = q[d] - 2.1*a;
      hi[d] = q[d] + 2.1*a;
    }
    std::array<Waves, 2> z{};
    double weight[2]{};
    atoms.visit(lo, hi, {{false, false, false}}, [&](int i, const A3 &x) {
      double dist = 0;
      for (int d = 0; d < 3; ++d) dist += (x[d]-q[d])*(x[d]-q[d])/(a*a);
      if (dist > 2.1*2.1) return;
      auto entry = cache.emplace(i, Waves{});
      auto &val = entry.first->second;
      if (entry.second) for (size_t k = 0; k < val.size(); ++k) {
        double phase = 0;
        for (int d = 0; d < 3; ++d)
          phase += rimReflections[k][d]*atoms.p[i][d]/unit[d];
        val[k] = std::polar(1., 2*PI*phase);
      }
      for (int s = 0; s < 2; ++s) {
        const double width = s ? .7 : .5;
        if (dist > 9*width*width) continue;
        const double w = std::exp(-.5*dist/(width*width));
        weight[s] += w;
        for (size_t k = 0; k < val.size(); ++k) z[s][k] += w*val[k];
      }
    });
    for (int s = 0; s < 2; ++s)
      if (weight[s] > 0) for (auto &v : z[s]) v /= weight[s];
    return z;
  }

  bool circle(const A3 &center, const A3 &u, const A3 &v, double radius, Sixths &b) {
    if (radius + 2.1*unit[0] >= .5 * *std::min_element(atoms.L.begin(), atoms.L.end())) return false;
    std::array<Waves, 2> first{}, prev{};
    double total[2][6]{};
    bool good[2][6];
    for (auto &row : good) std::fill(row,row+6,true);
    for (int j = 0; j <= 96; ++j) {
      const double angle = 2*PI*j/96;
      A3 q=center;
      for (int d=0; d<3; ++d)
        q[d]+=radius*(u[d]*std::cos(angle)+v[d]*std::sin(angle));
      const auto z = j == 96 ? first : sample(q);
      if (!j) first = z;
      for (int s = 0; s < 2; ++s) for (int k = 0; k < 6; ++k) {
        const double step = j ? argStep(z[s][k],prev[s][k]) : 0.;
        good[s][k] &= std::abs(z[s][k]) >= .15 && std::abs(step) <= .75*PI;
        total[s][k] += step;
      }
      prev = z;
    }
    for (int s = 0; s < 2; ++s) {
      int w[6];
      for (int k = 0; k < 6; ++k) w[k] = std::lround(total[s][k]/(2*PI));
      Sixths v{{3*w[0], w[1]-w[2], 3*w[3]}};
      for (int k = 0; k < 6; ++k)
        good[s][k] &= std::inner_product(v.begin(), v.end(), rimReflections[k].begin(), 0) == 6*w[k];
      if (!good[s][0] || !good[s][1] || !good[s][2] || !good[s][3] || !(good[s][4] || good[s][5])) return false;
      if (s && b != v) return false;
      b = v;
    }
    return true;
  }

  bool winding(const A3 &center,double radius,double angle,double fraction,Sixths &b) {
    A3 radial{{std::cos(angle),std::sin(angle),0}}, base=center;
    for (int d=0;d<3;++d) base[d]+=radius*radial[d];
    return circle(base,radial,{{0,0,1}},fraction*radius,b);
  }
};


// Resample the continuous density on the actual track, without interpolation
// from the extraction grid. Two additional axial reflections test aliasing.
void spanCheck(Json &out,RimPhase &phase,const Track &track,const A3 &origin) {
  A3 u{},v{};
  u[(track.axis+1)%3]=1;
  v[(track.axis+2)%3]=1;
  out.o<<"[";
  for (size_t j=0;j<track.points.size();++j) {
    if (j) out.o<<',';
    A3 center=track.points[j];
    for (int d=0;d<3;++d) center[d]-=origin[d];
    out.o<<'[';
    int k=0;
    for (double radius:{1.25,1.75,2.25}) {
      if (k++) out.o<<',';
      Sixths measured{};
      if (phase.circle(center,u,v,radius*phase.unit[0],measured)) out.ivec(measured);
      else out.o<<"null";
    }
    out.o<<']';
  }
  out.o<<']';
}

std::vector<Track> tracks(const std::array<std::vector<PRec>, 4> &settings, double a,
                          const std::set<std::string> &kinds) {
  // index: 0 -> (0.5, 0), 1 -> (0.7, 0), 2 -> (0.5, 0.5), 3 -> (0.7, 0.5)
  std::set<std::pair<int, std::array<int, 4>>> keys;
  for (const auto &r : settings[0])
    if (kinds.count(r.kind)) keys.insert({r.axis, r.w});
  std::vector<Track> result;
  for (const auto &key : keys) {
    std::vector<const PRec *> base;
    for (const auto &r : settings[0])
      if (r.axis == key.first && r.w == key.second) base.push_back(&r);
    const size_t nb = base.size();
    std::vector<bool> keep(nb, true);
    std::vector<std::array<double, 3>> support(nb);
    for (int s = 1; s < 4; s++) {
      std::vector<const PRec *> cand;
      for (const auto &r : settings[s])
        if (r.axis == key.first && r.w == key.second) cand.push_back(&r);
      for (size_t i = 0; i < nb; i++) {
        double best = std::numeric_limits<double>::infinity();
        for (auto *c : cand) best = std::min(best, dist(c->pos, base[i]->pos));
        support[i][s - 1] = best;
        if (!(best < a)) keep[i] = false;
      }
    }
    std::vector<int> keepIdx;
    for (size_t i = 0; i < nb; i++)
      if (keep[i]) keepIdx.push_back((int)i);
    std::set<long> slices;
    for (int i : keepIdx) slices.insert(base[i]->slice);
    std::vector<std::vector<int>> paths;
    std::vector<std::pair<int, int>> last; // (record index, path index) in insertion order
    for (long k : slices) {
      std::vector<int> current;
      for (int i : keepIdx)
        if (base[i]->slice == k) current.push_back(i);
      std::vector<int> previous;
      if (!last.empty() && base[last.front().first]->slice == k - 1)
        for (auto &pr : last) previous.push_back(pr.first);
      std::vector<std::pair<int, int>> next;
      for (int i : current) {
        int best = -1;
        if (!previous.empty()) {
          size_t jm = 0;
          double dmin = std::numeric_limits<double>::infinity();
          for (size_t t = 0; t < previous.size(); t++) {
            const double d = dist(base[previous[t]]->pos, base[i]->pos);
            if (d < dmin) { dmin = d; jm = t; }
          }
          const int j = previous[jm];
          size_t bm = 0;
          double bmin = std::numeric_limits<double>::infinity();
          for (size_t t = 0; t < current.size(); t++) {
            const double d = dist(base[current[t]]->pos, base[j]->pos);
            if (d < bmin) { bmin = d; bm = t; }
          }
          if (dmin < a && current[bm] == i)
            for (auto &pr : last)
              if (pr.first == j) best = pr.second;
        }
        if (best < 0) {
          paths.emplace_back();
          best = (int)paths.size() - 1;
        }
        paths[best].push_back(i);
        next.push_back({i, best});
      }
      last = next;
    }
    for (const auto &path : paths) {
      const double span = std::fabs(base[path.back()]->pos[key.first] - base[path.front()]->pos[key.first]);
      if (span < 2 * a) continue;
      Track t;
      t.axis = key.first;
      t.kind = base[path.front()]->kind;
      t.w = key.second;
      t.b = base[path.front()]->b;
      t.span = roundTo(span, 1000);
      t.window = base[path.front()]->window;
      for (int i : path) {
        t.points.push_back(base[i]->pos);
        t.slices.push_back(base[i]->slice);
        t.ampMin.push_back(base[i]->ampMin);
        t.stepMax.push_back(base[i]->stepMax);
        t.radii.push_back(base[i]->radii);
        t.support.push_back(support[i]);
      }
      result.push_back(t);
    }
  }
  return result;
}

// ------------------------------------------------------------ prismatic ----
struct PrRow {
  int variant;
  int setting; // 0: (0, 0.67), 1: (0.5, 0.85)
  int sign;
  A3 pos;
  std::vector<double> radii;
  double ampMin;
  int window;
  long k;
};

// The reference's _registry_variants on the given atoms (box frame, wrapped).
std::vector<int> registryVariants(const CellList &cl, const std::vector<int> &atoms, double a,
                                  std::array<long, 3> &hitsOut) {
  std::array<long, 3> hits{{0, 0, 0}};
  const A3 &L = cl.L;
  const double R = 1.5 * a;
  for (int i : atoms) {
    const A3 &x = cl.p[i];
    std::vector<std::pair<double, A3>> nb;
    A3 lo{{x[0] - R, x[1] - R, x[2] - R}}, hi{{x[0] + R, x[1] + R, x[2] + R}};
    cl.visit(lo, hi, B3{{false, false, false}}, [&](int j, const A3 &y) {
      A3 d{{y[0] - x[0], y[1] - x[1], y[2] - x[2]}};
      for (int t = 0; t < 3; t++) d[t] -= L[t] * std::nearbyint(d[t] / L[t]);
      nb.push_back({std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), d});
    });
    std::sort(nb.begin(), nb.end(), [](const auto &p, const auto &q) { return p.first < q.first; });
    if (nb.size() > 16) nb.resize(16); // cKDTree.query(k=16) includes the atom itself
    for (const auto &pr : nb) {
      const double d = pr.first;
      const A3 &v = pr.second;
      if (!(d > 0.62 * a && d < 1.12 * a && std::fabs(v[2]) < 0.12 * a)) continue;
      for (int variant = 0; variant < 3; variant++) {
        const double ang = variant * PI / 3;
        const double along = v[0] * std::cos(ang) + v[1] * std::sin(ang);
        const double across = v[0] * -std::sin(ang) + v[1] * std::cos(ang);
        if (std::fabs(along) < 0.18 * a && across > 0.65 * a) hits[variant]++;
      }
    }
  }
  hitsOut = hits;
  std::vector<int> out;
  for (int v = 0; v < 3; v++)
    if (hits[v] >= 4) out.push_back(v);
  return out;
}

Flags prismScanWindow(const CellList &cl, const A3 &L, const A3 &unit, const A3 &boxMin,
                      const Window &win, int wi, int variant, int setting, bool oracle, bool lattice,
                      std::vector<PrRow> &rows, size_t &gridPoints) {
  Flags flags;
  const double a = unit[0], ay = unit[1], c = unit[2];
  const double shift = setting == 0 ? 0.0 : 0.5, sigma = setting == 0 ? 0.67 : 0.85;
  const int normal[3][2] = {{0, 2}, {-1, 1}, {-1, -1}};
  const int tangent[3][2] = {{2, 0}, {1, 3}, {-1, 3}};
  std::array<A3, 3> G;
  G[0] = {{2 * PI * (normal[variant][0] / a), 2 * PI * (normal[variant][1] / ay), 2 * PI * 0.0}};
  G[1] = {{2 * PI * (tangent[variant][0] / a), 2 * PI * (tangent[variant][1] / ay), 2 * PI * 0.0}};
  G[2] = {{0, 0, 2 * PI * (2 / c)}};
  L3 dims;
  A3 h;
  for (int d = 0; d < 3; d++) {
    dims[d] = gridDims(L[d], unit[d], a, lattice, d);
    h[d] = L[d] / dims[d];
  }
  WGrid g = gridFor(win, boxMin, dims, h, shift);
  gridPoints += g.size();
  std::vector<std::vector<cd>> f;
  deposit(cl, g, 4,
          [&](int i, std::vector<cd> &wv) {
            const A3 &p = cl.p[i];
            for (int j = 0; j < 3; j++)
              wv[j + 1] = std::exp(cd(0, p[0] * G[j][0] + p[1] * G[j][1] + p[2] * G[j][2]));
          },
          f);
  Margins m;
  for (int d = 0; d < 3; d++) {
    const double sd = sigma * a / h[d];
    const auto w = gaussKernel(sd);
    m.r[d] = kernelRadius(sd);
    m.rc[d] = (long)std::ceil(2.5 * a / h[d]) + 2;
    for (auto &comp : f) smoothAxis(comp, g, d, w);
  }
  for (size_t q = 0; q < g.size(); q++) {
    const double den = std::max(f[0][q].real(), 1e-12);
    for (int j = 1; j < 4; j++) f[j][q] /= den;
  }
  const int axis = 2, u = 0, v = 1;
  const int nPts = 48;
  std::vector<double> theta(nPts);
  for (int i = 0; i < nPts; i++) theta[i] = i * (2 * PI / nPts);
  const auto &F = f[1];
  for (long k = 0; k < g.n[axis]; k++) {
    int side;
    const int rk = regionOf(g, m, axis, k, side);
    if (rk == 0) continue;
    std::array<std::vector<std::array<long, 2>>, 2> ev; // sign -1, +1
    for (long i = 0; i < g.n[u]; i++)
      for (long j = 0; j < g.n[v]; j++) {
        int s1, s2;
        const int r1 = regionOf(g, m, u, i, s1), r2 = regionOf(g, m, v, j, s2);
        if (!r1 || !r2) continue;
        const long i1 = g.full[u] ? imod(i + 1, g.n[u]) : i + 1;
        const long j1 = g.full[v] ? imod(j + 1, g.n[v]) : j + 1;
        const size_t q00 = g.at(i, j, k), q10 = g.at(i1, j, k), q01 = g.at(i, j1, k), q11 = g.at(i1, j1, k);
        const double curl = argStep(F[q10], F[q00]) + argStep(F[q11], F[q10]) - argStep(F[q11], F[q01]) -
                            argStep(F[q01], F[q00]);
        if (!(std::fabs(curl) > PI)) continue;
        if (rk == 1 || r1 == 1 || r2 == 1) {
          if (rk == 1) flags.set(axis, side);
          if (r1 == 1) flags.set(u, s1);
          if (r2 == 1) flags.set(v, s2);
          continue;
        }
        ev[curl > 0 ? 1 : 0].push_back({{i, j}});
      }
    for (int si = 0; si < 2; si++) {
      const int sign = si == 0 ? -1 : 1;
      if (ev[si].empty()) continue;
      const bool perU = g.full[u] && !oracle, perV = g.full[v] && !oracle;
      auto comps = sliceComponents(ev[si], g.n[u], g.n[v], perU, perV, h[u], h[v], 0, true);
      for (const auto &cp : comps) {
        A3 center;
        center[axis] = (double)(g.lo[axis] + k);
        double su = 0, sv = 0;
        for (const auto &e : cp.uv) { su += e[0]; sv += e[1]; }
        center[u] = su / cp.uv.size() + 0.5 + g.lo[u];
        center[v] = sv / cp.uv.size() + 0.5 + g.lo[v];
        if (g.full[u] && !oracle) center[u] = pymod(center[u], (double)dims[u]);
        if (g.full[v] && !oracle) center[v] = pymod(center[v], (double)dims[v]);
        std::vector<double> good;
        double ampMin = std::numeric_limits<double>::infinity();
        for (double radius : {1.5, 2.0, 2.5}) {
          std::array<std::vector<cd>, 3> vals;
          for (int comp = 0; comp < 3; comp++) vals[comp].resize(nPts);
          for (int t = 0; t < nPts; t++) {
            A3 x = center;
            x[u] += radius * a * std::cos(theta[t]) / h[u];
            x[v] += radius * a * std::sin(theta[t]) / h[v];
            for (int comp = 0; comp < 3; comp++)
              vals[comp][t] = interp(g, x, [&f, comp](size_t q) { return f[comp + 1][q]; });
          }
          int w[3];
          double minAbs = std::numeric_limits<double>::infinity(), maxStep = 0;
          for (int comp = 0; comp < 3; comp++) {
            double s = 0;
            for (int t = 0; t < nPts; t++) {
              const double st = argStep(vals[comp][(t + 1) % nPts], vals[comp][t]);
              s += st;
              maxStep = std::max(maxStep, std::fabs(st));
              minAbs = std::min(minAbs, std::abs(vals[comp][t]));
            }
            w[comp] = (int)std::nearbyint(s / (2 * PI));
          }
          if (w[0] == sign && w[1] == 0 && w[2] == 0 && minAbs > 0.10 && maxStep < 1.2) {
            good.push_back(radius);
            ampMin = std::min(ampMin, minAbs);
          }
        }
        if (good.size() < 2) continue;
        PrRow row;
        row.variant = variant;
        row.setting = setting;
        row.sign = sign;
        for (int d = 0; d < 3; d++) row.pos[d] = roundTo((center[d] + shift) * h[d], 100);
        row.radii = good;
        row.ampMin = ampMin;
        row.window = wi;
        row.k = g.lo[axis] + k;
        rows.push_back(row);
      }
    }
  }
  return flags;
}

struct PrTrack {
  int variant, sign;
  std::vector<A3> points;
  int window;
};

// The reference's hcp_prismatic._tracks
std::vector<PrTrack> prismTracks(const std::vector<PrRow> &rows, const A3 &unit, double dz) {
  const double a = unit[0];
  std::vector<PrTrack> out;
  std::set<std::pair<int, int>> keys;
  for (const auto &r : rows) keys.insert({r.variant, r.sign});
  for (const auto &key : keys) {
    std::vector<const PrRow *> strict, loose;
    for (const auto &r : rows)
      if (r.variant == key.first && r.sign == key.second) (r.setting == 0 ? strict : loose).push_back(&r);
    if (strict.empty() || loose.empty()) continue;
    std::set<double> zs;
    for (auto *p : loose) zs.insert(p->pos[2]);
    std::vector<std::vector<const PrRow *>> current, done;
    for (double z : zs) {
      std::vector<const PrRow *> level;
      for (auto *p : loose) {
        if (p->pos[2] != z) continue;
        bool ok = false;
        for (auto *s : strict) {
          const double dx = s->pos[0] - p->pos[0], dy = s->pos[1] - p->pos[1];
          if (std::fabs(s->pos[2] - z) < 0.65 * dz && std::sqrt(dx * dx + dy * dy) < 0.75 * a) ok = true;
        }
        if (ok) level.push_back(p);
      }
      std::vector<std::vector<int>> links;
      for (const auto &t : current) {
        std::vector<int> ch;
        for (size_t j = 0; j < level.size(); j++) {
          const auto &e = t.back()->pos;
          const double dx = level[j]->pos[0] - e[0], dy = level[j]->pos[1] - e[1];
          if (0 < z - e[2] && z - e[2] < 1.5 * dz && std::sqrt(dx * dx + dy * dy) < 0.85 * a) ch.push_back((int)j);
        }
        links.push_back(ch);
      }
      std::set<int> used;
      std::vector<std::vector<const PrRow *>> active;
      for (size_t ti = 0; ti < current.size(); ti++) {
        const auto &ch = links[ti];
        int count = 0;
        if (ch.size() == 1)
          for (const auto &c : links) count += std::count(c.begin(), c.end(), ch[0]) > 0;
        if (ch.size() == 1 && count == 1) {
          current[ti].push_back(level[ch[0]]);
          used.insert(ch[0]);
          active.push_back(current[ti]);
        } else {
          done.push_back(current[ti]);
        }
      }
      current = active;
      for (size_t j = 0; j < level.size(); j++)
        if (!used.count((int)j)) current.push_back({level[j]});
    }
    for (auto &t : current) done.push_back(t);
    for (const auto &t : done) {
      if (!(t.back()->pos[2] - t.front()->pos[2] >= 2 * a)) continue;
      PrTrack tr;
      tr.variant = key.first;
      tr.sign = key.second;
      tr.window = t.front()->window;
      for (auto *p : t) tr.points.push_back(p->pos);
      out.push_back(tr);
    }
  }
  return out;
}

// -------------------------------------------------------- basal stacking ----
// scipy.signal.find_peaks(x, distance, prominence) for integer distance
std::vector<long> findPeaks(const std::vector<double> &x, long distance, double prominence) {
  const long n = (long)x.size();
  std::vector<long> peaks;
  long i = 1;
  const long imax = n - 1;
  while (i < imax) {
    if (x[i - 1] < x[i]) {
      long ahead = i + 1;
      while (ahead < imax && x[ahead] == x[i]) ahead++;
      if (x[ahead] < x[i]) {
        peaks.push_back((i + ahead - 1) / 2);
        i = ahead;
      }
    }
    i++;
  }
  // distance
  if (distance > 1 && !peaks.empty()) {
    const size_t np = peaks.size();
    std::vector<size_t> ord(np);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](size_t p, size_t q) { return x[peaks[p]] < x[peaks[q]]; });
    std::vector<bool> keep(np, true);
    for (long t = (long)np - 1; t >= 0; t--) {
      const size_t j = ord[t];
      if (!keep[j]) continue;
      for (long k = (long)j - 1; k >= 0 && peaks[j] - peaks[k] < distance; k--) keep[k] = false;
      for (size_t k = j + 1; k < np && peaks[k] - peaks[j] < distance; k++) keep[k] = false;
    }
    std::vector<long> kept;
    for (size_t j = 0; j < np; j++)
      if (keep[j]) kept.push_back(peaks[j]);
    peaks.swap(kept);
  }
  // prominence
  std::vector<long> out;
  for (long p : peaks) {
    double leftMin = x[p];
    for (long t = p; t >= 0 && x[t] <= x[p]; t--) leftMin = std::min(leftMin, x[t]);
    double rightMin = x[p];
    for (long t = p; t < n && x[t] <= x[p]; t++) rightMin = std::min(rightMin, x[t]);
    if (prominence <= x[p] - std::max(leftMin, rightMin)) out.push_back(p);
  }
  return out;
}

struct Run {
  double z;
  int length, sign;
};
struct ColumnResult {
  std::vector<Run> found;
  long resolved{0}, total{0};
  bool lowAnomaly{false}, highAnomaly{false};
};

// The reference's _aperture_runs. periodic: whole z axis (reference exactly).
// Otherwise z are unwrapped within [zlo, zhi) and edge layers are dropped.
ColumnResult apertureRuns(const std::vector<double> &qz, const std::vector<std::array<cd, 2>> &waves,
                          double boxZ, double h, long nbin, bool periodic, double zlo, double zhi) {
  ColumnResult res;
  const double dz = boxZ / nbin;
  std::vector<double> z;
  long b0 = 0, nb = nbin;
  if (periodic) {
    std::vector<double> hist(nbin, 0);
    for (double q : qz) hist[std::min((long)(q / dz), nbin - 1)] += 1;
    const auto w = gaussKernel(1.0);
    std::vector<double> smooth(nbin), tiled(3 * nbin);
    for (long i = 0; i < nbin; i++) {
      double s = 0;
      for (int k = -4; k <= 4; k++) s += w[k + 4] * hist[imod(i + k, nbin)];
      smooth[i] = s;
    }
    for (long i = 0; i < 3 * nbin; i++) tiled[i] = smooth[i % nbin];
    for (long p : findPeaks(tiled, std::max(1L, (long)(0.65 * h / dz)), 0.5))
      if (p >= nbin && p < 2 * nbin) z.push_back((p - nbin + 0.5) * dz);
  } else {
    b0 = (long)std::floor(zlo / dz);
    nb = (long)std::ceil(zhi / dz) - b0;
    std::vector<double> hist(nb, 0), smooth(nb, 0);
    for (double q : qz) {
      const long b = (long)std::floor(q / dz) - b0;
      if (b >= 0 && b < nb) hist[b] += 1;
    }
    const auto w = gaussKernel(1.0);
    for (long i = 0; i < nb; i++) {
      double s = 0;
      for (int k = -4; k <= 4; k++)
        if (i + k >= 0 && i + k < nb) s += w[k + 4] * hist[i + k];
      smooth[i] = s;
    }
    const long edge = (long)std::ceil(h / dz) + 4;
    for (long p : findPeaks(smooth, std::max(1L, (long)(0.65 * h / dz)), 0.5))
      if (p >= edge && p < nb - edge) z.push_back((b0 + p + 0.5) * dz);
  }
  std::sort(z.begin(), z.end());
  const long nz = (long)z.size();
  if (nz < 8) return res;
  std::vector<std::array<cd, 2>> phase(nz, {{cd(0, 0), cd(0, 0)}});
  std::vector<bool> valid(nz, false);
  std::vector<double> measured(z);
  std::vector<std::vector<size_t>> members(nz);
  std::vector<double> memberOffset(qz.size(), 0);
  for (size_t t = 0; t < qz.size(); t++) {
    const double q = qz[t];
    long right = (long)(std::lower_bound(z.begin(), z.end(), q) - z.begin());
    long assign;
    double distance;
    if (periodic) {
      right = right % nz;
      const long left = imod(right - 1, nz);
      const double rd = std::fabs(pymod(q - z[right] + boxZ / 2, boxZ) - boxZ / 2);
      const double ld = std::fabs(pymod(q - z[left] + boxZ / 2, boxZ) - boxZ / 2);
      assign = ld <= rd ? left : right;
      distance = std::min(ld, rd);
    } else {
      if (right == 0) { assign = 0; distance = std::fabs(q - z[0]); }
      else if (right == nz) { assign = nz - 1; distance = std::fabs(q - z[nz - 1]); }
      else {
        const double rd = std::fabs(q - z[right]), ld = std::fabs(q - z[right - 1]);
        assign = ld <= rd ? right - 1 : right;
        distance = std::min(ld, rd);
      }
    }
    if (distance < 0.35 * h) {
      members[assign].push_back(t);
      memberOffset[t] = periodic ? pymod(q - z[assign] + boxZ / 2, boxZ) - boxZ / 2 : q - z[assign];
    }
  }
  for (long k = 0; k < nz; k++) {
    if (members[k].size() < 3) continue;
    double off = 0;
    std::array<cd, 2> s{{cd(0, 0), cd(0, 0)}};
    for (size_t t : members[k]) {
      off += memberOffset[t];
      s[0] += waves[t][0];
      s[1] += waves[t][1];
    }
    const double cnt = (double)members[k].size();
    measured[k] = periodic ? pymod(z[k] + off / cnt, boxZ) : z[k] + off / cnt;
    phase[k] = {{s[0] / cnt, s[1] / cnt}};
    valid[k] = std::min(std::abs(phase[k][0]), std::abs(phase[k][1])) > 0.72;
  }
  for (auto &m : measured)
    if (periodic && m >= boxZ) m = 0.0;
  std::vector<int> signs(nz, 0);
  const long last = periodic ? nz : nz - 1;
  for (long k = 0; k < last; k++) {
    const long k1 = (k + 1) % nz;
    const double gap = periodic ? pymod(z[k1] - z[k], boxZ) : z[k1] - z[k];
    double ang[2];
    for (int j = 0; j < 2; j++) ang[j] = argStep(phase[k1][j], phase[k][j]);
    for (int sign : {-1, 1}) {
      bool ok = valid[k] && valid[k1] && gap > 0.55 * h && gap < 1.45 * h;
      for (int j = 0; j < 2 && ok; j++)
        ok = std::fabs(angleOf(std::exp(cd(0, ang[j] - sign * 2 * PI / 3)))) < 0.45;
      if (ok) signs[k] = sign;
    }
  }
  res.total = nz;
  for (int s : signs) res.resolved += s != 0;
  auto sg = [&](long i) -> int {
    if (periodic) return signs[imod(i, nz)];
    if (i < 0 || i >= last) return 0;
    return signs[i];
  };
  for (long start = 0; start < nz; start++) {
    const int sign = signs[start];
    if (!sign || sg(start - 1) != -sign || sg(start - 2) != sign) continue;
    for (int length : {2, 3, 4}) {
      bool all = true;
      for (int j = 0; j < length; j++) all = all && sg(start + j) == sign;
      if (all && sg(start + length) == -sign && sg(start + length + 1) == sign)
        res.found.push_back({periodic ? measured[start] : pymod(measured[start], boxZ), length, sign});
    }
  }
  if (!periodic)
    for (long k = 0; k + 1 < last; k++)
      if (signs[k] && signs[k] == signs[k + 1]) {
        if (k < 6) res.lowAnomaly = true;
        if (k + 1 > last - 7) res.highAnomaly = true;
      }
  return res;
}

struct Sample {
  double x, y, z;
  int length, sign;
  int window;
};

// reference: hcp_local_stacking._components
void stackingComponents(const std::vector<Sample> &samples, const A3 &box, double a, double h,
                        double cellArea, Json &js, int &unresolvedOut, std::vector<std::vector<int>> &members) {
  struct Patch {
    std::string kind;
    int sign, n;
    bool hasX, hasY;
    double cx, cy, z;
    std::vector<int> idx;
  };
  std::vector<Patch> patches;
  int unresolved = 0;
  const std::pair<int, const char *> kinds[3] = {{2, "I1"}, {3, "I2"}, {4, "E"}};
  for (const auto &kk : kinds)
    for (int sign : {-1, 1}) {
      std::vector<int> subset;
      for (size_t i = 0; i < samples.size(); i++)
        if (samples[i].length == kk.first && samples[i].sign == sign) subset.push_back((int)i);
      if (subset.size() < 4) continue;
      const size_t n = subset.size();
      std::vector<int> parent(n);
      std::iota(parent.begin(), parent.end(), 0);
      std::function<int(int)> find = [&](int x) { return parent[x] == x ? x : parent[x] = find(parent[x]); };
      bool anyEdge = false;
      for (size_t i = 0; i < n; i++)
        for (size_t j = i + 1; j < n; j++) {
          const Sample &p = samples[subset[i]], &q = samples[subset[j]];
          double d[3] = {p.x - q.x, p.y - q.y, p.z - q.z};
          for (int t = 0; t < 3; t++) d[t] -= box[t] * std::nearbyint(d[t] / box[t]);
          if (std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) > 1.5 * a) continue;
          anyEdge = true;
          if (!(std::fabs(d[2]) < 0.45 * h)) continue;
          parent[find((int)i)] = find((int)j);
        }
      if (!anyEdge) continue;
      std::map<int, std::vector<int>> comp;
      std::vector<int> rootOrder;
      for (size_t i = 0; i < n; i++) {
        const int r = find((int)i);
        if (!comp.count(r)) rootOrder.push_back(r);
        comp[r].push_back(subset[i]);
      }
      for (int r : rootOrder) {
        const auto &sel = comp[r];
        if (sel.size() < 4) continue;
        if (sel.size() < 10) unresolved++;
        Patch pt;
        pt.kind = kk.second;
        pt.sign = sign;
        pt.n = (int)sel.size();
        pt.idx = sel;
        for (int axis = 0; axis < 2; axis++) {
          cd mom(0, 0);
          for (int i : sel) mom += std::exp(cd(0, 2 * PI * (axis ? samples[i].y : samples[i].x) / box[axis]));
          mom /= (double)sel.size();
          const bool has = std::abs(mom) > 0.05;
          const double val = pymod(angleOf(mom), 2 * PI) * box[axis] / (2 * PI);
          if (axis == 0) { pt.hasX = has; pt.cx = val; }
          else { pt.hasY = has; pt.cy = val; }
        }
        cd zm(0, 0);
        for (int i : sel) zm += std::exp(cd(0, 2 * PI * samples[i].z / box[2]));
        zm /= (double)sel.size();
        pt.z = pymod(angleOf(zm), 2 * PI) * box[2] / (2 * PI);
        patches.push_back(pt);
      }
    }
  std::stable_sort(patches.begin(), patches.end(), [](const Patch &p, const Patch &q) { return p.n > q.n; });
  js.o << "[";
  for (size_t i = 0; i < patches.size(); i++) {
    const auto &p = patches[i];
    js.o << (i ? ", " : "") << "{\"fault_type\": \"" << p.kind << "\", \"handedness\": " << p.sign
         << ", \"confidence\": \"" << (p.n < 10 ? "tentative" : "resolved") << "\", \"n_samples\": " << p.n
         << ", \"area_A2\": ";
    js.num(p.n * cellArea);
    js.o << ", \"center_xy_A\": [";
    if (p.hasX) js.num(p.cx); else js.o << "null";
    js.o << ", ";
    if (p.hasY) js.num(p.cy); else js.o << "null";
    js.o << "], \"z_A\": ";
    js.num(p.z);
    js.o << ", \"sample_index\": " << i << "}";
    members.push_back(p.idx);
  }
  js.o << "]";
  unresolvedOut = unresolved;
}

// ------------------------------------------------------- all-site field ----
// reference: hcp_all_site_field.measure_all_sites
std::string allSiteField(const std::vector<double> &sv, const A3 &box, double a, double c) {
  Json js;
  const size_t n = sv.size() / 6;
  std::vector<A3> p(n), off(n);
  for (size_t i = 0; i < n; i++)
    for (int d = 0; d < 3; d++) {
      double x = pymod(sv[6 * i + d], box[d]);
      if (x >= box[d]) x = 0.0;
      p[i][d] = x;
      double o = sv[6 * i + 3 + d] - sv[6 * i + d];
      o -= box[d] * std::nearbyint(o / box[d]);
      off[i][d] = o;
    }
  CellList cl;
  cl.build(p, box, std::max(a, c) * 0.75);
  const double rCut = 1.03 * std::hypot(a / std::sqrt(3.0), c / 2);
  std::vector<int> lo, hi;
  std::vector<A3> jump;
  for (size_t i = 0; i < n; i++) {
    const A3 &x = p[i];
    cl.visit(A3{{x[0] - rCut, x[1] - rCut, x[2] - rCut}}, A3{{x[0] + rCut, x[1] + rCut, x[2] + rCut}},
             B3{{false, false, false}}, [&](int j, const A3 &) {
               if ((size_t)j <= i) return;
               A3 v;
               for (int d = 0; d < 3; d++) {
                 v[d] = p[j][d] - x[d];
                 v[d] -= box[d] * std::nearbyint(v[d] / box[d]);
               }
               if (std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) > rCut) return;
               if (!(std::fabs(std::fabs(v[2]) - c / 2) < 0.03 * c &&
                     std::fabs(std::hypot(v[0], v[1]) - a / std::sqrt(3.0)) < 0.03 * a))
                 return;
               int l = (int)i, u = j;
               if (v[2] < 0) std::swap(l, u);
               lo.push_back(l);
               hi.push_back(u);
               jump.push_back(A3{{off[u][0] - off[l][0], off[u][1] - off[l][1], off[u][2] - off[l][2]}});
             });
  }
  // the reference enumerates pairs in cKDTree order; keep a canonical order
  std::vector<size_t> ord(lo.size());
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](size_t x, size_t y) {
    return std::make_pair(std::min(lo[x], hi[x]), std::max(lo[x], hi[x])) <
           std::make_pair(std::min(lo[y], hi[y]), std::max(lo[y], hi[y]));
  });
  {
    std::vector<int> l2, h2;
    std::vector<A3> j2;
    for (size_t k : ord) { l2.push_back(lo[k]); h2.push_back(hi[k]); j2.push_back(jump[k]); }
    lo.swap(l2); hi.swap(h2); jump.swap(j2);
  }
  cd ph(0, 0);
  for (size_t i = 0; i < n; i++) ph += std::exp(cd(0, 4 * PI * p[i][2] / c));
  const double phase = angleOf(ph) * c / (4 * PI);
  const long nLayers = std::lround(2 * box[2] / c);
  std::vector<long> planes(n);
  for (size_t i = 0; i < n; i++) planes[i] = imod((long)std::nearbyint(2 * (p[i][2] - phase) / c), nLayers);
  std::array<A3, 6> variants;
  for (int k = 0; k < 6; k++) {
    const double ang = (30 + 60 * k) * PI / 180;
    variants[k] = {{std::cos(ang) * a / std::sqrt(3.0), std::sin(ang) * a / std::sqrt(3.0), 0}};
  }
  const double vnorm = a / std::sqrt(3.0);
  auto nearest = [&](const A3 &j, int &var, double &err) {
    var = 0;
    double best = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < 6; k++) {
      const double s = j[0] * variants[k][0] + j[1] * variants[k][1];
      if (s > best) { best = s; var = k; }
    }
    A3 d{{j[0] - variants[var][0], j[1] - variants[var][1], j[2] - variants[var][2]}};
    err = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / vnorm;
  };
  const size_t nb = lo.size();
  std::vector<int> var(nb);
  std::vector<double> err(nb), seed(nb);
  double maxJump = 0;
  for (size_t k = 0; k < nb; k++) {
    nearest(jump[k], var[k], err[k]);
    seed[k] = std::max(std::sqrt(off[lo[k]][0] * off[lo[k]][0] + off[lo[k]][1] * off[lo[k]][1] + off[lo[k]][2] * off[lo[k]][2]),
                       std::sqrt(off[hi[k]][0] * off[hi[k]][0] + off[hi[k]][1] * off[hi[k]][1] + off[hi[k]][2] * off[hi[k]][2])) / a;
    maxJump = std::max(maxJump, std::hypot(jump[k][0], jump[k][1]));
  }
  js.o << "{\"single_sites\": " << n << ", \"interlayer_bonds\": " << nb << ", \"layer_origin\": ";
  js.num(phase);
  js.o << ", \"max_basal_jump_A\": ";
  js.num(maxJump);
  // triangles
  std::vector<int> degree(n, 0);
  std::vector<A3> sum(n, A3{{0, 0, 0}});
  for (size_t k = 0; k < nb; k++) {
    degree[lo[k]]++;
    for (int d = 0; d < 3; d++) sum[lo[k]][d] += jump[k][d];
  }
  long full = 0, tri = 0;
  for (size_t i = 0; i < n; i++)
    if (degree[i] == 3) {
      full++;
      A3 m{{sum[i][0] / 3, sum[i][1] / 3, sum[i][2] / 3}};
      int v;
      double e;
      nearest(m, v, e);
      tri += e < 0.35;
    }
  js.o << ", \"full_triangles\": " << full << ", \"triangle_mean_matches_35pct\": " << tri;
  // depth profiles
  js.o << ", \"depth_profiles\": [";
  auto exact = [&](const A3 &q) -> long {
    long found = -1;
    double best = 0.03 * a;
    const double r = 0.03 * a;
    cl.visit(A3{{q[0] - r, q[1] - r, q[2] - r}}, A3{{q[0] + r, q[1] + r, q[2] + r}}, B3{{false, false, false}},
             [&](int j, const A3 &y) {
               const double d = dist(y, q);
               if (d < best) { best = d; found = j; }
             });
    return found;
  };
  for (int depth : {1, 2}) {
    long measured = 0, same = 0, far = 0, lin = 0;
    const double sep = 1 + 4 * depth;
    for (size_t k = 0; k < nb; k++) {
      A3 ql = p[lo[k]], qh = p[hi[k]];
      ql[2] = pymod(ql[2] - depth * c, box[2]);
      qh[2] = pymod(qh[2] + depth * c, box[2]);
      const long il = exact(ql), ih = exact(qh);
      if (il < 0 || ih < 0) continue;
      measured++;
      A3 fj{{off[ih][0] - off[il][0], off[ih][1] - off[il][1], off[ih][2] - off[il][2]}};
      int fv;
      double fe;
      nearest(fj, fv, fe);
      same += err[k] < 0.35 && fe < 0.35 && var[k] == fv;
      far += fe < 0.35;
      A3 bj;
      for (int d = 0; d < 3; d++) bj[d] = (sep * jump[k][d] - fj[d]) / (sep - 1);
      int sv2;
      double se;
      nearest(bj, sv2, se);
      lin += se < 0.35;
    }
    js.o << (depth == 2 ? ", " : "") << "{\"separation_half_layers\": " << (int)sep << ", \"measured\": " << measured
         << ", \"near_and_far_same_variant\": " << same << ", \"far_matches\": " << far
         << ", \"linear_gradient_subtracted_matches\": " << lin << "}";
  }
  js.o << "], \"sweeps\": [";
  int sw = 0;
  for (double tol : {0.20, 0.35}) {
    std::vector<size_t> sel;
    for (size_t k = 0; k < nb; k++)
      if (err[k] < tol) sel.push_back(k);
    std::set<long> layers;
    for (size_t k : sel) layers.insert(planes[lo[k]]);
    long seeded[3] = {0, 0, 0};
    const double thr[3] = {0.1, 0.15, 0.345};
    for (size_t k : sel)
      for (int t = 0; t < 3; t++) seeded[t] += seed[k] >= thr[t];
    js.o << (sw++ ? ", " : "") << "{\"rel_tol\": " << tol << ", \"matches\": " << sel.size()
         << ", \"layers\": " << layers.size() << ", \"seeded_matches\": {\"0.1\": " << seeded[0]
         << ", \"0.15\": " << seeded[1] << ", \"0.345\": " << seeded[2] << "}, \"patches\": [";
    // _patches: group lower sites by plane*6+variant, components within 1.03a in xy
    std::map<long, std::map<int, int>> groups; // key -> lower site -> bond count
    for (size_t k : sel) groups[planes[lo[k]] * 6 + var[k]][lo[k]]++;
    struct P { long key; std::vector<int> sites; long bonds; };
    std::vector<P> ps;
    for (const auto &gkv : groups) {
      if (gkv.second.size() < 3) continue;
      std::vector<int> idx;
      std::vector<int> cnt;
      for (const auto &kv : gkv.second) { idx.push_back(kv.first); cnt.push_back(kv.second); }
      const size_t m = idx.size();
      std::vector<int> parent(m);
      std::iota(parent.begin(), parent.end(), 0);
      std::function<int(int)> find = [&](int x) { return parent[x] == x ? x : parent[x] = find(parent[x]); };
      bool anyEdge = false;
      for (size_t i = 0; i < m; i++)
        for (size_t j = i + 1; j < m; j++) {
          double dx = p[idx[i]][0] - p[idx[j]][0], dy = p[idx[i]][1] - p[idx[j]][1];
          dx -= box[0] * std::nearbyint(dx / box[0]);
          dy -= box[1] * std::nearbyint(dy / box[1]);
          if (std::sqrt(dx * dx + dy * dy) <= 1.03 * a) { anyEdge = true; parent[find((int)i)] = find((int)j); }
        }
      if (!anyEdge) continue;
      std::map<int, std::vector<int>> comp;
      std::vector<int> roots;
      for (size_t i = 0; i < m; i++) {
        const int r = find((int)i);
        if (!comp.count(r)) roots.push_back(r);
        comp[r].push_back((int)i);
      }
      for (int r : roots) {
        if (comp[r].size() < 3) continue;
        P pp;
        pp.key = gkv.first;
        pp.bonds = 0;
        for (int i : comp[r]) { pp.sites.push_back(idx[i]); pp.bonds += cnt[i]; }
        ps.push_back(pp);
      }
    }
    std::stable_sort(ps.begin(), ps.end(), [](const P &x, const P &y) { return x.sites.size() > y.sites.size(); });
    for (size_t i = 0; i < ps.size(); i++) {
      const auto &pp = ps[i];
      js.o << (i ? ", " : "") << "{\"lower_layer\": " << pp.key / 6 << ", \"variant\": " << pp.key % 6
           << ", \"variant_vector\": ";
      js.vec(variants[pp.key % 6]);
      js.o << ", \"n_sites\": " << pp.sites.size() << ", \"bond_count\": " << pp.bonds << ", \"sites\": [";
      for (size_t t = 0; t < pp.sites.size(); t++) { if (t) js.o << ", "; js.vec(p[pp.sites[t]]); }
      js.o << "], \"area_A2\": ";
      js.num(pp.sites.size() * std::sqrt(3.0) * a * a / 2);
      js.o << "}";
    }
    js.o << "]}";
  }
  js.o << "]}";
  return js.o.str();
}

// ------------------------------------------------------- retained state ----
struct Kept {
  bool have{false};
  A3 L{}, boxMin{}, unit{};
  bool lattice{false};
  A3 origin{};
  CellList phase; // absolute frame, wrapped
  std::vector<long> cropRows;
  std::vector<double> cropXyz;
  std::string lastJson;
};
thread_local Kept gKept;

double segDist(const A3 &x, const A3 &p, const A3 &q, const A3 &L) {
  A3 d, r;
  for (int t = 0; t < 3; t++) {
    d[t] = q[t] - p[t];
    d[t] -= L[t] * std::nearbyint(d[t] / L[t]);
    r[t] = x[t] - p[t];
    r[t] -= L[t] * std::nearbyint(r[t] / L[t]);
  }
  const double dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  double t = dd > 0 ? (r[0] * d[0] + r[1] * d[1] + r[2] * d[2]) / dd : 0;
  t = std::min(1.0, std::max(0.0, t));
  A3 e{{r[0] - t * d[0], r[1] - t * d[1], r[2] - t * d[2]}};
  return std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
}
double polyDist(const A3 &x, const std::vector<A3> &poly, const A3 &L) {
  double best = std::numeric_limits<double>::infinity();
  if (poly.size() == 1) return segDist(x, poly[0], poly[0], L);
  for (size_t i = 0; i + 1 < poly.size(); i++) best = std::min(best, segDist(x, poly[i], poly[i + 1], L));
  return best;
}

// nearest seed (by periodic distance to the polyline) among one window's seeds
// index of the window seed nearest (periodic) to a polyline, -1 if none
int nearestSeed(const std::vector<A3> &poly, const Window &w, const std::vector<Seed> &seeds, const A3 &L) {
  int best = -1;
  double bd = std::numeric_limits<double>::infinity();
  for (int s : w.seeds) {
    const double d = polyDist(seeds[s].x, poly, L);
    if (d < bd) { bd = d; best = s; }
  }
  return best;
}

void parentOf(const std::vector<A3> &poly, const Window &w, const std::vector<Seed> &seeds, const A3 &L,
              Json &js) {
  int best = -1;
  double bd = std::numeric_limits<double>::infinity();
  for (int s : w.seeds) {
    const double d = polyDist(seeds[s].x, poly, L);
    if (d < bd) { bd = d; best = s; }
  }
  js.o << ", \"cluster\": ";
  if (best < 0) js.o << "null";
  else js.o << seeds[best].cluster;
  js.o << ", \"cluster_seed_distance_A\": ";
  if (best < 0) js.o << "null";
  else js.num(bd);
}

double phaseWindowMargin(const PhaseGeom &pg) {
  const double hmax = *std::max_element(pg.h.begin(), pg.h.end());
  return 4 * 0.85 * pg.a + 2.5 * pg.a + 4 * hmax + pg.a; // kernel + circle + stencil + slack
}

std::vector<Window> fieldWindows(const std::vector<Seed> &seeds, const A3 &L, const A3 &boxMin,
                                 double a, double margin, int mode) {
  std::vector<Window> windows;
  if (!(mode & 1)) {
    Window w;
    w.full = {{true, true, true}};
    for (int d = 0; d < 3; d++) { w.lo[d] = boxMin[d]; w.hi[d] = boxMin[d] + L[d]; }
    for (size_t s = 0; s < seeds.size(); s++) w.seeds.push_back((int)s);
    windows.push_back(w);
  } else {
    windows = seedWindows(seeds, L, boxMin, a, margin);
    mergeAll(windows, L, boxMin);
  }
  return windows;
}

bool growWindows(std::vector<Window> &windows, const std::vector<Flags> &flags, const A3 &L,
                 const A3 &boxMin, double margin, int mode, int iterations) {
  bool grow = false;
  for (size_t wi = 0; wi < windows.size(); wi++) {
    if (!flags[wi].any()) continue;
    for (int d = 0; d < 3; d++) {
      if (windows[wi].full[d]) continue;
      if (flags[wi].f[d][0]) windows[wi].lo[d] -= margin;
      if (flags[wi].f[d][1]) windows[wi].hi[d] += margin;
      if (flags[wi].f[d][0] || flags[wi].f[d][1]) {
        grow = true;
        windows[wi].grown++;
        if (windows[wi].hi[d] - windows[wi].lo[d] >= L[d]) {
          windows[wi].full[d] = true;
          windows[wi].lo[d] = boxMin[d];
          windows[wi].hi[d] = boxMin[d] + L[d];
        }
      }
    }
  }
  if (!grow || !(mode & 1) || iterations >= 40) return false;
  mergeAll(windows, L, boxMin);
  return true;
}

using PhaseRecords = std::array<std::vector<PRec>, 4>;

void scanPhaseSettings(const CellList &atoms, const PhaseGeom &pg, const std::vector<Window> &windows,
                       const A3 &origin, bool oracle, PhaseRecords &basal, PhaseRecords *axial,
                       std::vector<Flags> &flags, size_t &points) {
  const double shifts[] = {0, 0, 0.5, 0.5}, widths[] = {0.5, 0.7, 0.5, 0.7};
  for (size_t wi = 0; wi < windows.size(); ++wi)
    for (int s = 0; s < 4; ++s)
      flags[wi].merge(phaseScanWindow(atoms, pg, windows[wi], (int)wi, shifts[s], widths[s], oracle,
                                      basal[s], axial ? &(*axial)[s] : nullptr, points, origin));
}

// Reuse the perfect-mode atom index for both the search and the direct winding checks.
std::string fullBasalField(const CellList &atoms, const A3 &origin, const A3 &boxMin, const A3 &unit,
                          const std::vector<std::pair<A3, int>> &seedInput, int mode) {
  const A3 &L = atoms.L;
  const PhaseGeom pg = phaseGeom(L, unit, true);
  const double margin = phaseWindowMargin(pg);
  std::vector<Seed> seeds;
  for (const auto &s : seedInput) seeds.push_back({s.first, s.second});
  auto windows = fieldWindows(seeds, L, boxMin, pg.a, margin, mode);
  PhaseRecords basal;
  size_t points = 0;
  for (int iteration = 1; ; ++iteration) {
    for (auto &setting : basal) setting.clear();
    std::vector<Flags> flags(windows.size());
    scanPhaseSettings(atoms, pg, windows, origin, false, basal, nullptr, flags, points);
    if (!growWindows(windows, flags, L, boxMin, margin, mode, iteration)) break;
  }

  Json js;
  js.o << "{\"status\":\"evaluated\",\"mode\":\"parents_and_full_basal\",\"unit\":";
  js.vec(unit);
  js.o << ",\"box_min\":";
  js.vec(boxMin);
  js.o << ",\"lengths\":";
  js.vec(L);
  js.o << ",\"phase_grid_points_evaluated\":" << points << ",\"basal\":{\"candidates\":[";
  RimPhase phase{atoms, unit, {}};
  auto candidates = tracks(basal, pg.a, {"a"});
  for (size_t i = 0; i < candidates.size(); ++i) {
    auto &track = candidates[i];
    for (auto &p : track.points)
      for (int d = 0; d < 3; ++d) p[d] += origin[d];
    js.o << (i ? "," : "") << "{\"kind\":\"a\",\"axis\":" << track.axis << ",\"b\":";
    js.vec(track.b);
    js.o << ",\"points\":";
    js.pts(track.points);
    parentOf(track.points, windows[track.window], seeds, L, js);
    js.o << ",\"direct_vectors_sixths\":";
    spanCheck(js, phase, track, origin);
    js.o << "}";
  }
  js.o << "]}}";
  return js.o.str();
}

} // namespace

// ------------------------------------------------------------- acceptance ----
namespace avi {
// Field-only acceptance (product rule, coordinator 2026-11-15): exactly the
// reference's field criteria before its atom-circuit call. Support at both
// widths and both grid origins, the amplitude / phase-step gates on every
// circle and the 2a span floor are already inside tracks()/prismTracks(); what
// remains is the family's kind. Inputs are field quantities only.
//   basal  : kind "basal_partial"           (hcp_phase_flux.locate_partials)
//   axial  : kind "c/2" or "c/2+p"          (hcp_phase_flux.locate_axial_partials)
//   prism  : every stable track             (hcp_prismatic.analyze_prismatic)
// Other kinds stay in the record as "consensus_only" and are never emitted.
std::string acceptFieldCandidates(const std::string &family, const std::string &kind) {
  if (family == "prismatic") return "field_measured";
  if (family == "basal") return kind == "basal_partial" ? "field_measured" : "consensus_only";
  if (family == "axial") return (kind == "c/2" || kind == "c/2+p") ? "field_measured" : "consensus_only";
  return "consensus_only";
}
} // namespace avi

// ------------------------------------------------------------------ core ----
std::string avi::hcpFieldMeasure(const std::vector<Coords> &positions, const Coords &boxMin, const Coords &L,
                                 const Coords &unit, const std::vector<std::pair<Coords, int>> &seedIn,
                                 int mode, const std::vector<double> *sites, const Coords *latticeOrigin) {
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();
  auto secs = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
  Json js;
  const bool oracle = (mode & 3) == 0;
  // Lattice-commensurate grid and aperture lattice: every product mode. The
  // box-length grid of the Python reference is used only by the oracle (mode
  // without bits 1 and 2), so the same defect in a larger box gives the same result.
  const bool latticeGrid = (mode & 3) != 0;
  const double a = unit[0], c = unit[2];
  js.o << "{\"mode\": \"" << (oracle ? "whole_box_reference" : ((mode & 1) ? "defect_windows" : "whole_box"))
       << "\", \"grid\": \"" << (latticeGrid ? "lattice" : "box") << "\"";
  auto finish = [&](const char *status) {
    js.o << ", \"status\": \"" << status << "\", \"seconds\": ";
    js.num(secs(t0, clock::now()));
    js.o << "}";
    return js.o.str();
  };
  gKept = Kept{};
  if (!(L[0] > 0 && L[1] > 0 && L[2] > 0) || !(a > 0 && c > 0)) return finish("invalid_inputs");
  if (!isclose(unit[1], std::sqrt(3.0) * a, 0.005)) return finish("unsupported_geometry");
  if (positions.size() < 30) return finish("insufficient_data");

  // Sampling frames. Every product mode anchors all sampling lattices (field
  // grid of every scan, prismatic grid, stacking apertures) to the lattice
  // origin AnuVikar determined for site assignment, so a rigid shift of the
  // frame moves every sample with the crystal. The reference oracle (mode 0)
  // keeps the Python frames: absolute coordinates for the phase scans, box
  // minimum for the prismatic and stacking scans.
  A3 phO{{0, 0, 0}}, rlO = boxMin;
  const bool anchored = !oracle && latticeOrigin != nullptr;
  if (anchored) {
    for (int d = 0; d < 3; d++) phO[d] = rlO[d] = boxMin[d] + pymod((*latticeOrigin)[d] - boxMin[d], unit[d]);
  }
  // frames: phase = coordinates - phO mod box; relative = coordinates - rlO
  std::vector<A3> pAbs(positions.size()), pRel(positions.size());
  for (size_t i = 0; i < positions.size(); i++)
    for (int d = 0; d < 3; d++) {
      pAbs[i][d] = pymod(positions[i][d] - phO[d], L[d]);
      pRel[i][d] = pymod(positions[i][d] - rlO[d], L[d]);
      if (pRel[i][d] >= L[d]) pRel[i][d] = 0.0;
    }
  CellList clAbs, clRel;
  clAbs.build(pAbs, L, a);
  clRel.build(pRel, L, a);
  const A3 zero{{0, 0, 0}};
  const PhaseGeom pg = phaseGeom(L, unit, latticeGrid);
  long boxGrid = pg.dims[0] * pg.dims[1] * pg.dims[2];

  // windows
  std::vector<Seed> seeds;
  for (const auto &s : seedIn) seeds.push_back({s.first, s.second});
  const double margin = phaseWindowMargin(pg);
  auto windows = fieldWindows(seeds, L, boxMin, a, margin, mode);

  // measurement loop with growth
  std::array<std::vector<PRec>, 4> basalS, axialS;
  std::vector<PrRow> prRows;
  std::vector<Sample> samples;
  std::vector<int> variants;
  std::array<long, 3> variantHits{{0, 0, 0}};
  long stResolved = 0, stTotal = 0;
  size_t phasePoints = 0, prismPoints = 0;
  int iterations = 0;
  // stacking geometry (reference: analyze_local_stacking)
  // aperture lattice: reference ceil(L/a) per axis; lattice mode one column per
  // a in x and two per orthohexagonal repeat in y (spacing sqrt(3)a/2)
  const long nx = latticeGrid ? std::max(1L, std::lround(L[0] / unit[0]))
                              : std::max(1L, (long)std::ceil(roundTo(L[0] / a, 1e8)));
  const long ny = latticeGrid ? 2 * std::max(1L, std::lround(L[1] / unit[1]))
                              : std::max(1L, (long)std::ceil(roundTo(L[1] / a, 1e8)));
  const long nbin = (long)std::ceil(roundTo(L[2] / (c / 2) * 10, 1e8));
  const bool stackOk = L[2] >= 4 * c;
  const double R0 = 2 * PI / a, R1 = -2 * PI / (std::sqrt(3.0) * a), R3 = 4 * PI / (std::sqrt(3.0) * a);
  double tPhase = 0, tPrism = 0, tStack = 0;
  while (true) {
    iterations++;
    for (auto &v : basalS) v.clear();
    for (auto &v : axialS) v.clear();
    prRows.clear();
    samples.clear();
    stResolved = stTotal = 0;
    phasePoints = prismPoints = 0;
    std::vector<Flags> flags(windows.size());
    auto ta = clock::now();
    scanPhaseSettings(clAbs, pg, windows, phO, oracle, basalS, &axialS, flags, phasePoints);
    auto tb = clock::now();
    tPhase += secs(ta, tb);
    // prismatic registry preselection on atoms inside windows
    std::vector<int> inWin;
    {
      std::vector<unsigned char> seen(pRel.size(), 0);
      for (const auto &w : windows) {
        A3 lo, hi;
        for (int d = 0; d < 3; d++) { lo[d] = w.lo[d] - rlO[d]; hi[d] = w.hi[d] - rlO[d]; }
        clRel.visit(lo, hi, w.full, [&](int i, const A3 &) { seen[i] = 1; });
      }
      for (size_t i = 0; i < seen.size(); i++)
        if (seen[i]) inWin.push_back((int)i);
    }
    variants = registryVariants(clRel, inWin, a, variantHits);
    for (int variant : variants)
      for (int setting = 0; setting < 2; setting++)
        for (size_t wi = 0; wi < windows.size(); wi++)
          flags[wi].merge(prismScanWindow(clRel, L, unit, rlO, windows[wi], (int)wi, variant, setting, oracle, latticeGrid,
                                          prRows, prismPoints));
    auto tc = clock::now();
    tPrism += secs(tb, tc);
    // basal stacking columns
    if (stackOk) {
      for (size_t wi = 0; wi < windows.size(); wi++) {
        const Window &w = windows[wi];
        // column index ranges in the window. Lattice mode: a centred
        // (triangular) aperture lattice, row j shifted by half a column for odd
        // j, so the C-centring translation maps it onto itself.
        auto rowOff = [&](long iy) { return latticeGrid ? 0.5 * (double)imod(iy, 2) : 0.0; };
        long cy0, cy1;
        bool fullX = w.full[0], fullY = w.full[1];
        if (fullY) { cy0 = 0; cy1 = ny; }
        else {
          cy0 = (long)std::ceil((w.lo[1] - rlO[1]) * ny / L[1] - 0.5);
          cy1 = (long)std::ceil((w.hi[1] - rlO[1]) * ny / L[1] - 0.5);
          if (cy1 - cy0 >= ny) { fullY = true; cy0 = 0; cy1 = ny; }
        }
        const bool perZ = w.full[2];
        const double zlo = w.lo[2] - rlO[2], zhi = w.hi[2] - rlO[2];
        for (long iy = cy0; iy < cy1; iy++) {
          long cx0, cx1;
          if (fullX) { cx0 = 0; cx1 = nx; }
          else {
            cx0 = (long)std::ceil((w.lo[0] - rlO[0]) * nx / L[0] - 0.5 - rowOff(iy));
            cx1 = (long)std::ceil((w.hi[0] - rlO[0]) * nx / L[0] - 0.5 - rowOff(iy));
            if (cx1 - cx0 >= nx) { cx0 = 0; cx1 = nx; }
          }
          const bool rowFullX = fullX || (cx0 == 0 && cx1 == nx && w.hi[0] - w.lo[0] >= L[0]);
          for (long ix = cx0; ix < cx1; ix++) {
            const double x = (imod(ix, nx) + 0.5 + rowOff(iy)) * L[0] / nx, y = (imod(iy, ny) + 0.5) * L[1] / ny;
            const double r = 1.45 * a;
            std::vector<double> qz;
            std::vector<std::array<cd, 2>> wv;
            A3 lo{{x - r, y - r, perZ ? 0.0 : zlo}}, hi{{x + r, y + r, perZ ? L[2] : zhi}};
            clRel.visit(lo, hi, B3{{false, false, perZ}}, [&](int i, const A3 &img) {
              const double dx = img[0] - x, dy = img[1] - y;
              if (std::sqrt(dx * dx + dy * dy) > r) return;
              const A3 &p = pRel[i];
              qz.push_back(perZ ? p[2] : img[2]);
              wv.push_back({{std::exp(cd(0, p[0] * R0 + p[1] * R1)), std::exp(cd(0, p[0] * 0.0 + p[1] * R3))}});
            });
            const ColumnResult cr = apertureRuns(qz, wv, L[2], c / 2, nbin, perZ, zlo, zhi);
            stResolved += cr.resolved;
            stTotal += cr.total;
            if (cr.lowAnomaly) flags[wi].set(2, -1);
            if (cr.highAnomaly) flags[wi].set(2, 1);
            if (!cr.found.empty()) {
              if (!rowFullX && ix <= cx0 + 1) flags[wi].set(0, -1);
              if (!rowFullX && ix >= cx1 - 2) flags[wi].set(0, 1);
              if (!fullY && iy <= cy0 + 1) flags[wi].set(1, -1);
              if (!fullY && iy >= cy1 - 2) flags[wi].set(1, 1);
            }
            // samples are recorded relative to the box minimum (the reference frame of the patch record)
            for (const auto &run : cr.found)
              samples.push_back({pymod(x + rlO[0] - boxMin[0], L[0]), pymod(y + rlO[1] - boxMin[1], L[1]),
                                 pymod(run.z + rlO[2] - boxMin[2], L[2]), run.length, run.sign, (int)wi});
          }
        }
      }
    }
    tStack += secs(tc, clock::now());
    if (!growWindows(windows, flags, L, boxMin, margin, mode, iterations)) break;
  }

  // ---- candidates
  const std::set<std::string> basalKinds{"a", "basal_partial"};
  const std::set<std::string> axialKinds{"c/2", "c/2+p", "c", "c+a", "a", "basal_partial", "other"};
  auto basalT = tracks(basalS, a, basalKinds);
  auto axialT = tracks(axialS, a, axialKinds);
  // phase track points to absolute coordinates (phO = 0 in the oracle)
  for (auto *ts : {&basalT, &axialT})
    for (auto &t : *ts)
      for (auto &p : t.points)
        for (int d = 0; d < 3; d++) p[d] += phO[d];
  std::sort(prRows.begin(), prRows.end(), [](const PrRow &x, const PrRow &y) {
    return std::make_tuple(x.variant, x.setting, x.k, x.sign) < std::make_tuple(y.variant, y.setting, y.k, y.sign);
  });
  const auto prT = prismTracks(prRows, unit, L[2] / (double)gridDims(L[2], unit[2], a, latticeGrid, 2));

  // ---- rim completion between families (switchable; default "plane").
  // Why: a rigid first-prism normal jump of sqrt(3)a/2 = 2.801 A is
  // (0, -1.5, -1.5, 0) cycles in the four basal/axial reflections, half a
  // basal registry period; the integer rounding of the circle windings turns
  // that into w = (0, +-1, +-1, 0), a "1/3<10-10>" reading with b along the
  // prism normal. The z-sliced prismatic scan cannot follow the horizontal
  // parts of a prismatic loop rim; the basal-reflection scans on x/y slices see
  // them with this half-period reading. So a basal candidate on the SAME
  // AnuVikar cluster as a first-prism span, with b parallel to that span's
  // prism normal and every point within a of its prism plane, is the
  // horizontal rim of that prismatic loop: it is attached to the prismatic
  // record as a rim-completion segment and not emitted as a basal span.
  // rule "line" (option): median distance to the prism polyline <= a, same cluster.
  const int aliasRule = (mode & 8) ? 2 : ((mode & 4) ? 1 : 0);
  // A horizontal rim between two sides of one prismatic loop (same plane, same cluster) is
  // equidistant from both side tracks; its median distances then differ only by sampling noise
  // and the nearest side would depend on the origin (and the platform's rounding). Sides whose
  // median distance is within tieTol of the nearest eligible side all receive the segment.
  const double tieTol = 0.1 * a;
  struct AliasInfo { int track{-1}; double lineDist{std::numeric_limits<double>::infinity()}; int nearest{-1};
                     double planeDist{std::numeric_limits<double>::infinity()}; std::string rule;
                     std::vector<int> tracks; };
  std::vector<AliasInfo> alias(basalT.size());
  std::vector<std::vector<int>> prismAliases(prT.size());
  {
    std::vector<std::vector<A3>> prAbs(prT.size());
    std::vector<int> prCluster(prT.size(), INT_MIN);
    for (size_t j = 0; j < prT.size(); j++) {
      for (const auto &p : prT[j].points) prAbs[j].push_back(A3{{p[0] + rlO[0], p[1] + rlO[1], p[2] + rlO[2]}});
      const int sd = nearestSeed(prAbs[j], windows[prT[j].window], seeds, L);
      if (sd >= 0) prCluster[j] = seeds[sd].cluster;
    }
    for (size_t i = 0; i < basalT.size(); i++) {
      const auto &t = basalT[i];
      if (avi::acceptFieldCandidates("basal", t.kind) != "field_measured") continue;
      AliasInfo &ai = alias[i];
      const int sd = nearestSeed(t.points, windows[t.window], seeds, L);
      const int cl = sd >= 0 ? seeds[sd].cluster : INT_MIN;
      const double nb = std::sqrt(t.b[0] * t.b[0] + t.b[1] * t.b[1] + t.b[2] * t.b[2]);
      double bestMed = std::numeric_limits<double>::infinity();
      std::vector<std::pair<double, int>> eligible;
      for (size_t j = 0; j < prT.size(); j++) {
        std::vector<double> d;
        for (const auto &p : t.points) d.push_back(polyDist(p, prAbs[j], L));
        std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
        const double med = d[d.size() / 2];
        if (med < ai.lineDist) { ai.lineDist = med; ai.nearest = (int)j; }
        const double ang = prT[j].variant * PI / 3;
        const A3 n{{-std::sin(ang), std::cos(ang), 0}};
        const bool par = nb > 0 && std::fabs(t.b[0] * n[0] + t.b[1] * n[1]) / nb > 0.99;
        A3 q0{{0, 0, 0}};
        for (const auto &q : prAbs[j]) { for (int d2 = 0; d2 < 3; d2++) q0[d2] += q[d2] / prAbs[j].size(); }
        double pmax = 0;
        for (const auto &p : t.points) {
          A3 r;
          for (int d2 = 0; d2 < 3; d2++) { r[d2] = p[d2] - q0[d2]; r[d2] -= L[d2] * std::nearbyint(r[d2] / L[d2]); }
          pmax = std::max(pmax, std::fabs(r[0] * n[0] + r[1] * n[1]));
        }
        if (par) ai.planeDist = std::min(ai.planeDist, pmax);
        const bool sameCluster = cl != INT_MIN && cl == prCluster[j];
        if (!sameCluster) continue;
        if ((aliasRule == 1 && med <= a) || (aliasRule == 2 && par && pmax <= a)) {
          eligible.emplace_back(med, (int)j);
          if (med < bestMed) {
            bestMed = med;
            ai.track = (int)j;
            ai.rule = aliasRule == 2 ? "plane" : "line";
          }
        }
      }
      for (const auto &e : eligible) {
        if (e.first <= bestMed + tieTol) {
          ai.tracks.push_back(e.second);
          prismAliases[e.second].push_back((int)i);
        }
      }
    }
  }

  RimPhase spanPhase{clAbs,unit,{}};
  js.o << ", \"status\": \"evaluated\", \"oracle_seam_exclusion\": " << (oracle ? "true" : "false");
  js.o << ", \"box_grid_points\": " << boxGrid << ", \"phase_grid_points_evaluated\": " << phasePoints
       << ", \"prismatic_grid_points_evaluated\": " << prismPoints << ", \"iterations\": " << iterations
       << ", \"n_atoms\": " << positions.size() << ", \"n_seeds\": " << seeds.size() << ", \"margin_A\": ";
  js.num(margin);
  js.o << ", \"sampling_origin\": ";
  js.vec(phO);
  js.o << ", \"sampling_anchor\": \"" << (anchored ? "anuvikar_lattice_origin" : (oracle ? "reference_frames" : "box_min")) << "\"";
  js.o << ", \"box_min\": ";
  js.vec(boxMin);
  js.o << ", \"lengths\": ";
  js.vec(L);
  js.o << ", \"unit\": ";
  js.vec(unit);
  js.o << ", \"windows\": [";
  for (size_t wi = 0; wi < windows.size(); wi++) {
    const auto &w = windows[wi];
    std::set<int> cl;
    for (int s : w.seeds) cl.insert(seeds[s].cluster);
    js.o << (wi ? ", " : "") << "{\"lo\": ";
    js.vec(w.lo);
    js.o << ", \"hi\": ";
    js.vec(w.hi);
    js.o << ", \"full\": [" << (w.full[0] ? "true" : "false") << ", " << (w.full[1] ? "true" : "false") << ", "
         << (w.full[2] ? "true" : "false") << "], \"grown\": " << w.grown << ", \"n_seeds\": " << w.seeds.size()
         << ", \"clusters\": ";
    js.ivec(std::vector<int>(cl.begin(), cl.end()));
    js.o << "}";
  }
  js.o << "]";
  auto emitTracks = [&](const char *name, const std::vector<Track> &ts, const std::array<std::vector<PRec>, 4> &sc,
                        bool isBasal) {
    js.o << ", \"" << name << "\": {\"records_per_setting\": [" << sc[0].size() << ", " << sc[1].size() << ", "
         << sc[2].size() << ", " << sc[3].size() << "], \"settings\": [[0.5, 0.0], [0.7, 0.0], [0.5, 0.5], [0.7, 0.5]]"
         << ", \"candidates\": [";
    for (size_t i = 0; i < ts.size(); i++) {
      const auto &t = ts[i];
      js.o << (i ? ", " : "") << "{\"axis\": " << t.axis << ", \"kind\": \"" << t.kind << "\", \"w\": ";
      js.ivec(t.w);
      js.o << ", \"b\": ";
      js.vec(t.b);
      js.o << ", \"span_A\": ";
      js.num(t.span);
      js.o << ", \"points\": ";
      js.pts(t.points);
      if (!oracle && (t.kind=="c/2" || t.kind=="c/2+p" || t.kind=="basal_partial" ||
                      (isBasal && t.kind=="a"))) {
        js.o<<",\"direct_vectors_sixths\":";
        spanCheck(js,spanPhase,t,phO);
      }
      js.o << ", \"slices\": ";
      js.ivec(t.slices);
      js.o << ", \"amplitude_min\": ";
      js.dvec(t.ampMin);
      js.o << ", \"step_max\": ";
      js.dvec(t.stepMax);
      js.o << ", \"radii_a\": [";
      for (size_t j = 0; j < t.radii.size(); j++) { if (j) js.o << ", "; js.dvec(t.radii[j]); }
      js.o << "], \"support_distance_A\": [";
      for (size_t j = 0; j < t.support.size(); j++) {
        if (j) js.o << ", ";
        js.dvec(std::vector<double>(t.support[j].begin(), t.support[j].end()));
      }
      js.o << "], \"window\": " << t.window;
      parentOf(t.points, windows[t.window], seeds, L, js);
      std::string acc = avi::acceptFieldCandidates(name, t.kind);
      if (isBasal && alias[i].track >= 0) acc = "rim_completion_prismatic";
      js.o << ", \"acceptance\": \"" << acc << "\"";
      if (isBasal && std::isfinite(alias[i].lineDist)) {
        js.o << ", \"prism_line_distance_A\": ";
        js.num(alias[i].lineDist);
        js.o << ", \"prism_nearest_track\": " << alias[i].nearest << ", \"prism_plane_distance_A\": ";
        if (std::isfinite(alias[i].planeDist)) js.num(alias[i].planeDist); else js.o << "null";
        if (alias[i].track >= 0) {
          js.o << ", \"rim_of_track\": " << alias[i].track << ", \"alias_rule\": \"" << alias[i].rule << "\"";
          js.o << ", \"rim_of_tracks\": ";
          js.ivec(alias[i].tracks);
        }
      }
      js.o << "}";
    }
    js.o << "]}";
  };
  js.o << ", \"alias_rule\": \"" << (aliasRule == 2 ? "plane" : (aliasRule == 1 ? "line" : "off")) << "\"";
  emitTracks("basal", basalT, basalS, true);
  emitTracks("axial", axialT, axialS, false);
  js.o << ", \"prismatic\": {\"variants\": ";
  js.ivec(variants);
  js.o << ", \"variant_hits\": ";
  js.ivec(variantHits);
  js.o << ", \"rows\": " << prRows.size() << ", \"stable_tracks\": " << prT.size() << ", \"tracks\": [";
  for (size_t i = 0; i < prT.size(); i++) {
    const auto &t = prT[i];
    js.o << (i ? ", " : "") << "{\"variant\": " << t.variant << ", \"sign\": " << t.sign << ", \"points\": ";
    {
      std::vector<A3> rel; // relative to the box minimum (identical to t.points in the oracle)
      for (const auto &p : t.points) rel.push_back(A3{{p[0] + rlO[0] - boxMin[0], p[1] + rlO[1] - boxMin[1], p[2] + rlO[2] - boxMin[2]}});
      js.pts(rel);
    }
    std::vector<A3> absPts;
    for (const auto &p : t.points) absPts.push_back(A3{{p[0] + rlO[0], p[1] + rlO[1], p[2] + rlO[2]}});
    js.o << ", \"window\": " << t.window;
    parentOf(absPts, windows[t.window], seeds, L, js);
    js.o << ", \"acceptance\": \"" << avi::acceptFieldCandidates("prismatic", "prismatic_partial")
         << "\", \"rim_completion_candidates\": ";
    js.ivec(prismAliases[i]);
    js.o << "}";
  }
  js.o << "]}";
  // stacking
  js.o << ", \"basal_stacking\": ";
  if (!stackOk) js.o << "{\"status\": \"insufficient_data\", \"patches\": []}";
  else if (oracle && nx * ny * nbin > 3000000) js.o << "{\"status\": \"too_large\", \"patches\": []}";
  else {
    Json pj;
    pj.o << std::setprecision(17);
    int unresolved = 0;
    std::vector<std::vector<int>> members;
    stackingComponents(samples, L, a, c / 2, L[0] * L[1] / (double)(nx * ny), pj, unresolved, members);
    // No window means no disturbed region: nothing to type, which is the
    // reference's "ok" with no patches on an undisturbed crystal.
    const bool noWindows = !oracle && windows.empty();
    const char *status = noWindows ? "ok" : (stTotal == 0 ? "insufficient_data" : (unresolved ? "partially_resolved" : "ok"));
    js.o << "{\"status\": \"" << status << "\", \"patches\": " << pj.o.str()
         << ", \"unresolved_small_components\": " << unresolved << ", \"resolved_step_fraction\": ";
    js.num(stTotal ? (double)stResolved / stTotal : 0.0);
    js.o << ", \"n_run_samples\": " << samples.size();
    if (std::getenv("HCPFIELD_DEBUG_SAMPLES")) {
      js.o << ", \"samples\": [";
      for (size_t i = 0; i < samples.size(); i++) {
        js.o << (i ? ", " : "") << "[";
        js.num(samples[i].x); js.o << ", "; js.num(samples[i].y); js.o << ", "; js.num(samples[i].z);
        js.o << ", " << samples[i].length << ", " << samples[i].sign << "]";
      }
      js.o << "]";
    }
    js.o << ", \"resolved_step_scope\": \"" << (oracle ? "whole_box" : (noWindows ? "no_windows" : "window_columns"))
         << "\", \"parents\": [";
    for (size_t i = 0; i < members.size(); i++) {
      std::vector<A3> pts;
      for (int s : members[i]) pts.push_back(A3{{samples[s].x + boxMin[0], samples[s].y + boxMin[1], samples[s].z + boxMin[2]}});
      // nearest seed of the windows holding this patch's samples
      Window merged;
      std::set<int> ws;
      for (int s : members[i]) ws.insert(samples[s].window);
      for (int wi : ws) merged.seeds.insert(merged.seeds.end(), windows[wi].seeds.begin(), windows[wi].seeds.end());
      int best = -1;
      double bd = std::numeric_limits<double>::infinity();
      for (int s : merged.seeds)
        for (const auto &p : pts) {
          A3 d;
          for (int t = 0; t < 3; t++) { d[t] = seeds[s].x[t] - p[t]; d[t] -= L[t] * std::nearbyint(d[t] / L[t]); }
          const double dd = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
          if (dd < bd) { bd = dd; best = s; }
        }
      js.o << (i ? ", " : "") << "{\"windows\": ";
      js.ivec(std::vector<int>(ws.begin(), ws.end()));
      js.o << ", \"cluster\": ";
      if (best < 0) js.o << "null"; else js.o << seeds[best].cluster;
      js.o << ", \"cluster_seed_distance_A\": ";
      if (best < 0) js.o << "null"; else js.num(bd);
      js.o << "}";
    }
    js.o << "]}";
  }
  // all-site field
  if (sites && !sites->empty()) {
    const auto ta = clock::now();
    js.o << ", \"all_sites\": " << allSiteField(*sites, L, a, c) << ", \"all_sites_seconds\": ";
    js.num(secs(ta, clock::now()));
  }

  // crops for the validation gate: atoms near every candidate
  {
    std::vector<unsigned char> take(positions.size(), 0);
    auto box = [&](const CellList &cl, const A3 &centre, const A3 &half) {
      A3 lo, hi;
      for (int d = 0; d < 3; d++) { lo[d] = centre[d] - half[d]; hi[d] = centre[d] + half[d]; }
      cl.visit(lo, hi, B3{{false, false, false}}, [&](int i, const A3 &) { take[i] = 1; });
    };
    auto trackBox = [&](const std::vector<Track> &ts) {
      for (const auto &t : ts) {
        A3 lo = t.points[0], hi = t.points[0];
        for (const auto &p : t.points)
          for (int d = 0; d < 3; d++) { lo[d] = std::min(lo[d], p[d]); hi[d] = std::max(hi[d], p[d]); }
        A3 ctr, half;
        for (int d = 0; d < 3; d++) {
          ctr[d] = (lo[d] + hi[d]) / 2;
          half[d] = (hi[d] - lo[d]) / 2 + 6.5 * a;
          if (2 * half[d] >= L[d]) half[d] = L[d]; // whole axis
        }
        for (int d = 0; d < 3; d++) ctr[d] -= phO[d];
        box(clAbs, ctr, half);
      }
    };
    bool anyBasal = false;
    for (const auto &t : basalT) anyBasal |= t.kind == "basal_partial";
    if (anyBasal) trackBox(basalT);
    bool anyAxial = false;
    for (const auto &t : axialT) anyAxial |= t.kind == "c/2" || t.kind == "c/2+p";
    if (anyAxial) trackBox(axialT);
    for (const auto &t : prT)
      for (const auto &p : t.points) box(clRel, p, A3{{4.3 * a, 4.3 * a, 1.6 * c}});
    for (size_t i = 0; i < take.size(); i++)
      if (take[i]) {
        gKept.cropRows.push_back((long)i);
        for (int d = 0; d < 3; d++) gKept.cropXyz.push_back(positions[i][d]);
      }
    js.o << ", \"crop_atoms\": " << gKept.cropRows.size();
  }
  js.o << ", \"timing\": {\"phase\": ";
  js.num(tPhase);
  js.o << ", \"prismatic\": ";
  js.num(tPrism);
  js.o << ", \"stacking\": ";
  js.num(tStack);
  js.o << "}, \"seconds\": ";
  js.num(secs(t0, clock::now()));
  js.o << "}";
  gKept.have = true;
  gKept.L = L;
  gKept.boxMin = boxMin;
  gKept.unit = unit;
  gKept.lattice = latticeGrid;
  gKept.origin = phO;
  gKept.phase = std::move(clAbs);
  return js.o.str();
}

namespace {
// A basal disc fitted to surviving point defects locates five rim-linking
// contours at each azimuth. The atom phases supply every component of b.
using HcpDefect = std::tuple<A3, bool, int, bool>;

#include "hcpBasalPatches.inc"

void basalParentRims(Json &js, const std::vector<HcpDefect> &defects, const CellList &atoms,
                     const A3 &origin, const A3 &unit, bool measurePartialBonds, bool everyCluster = false, bool direct = false) {
  using Sites = std::array<std::vector<A3>, 2>;
  std::map<int, Sites> groups;
  for (const auto &d : defects)
    if (std::get<3>(d) && std::get<2>(d)>0)
      groups[std::get<2>(d)][std::get<1>(d)].push_back(std::get<0>(d));
  js.o << "{\"status\":\"evaluated\",\"basis\":\"sixths_of_orthogonal_cell\","
          "\"normal\":[0,0,1],\"radius_fractions\":[0.45,0.7,0.9,1.1,1.3],\"rims\":[";
  bool first = true;
  for (const auto &group : groups) {
    const auto &counts = group.second;
    if (counts[0].size() == counts[1].size()) continue;
    const bool interstitial = counts[1].size() > counts[0].size();
    auto sites = counts[interstitial];
    if (sites.size() < 3) continue;
    const A3 anchor = sites.front();
    A3 center{}, lo{}, hi{};
    for (auto &site : sites) for (int d = 0; d < 3; ++d) {
      double x = site[d] - anchor[d];
      x -= atoms.L[d]*std::nearbyint(x/atoms.L[d]);
      site[d] = x;
      center[d] += x/sites.size();
      lo[d] = std::min(lo[d], x);
      hi[d] = std::max(hi[d], x);
    }
    bool compact = true;
    for (int d = 0; d < 3; ++d) compact &= hi[d]-lo[d] < atoms.L[d]/2;
    // The habit below unwraps the population about its circular mean on each periodic axis,
    // so an object larger than half the box (a 10 nm loop in a 16 nm cell) still gets one
    // contiguous image; the anchor-relative unwrap above is kept for the basal disc only.
    std::vector<A3> hs = counts[interstitial];
    A3 hcenter{}, hlo{}, hhi{};
    for (int d = 0; d < 3; ++d) {
      double sn = 0, cs = 0;
      for (const auto &p : hs) { sn += std::sin(2*PI*p[d]/atoms.L[d]); cs += std::cos(2*PI*p[d]/atoms.L[d]); }
      const double c0 = atoms.L[d]*std::atan2(sn, cs)/(2*PI);
      for (auto &p : hs) { double x = p[d]-c0; x -= atoms.L[d]*std::nearbyint(x/atoms.L[d]); p[d] = x; hcenter[d] += x/hs.size(); }
      for (const auto &p : hs) { hlo[d] = std::min(hlo[d], p[d]-hcenter[d]); hhi[d] = std::max(hhi[d], p[d]-hcenter[d]); }
      for (auto &p : hs) p[d] -= hcenter[d];
      hcenter[d] += c0;
    }
    A3 variance{};
    double xy = 0;
    for (const auto &site : sites) {
      for (int d = 0; d < 3; ++d)
        variance[d] += (site[d]-center[d])*(site[d]-center[d])/sites.size();
      xy += (site[0]-center[0])*(site[1]-center[1])/sites.size();
    }
    const double trace = variance[0]+variance[1];
    const double spread = std::hypot(variance[0]-variance[1], 2*xy);
    const double minor = .5*(trace-spread), major = .5*(trace+spread);
    const double R = std::sqrt(2*trace);
    const double half = .5 * *std::min_element(atoms.L.begin(), atoms.L.end());
    // Disc geometry only. A 2:1 in-plane axis ratio is the outer limit.
    // Require the thickness variance to be smaller than both in-plane variances.
    const bool basal = compact && !(minor <= variance[2] || major > 4*minor || 1.3*R+2.1*unit[0] >= half);
    // The habit of the same population: the plane of its two largest principal
    // variances (any orientation), an ellipse of semi-axes 2 sigma. Relaxed c and
    // c+a objects incline and step out of the basal plane, and prismatic loops
    // are never basal; the same rim contours are then placed on the fitted plane.
    double C[3][3] = {}, ev[3], V[3][3];
    for (const auto &site : hs)
      for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q)
        C[p][q] += site[p]*site[q]/hs.size();
    avi::eigh3(C, ev, V);
    A3 n{{V[0][0], V[1][0], V[2][0]}}, u{{V[0][2], V[1][2], V[2][2]}};
    {
      // deterministic sense, stable under noise: z > 0 when |z| > 0.2, else the larger of
      // |x|, |y| positive (a prismatic normal's tiny z would flip the sense at random)
      auto orient = [](A3 &w) {
        const double s = std::fabs(w[2]) > .2 ? w[2] : (std::fabs(w[0]) >= std::fabs(w[1]) ? w[0] : w[1]);
        if (s < 0) for (auto &x : w) x = -x;
      };
      orient(n);
      orient(u);
    }
    const A3 v{{n[1]*u[2]-n[2]*u[1], n[2]*u[0]-n[0]*u[2], n[0]*u[1]-n[1]*u[0]}};
    const double ra = 2*std::sqrt(std::max(ev[2], 0.)), rb = 2*std::sqrt(std::max(ev[1], 0.));
    const double Rm = std::sqrt(ra*rb);
    // A contour about a rim point needs only to link the line there; beyond ~8a a radius
    // proportional to the object reaches its periodic images or other defects. Contours on
    // larger objects use the capped radius (objects up to 5 nm are unaffected).
    // A contour about a rim point (radius up to 1.3 Rp, sampled 2.1a around it) must stay clear
    // of the object's own periodic image (one more a for its core) and of half the cell: in a
    // tight cell the contours shrink to the largest safe radius instead of being dropped, down
    // to 3a (a smaller contour no longer clears the core).
    double Rsafe = (half - 2.1*unit[0]) / 1.3;
    for (int d = 0; d < 3; ++d) Rsafe = std::min(Rsafe, (atoms.L[d] - (hhi[d]-hlo[d]) - 3.1*unit[0]) / 1.3);
    const double Rwant = std::min(Rm, 8*unit[0]), Rp = std::min(Rwant, Rsafe);
    const char *bound = Rp == Rm ? "object" : (Rp == Rsafe ? "periodic_image" : "cap_8a");
    // the image-safe shrink may not take the contours below 3a; an object that is itself smaller keeps its own size
    const bool habit = sites.size() >= 6 && ev[0] < ev[1] && ev[2] <= 4*ev[1] && rb > 0 && Rp > 0 &&
                       (Rp >= Rwant || Rp >= 3*unit[0]);
    const char *habitWhy = sites.size() < 6 ? "too_few_sites" : !(ev[0] < ev[1]) ? "no_plane" :
                           !(ev[2] <= 4*ev[1]) ? "axis_ratio_above_2" : !(Rp > 0 && (Rp >= Rwant || Rp >= 3*unit[0])) ? "cell_too_small_for_contours" : "";
    // a cluster with six or more sites that fails both geometries still gets a record with the reason, so
    // every contour on it can say why its enclosure is silent
    if (!basal && !habit && sites.size() < 6) continue;
    for (int d = 0; d < 3; ++d) center[d] += anchor[d]-origin[d];
    for (int d = 0; d < 3; ++d) hcenter[d] -= origin[d];
    if (!basal) center = hcenter;
    RimPhase phase{atoms,unit,{}};
    bool mixedRim = false;
    auto writeWinding = [&](const Sixths &b, double fraction) {
      js.ivec(b);
      mixedRim |= fraction >= 1. && std::abs(b[2]) == 6 && b[0]*b[0]+3*b[1]*b[1] == 36;
    };
    if (!first) js.o << ',';
    first = false;
    js.o << "{\"cluster_id\":" << group.first << ",\"vacancies\":" << counts[0].size()
         << ",\"interstitials\":" << counts[1].size() << ",\"center_A\":";
    A3 absolute = center;
    for (int d = 0; d < 3; ++d) absolute[d]=origin[d]+pymod(center[d],atoms.L[d]);
    js.vec(absolute);
    js.o << ",\"radius_A\":" << R << ",\"basal_disc\":" << (basal ? "true" : "false")
         << ",\"sector_vectors_sixths\":[";
    for (int j = 0; !direct && basal && j < 8; ++j) {
      js.o << (j ? ",[" : "[");
      int ri=0;
      for (double f : {.45,.7,.9,1.1,1.3}) {
        if (ri++) js.o << ',';
        Sixths b{};
        if (phase.winding(center,R,j*PI/4,f,b)) writeWinding(b,f);
        else js.o << "null";
      }
      js.o << ']';
    }
    js.o << "]";
    if (!habit) js.o << ",\"habit_ineligible\":\"" << habitWhy << "\"";
    if (habit && !direct) {
      const double tilt = std::acos(std::min(1., std::fabs(n[2]))) * 180 / PI;
      A3 habs = hcenter;
      for (int d = 0; d < 3; ++d) habs[d] = origin[d]+pymod(hcenter[d],atoms.L[d]);
      js.o << ",\"habit\":{\"center_A\":";
      js.vec(habs);
      js.o << ",\"normal\":";
      js.vec(n);
      js.o << ",\"major_axis\":";
      js.vec(u);
      js.o << ",\"unit_A\":[" << unit[0] << ',' << unit[1] << ',' << unit[2] << "]";
      js.o << ",\"semi_axes_A\":[" << ra << ',' << rb << "],\"radius_A\":" << Rm << ",\"probe_radius_A\":" << Rp << ",\"probe_radius_bound\":\"" << bound << "\"" << ",\"tilt_deg\":" << tilt
           << ",\"thickness_sd_A\":" << std::sqrt(std::max(ev[0], 0.)) << ",\"sector_vectors_sixths\":[";
      for (int j = 0; j < 8; ++j) {
        const double phi = j*PI/4, cs = std::cos(phi), sn = std::sin(phi);
        A3 base, g;
        double gn = 0;
        for (int d = 0; d < 3; ++d) {
          base[d] = hcenter[d] + ra*cs*u[d] + rb*sn*v[d];
          g[d] = cs/ra*u[d] + sn/rb*v[d];   // outward normal of the ellipse at phi (perpendicular to its tangent)
          gn += g[d]*g[d];
        }
        for (auto &x : g) x /= std::sqrt(gn);
        js.o << (j ? ",[" : "[");
        int ri=0;
        for (double f : {.45,.7,.9,1.1,1.3}) {
          if (ri++) js.o << ',';
          Sixths b{};
          if (phase.circle(base,g,n,f*Rp,b)) writeWinding(b,f);
          else js.o << "null";
        }
        js.o << ']';
      }
      js.o << "]}";
    }
    // Only mixed rims in partial mode need a local atom window for the bond
    // circuit mesh. Send unwrapped neighbours once, indexed in frame order.
    // HD-005 (mode bit 64, opt-in): every cluster with a record gets the window. The contours of a relaxed c or
    // c+a loop that has split into sheets often read nothing (the 3 nm c+a: 1 reading of 40), so the mixed-rim
    // test never passes there although the bond circuits can follow its lines.
    if (measurePartialBonds && ((mixedRim && habit) || everyCluster)) {
      const double radius = std::max(ra, rb);
      const double halo = radius + 10*unit[0];
      A3 low, high;
      for (int k=0; k<3; ++k) {low[k]=hcenter[k]-halo; high[k]=hcenter[k]+halo;}
      std::vector<int> ids;
      atoms.visit(low, high, {{false,false,false}}, [&](int i, const A3 &) {
        A3 d;
        for (int k=0; k<3; ++k) {
          d[k]=atoms.p[i][k]-hcenter[k];
          d[k]-=atoms.L[k]*std::nearbyint(d[k]/atoms.L[k]);
        }
        if (std::inner_product(d.begin(),d.end(),d.begin(),0.) < halo*halo) ids.push_back(i);
      });
      std::sort(ids.begin(),ids.end());
      std::vector<A3> positions;
      positions.reserve(ids.size());
      for (int i:ids) {
        A3 x;
        for (int k=0; k<3; ++k) {
          double d = atoms.p[i][k]-hcenter[k];
          d -= atoms.L[k]*std::nearbyint(d/atoms.L[k]);
          x[k] = d + hcenter[k] + origin[k];
        }
        positions.push_back(x);
      }
      js.o << (direct ? ",\"displacement_window\":" : ",\"bond_window\":") << "{\"center_A\":";
      A3 c=hcenter;
      for(int k=0;k<3;++k) c[k]+=origin[k];
      js.vec(c);
      js.o << ",\"radius_A\":" << radius << ",\"rows\":";
      js.ivec(ids);
      js.o << ",\"positions\":";
      js.pts(positions);
      js.o << "}";
    }
    js.o << "}";
  }
  js.o << "]}";
}

} // namespace

// --------------------------------------------------------- product path ----
avi::HcpFieldSettings &avi::hcpFieldSettings() { return gSettings; }

void avi::hcpField(const std::vector<std::tuple<Coords, bool, int, bool>> &defects, const InputInfo &info,
                   HcpFieldRes &out) {
  if (!gSettings.on) return;
  out.enabled = true;
  std::vector<double> atoms, sites;
  double box[6];
  if (info.structure != "hcp") { out.json = "{\"status\": \"not_hcp\"}"; return; }
  if (!avi::hcpTakeCapture(atoms, sites, box)) {
    out.json = "{\"status\": \"atoms_unavailable\"}";
    return;
  }
  std::vector<Coords> pos(atoms.size() / 3);
  for (size_t i = 0; i < pos.size(); i++) pos[i] = {{atoms[3 * i], atoms[3 * i + 1], atoms[3 * i + 2]}};
  std::vector<double>().swap(atoms);
  const Coords boxMin{{box[0], box[1], box[2]}}, L{{box[3], box[4], box[5]}};
  if (info.ncellX <= 0 || info.ncellY <= 0 || info.ncellZ <= 0) { out.json = "{\"status\": \"invalid_inputs\"}"; return; }
  const Coords unit{{L[0] / info.ncellX, L[1] / info.ncellY, L[2] / info.ncellZ}};
  std::vector<std::pair<Coords, int>> seeds;
  // Seeds: records that belong to a cluster (id > 0, surviving or not), and
  // unclustered non-surviving records (displaced pairs: the atom left its site
  // by more than the threshold, the site stays occupied). Whole-plane faults
  // carry only the latter (cluster 0). Unclustered surviving vacancies and
  // interstitials are isolated point defects: they cannot carry a span, have
  // no parent, and in a cascade they are scattered through the whole box.
  for (const auto &d : defects)
    if (std::get<2>(d) > 0 || !std::get<3>(d)) seeds.push_back({std::get<0>(d), std::get<2>(d)});
  // AnuVikar's lattice origin (cell units of a, sqrt(3)a, c) in Cartesian
  const Coords origin{{info.originX * unit[0], info.originY * unit[1], info.originZ * unit[2]}};
  // The perfect-only path measures just the envelope evidence. It can also acquire full basal
  // spans on the same atom index when explicitly requested.
  // HD-006: return spatial crops only. No reciprocal-phase, rim or stacking probes.
  const bool direct = (gSettings.mode & 128) != 0;
  bool parentOnly = direct || (gSettings.mode & 16) != 0;
  if (parentOnly) {
    if (pos.size()<30 || unit[0]<=0 || unit[2]<=0 ||
        !isclose(unit[1],std::sqrt(3.)*unit[0],.005)) {
      out.json="{\"status\":\"unsupported_geometry\"}";
      return;
    }
    for (auto &q:pos) for (int d=0;d<3;++d) q[d]=pymod(q[d]-origin[d],L[d]);
    gKept.phase.build(pos,L,unit[0]);
    gKept.origin=origin;
    gKept.have=true;
    if (direct) {
      Json js;
      js.o << "{\"status\":\"evaluated\",\"mode\":\"direct_displacement\",\"unit\":";
      js.vec(unit);
      js.o << ",\"lengths\":";
      js.vec(L);
      js.o << ",\"box_min\":";
      js.vec(boxMin);
      js.o << ",\"regions\":";
      basalParentRims(js, defects, gKept.phase, origin, unit, true, true, true);
      js.o << "}";
      out.json = js.o.str();
      gKept = Kept{};
      return;
    }
    if (gSettings.mode & 32)
      out.json = fullBasalField(gKept.phase, origin, boxMin, unit, seeds, gSettings.mode);
    else
      out.json = "{\"status\":\"evaluated\",\"mode\":\"parents_only\"}";
  } else {
    out.json = avi::hcpFieldMeasure(pos, boxMin, L, unit, seeds, gSettings.mode, &sites, &origin);
  }
  if (gKept.have) {
    Json rims, patches;
    const bool everyCluster = !parentOnly && (gSettings.mode & 64) != 0;
    basalParentRims(rims, defects, gKept.phase, gKept.origin, unit, !parentOnly, everyCluster);
    basalpatch::measure(patches, gKept.phase, gKept.origin, unit, defects, !parentOnly);
    out.json.pop_back();
    if (!parentOnly) out.json += everyCluster ? ",\"partial_bond_windows_version\":2" : ",\"partial_bond_windows_version\":1";
    out.json += ",\"basal_parent_winding\":" + rims.o.str() +
                ",\"composite_patches\":" + patches.o.str() + "}";
  }
  gKept = Kept{}; // the product path keeps nothing after the measurement
}

void avi::printHcpField(const HcpFieldRes &f, std::ostream &o) {
  if (!f.enabled) return;
  o << ",\"hcp_field\": " << f.json << "\n";
}

// ------------------------------------------------------------- C exports ----
extern "C" int pyHcpDirectWindowVersion() { return 1; }
extern "C" int pyHcpCompositeFieldVersion() { return 2; }

extern "C" void pyHcpFieldConfig(int on, int mode) {
  gSettings.on = on != 0;
  gSettings.mode = mode;
}

// Validation entry: the same core on caller-supplied atoms (no file read).
// seeds: n x 4 (x, y, z, cluster id). sites: m x 6 or null.
extern "C" const char *pyHcpFieldRun(const double *pos, size_t n, const double *boxMin, const double *L,
                                     const double *unit, const double *seeds, size_t nSeeds, int mode,
                                     const double *sites, size_t nSites, const double *latticeOrigin) {
  std::vector<avi::Coords> p(n);
  for (size_t i = 0; i < n; i++) p[i] = {{pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]}};
  std::vector<std::pair<avi::Coords, int>> s(nSeeds);
  for (size_t i = 0; i < nSeeds; i++) s[i] = {{{seeds[4 * i], seeds[4 * i + 1], seeds[4 * i + 2]}}, (int)seeds[4 * i + 3]};
  std::vector<double> sv;
  if (sites && nSites) sv.assign(sites, sites + 6 * nSites);
  const avi::Coords lo3{{latticeOrigin ? latticeOrigin[0] : 0, latticeOrigin ? latticeOrigin[1] : 0,
                         latticeOrigin ? latticeOrigin[2] : 0}};
  auto js = avi::hcpFieldMeasure(p, {{boxMin[0], boxMin[1], boxMin[2]}}, {{L[0], L[1], L[2]}},
                                 {{unit[0], unit[1], unit[2]}}, s, mode, sv.empty() ? nullptr : &sv,
                                 latticeOrigin ? &lo3 : nullptr);
  gKept.lastJson = js;
  return gKept.lastJson.c_str();
}

extern "C" size_t pyHcpCropCount() { return gKept.cropRows.size(); }
extern "C" const long *pyHcpCropRows() { return gKept.cropRows.data(); }
extern "C" const double *pyHcpCropXyz() { return gKept.cropXyz.data(); }

// Sample the four basal/axial phase components (shift, width) at n points of
// the absolute frame (the reference's map_coordinates on its smoothed waves),
// using a local exact window around the points. out: n x 4 x (re, im).
extern "C" int pyHcpPhaseSample(const double *pts, size_t n, double shift, double width, double *out) {
  if (!gKept.have || n == 0) return 0;
  const auto &cl = gKept.phase;
  const PhaseGeom pg = phaseGeom(gKept.L, gKept.unit, gKept.lattice);
  const double a = gKept.unit[0];
  Window w;
  for (int d = 0; d < 3; d++) {
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (size_t i = 0; i < n; i++) {
      lo = std::min(lo, pts[3 * i + d] - gKept.origin[d]);
      hi = std::max(hi, pts[3 * i + d] - gKept.origin[d]);
    }
    const double m = (kernelRadius(width * a / pg.h[d]) + 3) * pg.h[d];
    w.lo[d] = lo - m;
    w.hi[d] = hi + m;
    if (w.hi[d] - w.lo[d] >= gKept.L[d]) w.full[d] = true;
  }
  const A3 zero{{0, 0, 0}};
  WGrid g = gridFor(w, zero, pg.dims, pg.h, shift);
  std::vector<std::vector<cd>> f;
  deposit(cl, g, 5,
          [&](int i, std::vector<cd> &wv) {
            const A3 &p = cl.p[i];
            for (int j = 0; j < 4; j++)
              wv[j + 1] = std::exp(cd(0, p[0] * pg.G[j][0] + p[1] * pg.G[j][1] + p[2] * pg.G[j][2]));
          },
          f);
  for (int d = 0; d < 3; d++) {
    const auto k = gaussKernel(width * a / pg.h[d]);
    for (auto &comp : f) smoothAxis(comp, g, d, k);
  }
  for (size_t q = 0; q < g.size(); q++) {
    const double den = std::max(f[0][q].real(), 1e-12);
    for (int j = 1; j < 5; j++) f[j][q] /= den;
  }
  for (size_t i = 0; i < n; i++) {
    A3 x;
    for (int d = 0; d < 3; d++) x[d] = (pts[3 * i + d] - gKept.origin[d]) / pg.h[d] - shift;
    for (int comp = 0; comp < 4; comp++) {
      const cd v = interp(g, x, [&f, comp](size_t q) { return f[comp + 1][q]; });
      out[8 * i + 2 * comp] = v.real();
      out[8 * i + 2 * comp + 1] = v.imag();
    }
  }
  return 1;
}

extern "C" void pyHcpFieldRelease() {
  gKept = Kept{};
}
