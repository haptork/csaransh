#include <symmetricEigen3.hpp>
// FCC Frank jump across single-sign defect sheets; see include/frankJump.hpp.
// Every constant below is the one in the live `savi/fcc_frank.py`.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <iomanip>
#include <map>
#include <unordered_map>

#include <frankJump.hpp>
#include <siteJump.hpp>

namespace {

using avi::Coords;
constexpr double kPi = 3.14159265358979323846;

struct Kept {
  bool have{false};
  std::vector<avi::offsetCoords> atoms;
  std::array<long, 3> n2{{0, 0, 0}};
  Coords o4{{0, 0, 0}};
  double latConst{0.0};
};

thread_local avi::FrankJumpSettings gSettings;
thread_local Kept gKept;

inline double pmod(double x, double m) { // python x % m for m > 0
  double r = std::fmod(x, m);
  return r < 0 ? r + m : r;
}

inline double wrapc(double x, double L) { return pmod(x + L / 2, L) - L / 2; }

inline double dot(const Coords &a, const Coords &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

using avi::eigh3;

// numpy.quantile, linear interpolation
double quantile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  const double pos = q * (v.size() - 1);
  const size_t lo = (size_t)std::floor(pos);
  if (lo + 1 >= v.size()) return v.back();
  return v[lo] + (pos - lo) * (v[lo + 1] - v[lo]);
}

// convex hull (monotone chain), counter-clockwise indices; area via shoelace
std::vector<int> hull2(const std::vector<std::array<double, 2>> &P, double &area) {
  std::vector<int> idx(P.size());
  for (size_t i = 0; i < P.size(); i++) idx[i] = (int)i;
  std::sort(idx.begin(), idx.end(), [&](int a, int b) {
    return P[a][0] < P[b][0] || (P[a][0] == P[b][0] && P[a][1] < P[b][1]);
  });
  auto cross = [&](int o, int a, int b) {
    return (P[a][0] - P[o][0]) * (P[b][1] - P[o][1]) - (P[a][1] - P[o][1]) * (P[b][0] - P[o][0]);
  };
  std::vector<int> H(2 * idx.size());
  size_t k = 0;
  for (size_t i = 0; i < idx.size(); i++) {
    while (k >= 2 && cross(H[k - 2], H[k - 1], idx[i]) <= 0) k--;
    H[k++] = idx[i];
  }
  for (size_t i = idx.size() - 1, t = k + 1; i > 0; i--) {
    while (k >= t && cross(H[k - 2], H[k - 1], idx[i - 1]) <= 0) k--;
    H[k++] = idx[i - 1];
  }
  H.resize(k > 0 ? k - 1 : 0);
  area = 0;
  for (size_t i = 0; i < H.size(); i++) {
    const auto &p = P[H[i]], &q = P[H[(i + 1) % H.size()]];
    area += p[0] * q[1] - q[0] * p[1];
  }
  area = std::fabs(area) / 2;
  return H;
}

struct HostGeom {
  avi::FrankJumpHost rec;
  double rCut;     // 0.65 * radius
  double phase;    // layer phase of the lattice along the normal
  avi::SiteJump jumps;
};

} // namespace

avi::FrankJumpSettings &avi::frankJumpSettings() { return gSettings; }

// Python switch (ctypes): on/off, minimum sheet population, sign mask.
extern "C" void pyFrankJumpConfig(int on, int minPopulation, int signs) {
  gSettings.on = on != 0;
  gSettings.minPopulation = minPopulation;
  gSettings.signs = signs;
  gKept = Kept{};
}

void avi::frankKeepAtoms(std::vector<avi::offsetCoords> &atoms, const avi::InputInfo &info,
                         bool isFcc) {
  gKept = Kept{};
  if (!gSettings.on || !isFcc) return;
  gKept.have = true;
  gKept.atoms = std::move(atoms);
  gKept.n2 = {{2L * info.ncellX, 2L * info.ncellY, 2L * info.ncellZ}};
  gKept.o4 = {{std::floor(info.originX * 10000.0) / 10000.0,
               std::floor(info.originY * 10000.0) / 10000.0,
               std::floor(info.originZ * 10000.0) / 10000.0}};
  gKept.latConst = info.latticeConst;
}

void avi::frankJump(const std::vector<std::tuple<Coords, bool, int, bool>> &defects,
                    const avi::InputInfo &info, avi::FrankJumpRes &out) {
  const auto t0 = std::chrono::steady_clock::now();
  Kept kept;
  std::swap(kept, gKept);
  if (!gSettings.on) return;
  out.enabled = true;
  out.minPopulation = gSettings.minPopulation;
  out.signs = gSettings.signs;
  auto finish = [&](const char *status) {
    out.status = status;
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  if (info.structure != "fcc") return finish("not_fcc");
  if (!kept.have) return finish("atoms_unavailable");
  const Coords L{{info.boxSizeX, info.boxSizeY, info.boxSizeZ}};
  const std::array<int, 3> nc{{info.ncellX, info.ncellY, info.ncellZ}};
  for (int t = 0; t < 3; t++)
    if (!(L[t] > 0) || nc[t] <= 0) return finish("invalid_inputs");
  Coords a3;
  for (int t = 0; t < 3; t++) a3[t] = L[t] / nc[t];
  const double a = (a3[0] + a3[1] + a3[2]) / 3;
  if (*std::max_element(a3.begin(), a3.end()) - *std::min_element(a3.begin(), a3.end()) > 0.01 * a)
    return finish("unsupported_cell");
  if (kept.atoms.size() < 100) return finish("insufficient_atoms");
  const double h = a / std::sqrt(3.0);

  // signed populations: surviving WS records of one cluster and one sign
  std::map<std::pair<std::string, int>, std::pair<int, std::vector<int>>> grouped;
  for (size_t i = 0; i < defects.size(); i++) {
    const auto &d = defects[i];
    if (!std::get<3>(d) || std::get<2>(d) == -1) continue;
    const int typ = std::get<1>(d) ? 1 : -1;
    auto &g = grouped[{std::to_string(std::get<2>(d)), typ}];
    g.first = std::get<2>(d);
    g.second.push_back((int)i);
  }
  std::vector<HostGeom> hosts;
  static const double s3 = std::sqrt(3.0);
  // One host from a set of records: the sheet tests, then the geometry. False if a test fails.
  auto tryHost = [&](int cluster, int sign, const std::vector<int> &ids, bool subSheet) -> bool {
    const size_t n = ids.size();
    std::vector<Coords> p(n);
    for (size_t j = 0; j < n; j++) {
      const auto &c = std::get<0>(defects[ids[j]]);
      for (int t = 0; t < 3; t++) // coords as printed (4 dp), then into the box
        p[j][t] = pmod(std::round(c[t] * 10000.0) / 10000.0, L[t]);
    }
    Coords center;
    bool spread = false;
    for (int t = 0; t < 3; t++) {
      std::complex<double> z{0, 0};
      for (size_t j = 0; j < n; j++) z += std::polar(1.0, 2 * kPi * p[j][t] / L[t]);
      z /= (double)n;
      if (std::abs(z) < 0.3) spread = true;
      center[t] = std::arg(z) * L[t] / (2 * kPi);
    }
    if (spread) return false;
    std::vector<Coords> q(n);
    for (int pass = 0; pass < 2; pass++) {
      Coords m{{0, 0, 0}};
      for (size_t j = 0; j < n; j++)
        for (int t = 0; t < 3; t++) {
          q[j][t] = wrapc(p[j][t] - center[t], L[t]);
          m[t] += q[j][t];
        }
      if (pass == 0)
        for (int t = 0; t < 3; t++) center[t] = pmod(center[t] + m[t] / n, L[t]);
    }
    double C[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, vals[3], V[3][3];
    for (size_t j = 0; j < n; j++)
      for (int r = 0; r < 3; r++)
        for (int s = 0; s < 3; s++) C[r][s] += q[j][r] * q[j][s] / n;
    eigh3(C, vals, V);
    const Coords raw{{V[0][0], V[1][0], V[2][0]}};
    Coords normal{{0, 0, 0}};
    double best = -1;
    for (int sx = -1; sx <= 1; sx += 2) // itertools.product((-1, 1), repeat=3) order
      for (int sy = -1; sy <= 1; sy += 2)
        for (int sz = -1; sz <= 1; sz += 2) {
          const Coords cand{{sx / s3, sy / s3, sz / s3}};
          const double v = std::fabs(dot(cand, raw));
          if (v > best) { best = v; normal = cand; }
        }
    if (dot(normal, raw) < 0)
      for (auto &x : normal) x = -x;
    if (normal[0] < 0)
      for (auto &x : normal) x = -x;
    const double alignment = std::fabs(dot(normal, raw));
    if (alignment < std::cos(10.0 * kPi / 180.0)) return false;
    const Coords e1{{V[0][1], V[1][1], V[2][1]}}, e2{{V[0][2], V[1][2], V[2][2]}};
    std::vector<std::array<double, 2>> uv(n);
    std::vector<double> r(n);
    for (size_t j = 0; j < n; j++) {
      uv[j] = {{dot(q[j], e1), dot(q[j], e2)}};
      r[j] = std::hypot(uv[j][0], uv[j][1]);
    }
    const double radius = quantile(r, 0.8);
    const double thickness = std::sqrt(std::max(vals[0], 0.0));
    if (radius < 1.3 * a || thickness > 0.45 * a) return false;
    double area = 0;
    const auto H = hull2(uv, area);
    if (H.size() < 3 || !(area > 1e-12)) return false; // Qhull would refuse it
    HostGeom g;
    g.rec.cluster = cluster;
    g.rec.sign = sign;
    g.rec.subSheet = subSheet;
    g.rec.coordIndices = ids;
    g.rec.center = center;
    g.rec.normal = normal;
    g.rec.pcaNormal = raw;
    g.rec.alignment = alignment;
    g.rec.thickness = thickness;
    g.rec.hullArea = area;
    g.rec.radius80 = radius;
    for (int v : H) {
      Coords w;
      for (int t = 0; t < 3; t++) w[t] = center[t] + uv[v][0] * e1[t] + uv[v][1] * e2[t];
      g.rec.hull.push_back(w);
    }
    g.rCut = 0.65 * radius;
    hosts.push_back(std::move(g));
    return true;
  };
  // The largest set of records of one group that lie on one {111} layer and are connected through
  // nearest neighbours: the part of a cluster that is a sheet when the cluster as a whole is not
  // (a platelet part-way between a (110) habit and a {111} sheet).
  auto layerSheet = [&](const std::vector<int> &ids) {
    const size_t n = ids.size();
    std::vector<Coords> q(n);
    Coords p0;
    for (int t = 0; t < 3; t++) p0[t] = pmod(std::round(std::get<0>(defects[ids[0]])[t] * 10000.0) / 10000.0, L[t]);
    for (size_t j = 0; j < n; j++)
      for (int t = 0; t < 3; t++)
        q[j][t] = wrapc(pmod(std::round(std::get<0>(defects[ids[j]])[t] * 10000.0) / 10000.0, L[t]) - p0[t], L[t]);
    const double link = 1.05 * a / std::sqrt(2.0);
    std::vector<int> best;
    for (int f = 0; f < 4; f++) {
      const Coords nrm{{1 / s3, (f & 1 ? -1 : 1) / s3, (f & 2 ? -1 : 1) / s3}};
      std::map<long, std::vector<int>> layers;
      for (size_t j = 0; j < n; j++) layers[std::lround(dot(q[j], nrm) / h)].push_back((int)j);
      for (const auto &lay : layers) {
        const auto &m = lay.second;
        if (m.size() <= best.size()) continue;
        std::vector<char> seen(m.size(), 0);
        for (size_t s0 = 0; s0 < m.size(); s0++) {
          if (seen[s0]) continue;
          std::vector<int> comp, stack{(int)s0};
          seen[s0] = 1;
          while (!stack.empty()) {
            const int u = stack.back();
            stack.pop_back();
            comp.push_back(m[u]);
            for (size_t w = 0; w < m.size(); w++) {
              if (seen[w]) continue;
              Coords d;
              for (int t = 0; t < 3; t++) d[t] = wrapc(q[m[w]][t] - q[m[u]][t], L[t]);
              if (std::sqrt(dot(d, d)) <= link) { seen[w] = 1; stack.push_back((int)w); }
            }
          }
          if (comp.size() > best.size()) best = comp;
        }
      }
    }
    std::vector<int> sub;
    std::sort(best.begin(), best.end());
    for (int j : best) sub.push_back(ids[j]);
    return sub;
  };
  for (const auto &it : grouped) {
    const int sign = it.first.second;
    const auto &ids = it.second.second;
    if ((int)ids.size() < gSettings.minPopulation) continue;
    out.nGroups++;
    if (!(gSettings.signs & (sign < 0 ? 1 : 2))) continue;
    if (tryHost(it.second.first, sign, ids, false)) continue;
    // the group as a whole is no sheet: its largest single-layer part, if that is one
    const std::vector<int> sub = layerSheet(ids);
    if ((int)sub.size() >= gSettings.minPopulation && sub.size() < ids.size())
      tryHost(it.second.first, sign, sub, true);
  }
  out.nSheets = (int)hosts.size();
  if (hosts.empty()) return finish("no_host");

  // Lattice sites from the WS anchors (half-lattice keys; site = (o4 + k/2) a).
  const auto &n2 = kept.n2;
  const auto &o4 = kept.o4;
  const double la = kept.latConst > 0 ? kept.latConst : a;
  auto siteOf = [&](const std::array<long, 3> &k) {
    return Coords{{(o4[0] + 0.5 * k[0]) * la, (o4[1] + 0.5 * k[1]) * la, (o4[2] + 0.5 * k[2]) * la}};
  };
  // all lattice sites share one layer phase along a {111} normal
  for (auto &g : hosts) {
    const Coords s0 = siteOf({{0, 0, 0}});
    Coords rel;
    for (int t = 0; t < 3; t++) rel[t] = wrapc(s0[t] - g.rec.center[t], L[t]);
    g.phase = std::arg(std::polar(1.0, 2 * kPi * dot(rel, g.rec.normal) / h)) * h / (2 * kPi);
  }
  const double axMax = 3.28 * h;
  struct SiteAcc { int count; Coords disp; Coords site; };
  std::unordered_map<long long, SiteAcc> sites;
  auto keyHash = [&](const std::array<long, 3> &k) {
    return ((long long)k[0] * n2[1] + k[1]) * n2[2] + k[2];
  };
  for (const auto &row : kept.atoms) {
    const auto &ar = std::get<0>(row);
    std::array<long, 3> k;
    for (int t = 0; t < 3; t++) {
      long v = std::lround((ar[t] - o4[t]) * 2.0) % n2[t];
      if (v < 0) v += n2[t];
      k[t] = v;
    }
    const Coords s = siteOf(k);
    bool inside = false;
    for (const auto &g : hosts) {
      Coords rel;
      for (int t = 0; t < 3; t++) rel[t] = wrapc(s[t] - g.rec.center[t], L[t]);
      const double ax = dot(rel, g.rec.normal) - g.phase;
      if (std::fabs(ax) > axMax) continue;
      const double r2 = dot(rel, rel) - (ax + g.phase) * (ax + g.phase);
      if (r2 < g.rCut * g.rCut) { inside = true; break; }
    }
    if (!inside) continue;
    const auto &c = std::get<2>(row);
    auto &acc = sites[keyHash(k)];
    if (acc.count++ == 0) {
      acc.site = s;
      for (int t = 0; t < 3; t++) acc.disp[t] = wrapc(c[t] - s[t], L[t]);
    }
  }
  out.nSites = sites.size();
  for (const auto &kv : sites) {
    const auto &acc = kv.second;
    if (acc.count != 1) continue;
    if (std::sqrt(dot(acc.disp, acc.disp)) >= 0.47 * a) continue;
    for (auto &g : hosts) {
      Coords rel;
      for (int t = 0; t < 3; t++) rel[t] = wrapc(acc.site[t] - g.rec.center[t], L[t]);
      const double axial = dot(rel, g.rec.normal);
      Coords rad;
      for (int t = 0; t < 3; t++) rad[t] = rel[t] - axial * g.rec.normal[t];
      if (!(std::sqrt(dot(rad, rad)) < g.rCut)) continue;
      g.jumps.add(acc.disp, axial - g.phase, h, 0.28);
    }
  }
  for (auto &g : hosts) {
    for (int d = 1; d <= 3; d++) {
      const int np = g.jumps.nP[d - 1], nm = g.jumps.nM[d - 1];
      if (std::min(np, nm) < 6) continue;
      const auto j = g.jumps.meanDifference(d - 1);
      g.rec.depths.push_back(avi::FrankJumpDepth{d, np, nm, j});
    }
    if (g.rec.depths.size() >= 2) out.hosts.push_back(std::move(g.rec));
  }
  finish(out.hosts.empty() ? "no_sufficiently_sampled_sheet_and_field" : "evaluated");
}

void avi::printFrankJump(const avi::FrankJumpRes &f, std::ostream &o) {
  const auto prec = o.precision();
  o << std::setprecision(6);
  auto vec = [&](const Coords &c) { o << "[" << c[0] << ", " << c[1] << ", " << c[2] << "]"; };
  o << ",\"frank_jump\": {\"status\": \"" << f.status << "\", \"min_population\": " << f.minPopulation
    << ", \"signs\": " << f.signs << ", \"n_groups\": " << f.nGroups << ", \"n_sheets\": " << f.nSheets
    << ", \"n_sites\": " << f.nSites << ", \"seconds\": " << f.seconds << ", \"hosts\": [";
  for (size_t i = 0; i < f.hosts.size(); i++) {
    const auto &h = f.hosts[i];
    o << (i ? ", " : "") << "{\"cluster\": " << h.cluster << ", \"sign\": " << h.sign;
    if (h.subSheet) o << ", \"sub_sheet\": true";
    o << ", \"count\": " << h.coordIndices.size() << ", \"coord_indices\": [";
    for (size_t j = 0; j < h.coordIndices.size(); j++) o << (j ? ", " : "") << h.coordIndices[j];
    o << "], \"center\": ";
    vec(h.center);
    o << ", \"normal\": ";
    vec(h.normal);
    o << ", \"pca_normal\": ";
    vec(h.pcaNormal);
    o << ", \"pca_normal_alignment\": " << h.alignment << ", \"thickness_rms\": " << h.thickness
      << ", \"projected_hull_area\": " << h.hullArea << ", \"radius_quantile_80\": " << h.radius80
      << ", \"projected_hull\": [";
    for (size_t j = 0; j < h.hull.size(); j++) {
      if (j) o << ", ";
      vec(h.hull[j]);
    }
    o << "], \"depths\": [";
    for (size_t j = 0; j < h.depths.size(); j++) {
      const auto &d = h.depths[j];
      o << (j ? ", " : "") << "{\"depth_layers\": " << d.depth << ", \"positive_samples\": " << d.nPlus
        << ", \"negative_samples\": " << d.nMinus << ", \"jump\": ";
      vec(d.jump);
      o << "}";
    }
    o << "]}";
  }
  o << "]}\n";
  o.precision(prec);
}
