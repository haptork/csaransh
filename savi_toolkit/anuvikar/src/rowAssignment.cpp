/*!
 * @file
 * HCP row-consistent assignment; see rowAssignment.hpp.
 * */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

#include <logger.hpp>
#include <rowAssignment.hpp>

namespace avi {
const char *const rowAxisLabels[7] = {"c",     "c+a_0", "c+a_1", "c+a_2",
                                      "c+a_3", "c+a_4", "c+a_5"};
const double rowAxisDirs[7][3] = {{0., 0., 1.},   {1., 0., 1.},   {.5, .5, 1.},
                                  {-.5, .5, 1.},  {-1., 0., 1.},  {-.5, -.5, 1.},
                                  {.5, -.5, 1.}};
} // namespace avi

namespace {
using avi::Coords;
constexpr int NAX = 7;
// orthogonal HCP basis in sixths of the (a, sqrt3 a, c) cell
constexpr int BASIS[4][3] = {{0, 0, 0}, {3, 1, 3}, {3, 3, 0}, {0, 4, 3}};

struct UnionFind {
  std::vector<int> p;
  int add() { p.push_back((int)p.size()); return (int)p.size() - 1; }
  int find(int x) {
    while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
    return x;
  }
  void unite(int a, int b) { // smaller index becomes the root
    a = find(a); b = find(b);
    if (a == b) return;
    if (a < b) p[b] = a; else p[a] = b;
  }
};

double median(std::vector<double> v) {
  if (v.empty()) return 99.0;
  std::sort(v.begin(), v.end());
  const auto n = v.size();
  return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double percentile(std::vector<double> v, double q) { // numpy 'linear'
  if (v.empty()) return 99.0;
  std::sort(v.begin(), v.end());
  const double pos = q / 100.0 * (double)(v.size() - 1);
  const auto lo = (size_t)std::floor(pos);
  const auto hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (pos - (double)lo);
}

struct Lattice {
  std::array<long, 3> n{{0, 0, 0}};
  std::array<double, 3> P{{0, 0, 0}}, L{{0, 0, 0}}, O{{0, 0, 0}}, o4{{0, 0, 0}};
  int basisOf[6][6][6];
  void init(const avi::InputInfo &info) {
    const double a = info.latticeConst;
    const double c = info.latticeConstC > 0 ? info.latticeConstC : a * 1.633;
    P = {{a, a * std::sqrt(3.0), c}};
    n = {{info.ncellX, info.ncellY, info.ncellZ}};
    O = {{info.originX, info.originY, info.originZ}};
    for (int i = 0; i < 3; i++) {
      L[i] = P[i] * (double)n[i];
      o4[i] = std::floor(O[i] * 10000.0) / 10000.0;
    }
    for (auto &x : basisOf) for (auto &y : x) for (auto &z : y) z = -1;
    for (int b = 0; b < 4; b++) basisOf[BASIS[b][0]][BASIS[b][1]][BASIS[b][2]] = b;
  }
  long nSites() const { return 4 * n[0] * n[1] * n[2]; }
  // integer site key (sixths, wrapped) of a wrapped AnuVikar anchor
  std::array<long, 3> keyOfAnchor(const Coords &a) const {
    std::array<long, 3> k;
    for (int i = 0; i < 3; i++) {
      const long period = 6 * n[i];
      k[i] = (long)(std::llround((a[i] - o4[i]) * 6.0) % period);
      if (k[i] < 0) k[i] += period;
    }
    return k;
  }
  long index(const std::array<long, 3> &k) const {
    const int b = basisOf[k[0] % 6][k[1] % 6][k[2] % 6];
    if (b < 0) return -1;
    return (((k[0] / 6) * n[1] + k[1] / 6) * n[2] + k[2] / 6) * 4 + b;
  }
  std::array<long, 3> keyOfIndex(long idx) const {
    const int b = (int)(idx % 4);
    long cell = idx / 4;
    const long cz = cell % n[2]; cell /= n[2];
    const long cy = cell % n[1];
    const long cx = cell / n[1];
    return {{cx * 6 + BASIS[b][0], cy * 6 + BASIS[b][1], cz * 6 + BASIS[b][2]}};
  }
  // site position relative to the origin O*P (A)
  Coords siteRel(long idx) const {
    const auto k = keyOfIndex(idx);
    return {{k[0] / 6.0 * P[0], k[1] / 6.0 * P[1], k[2] / 6.0 * P[2]}};
  }
  Coords wrapped(const Coords &c) const {
    Coords x;
    for (int i = 0; i < 3; i++) {
      x[i] = std::fmod(c[i] - O[i] * P[i], L[i]);
      if (x[i] < 0) x[i] += L[i];
    }
    return x;
  }
  Coords mi(Coords d) const {
    for (int i = 0; i < 3; i++) d[i] -= L[i] * std::round(d[i] / L[i]);
    return d;
  }
  Coords anchorOf(long idx) const { // same values as hcpPeriodicAnchor
    const auto k = keyOfIndex(idx);
    Coords a;
    for (int i = 0; i < 3; i++)
      a[i] = avi::hcpPeriodicAnchor(o4[i] + k[i] / 6.0, o4[i], (int)n[i]);
    return a;
  }
};

double norm(const Coords &d) { return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]); }

struct Chain {
  int axis;
  int dD, dV;
  size_t firstAtom;
  std::vector<size_t> atoms;  // atom indices (ascending)
  std::vector<long> rows;     // row site per atom
  std::vector<double> angs;
  std::vector<long> doubleSites; // sites with occupancy 2 after the move
  bool applied{false};
  int region{-1};
};

// spatial grid over a point set (periodic), cell >= link
struct Grid {
  std::array<long, 3> m{{1, 1, 1}};
  std::array<double, 3> g{{1, 1, 1}};
  std::unordered_map<long, std::vector<int>> cells;
  void init(const std::array<double, 3> &L, double link) {
    for (int i = 0; i < 3; i++) {
      m[i] = std::max(1L, (long)std::floor(L[i] / link));
      g[i] = L[i] / (double)m[i];
    }
  }
  std::array<long, 3> cellOf(const Coords &x) const {
    std::array<long, 3> c;
    for (int i = 0; i < 3; i++) {
      c[i] = (long)std::floor(x[i] / g[i]);
      c[i] = ((c[i] % m[i]) + m[i]) % m[i];
    }
    return c;
  }
  long key(const std::array<long, 3> &c) const { return (c[0] * m[1] + c[1]) * m[2] + c[2]; }
  void add(const Coords &x, int i) { cells[key(cellOf(x))].push_back(i); }
  template <class F> void around(const Coords &x, F f) const {
    const auto c = cellOf(x);
    long seen[27]; int ns = 0;
    for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++)
    for (int dz = -1; dz <= 1; dz++) {
      std::array<long, 3> q{{((c[0] + dx) % m[0] + m[0]) % m[0], ((c[1] + dy) % m[1] + m[1]) % m[1],
                             ((c[2] + dz) % m[2] + m[2]) % m[2]}};
      const long k = key(q);
      if (std::find(seen, seen + ns, k) != seen + ns) continue;
      seen[ns++] = k;
      auto it = cells.find(k);
      if (it == cells.end()) continue;
      for (int i : it->second) f(i);
    }
  }
};
} // namespace

void avi::rowAssignment(std::vector<offsetCoords> &atoms, const InputInfo &info,
                        const Config &config, RowAssignRes &out) {
  using std::get;
  const auto tStart = std::chrono::steady_clock::now();
  out.enabled = true;
  out.t0 = config.rowAssignT0;
  out.link = config.rowAssignLink;
  out.acceptDeg = config.rowAssignAcceptDeg;
  out.applyDeg = config.rowAssignApplyDeg;
  out.minPairs = config.rowAssignMinPairs;
  out.targets = config.rowAssignTargets;
  out.decision = config.rowAssignDecision;
  out.pairDeg = config.rowAssignPairDeg;
  out.patchPairs = config.rowAssignPatchPairs;
  out.recordAtoms = config.rowAssignRecordAtoms;
  out.nAtoms = atoms.size();
  auto finish = [&](const std::string &status) {
    out.status = status;
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
  };
  Lattice lat;
  lat.init(info);
  const long nSites = lat.nSites();
  if (nSites <= 0 || nSites > (long)UINT32_MAX) return finish("skipped:cells");

  // occupancy of the nearest-site assignment
  std::vector<uint8_t> occ((size_t)nSites, 0);
  for (const auto &a : atoms) {
    const long s = lat.index(lat.keyOfAnchor(get<0>(a)));
    if (s < 0) return finish("skipped:anchor_not_on_hcp_lattice");
    if (occ[s] < 255) occ[s]++;
  }

  // candidates
  std::vector<size_t> cand;
  for (size_t i = 0; i < atoms.size(); i++)
    if (get<1>(atoms[i]) > out.t0) cand.push_back(i);
  out.nCandidates = cand.size();
  if (cand.empty()) return finish("no_candidates");

  std::array<Coords, NAX> tdir;
  for (int t = 0; t < NAX; t++) {
    Coords d{{rowAxisDirs[t][0] * lat.P[0], rowAxisDirs[t][1] * lat.P[1], rowAxisDirs[t][2] * lat.P[2]}};
    const double nn = norm(d);
    for (auto &x : d) x /= nn;
    tdir[t] = d;
  }
  // zigzag lateral offset of each axis: smallest distance from the line of T of
  // an out-of-plane nearest-neighbour hop (c: a/sqrt3, c+a: a/(2 sqrt3))
  std::array<double, NAX> zig;
  for (int t = 0; t < NAX; t++) {
    zig[t] = 1e300;
    for (int k = 0; k < 6; k++) for (int sz = -1; sz <= 1; sz += 2) {
      const double ang = M_PI / 6.0 + k * M_PI / 3.0, r = lat.P[0] / std::sqrt(3.0);
      const Coords h{{r * std::cos(ang), r * std::sin(ang), sz * lat.P[2] / 2.0}};
      const double dot = h[0] * tdir[t][0] + h[1] * tdir[t][1] + h[2] * tdir[t][2];
      zig[t] = std::min(zig[t], std::sqrt(std::max(0.0, h[0] * h[0] + h[1] * h[1] + h[2] * h[2] - dot * dot)));
    }
  }
  const size_t nc = cand.size();
  std::vector<Coords> xc(nc);           // wrapped candidate positions
  std::vector<long> nearest(nc);
  std::vector<std::array<long, NAX>> row(nc);
  const double tie = 1e-10 * lat.P[0] * lat.P[0];
  {
    struct Site { long idx; double d2; double perp[NAX]; Coords dn; };
    std::vector<Site> sites;
    sites.reserve(500);
    for (size_t j = 0; j < nc; j++) {
      const auto &a = atoms[cand[j]];
      xc[j] = lat.wrapped(get<2>(a));
      nearest[j] = lat.index(lat.keyOfAnchor(get<0>(a)));
      std::array<long, 3> c0;
      for (int i = 0; i < 3; i++) c0[i] = (long)std::floor(xc[j][i] / lat.P[i]);
      sites.clear();
      for (int dx = -2; dx <= 2; dx++) for (int dy = -2; dy <= 2; dy++)
      for (int dz = -2; dz <= 2; dz++) for (int b = 0; b < 4; b++) {
        const long cc[3] = {c0[0] + dx, c0[1] + dy, c0[2] + dz};
        Site s;
        Coords d;
        std::array<long, 3> k;
        s.d2 = 0;
        for (int i = 0; i < 3; i++) {
          d[i] = xc[j][i] - (cc[i] + BASIS[b][i] / 6.0) * lat.P[i];
          s.d2 += d[i] * d[i];
          k[i] = ((cc[i] % lat.n[i] + lat.n[i]) % lat.n[i]) * 6 + BASIS[b][i];
        }
        for (int t = 0; t < NAX; t++) {
          const double dot = d[0] * tdir[t][0] + d[1] * tdir[t][1] + d[2] * tdir[t][2];
          s.perp[t] = std::max(0.0, s.d2 - dot * dot);
        }
        s.idx = lat.index(k);
        sites.push_back(s);
      }
      const auto nrel = lat.siteRel(nearest[j]);
      for (auto &s : sites) {
        const auto r = lat.siteRel(s.idx);
        s.dn = lat.mi({{r[0] - nrel[0], r[1] - nrel[1], r[2] - nrel[2]}});
      }
      // allowed under targets == 1: own site, or an out-of-plane nn hop whose
      // distance from the line of T is the zigzag offset of T's rows
      auto allowed = [&](const Site &s, int t) {
        if (out.targets == 0 || s.idx == nearest[j]) return true;
        const auto &d = s.dn;
        const double L = norm(d);
        if (!(std::abs(std::abs(d[2]) - lat.P[2] / 2.0) < 0.1 && L < 1.15 * lat.P[0])) return false;
        const double dot = d[0] * tdir[t][0] + d[1] * tdir[t][1] + d[2] * tdir[t][2];
        return std::sqrt(std::max(0.0, L * L - dot * dot)) <= zig[t] + 0.1;
      };
      for (int t = 0; t < NAX; t++) {
        double best = 1e300;
        for (const auto &s : sites) if (allowed(s, t)) best = std::min(best, s.perp[t]);
        double bd = 1e300; long bi = -1;
        for (const auto &s : sites)
          if (allowed(s, t) && s.perp[t] <= best + tie && s.d2 < bd) { bd = s.d2; bi = s.idx; }
        row[j][t] = bi;
      }
    }
  }

  // chains per axis
  std::unordered_map<size_t, int> candOf;
  candOf.reserve(nc * 2);
  for (size_t j = 0; j < nc; j++) candOf[cand[j]] = (int)j;
  std::vector<Chain> chains; // dD <= 0 only
  std::vector<char> switchedAny(nc, 0);
  std::vector<uint8_t> needSite; // sites whose occupants are needed (lazy)
  for (int t = 0; t < NAX; t++) {
    std::unordered_map<long, int> siteId;
    UnionFind uf;
    std::vector<size_t> sw;
    auto sid = [&](long s) {
      auto it = siteId.find(s);
      if (it != siteId.end()) return it->second;
      const int id = uf.add();
      siteId.emplace(s, id);
      return id;
    };
    for (size_t j = 0; j < nc; j++) {
      if (row[j][t] == nearest[j]) continue;
      sw.push_back(j);
      switchedAny[j] = 1;
      uf.unite(sid(nearest[j]), sid(row[j][t]));
    }
    if (sw.empty()) continue;
    // group switched candidates by chain, ascending atom index within each
    std::unordered_map<int, std::vector<size_t>> byRoot;
    std::vector<int> rootOrder;
    for (auto j : sw) {
      const int r = uf.find(siteId[nearest[j]]);
      auto &v = byRoot[r];
      if (v.empty()) rootOrder.push_back(r);
      v.push_back(j);
    }
    for (int r : rootOrder) {
      const auto &js = byRoot[r];
      std::unordered_map<long, std::array<int, 2>> delta; // site -> (minus, plus)
      for (auto j : js) { delta[nearest[j]][0]++; delta[row[j][t]][1]++; }
      int dD = 0, dV = 0;
      std::vector<long> dbl;
      for (const auto &kv : delta) {
        const int before = occ[kv.first];
        const int after = before - kv.second[0] + kv.second[1];
        dD += std::abs(after - 1) - std::abs(before - 1);
        dV += (after == 0) - (before == 0);
        if (after == 2) dbl.push_back(kv.first);
      }
      if (dD > 0) continue;
      Chain ch;
      ch.axis = t; ch.dD = dD; ch.dV = dV;
      for (auto j : js) { ch.atoms.push_back(cand[j]); ch.rows.push_back(row[j][t]); }
      ch.firstAtom = ch.atoms.front();
      std::sort(dbl.begin(), dbl.end());
      ch.doubleSites = dbl;
      if (!dbl.empty()) {
        if (needSite.empty()) needSite.assign((size_t)nSites, 0);
        for (auto s : dbl) needSite[s] = 1;
      }
      chains.push_back(std::move(ch));
    }
  }
  for (size_t j = 0; j < nc; j++) out.nSwitched += switchedAny[j];
  // diagnostic: row site is not one of the 6 out-of-plane neighbours of the nearest site
  auto beyondNn = [&](long r, long n) {
    const auto a = lat.siteRel(r), b = lat.siteRel(n);
    const auto d = lat.mi({{a[0] - b[0], a[1] - b[1], a[2] - b[2]}});
    return !(std::abs(d[2]) > 0.1 && norm(d) < 1.15 * lat.P[0]);
  };
  for (size_t j = 0; j < nc; j++)
    for (int t = 0; t < NAX; t++)
      if (row[j][t] != nearest[j] && beyondNn(row[j][t], nearest[j])) out.nRowSiteBeyondNn++;

  // occupants (nearest assignment) of the doubly occupied sites after a move
  std::unordered_map<long, std::vector<size_t>> siteAtoms;
  if (!needSite.empty()) {
    for (size_t i = 0; i < atoms.size(); i++) {
      const long s = lat.index(lat.keyOfAnchor(get<0>(atoms[i])));
      if (needSite[s]) siteAtoms[s].push_back(i);
    }
  }
  auto posOf = [&](size_t i) { return lat.wrapped(get<2>(atoms[i])); };
  for (auto &ch : chains) {
    const auto &T = tdir[ch.axis];
    for (auto s : ch.doubleSites) {
      std::vector<size_t> occs;
      for (size_t k = 0; k < ch.atoms.size(); k++)
        if (ch.rows[k] == s) occs.push_back(ch.atoms[k]);
      for (auto i : siteAtoms[s]) {
        auto it = candOf.find(i);
        if (it != candOf.end() && row[it->second][ch.axis] != nearest[it->second]) continue;
        occs.push_back(i);
      }
      if (occs.size() != 2) continue;
      const auto p0 = posOf(occs[0]), p1 = posOf(occs[1]);
      const auto v = lat.mi({{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]}});
      const double c = std::min(1.0, std::abs(v[0] * T[0] + v[1] * T[1] + v[2] * T[2]) / norm(v));
      ch.angs.push_back(std::acos(c) * 180.0 / M_PI);
    }
  }

  // regions: spatial components of atoms switched under any axis
  std::vector<size_t> U;
  for (size_t j = 0; j < nc; j++) if (switchedAny[j]) U.push_back(cand[j]);
  std::vector<Coords> xu(U.size());
  for (size_t u = 0; u < U.size(); u++) xu[u] = xc[candOf[U[u]]];
  Grid grid;
  grid.init(lat.L, out.link);
  for (size_t u = 0; u < U.size(); u++) grid.add(xu[u], (int)u);
  UnionFind ruf;
  ruf.p.resize(U.size());
  std::iota(ruf.p.begin(), ruf.p.end(), 0);
  const double link2 = out.link * out.link;
  for (size_t u = 0; u < U.size(); u++)
    grid.around(xu[u], [&](int v) {
      if (v <= (int)u) return;
      const auto d = lat.mi({{xu[v][0] - xu[u][0], xu[v][1] - xu[u][1], xu[v][2] - xu[u][2]}});
      if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= link2) ruf.unite((int)u, v);
    });
  // region of a chain = region of its first atom
  std::unordered_map<int, std::vector<int>> regChains; // root -> chain indices
  std::vector<int> regOrder;
  for (size_t c = 0; c < chains.size(); c++) {
    const auto u = (int)(std::lower_bound(U.begin(), U.end(), chains[c].firstAtom) - U.begin());
    const int r = ruf.find(u);
    auto &v = regChains[r];
    if (v.empty()) regOrder.push_back(r);
    v.push_back((int)c);
  }
  std::sort(regOrder.begin(), regOrder.end());
  out.nRegions = regOrder.size();
  std::unordered_map<int, int> regPos;
  for (size_t k = 0; k < regOrder.size(); k++) regPos[regOrder[k]] = (int)k;
  std::vector<RowRegion> regs(regOrder.size());
  // V0 / X0: empty / multiply occupied sites within link of a region atom
  for (long s = 0; s < nSites; s++) {
    if (occ[s] == 1) continue;
    const auto x = lat.siteRel(s);
    std::vector<int> hit;
    grid.around(x, [&](int v) {
      const auto d = lat.mi({{xu[v][0] - x[0], xu[v][1] - x[1], xu[v][2] - x[2]}});
      if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] >= link2) return;
      const int r = ruf.find(v);
      if (std::find(hit.begin(), hit.end(), r) == hit.end()) hit.push_back(r);
    });
    for (int r : hit) {
      auto it = regPos.find(r);
      if (it == regPos.end()) continue;
      if (occ[s] == 0) regs[it->second].V0++;
      else regs[it->second].X0 += occ[s] - 1;
    }
  }
  // region atoms: count and centre
  {
    std::vector<int> cnt(regOrder.size(), 0);
    std::vector<Coords> sum(regOrder.size(), Coords{{0, 0, 0}});
    std::vector<int> ref(regOrder.size(), -1);
    for (size_t u = 0; u < U.size(); u++) {
      auto it = regPos.find(ruf.find((int)u));
      if (it == regPos.end()) continue;
      const int k = it->second;
      if (ref[k] < 0) { ref[k] = (int)u; regs[k].firstAtom = U[u]; }
      const auto d = lat.mi({{xu[u][0] - xu[ref[k]][0], xu[u][1] - xu[ref[k]][1], xu[u][2] - xu[ref[k]][2]}});
      for (int i = 0; i < 3; i++) sum[k][i] += d[i];
      cnt[k]++;
    }
    for (size_t k = 0; k < regs.size(); k++) {
      regs[k].nAtoms = (size_t)cnt[k];
      for (int i = 0; i < 3; i++)
        regs[k].centre[i] = xu[ref[k]][i] + sum[k][i] / cnt[k] + lat.O[i] * lat.P[i];
    }
  }

  // decision per region, then apply
  std::unordered_map<long, int> appliedSiteRegion;
  int printedRegions = 0; // regions with best >= 0 before k (their index when printed)
  for (size_t k = 0; k < regs.size(); k++) {
    if (k > 0 && regs[k - 1].best >= 0) printedRegions++;
    auto &R = regs[k];
    const auto &mine = regChains[regOrder[k]];
    std::array<RowAxisStat, NAX> st;
    std::array<std::vector<double>, NAX> all;
    std::array<bool, NAX> present{};
    for (int c : mine) {
      const auto &ch = chains[c];
      auto &p = st[ch.axis];
      present[ch.axis] = true;
      all[ch.axis].insert(all[ch.axis].end(), ch.angs.begin(), ch.angs.end());
      if (!ch.angs.empty() && median(ch.angs) > out.applyDeg) continue;
      for (double a : ch.angs) p.aligned += (a <= out.applyDeg);
      p.dD += ch.dD; p.dV += ch.dV; p.atoms += (int)ch.atoms.size(); p.chains++;
    }
    int best = -1, bestAx = -1;
    for (int t = 0; t < NAX; t++) {
      if (!present[t]) continue;
      auto &p = st[t];
      p.axis = t;
      p.nAll = all[t].size();
      p.med = median(all[t]);
      p.p90 = percentile(all[t], 90.0);
      if (p.nAll > 0) R.axes.push_back(p);
      if ((int)p.nAll >= out.minPairs && (bestAx < 0 || p.med < st[bestAx].med)) bestAx = t;
    }
    if (bestAx < 0) { R.reason = "too_few_pairs"; continue; }
    for (size_t q = 0; q < R.axes.size(); q++) if (R.axes[q].axis == bestAx) best = (int)q;
    R.best = best;
    double runner = 99.0;
    for (size_t q = 0; q < R.axes.size(); q++) {
      const auto &p = R.axes[q];
      if ((int)q == best || (int)p.nAll < out.minPairs) continue;
      if (R.runner < 0 || p.med < runner) { runner = p.med; R.runner = (int)q; }
    }
    const auto &p = st[bestAx];
    // local decision: chains of T* whose own pairs are aligned
    auto localOk = [&](const Chain &ch) { return !ch.angs.empty() && median(ch.angs) <= out.pairDeg; };
    int locPairs = 0, locDV = 0;
    if (out.decision == 1)
      for (int c : mine) {
        const auto &ch = chains[c];
        if (ch.axis == bestAx && localOk(ch)) { locPairs += (int)ch.angs.size(); locDV += ch.dV; }
      }
    // patch decision: aligned chains and pair-less chains of T* joined in space
    // (link); a patch is applied when it holds >= patchPairs aligned pairs
    std::unordered_set<int> keep;
    if (out.decision == 2) {
      std::vector<int> pc;
      for (int c : mine) {
        const auto &ch = chains[c];
        if (ch.axis == bestAx && (ch.angs.empty() || localOk(ch))) pc.push_back(c);
      }
      UnionFind puf;
      puf.p.resize(pc.size());
      std::iota(puf.p.begin(), puf.p.end(), 0);
      Grid pg;
      pg.init(lat.L, out.link);
      std::vector<std::pair<Coords, int>> pts;
      for (size_t q = 0; q < pc.size(); q++)
        for (auto i : chains[pc[q]].atoms) {
          pts.emplace_back(xc[candOf[i]], (int)q);
          pg.add(pts.back().first, (int)pts.size() - 1);
        }
      for (size_t u = 0; u < pts.size(); u++)
        pg.around(pts[u].first, [&](int v) {
          if (v <= (int)u || pts[v].second == pts[u].second) return;
          const auto d = lat.mi({{pts[v].first[0] - pts[u].first[0], pts[v].first[1] - pts[u].first[1],
                                  pts[v].first[2] - pts[u].first[2]}});
          if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= link2) puf.unite(pts[u].second, pts[v].second);
        });
      std::unordered_map<int, int> compPairs;
      for (size_t q = 0; q < pc.size(); q++) compPairs[puf.find((int)q)] += (int)chains[pc[q]].angs.size();
      for (size_t q = 0; q < pc.size(); q++)
        if (compPairs[puf.find((int)q)] >= out.patchPairs) {
          keep.insert(pc[q]);
          locPairs += (int)chains[pc[q]].angs.size();
          locDV += chains[pc[q]].dV;
        }
    }
    const int aligned = out.decision >= 1 ? locPairs : p.aligned;
    const int vAfter = R.V0 + (out.decision >= 1 ? locDV : p.dV);
    R.localPairs = locPairs;
    std::string why;
    if (out.decision == 0 && !(p.med <= out.acceptDeg)) why += "angle";
    if (aligned < out.minPairs) why += std::string(why.empty() ? "" : "+") + "aligned_pairs";
    if (vAfter > aligned) why += std::string(why.empty() ? "" : "+") + "vacancy_guard";
    R.accepted = why.empty();
    R.reason = R.accepted ? "accepted" : why;
    if (!R.accepted) continue;
    for (int c : mine) {
      auto &ch = chains[c];
      if (ch.axis != bestAx) continue;
      if (out.decision == 1 && !localOk(ch)) continue;
      if (out.decision == 2 && !keep.count(c)) continue;
      if (!ch.angs.empty() && median(ch.angs) > out.applyDeg) continue;
      ch.applied = true;
      std::unordered_set<long> touched;
      for (size_t q = 0; q < ch.atoms.size(); q++) {
        const size_t i = ch.atoms[q];
        const long s = ch.rows[q];
        touched.insert(s);
        touched.insert(nearest[candOf[i]]);
        if (beyondNn(s, nearest[candOf[i]])) out.nMovedBeyondNn++;
        const auto site = lat.siteRel(s);
        const auto x = lat.wrapped(get<2>(atoms[i]));
        get<0>(atoms[i]) = lat.anchorOf(s);
        get<1>(atoms[i]) = norm(lat.mi({{x[0] - site[0], x[1] - site[1], x[2] - site[2]}}));
        if (out.recordAtoms) {
          out.movedAtoms.emplace_back(get<3>(atoms[i]), get<0>(atoms[i]));
          const auto from = lat.siteRel(nearest[candOf[i]]);
          const Coords xr{{x[0], x[1], x[2]}};
          out.movedDetail.push_back({i, printedRegions, ch.axis, from, site, xr});
        }
      }
      for (auto s : touched) {
        auto it = appliedSiteRegion.find(s);
        if (it == appliedSiteRegion.end()) appliedSiteRegion.emplace(s, (int)k);
        else if (it->second != (int)k) out.nSiteConflicts++;
      }
      R.moved += (int)ch.atoms.size();
      R.dV += ch.dV;
      R.dX += ch.dD - ch.dV;
    }
    out.movedTotal += R.moved;
    out.dVTotal += R.dV;
    out.dXTotal += R.dX;
  }
  if (out.recordAtoms) {
    std::vector<int> printed(regs.size(), -1);
    int np = 0;
    for (size_t k = 0; k < regs.size(); k++) if (regs[k].best >= 0) printed[k] = np++;
    for (size_t k = 0; k < regs.size(); k++)
      for (int c : regChains[regOrder[k]]) {
        const auto &ch = chains[c];
        out.chainDetail.push_back({printed[k], ch.axis, ch.dD, ch.dV, (int)ch.atoms.size(), ch.applied, ch.angs});
      }
  }
  for (auto &R : regs)
    if (R.best >= 0) out.regions.push_back(std::move(R));
  if (out.nSiteConflicts)
    Logger::inst().log_warning("row assignment: " + std::to_string(out.nSiteConflicts) +
                               " sites touched by applied chains of two regions");
  finish(out.movedTotal > 0 ? "applied" : "declined");
}
