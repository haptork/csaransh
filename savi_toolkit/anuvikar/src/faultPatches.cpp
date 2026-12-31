/*!
 * @file
 * FCC stacking-fault patch stream: unit test and patch test on the
 * displacement field of displaced atoms (see faultPatches.hpp).
 * */
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <tuple>

#include <faultPatches.hpp>

namespace {

using avi::Coords;

inline double dot(const Coords &a, const std::array<double, 3> &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline Coords minImage(Coords d, const Coords &box) {
  for (int i = 0; i < 3; i++)
    if (box[i] > 0) d[i] -= box[i] * std::round(d[i] / box[i]);
  return d;
}

inline Coords sub(const Coords &a, const Coords &b) {
  return Coords{{a[0] - b[0], a[1] - b[1], a[2] - b[2]}};
}

inline double norm(const Coords &a) {
  return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

// All index pairs (i < j) whose minimum-image distance is <= rc (periodic box).
template <class F>
void pairsWithin(const std::vector<Coords> &pts, const Coords &box, double rc,
                 F &&fn) {
  const size_t n = pts.size();
  if (n < 2) return;
  std::array<int, 3> nc;
  for (int d = 0; d < 3; d++)
    nc[d] = std::max(1, (int)std::floor(box[d] / rc));
  auto cellOf = [&](const Coords &p) {
    std::array<int, 3> c;
    for (int d = 0; d < 3; d++) {
      double x = std::fmod(p[d], box[d]);
      if (x < 0) x += box[d];
      int ci = (int)std::floor(x / box[d] * nc[d]);
      if (ci >= nc[d]) ci = nc[d] - 1;
      if (ci < 0) ci = 0;
      c[d] = ci;
    }
    return c;
  };
  auto key = [&](const std::array<int, 3> &c) {
    return ((long)c[0] * nc[1] + c[1]) * nc[2] + c[2];
  };
  std::vector<long> cellKey(n);
  std::vector<std::array<int, 3>> cellIdx(n);
  std::map<long, std::vector<size_t>> cells;
  for (size_t i = 0; i < n; i++) {
    cellIdx[i] = cellOf(pts[i]);
    cellKey[i] = key(cellIdx[i]);
    cells[cellKey[i]].push_back(i);
  }
  const double rc2 = rc * rc;
  for (size_t i = 0; i < n; i++) {
    std::set<long> seen;
    for (int dx = -1; dx <= 1; dx++)
      for (int dy = -1; dy <= 1; dy++)
        for (int dz = -1; dz <= 1; dz++) {
          std::array<int, 3> c{{(cellIdx[i][0] + dx + nc[0]) % nc[0],
                                (cellIdx[i][1] + dy + nc[1]) % nc[1],
                                (cellIdx[i][2] + dz + nc[2]) % nc[2]}};
          auto k = key(c);
          if (!seen.insert(k).second) continue;
          auto it = cells.find(k);
          if (it == cells.end()) continue;
          for (auto j : it->second) {
            if (j <= i) continue;
            auto d = minImage(sub(pts[j], pts[i]), box);
            if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= rc2) fn(i, j, d);
          }
        }
  }
}

struct UF {
  std::vector<int> p;
  explicit UF(size_t n) : p(n) { std::iota(p.begin(), p.end(), 0); }
  int find(int x) {
    while (p[x] != x) x = p[x] = p[p[x]];
    return x;
  }
  void unite(int a, int b) {
    a = find(a);
    b = find(b);
    if (a != b) p[std::max(a, b)] = std::min(a, b);
  }
};

} // namespace

const std::vector<std::array<int, 3>> &avi::faultVariants112() {
  static const std::vector<std::array<int, 3>> v = [] {
    std::set<std::array<int, 3>> s;
    const std::array<std::array<int, 3>, 3> perms{
        {{{1, 1, 2}}, {{1, 2, 1}}, {{2, 1, 1}}}};
    for (const auto &p : perms)
      for (int sx : {1, -1})
        for (int sy : {1, -1})
          for (int sz : {1, -1})
            s.insert(std::array<int, 3>{{p[0] * sx, p[1] * sy, p[2] * sz}});
    return std::vector<std::array<int, 3>>(s.begin(), s.end());
  }();
  return v;
}

const std::array<std::array<int, 3>, 4> &avi::faultNormals111() {
  static const std::array<std::array<int, 3>, 4> n{
      {{{1, 1, 1}}, {{1, 1, -1}}, {{1, -1, 1}}, {{-1, 1, 1}}}};
  return n;
}

namespace {
std::vector<std::array<int, 3>> signedFamily(std::array<int, 3> base) {
  std::set<std::array<int, 3>> s;
  std::sort(base.begin(), base.end());
  do {
    for (int sx : {1, -1})
      for (int sy : {1, -1})
        for (int sz : {1, -1})
          s.insert(std::array<int, 3>{{base[0] * sx, base[1] * sy, base[2] * sz}});
  } while (std::next_permutation(base.begin(), base.end()));
  return std::vector<std::array<int, 3>>(s.begin(), s.end());
}
} // namespace

const std::vector<avi::JumpClass> &avi::faultJumpClasses() {
  static const std::vector<JumpClass> c{
      JumpClass{"shockley", faultVariants112(), 6, true},
      JumpClass{"perfect", signedFamily({{0, 1, 1}}), 2, false}};
  return c;
}

void avi::FaultSiteMap::init(std::array<int, 3> cells, Coords origin4dp, double latConst) {
  for (int i = 0; i < 3; i++) n2[i] = 2L * std::max(cells[i], 1);
  o4 = origin4dp;
  a = latConst;
  const size_t n = (size_t)n2[0] * n2[1] * n2[2];
  d.assign(3 * n, 0.0f);
  cnt.assign(n, 0);
}

bool avi::FaultSiteMap::keyOf(const Coords &ar, std::array<long, 3> &k) const {
  for (int i = 0; i < 3; i++) {
    long v = std::lround((ar[i] - o4[i]) * 2.0) % n2[i];
    if (v < 0) v += n2[i];
    k[i] = v;
  }
  return n2[0] > 0;
}

void avi::FaultSiteMap::add(const Coords &ar, const Coords &disp) {
  std::array<long, 3> k;
  if (!keyOf(ar, k)) return;
  const size_t idx = ((size_t)k[0] * n2[1] + k[1]) * n2[2] + k[2];
  if (cnt[idx] < 255) cnt[idx]++;
  for (int i = 0; i < 3; i++) d[3 * idx + i] = (float)disp[i];
}

bool avi::FaultSiteMap::get(std::array<long, 3> k, Coords &disp, Coords &site) const {
  for (int i = 0; i < 3; i++) {
    k[i] %= n2[i];
    if (k[i] < 0) k[i] += n2[i];
  }
  const size_t idx = ((size_t)k[0] * n2[1] + k[1]) * n2[2] + k[2];
  if (cnt[idx] != 1) return false;
  for (int i = 0; i < 3; i++) {
    disp[i] = d[3 * idx + i];
    // the same anchor as the defect sites (periodicAnchor): wrapped, on the measured origin
    site[i] = std::round((o4[i] + 0.5 * k[i]) * 10000.0) / 10000.0 * a;
  }
  return true;
}

void avi::faultPatchStream(const std::vector<FaultNode> &nodesIn,
                           const Coords &box, double a,
                           const Coords &originCart, FaultStreamRes &out,
                           int unitMode, bool requireOpposite,
                           const FaultSiteMap *siteMap) {
  out.nodes.clear();
  out.units.clear();
  out.patches.clear();
  out.jumps.clear();
  out.sampledSites.clear();
  out.jumpSites.clear();
  const auto &classes = faultJumpClasses();
  out.nNodes = nodesIn.size();
  out.nUnits = out.nPatches = 0;
  out.nUnitsByClass.assign(classes.size(), 0);
  out.jHist.assign(31, 0);
  out.angHist.assign(10, 0);
  out.largestRejected = 0;
  out.unitMode = unitMode;
  out.requireOpposite = (unitMode == 0) ? true : requireOpposite;
  if (unitMode != 0 && siteMap == nullptr) return;
  if (nodesIn.size() < (unitMode == 0 ? 2u : 1u) || box[0] <= 0 || box[1] <= 0 || box[2] <= 0) return;
  const bool needOpp = out.requireOpposite;
  const double nn = a / std::sqrt(2.0), d111 = a / std::sqrt(3.0);
  std::array<std::array<double, 3>, 4> N;
  for (int k = 0; k < 4; k++)
    for (int d = 0; d < 3; d++)
      N[k][d] = faultNormals111()[k][d] / std::sqrt(3.0);
  // per class: unit vectors, |vector|, in-plane members per plane
  struct ClassData {
    std::vector<std::array<double, 3>> V;
    double len;
    std::array<std::vector<int>, 4> inplane;
  };
  std::vector<ClassData> CD(classes.size());
  for (size_t c = 0; c < classes.size(); c++) {
    const auto &vi = classes[c].vectors;
    const auto &v0 = vi[0];
    const double ilen = std::sqrt(double(v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]));
    CD[c].len = a * ilen / classes[c].denominator;
    CD[c].V.resize(vi.size());
    for (size_t i = 0; i < vi.size(); i++)
      for (int d = 0; d < 3; d++) CD[c].V[i][d] = vi[i][d] / ilen;
    for (int k = 0; k < 4; k++)
      for (size_t i = 0; i < vi.size(); i++)
        if (std::fabs(dot(Coords{{CD[c].V[i][0], CD[c].V[i][1], CD[c].V[i][2]}}, N[k])) < 1e-9)
          CD[c].inplane[k].push_back((int)i);
  }

  // node set; modes 1/2 append the non-candidate neighbours they use (kind 3)
  std::vector<FaultNode> nodes = nodesIn;
  std::vector<Coords> S(nodes.size()), D(nodes.size());
  for (size_t i = 0; i < nodes.size(); i++) {
    S[i] = nodes[i].site;
    D[i] = minImage(sub(nodes[i].atom, nodes[i].site), box);
  }
  const double tolFrac = out.tolMag, tolDeg = out.tolDeg;
  const double rad2deg = 180.0 / M_PI;

  // J test of class c on plane k: nearest in-plane class vector, magnitude,
  // angle, sense. Returns false if it fails.
  bool recordHist = true;
  auto testJ = [&](size_t c, int k, const Coords &J, const Coords &Dup, const Coords &Dlo,
                   int &var, double &mag, double &ang, bool &opp) {
    const double Jm = norm(J);
    double bestCos = -2.0;
    var = -1;
    for (auto vi : CD[c].inplane[k]) {
      const double cs = dot(J, CD[c].V[vi]) / std::max(Jm, 1e-9);
      if (cs > bestCos) {
        bestCos = cs;
        var = vi;
      }
    }
    ang = std::acos(std::max(-1.0, std::min(1.0, bestCos))) * rad2deg;
    mag = Jm / CD[c].len;
    if (c == 0 && recordHist) {
      out.jHist[std::min<size_t>(30, (size_t)(mag * 10.0))]++;
      if (std::fabs(mag - 1.0) <= tolFrac) out.angHist[std::min<size_t>(9, (size_t)(ang / 5.0))]++;
    }
    opp = dot(Dup, CD[c].V[var]) > 0 && dot(Dlo, CD[c].V[var]) < 0;
    return std::fabs(mag - 1.0) <= tolFrac && ang <= tolDeg && (opp || !needOpp);
  };

  std::vector<FaultUnit> units;
  // bond test (modes 0 and 1): classes in table order; one best plane per bond
  auto bondUnit = [&](int i, int j, const Coords &s) {
    for (size_t c = 0; c < classes.size(); c++) {
      bool found = false;
      FaultUnit best{};
      for (int k = 0; k < 4; k++) {
        const double h = dot(s, N[k]);
        if (!(std::fabs(std::fabs(h) - d111) < 0.3)) continue;
        const int lo = (h > 0) ? i : j;
        const int up = (h > 0) ? j : i;
        int var;
        double mag, ang;
        bool opp;
        if (!testJ(c, k, sub(D[up], D[lo]), D[up], D[lo], var, mag, ang, opp)) continue;
        if (!found || ang < best.ang) {
          const Coords sUp = minImage(sub(S[up], S[lo]), box);
          best = FaultUnit{lo, up, k, var, (int)c, mag, ang,
                           Coords{{S[lo][0] + 0.5 * sUp[0], S[lo][1] + 0.5 * sUp[1],
                                   S[lo][2] + 0.5 * sUp[2]}}};
          best.opp = opp;
          found = true;
        }
      }
      if (found) {
        units.push_back(best);
        out.nUnitsByClass[c]++;
        return;
      }
    }
  };

  if (unitMode == 0) {
    pairsWithin(S, box, nn * 1.15, [&](size_t i, size_t j, const Coords &s) {
      if (norm(s) <= nn * 0.85) return;
      bondUnit((int)i, (int)j, s);
    });
  } else {
    // nearest-neighbour offsets in half-lattice units
    std::vector<std::array<long, 3>> nb;
    for (int x = -1; x <= 1; x++)
      for (int y = -1; y <= 1; y++)
        for (int z = -1; z <= 1; z++)
          if (std::abs(x) + std::abs(y) + std::abs(z) == 2) nb.push_back({{x, y, z}});
    std::map<std::array<long, 3>, int> byKey;
    std::vector<std::array<long, 3>> keyOfNode(nodes.size());
    for (size_t i = 0; i < nodes.size(); i++) {
      siteMap->keyOf(Coords{{S[i][0] / a, S[i][1] / a, S[i][2] / a}}, keyOfNode[i]);
      byKey[keyOfNode[i]] = (int)i;
    }
    auto wrapKey = [&](std::array<long, 3> k) {
      for (int t = 0; t < 3; t++) {
        k[t] %= siteMap->n2[t];
        if (k[t] < 0) k[t] += siteMap->n2[t];
      }
      return k;
    };
    // index of the site at key k (appending a kind-3 node), -1 if not singly occupied
    auto siteIndex = [&](std::array<long, 3> k) {
      k = wrapKey(k);
      auto it = byKey.find(k);
      if (it != byKey.end()) return it->second;
      Coords dsp, site;
      if (!siteMap->get(k, dsp, site)) return -1;
      const Coords atom{{site[0] + dsp[0], site[1] + dsp[1], site[2] + dsp[2]}};
      nodes.push_back(FaultNode{site, atom, norm(dsp), 3});
      S.push_back(site);
      D.push_back(dsp);
      byKey[k] = (int)nodes.size() - 1;
      return (int)nodes.size() - 1;
    };
    const size_t nCand = nodesIn.size();
    for (size_t i = 0; i < nCand; i++) {
      const auto ki = keyOfNode[i];
      if (unitMode == 1) {
        for (const auto &o : nb) {
          const int j = siteIndex({{ki[0] + o[0], ki[1] + o[1], ki[2] + o[2]}});
          if (j < 0 || ((size_t)j < nCand && j < (int)i)) continue;  // each bond once
          const Coords s{{o[0] * a / 2, o[1] * a / 2, o[2] * a / 2}};
          // raw jump for the rim measurement: independent of the unit test below
          const Coords Jraw = sub(D[j], D[i]);
          if (norm(Jraw) >= out.tLow) {
            out.jumpSites.push_back({{i, static_cast<size_t>(j)}});
            out.jumps.push_back(FaultJump{
                Coords{{S[i][0] + 0.5 * s[0], S[i][1] + 0.5 * s[1], S[i][2] + 0.5 * s[2]}},
                std::array<int, 3>{{(int)o[0], (int)o[1], (int)o[2]}}, Jraw});
          }
          bondUnit((int)i, j, s);
        }
      } else {
        for (int k = 0; k < 4; k++) {
          const auto &nk = faultNormals111()[k];
          for (int dir : {1, -1}) {
            std::array<int, 3> side;
            int m = 0;
            Coords Davg{{0, 0, 0}};
            for (const auto &o : nb) {
              if (o[0] * nk[0] + o[1] * nk[1] + o[2] * nk[2] != 2 * dir) continue;
              const int j = siteIndex({{ki[0] + o[0], ki[1] + o[1], ki[2] + o[2]}});
              if (j < 0) {
                m = -1;
                break;
              }
              side[m++] = j;
              for (int t = 0; t < 3; t++) Davg[t] += D[j][t] / 3.0;
            }
            if (m != 3) continue;
            const Coords &Dup = dir > 0 ? Davg : D[i];
            const Coords &Dlo = dir > 0 ? D[i] : Davg;
            for (size_t c = 0; c < classes.size(); c++) {
              int var;
              double mag, ang;
              bool opp;
              if (!testJ(c, k, sub(Dup, Dlo), Dup, Dlo, var, mag, ang, opp)) continue;
              FaultUnit fu{dir > 0 ? (int)i : side[0], dir > 0 ? side[0] : (int)i, k, var, (int)c, mag, ang,
                           Coords{{S[i][0] + dir * N[k][0] * d111 / 2, S[i][1] + dir * N[k][1] * d111 / 2,
                                   S[i][2] + dir * N[k][2] * d111 / 2}}};
              fu.opp = opp;
              fu.avg = side;
              units.push_back(fu);
              out.nUnitsByClass[c]++;
              break;
            }
          }
        }
      }
    }
  }
  if (unitMode == 1) {
    out.sampledSites.reserve(S.size());
    for (size_t i = 0; i < S.size(); ++i)
      out.sampledSites.push_back({{S[i][0], S[i][1], S[i][2], D[i][0], D[i][1], D[i][2]}});
  }
  out.nUnits = units.size();
  if (units.empty()) return;

  // ---- patch test: patch classes; same plane, signed variant, layer pair --
  std::map<std::tuple<int, int, int>, std::vector<int>> groups;
  std::vector<int> perfect;
  for (size_t u = 0; u < units.size(); u++) {
    if (classes[units[u].cls].formsPatches)
      groups[std::make_tuple(units[u].cls, units[u].plane, units[u].variant)].push_back((int)u);
    else
      perfect.push_back((int)u);
  }
  struct Comp {
    int cls, plane, variant;
    std::vector<int> members;
  };
  std::vector<Comp> comps;
  for (auto &g : groups) {
    const auto &idx = g.second;
    const auto &n = N[std::get<1>(g.first)];
    std::vector<Coords> M(idx.size());
    for (size_t q = 0; q < idx.size(); q++) M[q] = units[idx[q]].mid;
    UF uf(idx.size());
    pairsWithin(M, box, nn * 1.15, [&](size_t p, size_t q, const Coords &d) {
      if (std::fabs(dot(d, n)) < 0.5) uf.unite((int)p, (int)q);
    });
    std::map<int, std::vector<int>> byRoot;
    for (size_t q = 0; q < idx.size(); q++) byRoot[uf.find((int)q)].push_back(idx[q]);
    for (auto &r : byRoot)
      comps.push_back(Comp{std::get<0>(g.first), std::get<1>(g.first), std::get<2>(g.first), r.second});
  }
  out.nPatches = comps.size();
  std::sort(comps.begin(), comps.end(), [](const Comp &x, const Comp &y) {
    if (x.members.size() != y.members.size()) return x.members.size() > y.members.size();
    return std::make_tuple(x.cls, x.plane, x.variant, x.members[0]) <
           std::make_tuple(y.cls, y.plane, y.variant, y.members[0]);
  });
  std::vector<int> nodeMap(nodes.size(), -1);
  auto emit = [&](FaultUnit fu, std::set<int> &inPatch, std::vector<int> &pNodes) {
    for (int *end : {&fu.lo, &fu.up, &fu.avg[0], &fu.avg[1], &fu.avg[2]}) {
      if (*end < 0) continue;
      if (nodeMap[*end] < 0) {
        nodeMap[*end] = (int)out.nodes.size();
        out.nodes.push_back(nodes[*end]);
      }
      *end = nodeMap[*end];
      if (inPatch.insert(*end).second) pNodes.push_back(*end);
    }
    out.units.push_back(fu);
    return (int)out.units.size() - 1;
  };
  for (const auto &c : comps) {
    if ((int)c.members.size() < out.minUnits) {
      out.largestRejected = std::max(out.largestRejected, (int)c.members.size());
      continue;
    }
    FaultPatch p;
    p.plane = c.plane;
    p.variant = c.variant;
    const auto &n = N[c.plane];
    const Coords ref = units[c.members[0]].mid;
    double h = 0.0;
    for (auto u : c.members) {
      const auto d = minImage(sub(units[u].mid, ref), box);
      h += dot(Coords{{ref[0] + d[0], ref[1] + d[1], ref[2] + d[2]}}, n);
    }
    p.height = h / c.members.size();
    p.layerPair = std::lround((p.height - dot(originCart, n)) / d111 - 0.5);
    std::set<int> inPatch;
    for (auto u : c.members) p.units.push_back(emit(units[u], inPatch, p.nodes));
    // perfect-class units in this layer pair, chained to the patch units;
    // oriented along this patch's normal, grouped by the oriented variant
    std::vector<int> cand;
    std::vector<FaultUnit> oriented;
    for (auto u : perfect) {
      FaultUnit fu = units[u];
      const auto &vv = classes[fu.cls].vectors[fu.variant];
      if (vv[0] * faultNormals111()[c.plane][0] + vv[1] * faultNormals111()[c.plane][1] +
              vv[2] * faultNormals111()[c.plane][2] != 0)
        continue;
      if (std::fabs(dot(minImage(sub(fu.mid, ref), box), n) - (p.height - dot(ref, n))) >= 0.5)
        continue;
      if (dot(minImage(sub(S[fu.up], S[fu.lo]), box), n) < 0) {
        std::swap(fu.lo, fu.up);
        const auto neg = std::array<int, 3>{{-vv[0], -vv[1], -vv[2]}};
        const auto &vl = classes[fu.cls].vectors;
        fu.variant = (int)(std::lower_bound(vl.begin(), vl.end(), neg) - vl.begin());
      }
      fu.plane = c.plane;
      cand.push_back(u);
      oriented.push_back(fu);
    }
    if (!cand.empty()) {
      std::vector<Coords> M;
      for (auto u : c.members) M.push_back(units[u].mid);
      for (auto &fu : oriented) M.push_back(fu.mid);
      const size_t np = c.members.size();
      UF uf(M.size());
      pairsWithin(M, box, nn * 1.15, [&](size_t x, size_t y, const Coords &d) {
        if (std::fabs(dot(d, n)) >= 0.5) return;
        if (x < np && y < np) return;  // patch-patch links are irrelevant here
        if (x >= np && y >= np && oriented[x - np].variant != oriented[y - np].variant) return;
        uf.unite((int)x, (int)y);
      });
      // a perfect unit is attached if chained (same variant) to a patch unit
      std::set<int> patchRoots;
      std::map<int, std::vector<int>> byRoot;
      for (size_t q = np; q < M.size(); q++) byRoot[uf.find((int)q)].push_back((int)(q - np));
      std::map<int, std::vector<int>> inner;  // variant -> oriented indices
      for (auto &r : byRoot) {
        bool touches = false;
        for (size_t q = 0; q < np && !touches; q++) touches = uf.find((int)q) == r.first;
        if (!touches) continue;
        for (auto o : r.second) inner[oriented[o].variant].push_back(o);
      }
      for (auto &iv : inner) {
        std::vector<int> ids;
        for (auto o : iv.second) ids.push_back(emit(oriented[o], inPatch, p.nodes));
        p.inner.emplace_back(iv.first, ids);
      }
    }
    out.patches.push_back(std::move(p));
  }
}

// A reversed {111} stacking step reflects the three interlayer FCC bonds
// in their tangential components: (033),(303),(330) become (411),(141),(114)
// in units of a/6. All sign-related normals use the same open-bond test.
void avi::measureStackingRegistry(const std::vector<Coords> &positions,
                                  const Coords &box, double a, FaultStreamRes &out) {
  const double tolerance = 0.30 * a / std::sqrt(6.);
  const double reach = a / std::sqrt(2.) + tolerance;
  if (a <= 0 || *std::min_element(box.begin(), box.end()) <= 2 * reach) return;
  out.registryMeasured = true;
  struct Triangle {
    int occupied = 0;
    bool duplicate = false;
    Coords sum{{0, 0, 0}};
    double worst = 0.;
  };
  std::map<std::pair<size_t, int>, Triangle> triangles;
  auto addArm = [&](size_t atom, int face, int arm, const Coords &bond, double err) {
    auto &tri = triangles[{atom, face}];
    if (tri.occupied & (1 << arm)) tri.duplicate = true;
    tri.occupied |= 1 << arm;
    tri.worst = std::max(tri.worst, err);
    for (int k = 0; k < 3; ++k) tri.sum[k] += bond[k];
  };
  pairsWithin(positions, box, reach, [&](size_t i, size_t j, const Coords &bond) {
    int arm = 0, face = 0;
    for (int k = 0; k < 3; ++k) {
      if (std::abs(bond[k]) > std::abs(bond[arm])) arm = k;
      if (bond[k] < 0) face |= 1 << k;
    }
    double error2 = 0.;
    for (int k = 0; k < 3; ++k) {
      double diff = std::abs(bond[k]) - (k == arm ? 4. : 1.) * a / 6.;
      error2 += diff * diff;
    }
    if (error2 > tolerance * tolerance) return;
    double error = std::sqrt(error2) * std::sqrt(6.) / a;
    addArm(i, face, arm, bond, error);
    addArm(j, face ^ 7, arm, {{-bond[0], -bond[1], -bond[2]}}, error);
  });
  for (auto &entry : triangles) {
    const auto &tri = entry.second;
    if (tri.duplicate || tri.occupied != 7) continue;
    StackingTriangle result;
    result.mid = positions[entry.first.first];
    for (int k = 0; k < 3; ++k) {
      result.mid[k] += tri.sum[k] / 6.;
      result.mid[k] -= box[k] * std::floor(result.mid[k] / box[k]);
      result.normal[k] = (entry.first.second & (1 << k)) ? -1 : 1;
    }
    result.residual = tri.worst;
    out.registry.push_back(result);
  }
}
