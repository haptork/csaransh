#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <cluster2features.hpp>
#include <helper.hpp>

using Coords = avi::Coords;

namespace {
// The feature histograms have a finite cutoff. Index cells at least that wide
// so their 27 neighboring cells contain every eligible point, including PBC
// images. The final distance test remains the original calcDist predicate.
class FeatureCells {
  using Key = std::array<long long, 3>;
  struct Hash {
    size_t operator()(const Key& key) const {
      size_t result = 0;
      for (const auto value : key)
        result ^= std::hash<long long>{}(value) + 0x9e3779b9 +
                  (result << 6) + (result >> 2);
      return result;
    }
  };
  Coords box_, width_;
  Key count_{};
  std::unordered_map<Key, std::vector<size_t>, Hash> cells_;

  Key key(const Coords& point) const {
    Key result;
    for (int axis = 0; axis < 3; ++axis) {
      auto x = point[axis];
      if (box_[axis] > 0.) {
        x = std::fmod(x, box_[axis]);
        if (x < 0.) x += box_[axis];
      }
      result[axis] = static_cast<long long>(std::floor(x / width_[axis]));
      if (count_[axis]) result[axis] = std::min(result[axis], count_[axis] - 1);
    }
    return result;
  }

public:
  FeatureCells(const std::vector<Coords>& points, Coords box, double cutoff)
      : box_(box) {
    const auto cellWidth = cutoff * (1. + 1e-12);
    for (int axis = 0; axis < 3; ++axis) {
      count_[axis] = box[axis] > 0. ?
          std::max(1LL, static_cast<long long>(std::floor(box[axis] / cellWidth))) : 0;
      width_[axis] = count_[axis] ? box[axis] / count_[axis] : cellWidth;
    }
    for (size_t i = 0; i < points.size(); ++i) cells_[key(points[i])].push_back(i);
  }

  std::vector<size_t> nearby(const Coords& point) const {
    const auto center = key(point);
    std::array<std::vector<long long>, 3> indices;
    for (int axis = 0; axis < 3; ++axis) {
      for (int delta = -1; delta <= 1; ++delta) {
        auto cell = center[axis] + delta;
        if (count_[axis]) cell = (cell % count_[axis] + count_[axis]) % count_[axis];
        if (std::find(indices[axis].begin(), indices[axis].end(), cell) == indices[axis].end())
          indices[axis].push_back(cell);
      }
    }
    std::vector<size_t> result;
    for (auto x : indices[0]) for (auto y : indices[1]) for (auto z : indices[2]) {
      const auto found = cells_.find({{x, y, z}});
      if (found != cells_.end()) result.insert(result.end(), found->second.begin(), found->second.end());
    }
    // Preserve the original j/k enumeration and histogram arithmetic.
    std::sort(result.begin(), result.end());
    return result;
  }
};
}

// dot product of two vectors
double dotv(const Coords &a, const Coords &b) {
  auto res = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    res += a[i] * b[i];
  }
  return res;
}

// cross product of two vectors
auto crossProd(const Coords &v1, const Coords &v2) {
  Coords prod{{0.0, 0.0, 0.0}};
  prod[0] = v1[1] * v2[2] - v1[2] * v2[1];
  prod[1] = v1[2] * v2[0] - v1[0] * v2[2];
  prod[2] = v1[0] * v2[1] - v1[1] * v2[0];
  return prod;
}

// calculates angle between ba and ca
auto calcAngle(Coords a, Coords b, Coords c) {
  Coords v1{{0.0, 0.0, 0.0}}, v2{{0.0,0.0,0.0}};
  using avi::invars::pi;
  using avi::maxAngle;
  for (size_t i = 0; i < a.size(); ++i) {
    v1[i] = b[i] - a[i];
    v2[i] = c[i] - a[i];
  }
  auto denominator = std::sqrt(dotv(v1, v1) * dotv(v2, v2));
  if (denominator == 0.0)
    return std::numeric_limits<double>::quiet_NaN();
  auto res = dotv(v1, v2) / denominator;
  // Collinear vectors can round just beyond the acos domain.
  return std::acos(std::max(-1.0, std::min(1.0, res))) * maxAngle / pi;
}

// histograms for angles, distances and adjacency for cluster characterization
avi::featT avi::pairHists(const std::vector<avi::Coords> &v,
                                    const std::vector<bool> &v2,
                                    double latConst, avi::Coords box) {
  using std::array;
  using std::vector;
  using avi::distBins;
  using avi::angleBins;
  using avi::angleBinSize;
  using avi::adjBins;
  using avi::invars::epsilon;
  constexpr auto maxDistAssumption = 1.0; //
  constexpr double distBinSize = maxDistAssumption / distBins;
  array<double, adjBins> adjacencyHistnn2{};
  array<double, distBins> distHist{};
  std::fill(begin(distHist), end(distHist), 0.0);
  double total = 0;
  double totalAdj = 0;
  auto nn = (std::sqrt(3) * latConst) / 2 + epsilon;
  auto nn2 = latConst + epsilon;
  auto nn4 = nn * 2;
  if (!std::isfinite(latConst) || latConst <= 0.)
    throw std::invalid_argument("Cluster features require a positive finite lattice constant");
  if (v.size() != v2.size())
    throw std::invalid_argument("Cluster feature point/type counts differ");
  for (auto length : box) if (!std::isfinite(length))
    throw std::invalid_argument("Cluster features require finite box lengths");
  for (const auto& point : v) for (auto x : point) if (!std::isfinite(x))
    throw std::invalid_argument("Cluster features require finite point coordinates");
  const FeatureCells cells(v, box, nn4 * 2);
  std::array<double, angleBins> angleHist{};
  double totalAngles = 0.;
  for (size_t i = 0; i < v.size(); ++i) {
    // if (v2[i]) continue;
    std::vector<double> pairDists;
    std::vector<size_t> neighbors;
    auto adjacencyCount = 0;
    for (const auto j : cells.nearby(v[i])) {
      // if (v2[j]) continue;
      if (i == j) continue;
      auto dist = calcDist(v[i], v[j], box);
      if (dist < nn2) adjacencyCount++;
      if (!v2[i] && dist <= nn4) neighbors.push_back(j);
      if (dist > nn4 * 2) continue; // ?
      pairDists.push_back(dist / latConst);
    }
    if (adjacencyCount >= adjBins) adjacencyCount = adjBins - 1;
    adjacencyHistnn2[adjacencyCount]++;
    totalAdj++;
    auto mx = std::max_element(begin(pairDists), end(pairDists));
    for (auto it : pairDists) {
      size_t bin = *mx > 0.0 ? (it / *mx) / distBinSize : 0;
      if (bin >= distHist.size()) bin = distHist.size() - 1;
      ++distHist[bin];
      ++total;
    }
    for (size_t jj = 0; jj < neighbors.size(); ++jj) {
      const auto j = neighbors[jj];
      for (size_t kk = jj + 1; kk < neighbors.size(); ++kk) {
        const auto k = neighbors[kk];
        if (v2[j] != v2[k]) continue;
        const auto angle = calcAngle(v[i], v[j], v[k]);
        if (!std::isfinite(angle)) continue;
        auto bin = static_cast<size_t>(angle / angleBinSize);
        if (bin >= angleHist.size()) bin = angleHist.size() - 1;
        ++angleHist[bin];
        ++totalAngles;
      }
    }
  }
  if (total > epsilon)
    for (auto &it : distHist)
      it /= total;
  if (totalAdj > epsilon) {
    for (auto &it : adjacencyHistnn2)
      it /= totalAdj;
  }
  if (totalAngles > epsilon)
    for (auto &it : angleHist)
      it /= totalAngles;
  return std::make_tuple(distHist, angleHist, adjacencyHistnn2);
}
