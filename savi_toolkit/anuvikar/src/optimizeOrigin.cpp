#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <AddOffset.hpp>
#include <optimizeOrigin.hpp>

namespace {
// Fixed-stride sampling aliases ordered multi-site crystal bases (notably
// HCP: stride 8 sees only one of four sites). A deterministic reservoir
// covers the whole input without dependence on a commensurate stride.
std::vector<avi::Coords> originSample(const std::vector<avi::Coords>& atoms) {
  const size_t count = std::min<size_t>(5000, atoms.size());
  std::vector<avi::Coords> sample(atoms.begin(), atoms.begin() + count);
  std::mt19937 rng(1729);
  for (size_t i = count; i < atoms.size(); ++i) {
    std::uniform_int_distribution<size_t> choose(0, i);
    size_t j = choose(rng);
    if (j < count) sample[j] = atoms[i];
  }
  return sample;
}
}


// ─────────────────────────────────────────────────────────────────────────────
// correctOrigin — BCC mean-shift refinement (period = latConst/2 per axis).
// Kept for backward compatibility; new code should use correctOriginGeneral.
// ─────────────────────────────────────────────────────────────────────────────
avi::Coords
avi::correctOrigin(const std::vector<avi::Coords> &atoms,
                        avi::Coords origin, double latConst) {
  std::vector<double> allOffsets;
  allOffsets.resize(atoms.size());
  const int topOffsetsToIgnore = atoms.size() > 2000 ? 1000 : atoms.size() / 10;
  avi::Coords res{{0.0, 0.0, 0.0}};
  for (int i = 0; i < 3; i++) {
    auto offsets = 0.0;
    for (size_t j = 0; j < atoms.size(); j++) {
      const auto &atom = atoms[j];
      auto offset = std::fmod(atom[i] - (origin[i] * latConst), latConst / 2.0);
      if (offset > latConst / 4.0) offset -= latConst / 2.0;
      allOffsets[j] = offset;
    }
    auto toConsider = allOffsets.size() - topOffsetsToIgnore;
    std::nth_element(
        begin(allOffsets), begin(allOffsets) + toConsider, end(allOffsets),
        [](double a, double b) { return std::fabs(a) < std::fabs(b); });
    for (size_t j = 0; j < toConsider; j++) {
      offsets += allOffsets[j];
    }
    res[i] = origin[i] + ((offsets / toConsider) / latConst);
  }
  return res;
}

// ─────────────────────────────────────────────────────────────────────────────
// correctOriginGeneral — AddOffset-based mean-shift refinement.
// Works for any structure because it uses AddOffset's actual unit-cell geometry
// instead of the BCC-specific modular shortcut.
//
// For each iteration and each axis i:
//   signed_residual = atom[i] - anchorFrac[i] * axisPeriod[i]
// where anchorFrac is the fractional lattice anchor returned by AddOffset.
// After wrapping residuals to [-period/2, period/2], the trimmed mean gives
// the correction to apply to origin[i].  3-5 iterations converge for any
// structure.
// ─────────────────────────────────────────────────────────────────────────────
avi::Coords
avi::correctOriginGeneral(const std::vector<avi::Coords> &atoms,
                          avi::Coords origin, double latConst,
                          const std::string &structure,
                          double latConstC) {
  // Axis periods: BCC/FCC use latConst; HCP uses (a, a*sqrt(3), c).
  auto axisPeriods = [&]() -> std::array<double, 3> {
    if (structure[0] == 'h' && latConstC > 0.0)
      return {latConst, latConst * std::sqrt(3.0), latConstC};
    return {latConst, latConst, latConst};
  }();

  const auto sample = originSample(atoms);
  if (sample.empty()) return origin;

  const int topToIgnore = sample.size() > 2000 ? 1000 : (int)sample.size() / 10;

  std::vector<double> residuals(sample.size());

  for (int iter = 0; iter < 4; ++iter) {
    auto obj = avi::AddOffset{latConst, structure,
                              avi::StaticCoords{{origin[0], origin[1], origin[2]}},
                              latConstC};
    for (int i = 0; i < 3; i++) {
      const double period = axisPeriods[i];
      for (size_t j = 0; j < sample.size(); j++) {
        auto result = obj(sample[j]);
        // anchorFrac[i] is the fractional lattice coordinate.
        double anchorCart = std::get<0>(result)[i] * period;
        double r = sample[j][i] - anchorCart;
        // Wrap to [-period/2, period/2].
        r = std::fmod(r, period);
        if (r >  period * 0.5) r -= period;
        if (r < -period * 0.5) r += period;
        residuals[j] = r;
      }
      const size_t toConsider = sample.size() - topToIgnore;
      std::nth_element(residuals.begin(),
                       residuals.begin() + toConsider,
                       residuals.end(),
                       [](double a, double b){ return std::fabs(a) < std::fabs(b); });
      double mean = 0.0;
      for (size_t j = 0; j < toConsider; j++) mean += residuals[j];
      mean /= (double)toConsider;
      origin[i] += mean / period;
    }
  }
  return origin;
}

// ─────────────────────────────────────────────────────────────────────────────
// estimateOriginGrid — coarse-grid + fine-grid + refinement.
//
// Searches the fractional-origin space [0,1)^3 using a two-level grid,
// scores each candidate by mean displacement to nearest lattice site, then
// refines the best candidate with correctOriginGeneral.
//
// Complexity: (K^3 + K2^3) * N_sample * n_sites ≈ 180 M float ops, <1 s.
// ─────────────────────────────────────────────────────────────────────────────
avi::Coords
avi::estimateOriginGrid(const std::vector<avi::Coords> &atoms,
                        double latConst, const std::string &structure,
                        double latConstC) {
  const auto sample = originSample(atoms);
  if (sample.empty()) return {{0.0, 0.0, 0.0}};

  // Score a candidate fractional origin: mean displacement over sample.
  auto score = [&](avi::StaticCoords cand) -> double {
    auto obj = avi::AddOffset{latConst, structure, cand, latConstC};
    double total = 0.0;
    for (const auto &a : sample)
      total += std::get<1>(obj(a));
    return total / (double)sample.size();
  };

  // ── Coarse grid: K=20 per dim → 8000 candidates ──────────────────────────
  constexpr int K = 20;
  avi::StaticCoords bestCoarse{{0.0, 0.0, 0.0}};
  double bestScore = 1e18;
  for (int ix = 0; ix < K; ix++) {
    for (int iy = 0; iy < K; iy++) {
      for (int iz = 0; iz < K; iz++) {
        avi::StaticCoords cand{{(double)ix / K,
                                 (double)iy / K,
                                 (double)iz / K}};
        double s = score(cand);
        if (s < bestScore) { bestScore = s; bestCoarse = cand; }
      }
    }
  }

  // ── Fine grid: K2=10 per dim in ±1/K window → 1000 candidates ────────────
  constexpr int K2 = 10;
  const double half = 1.0 / K;          // half-window = coarse step
  const double step2 = 2.0 * half / K2; // fine step
  avi::StaticCoords bestFine = bestCoarse;
  bestScore = 1e18;
  for (int ix = 0; ix < K2; ix++) {
    double cx = bestCoarse[0] - half + ix * step2;
    cx = cx - std::floor(cx); // wrap to [0,1)
    for (int iy = 0; iy < K2; iy++) {
      double cy = bestCoarse[1] - half + iy * step2;
      cy = cy - std::floor(cy);
      for (int iz = 0; iz < K2; iz++) {
        double cz = bestCoarse[2] - half + iz * step2;
        cz = cz - std::floor(cz);
        avi::StaticCoords cand{{cx, cy, cz}};
        double s = score(cand);
        if (s < bestScore) { bestScore = s; bestFine = cand; }
      }
    }
  }

  // ── Refinement ────────────────────────────────────────────────────────────
  avi::Coords refined{{bestFine[0], bestFine[1], bestFine[2]}};
  refined = correctOriginGeneral(atoms, refined, latConst, structure, latConstC);
  return refined;
}

// ─────────────────────────────────────────────────────────────────────────────
// estimateLatParamsFromCoords — histogram-based lattice parameter estimation.
//
// For LAMMPS files the box header gives dimensions directly.  For generic XYZ
// without a box header this function estimates lattice parameters from the
// distribution of atomic coordinates:
//   - Build a fine histogram of atom positions along each axis.
//   - Find peaks (local maxima above background).
//   - The median of consecutive peak spacings gives the sub-lattice plane spacing.
//   - For HCP: x-spacing ≈ a/2, z-spacing ≈ c/2.
//   - For BCC/FCC: spacing ≈ a/2 along each axis.
//
// Returns {a, c} where c==-1 for cubic structures.
// ─────────────────────────────────────────────────────────────────────────────
std::array<double, 2>
avi::estimateLatParamsFromCoords(const std::vector<avi::Coords> &atoms,
                                 const std::string &structure) {
  if (atoms.empty()) return {-1.0, -1.0};

  // Find axis range and build histogram.
  auto findSpacing = [&](int axis) -> double {
    double minV = atoms[0][axis], maxV = atoms[0][axis];
    for (const auto &a : atoms) {
      if (a[axis] < minV) minV = a[axis];
      if (a[axis] > maxV) maxV = a[axis];
    }
    const double range = maxV - minV;
    if (range < 1e-4) return -1.0;

    // 10000 bins over the full range (bin width ~0.03 Å for 300 Å box).
    const int nbins = 10000;
    std::vector<int> hist(nbins, 0);
    const double bw = range / nbins;
    for (const auto &a : atoms) {
      int bin = (int)((a[axis] - minV) / bw);
      if (bin >= nbins) bin = nbins - 1;
      hist[bin]++;
    }

    // Threshold: at least 0.025% of atoms per peak bin (avoids noise peaks).
    const int thresh = std::max(2, (int)(atoms.size() / 4000));
    std::vector<double> peaks;
    for (int i = 1; i < nbins - 1; i++) {
      if (hist[i] > thresh && hist[i] > hist[i-1] && hist[i] > hist[i+1])
        peaks.push_back(minV + (i + 0.5) * bw);
    }
    if (peaks.size() < 2) return -1.0;

    // Consecutive peak spacings, filter out sub-Angstrom noise.
    std::vector<double> diffs;
    for (size_t i = 1; i < peaks.size(); i++) {
      double d = peaks[i] - peaks[i-1];
      if (d > 0.5) diffs.push_back(d);
    }
    if (diffs.empty()) return -1.0;
    std::sort(diffs.begin(), diffs.end());
    return diffs[diffs.size() / 2]; // median
  };

  const double sx = findSpacing(0);
  const double sz = findSpacing(2);

  if (structure[0] == 'h') {
    // x-planes separated by a/2; z-planes separated by c/2.
    double a = (sx > 0) ? 2.0 * sx : -1.0;
    double c = (sz > 0) ? 2.0 * sz : -1.0;
    return {a, c};
  } else {
    // BCC/FCC: planes separated by a/2 along each axis; average for robustness.
    double sy = findSpacing(1);
    double count = 0.0, sum = 0.0;
    if (sx > 0) { sum += sx; count++; }
    if (sy > 0) { sum += sy; count++; }
    if (sz > 0) { sum += sz; count++; }
    double a = (count > 0) ? 2.0 * (sum / count) : -1.0;
    return {a, -1.0};
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// estimateOrigin — dispatch to grid estimator for HCP, legacy heuristic for BCC/FCC.
// ─────────────────────────────────────────────────────────────────────────────
avi::Coords
avi::estimateOrigin(const std::vector<avi::Coords> &atoms,
                         const double &latConst,
                         const std::string &structure,
                         double latConstC) {
  if (structure[0] == 'h') {
    return estimateOriginGrid(atoms, latConst, structure, latConstC);
  }

  // BCC/FCC legacy path: find atom with smallest coordinate sum, then refine.
  auto res = std::min_element(
      begin(atoms), end(atoms),
      [latConst](const avi::Coords &a, const avi::Coords &b) {
        // Fixed: was a[3] (out-of-bounds), now a[2].
        auto val1 = a[0] + a[1] + fmod(a[2], latConst) +
                    4 * std::max(std::max(a[0], a[1]), a[2]);
        auto val2 = b[0] + b[1] + fmod(b[2], latConst) +
                    4 * std::max(std::max(b[0], b[1]), b[2]);
        return val1 < val2;
      });
  auto originEstimated = *res;
  originEstimated[2] = fmod(originEstimated[2], latConst);
  for (auto i = 0; i < 3; i++) {
    if (originEstimated[i] > 0.9 * latConst)
      originEstimated[i] = latConst - originEstimated[i];
  }

  avi::StaticCoords originNormed{
      {originEstimated[0], originEstimated[1], originEstimated[2]}};
  for (size_t i = 0; i < originEstimated.size(); i++)
    originNormed[i] /= latConst;

  // Use the actual structure (fixed: was hardcoded "bcc") for AddOffset.
  auto obj2 = avi::AddOffset{latConst, structure, originNormed};
  return correctOrigin(atoms, std::get<0>(obj2(originEstimated)), latConst);
}
