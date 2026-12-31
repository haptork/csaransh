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
std::vector<avi::Coords> originSample(const std::vector<avi::Coords>& atoms, size_t most) {
  const size_t count = std::min<size_t>(most, atoms.size());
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


// ─────────────────────────────────────────────────
// correctOrigin — add the mean offset of the atoms from their nearest sites.
//
// The tenth of the atoms farthest from their sites is left out: they belong to
// defects or to the tail of the thermal motion.
// ─────────────────────────────────────────────────
avi::Coords
avi::correctOrigin(const std::vector<avi::Coords> &atoms, avi::Coords origin,
                   double latConst, const std::string &structure, double latConstC) {
  const auto sample = originSample(atoms, 200000);
  if (sample.empty()) return origin;
  const bool isHcp = structure[0] == 'h';
  const double periods[3] = {latConst, isHcp ? latConst * std::sqrt(3.0) : latConst,
                             isHcp ? (latConstC > 0.0 ? latConstC : 1.633 * latConst) : latConst};
  const size_t kept = sample.size() - sample.size() / 10;
  std::vector<std::pair<double, avi::Coords>> offsets(sample.size());
  for (int iter = 0; iter < 2; ++iter) {
    auto obj = avi::AddOffset{latConst, structure, origin, latConstC};
    for (size_t j = 0; j < sample.size(); j++) {
      const auto site = obj(sample[j]);
      offsets[j].first = std::get<1>(site);
      for (int i = 0; i < 3; i++)
        offsets[j].second[i] = std::remainder(
            sample[j][i] - std::get<0>(site)[i] * periods[i], periods[i]);
    }
    std::nth_element(offsets.begin(), offsets.begin() + (kept - 1), offsets.end(),
                     [](const auto &a, const auto &b) { return a.first < b.first; });
    for (int i = 0; i < 3; i++) {
      double sum = 0.0;
      for (size_t j = 0; j < kept; j++) sum += offsets[j].second[i];
      origin[i] += sum / double(kept) / periods[i];
    }
  }
  return origin;
}

// ─────────────────────────────────────────────────
// latticePhaseOrigin — the origin from the phase of the atomic planes.
//
// Every bcc, fcc and orthogonal hcp crystal has planes half a period apart
// along each axis, so the mean of exp(4 pi i x / period) over the atoms gives
// the origin within half a cell. No single atom decides it. The remaining
// half-cell choice is the one that leaves the atoms closest to lattice sites.
// ─────────────────────────────────────────────────
avi::Coords
avi::latticePhaseOrigin(const std::vector<avi::Coords> &atoms, double latConst,
                        const std::string &structure, double latConstC) {
  const auto sample = originSample(atoms, 5000);
  avi::StaticCoords base{{0.0, 0.0, 0.0}};
  if (sample.empty()) return base;
  const bool isHcp = structure[0] == 'h';
  const double periods[3] = {latConst, isHcp ? latConst * std::sqrt(3.0) : latConst,
                             isHcp ? (latConstC > 0.0 ? latConstC : 1.633 * latConst) : latConst};
  const double pi = std::acos(-1.0);
  for (int i = 0; i < 3; i++) {
    double re = 0.0, im = 0.0;
    for (const auto &a : sample) {
      const double angle = 4.0 * pi * a[i] / periods[i];
      re += std::cos(angle);
      im += std::sin(angle);
    }
    // The hcp basis has y = 0, 1/6, 1/2, 2/3 of the period: its own phase is 60 degrees.
    const double phase = std::atan2(im, re) - ((isHcp && i == 1) ? pi / 3.0 : 0.0);
    base[i] = phase / (4.0 * pi);
    base[i] -= 0.5 * std::floor(2.0 * base[i]);
  }
  auto best = base;
  double bestScore = -1.0;
  for (int half = 0; half < 8; half++) {
    const avi::StaticCoords cand{{base[0] + 0.5 * (half & 1), base[1] + 0.5 * ((half >> 1) & 1),
                                  base[2] + 0.5 * (half >> 2)}};
    auto obj = avi::AddOffset{latConst, structure, cand, latConstC};
    double score = 0.0;
    for (const auto &a : sample) score += std::get<1>(obj(a));
    score /= double(sample.size());
    // Candidates a lattice vector apart score the same; keep the first of them.
    if (bestScore < 0.0 || score < bestScore - 1e-3 * latConst) {
      bestScore = score;
      best = cand;
    }
  }
  return best;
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

// ─────────────────────────────────────────────────
// estimateOrigin — phase of the planes, then the trimmed mean offset.
// ─────────────────────────────────────────────────
avi::Coords
avi::estimateOrigin(const std::vector<avi::Coords> &atoms,
                         const double &latConst,
                         const std::string &structure,
                         double latConstC) {
  const auto origin = latticePhaseOrigin(atoms, latConst, structure, latConstC);
  return correctOrigin(atoms, origin, latConst, structure, latConstC);
}
