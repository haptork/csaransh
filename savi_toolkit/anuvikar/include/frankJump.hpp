/*!
 * @file
 * FCC Frank jump across single-sign defect sheets (optional, default off).
 *
 * Port of the measurement in the live toolkit's `savi/fcc_frank.py`
 * (analyze_fcc_frank_field), computed on AnuVikar's in-memory atoms and their
 * nearest lattice sites instead of a Python re-read of the atom file.
 *
 * Hosts: surviving Wigner-Seitz defects of one cluster and one sign (vacancy or
 * interstitial), at least `minPopulation` of them, forming a thin sheet whose
 * PCA normal is within 10 deg of a {111} normal (thickness rms <= 0.45 a,
 * 80 % radius >= 1.3 a). For each host: mean displacement of singly occupied
 * sites (|d| < 0.47 a) inside 0.65 of that radius on the {111} layers at
 * +-1, +-2, +-3 layer spacings from the sheet; the jump is the difference
 * (+ side minus - side). Kept when at least two depths have >= 6 sites on
 * both sides. Only atoms whose sites fall in a host's cylinder are touched.
 * */
#ifndef FRANKJUMP_ANUVIKAR_HPP
#define FRANKJUMP_ANUVIKAR_HPP

#include <array>
#include <ostream>
#include <string>
#include <tuple>
#include <vector>

#include <AddOffset.hpp>
#include <helper.hpp>

namespace avi {

struct FrankJumpSettings {
  bool on{false};
  int minPopulation{16};
  int signs{1}; // bit 1: vacancy sheets, bit 2: interstitial sheets
};

struct FrankJumpDepth {
  int depth;
  int nPlus;
  int nMinus;
  Coords jump; // mean displacement (+ side) - mean displacement (- side), A
};

struct FrankJumpHost {
  int cluster;
  int sign; // +1 interstitial, -1 vacancy
  bool subSheet{false};          // the largest single-layer part of a cluster that is no sheet as a whole
  std::vector<int> coordIndices; // indices into the output `coords`
  Coords center;                 // world Cartesian, wrapped into the box
  Coords normal;                 // unit {111}, first component positive
  Coords pcaNormal;              // smallest-variance axis (sign arbitrary)
  double alignment;
  double thickness;
  double hullArea;
  double radius80;
  std::vector<Coords> hull;      // projected hull vertices, world, contiguous image
  std::vector<FrankJumpDepth> depths;
};

struct FrankJumpRes {
  bool enabled{false};
  std::string status{"off"};
  int minPopulation{16};
  int signs{1};
  int nGroups{0};    // (cluster, sign) groups with >= minPopulation
  int nSheets{0};    // groups passing the sheet tests (measured)
  size_t nSites{0};  // lattice sites inside the host cylinders
  double seconds{0.0};
  std::vector<FrankJumpHost> hosts;
};

// thread-local switch set from Python before a processing call
FrankJumpSettings &frankJumpSettings();

// End of the Wigner-Seitz pass: keep the sorted atoms (moved) for the jump
// measurement after clustering. No-op unless switched on and FCC.
void frankKeepAtoms(std::vector<offsetCoords> &atoms, const InputInfo &info, bool isFcc);

// After clustering: hosts from `defects` (coords as printed), field from the
// kept atoms. Releases the kept atoms.
// (defects: avi::DefectVecT, i.e. coords, isInterstitial, clusterId, isSurviving)
void frankJump(const std::vector<std::tuple<Coords, bool, int, bool>> &defects,
               const InputInfo &info, FrankJumpRes &out);

void printFrankJump(const FrankJumpRes &f, std::ostream &outfile);

} // namespace avi

#endif // FRANKJUMP_ANUVIKAR_HPP
