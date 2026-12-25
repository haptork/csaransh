/*!
 * @file
 * HCP row-consistent assignment (optional in-memory step between AddOffset and
 * the Wigner-Seitz walk; HCP with full periodic cell counts only).
 *
 * Candidates (nearest-site offset > t0) get a row site per axis T in
 * {c, c+a_0..5}: minimal perpendicular distance to a row of T, then the
 * nearest site on that row. Atoms whose row site differs from their nearest
 * site are "switched"; per axis they form chains through shared sites
 * (site-disjoint). A chain is judged by dD, the change of sum|occ-1| on its
 * sites, and by the angle to T of every pair it leaves. Regions are spatial
 * components (link) of atoms switched under any axis. Per region: m_T =
 * median pair angle over chains with dD <= 0; T* = argmin m_T among axes with
 * >= minPairs pairs; accept if m_T* <= acceptDeg, aligned pairs >= minPairs
 * and V_after <= aligned pairs. Accepted regions re-assign the atoms of the
 * chains of T* with dD <= 0 and median pair angle <= applyDeg (anchor <- row
 * site, offset <- distance to it). Nothing else changes.
 * */
#ifndef ROWASSIGNMENT_ANUVIKAR_HPP
#define ROWASSIGNMENT_ANUVIKAR_HPP

#include <array>
#include <string>
#include <vector>

#include <AddOffset.hpp>
#include <helper.hpp>

namespace avi {

struct RowAxisStat {
  int axis{0};
  size_t nAll{0};      // pairs left by all dD <= 0 chains of this axis
  double med{99.0};    // median angle of those pairs to the axis (deg)
  double p90{99.0};
  int aligned{0};      // pairs <= applyDeg in the chains that would be applied
  int dD{0}, dV{0};    // over the chains that would be applied
  int atoms{0}, chains{0};
};

struct RowRegion {
  Coords centre{{0, 0, 0}}; // input (box) coordinates, A
  size_t nAtoms{0};         // switched atoms in the region (any axis)
  int V0{0}, X0{0};         // empty sites / excess occupancy within link of it
  std::vector<RowAxisStat> axes; // axes with at least one pair, axis order
  int best{-1};             // index into axes, -1: fewer than minPairs pairs
  int runner{-1};
  bool accepted{false};
  std::string reason;
  int moved{0};             // atoms re-assigned
  int dV{0}, dX{0};         // change of empty sites / excess occupancy
  size_t firstAtom{0};
  int localPairs{0};         // decision 1: pairs in locally aligned chains of T*
};

struct RowAssignRes {
  bool enabled{false};
  std::string status;       // applied | declined | no_candidates | skipped:<why>
  double t0{0.45}, link{3.9}, acceptDeg{8.0}, applyDeg{16.0}, pairDeg{8.0};
  int targets{1}, decision{0}, patchPairs{4};
  int minPairs{4};
  size_t nAtoms{0}, nCandidates{0}, nSwitched{0};
  size_t nRegions{0};       // regions with at least one dD <= 0 chain
  size_t nRowSiteBeyondNn{0}; // switched (any axis): row site not an out-of-plane nn
  size_t nMovedBeyondNn{0};   // re-assigned atoms: same test
  size_t nSiteConflicts{0}; // sites touched by applied chains of two regions
  int movedTotal{0}, dVTotal{0}, dXTotal{0};
  double seconds{0.0};
  std::vector<RowRegion> regions; // regions with >= 1 pair (any axis)
  bool recordAtoms{false};
  std::vector<std::pair<size_t, Coords>> movedAtoms; // (atom index, new anchor)
  // diagnostic, recordAtoms only: per re-assigned atom the move itself
  struct MovedDetail {
    size_t atom;
    int region;          // index into regions (as printed)
    int axis;            // applied axis
    Coords from, to;     // nearest site and row site, relative to the origin (A)
    Coords pos;          // wrapped position, relative to the origin (A)
  };
  std::vector<MovedDetail> movedDetail;
  // diagnostic, recordAtoms only: every dD <= 0 chain (region index as printed,
  // -1 if its region has < minPairs pairs), axis, dD, dV, atoms, applied, pair angles
  struct ChainDetail {
    int region, axis, dD, dV, atoms;
    bool applied;
    std::vector<double> angs;
  };
  std::vector<ChainDetail> chainDetail;
};

extern const char *const rowAxisLabels[7];
// fractional (orthogonal a, sqrt3 a, c cell) row directions, same order
extern const double rowAxisDirs[7][3];

// atoms: AddOffset output with wrapped HCP anchors (before the sort).
void rowAssignment(std::vector<offsetCoords> &atoms, const InputInfo &info,
                   const Config &config, RowAssignRes &out);

} // namespace avi

#endif // ROWASSIGNMENT_ANUVIKAR_HPP
