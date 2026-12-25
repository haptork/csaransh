
/*!
 * @file
 * Functions to correct the origin to minimize the overall offset of all the
 * atoms
 * */

#ifndef OPTIMIZEORIGIN_ANUVIKAR_HPP
#define OPTIMIZEORIGIN_ANUVIKAR_HPP

#include <helper.hpp>

namespace avi {

// BCC mean-shift refinement (period = latConst/2 per axis).
Coords correctOrigin(const std::vector<avi::Coords> &atoms,
                     avi::Coords origin, double latConst);

// General mean-shift refinement via AddOffset; works for BCC/FCC/HCP.
// Uses the structure's actual axis periods and sub-lattice geometry.
Coords correctOriginGeneral(const std::vector<avi::Coords> &atoms,
                            avi::Coords origin, double latConst,
                            const std::string &structure,
                            double latConstC = -1.0);

// Coarse-grid search + fine-grid + correctOriginGeneral refinement.
// Works for any structure (bcc/fcc/hcp).
Coords estimateOriginGrid(const std::vector<avi::Coords> &atoms,
                          double latConst, const std::string &structure,
                          double latConstC = -1.0);

// Original BCC-only estimator (kept for backward compatibility).
// For HCP/FCC, prefer estimateOriginGrid.
Coords estimateOrigin(const std::vector<avi::Coords> &atoms,
                      const double &latConst,
                      const std::string &structure = "bcc",
                      double latConstC = -1.0);

// Estimate lattice parameters from coordinate histograms when box dimensions
// are not available (non-LAMMPS formats without BOX BOUNDS header).
// Returns {a, latConstC} where latConstC==-1 for cubic structures.
std::array<double, 2> estimateLatParamsFromCoords(
    const std::vector<avi::Coords> &atoms, const std::string &structure);

} // namespace avi
#endif
