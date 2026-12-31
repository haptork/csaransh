
/*!
 * @file
 * Functions to correct the origin to minimize the overall offset of all the
 * atoms
 * */

#ifndef OPTIMIZEORIGIN_ANUVIKAR_HPP
#define OPTIMIZEORIGIN_ANUVIKAR_HPP

#include <helper.hpp>

namespace avi {

// Mean offset of the atoms from their nearest sites, added to the origin.
Coords correctOrigin(const std::vector<avi::Coords> &atoms,
                     avi::Coords origin, double latConst,
                     const std::string &structure = "bcc",
                     double latConstC = -1.0);

// Origin from the phase of the atomic planes along each axis (bcc/fcc/hcp).
Coords latticePhaseOrigin(const std::vector<avi::Coords> &atoms,
                          double latConst, const std::string &structure,
                          double latConstC = -1.0);

// latticePhaseOrigin followed by the trimmed mean offset.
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
