/*!
 * @file
 * HCP partial-mode field measurements inside AnuVikar (optional, default off).
 *
 * Port of SAVI's Python reference implementations
 *   savi/hcp_phase_flux.py   prep, phase_scan, tracks          (basal and axial)
 *   savi/hcp_prismatic.py    _registry_variants, fields, phase_observations, _tracks
 *   savi/hcp_local_stacking.py  _aperture_runs, _components, analyze_local_stacking
 *   savi/hcp_all_site_field.py  measure_all_sites
 * computed on AnuVikar's in-memory atoms of the one frame that was read.
 *
 * Windows. A perfect crystal has zero winding, so the reciprocal-phase field is
 * evaluated only in Cartesian windows around AnuVikar's own defect records
 * (all records of the frame, surviving or not, with their cluster ids), with a
 * margin covering the Gaussian kernel and the largest circle radius. Each
 * window is evaluated on the same global periodic grid as the whole-box
 * reference (identical node positions), so inside the window interior the field
 * equals the whole-box field. A detection is made only in the interior; any
 * phase event in the band between the interior and the exact-field region, or a
 * stacking run touching a window edge, grows that window on that side (up to
 * the whole periodic axis) and the frame is measured again. Overlapping windows
 * are merged. Cost therefore scales with the disturbed volume, not the box.
 *
 * Acceptance. This module returns candidate spans with their own field
 * quantities (winding, Burgers vector, amplitudes, step sizes, support at both
 * widths and both grid origins, extents). Acceptance is a separate step,
 * `acceptFieldCandidates`, on field quantities only: the reference's field
 * criteria before its atom-circuit call. A switchable alias step reads a basal
 * 1/3<10-10> candidate on a first-prism span once, as prismatic.
 *
 * mode bits: 1 windows, 2 whole box; neither = the Python reference oracle
 * (whole box, box-length grid, seam exclusion). Bits 1 and 2 always use the
 * lattice-commensurate grid. 4 rim rule "line", 8 rim rule "plane" (product).
 * The single-frame product entry also accepts bit 16 for perfect-mode parent measurements. Adding
 * bit 32 acquires full basal spans using the selected window or whole-box geometry.
 * Bit 128 selects direct displacement crops only (HD-006). It bypasses all phase scans and
 * enclosure probes and returns only local coordinates, lattice scale and window metadata.
 * */
#ifndef HCPFIELD_ANUVIKAR_HPP
#define HCPFIELD_ANUVIKAR_HPP

#include <array>
#include <ostream>
#include <string>
#include <tuple>
#include <vector>

#include <helper.hpp>

namespace avi {

struct HcpFieldSettings {
  bool on{false};
  // 1: windows around defect records (product). 0: one whole-box window with
  // the Python reference's seam exclusion and non-periodic clustering (oracle).
  int mode{1};
};

std::string acceptFieldCandidates(const std::string &family, const std::string &kind);

struct HcpFieldRes {
  bool enabled{false};
  std::string json; // complete JSON object for "hcp_field"
};

HcpFieldSettings &hcpFieldSettings();

// Measure on the retained atoms of this thread (see pyHcpCapture in
// xyz2defects.cpp). defects: coords as printed, isInterstitial, clusterId,
// isSurviving. No-op unless switched on.
void hcpField(const std::vector<std::tuple<Coords, bool, int, bool>> &defects,
              const InputInfo &info, HcpFieldRes &out);

void printHcpField(const HcpFieldRes &f, std::ostream &outfile);

// Core entry used by both the product path and the validation export.
// positions: raw Cartesian atoms; boxMin/L: box; unit: (a, sqrt(3)a, c);
// cells: repeat counts; seeds: Cartesian seed points with cluster ids;
// sites: optional interleaved (site xyz, atom xyz) of singly occupied sites;
// latticeOrigin: Cartesian position of a lattice site (AnuVikar's origin) that
// anchors every sampling lattice in product modes.
std::string hcpFieldMeasure(const std::vector<Coords> &positions, const Coords &boxMin,
                            const Coords &L, const Coords &unit,
                            const std::vector<std::pair<Coords, int>> &seeds, int mode,
                            const std::vector<double> *sites, const Coords *latticeOrigin = nullptr);

} // namespace avi

#endif // HCPFIELD_ANUVIKAR_HPP
