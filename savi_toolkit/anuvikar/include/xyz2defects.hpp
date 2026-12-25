/*!
 * @file
 * implements an O(log(N)) algorithm for detecting defects given a
 * single frame file having xyz coordinates of all the atoms
 * */
#ifndef XYZ2DEFECTS_ANUVIKAR_HPP
#define XYZ2DEFECTS_ANUVIKAR_HPP

#include <string>
#include <tuple>

#include <AddOffset.hpp>
#include <faultPatches.hpp>
#include <helper.hpp>
#include <results.hpp>
#include <rowAssignment.hpp>
#include <xyzReader.hpp>

namespace avi {

struct dispCoords {
  std::vector<std::pair<Coords, size_t>> sias;
  std::vector<Coords> vacs;
};

// exposed for testing
Coords getInitialMax(const Coords &origin, const Coords &maxes);

Coords getInitialMaxFcc(const Coords &origin, const Coords &maxes);

DefectRes
xyz2defectsTime(InputInfo &mainInfo, ExtraInfo &extraInfo, const Config &config,
                std::istream &infile, frameStatus &fs,
                const std::vector<std::pair<avi::Coords, size_t>> &refFrame,
                FaultStreamRes *fault = nullptr, RowAssignRes *rows = nullptr);

DefectRes displaced2defectsTime(InputInfo &mainInfo, ExtraInfo &extraInfo,
                                const Config &config, std::istream &infile,
                                frameStatus &fs);

DefectRes atoms2defects(std::tuple<xyzFileStatus, std::vector<offsetCoords>,
                                   std::vector<std::vector<double>>>
                            atoms,
                        InputInfo &info, ExtraInfo &extraInfo,
                        const Config &config, FaultStreamRes *fault = nullptr,
                        RowAssignRes *rows = nullptr);

DefectRes displacedAtoms2defects(
    std::tuple<xyzFileStatus, dispCoords, std::vector<std::vector<double>>> d,
    const InputInfo &info, avi::Coords box, const Config &config);

xyzFileStatus skipFrame(avi::InputInfo &info, avi::ExtraInfo &extraInfo,
                        std::istream &infile, avi::frameStatus fs);

std::tuple<avi::xyzFileStatus, std::vector<std::pair<avi::Coords, size_t>>>
getRefFrame(avi::InputInfo &info, avi::ExtraInfo &extraInfo,
            std::istream &infile, avi::frameStatus &fs);

std::tuple<avi::xyzFileStatus, std::vector<std::pair<avi::Coords, size_t>>>
getRefFrameFromFile(avi::InputInfo &info, avi::ExtraInfo &extraInfo);

/*
int atoms2defectsRef(
    std::vector<avi::Coords> ref,
    std::vector<std::pair<avi::Coords, size_t>> atoms,
    avi::InputInfo &info, avi::ExtraInfo &extraInfo,
    const avi::Config &config);
*/

// Per-thread HCP frame capture (pyHcpCapture). Mode 3 hands the frame to the
// native field measurement and leaves nothing for Python to read.
int hcpCaptureMode();
bool hcpTakeCapture(std::vector<double> &atoms, std::vector<double> &sites, double box[6]);

} // namespace avi

#endif // XYZ2DEFECTS_ANUVIKAR_HPP
