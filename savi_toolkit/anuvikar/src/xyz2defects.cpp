#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <AddOffset.hpp>
#include <faultPatches.hpp>
#include <frankJump.hpp>
#include <hcpField.hpp>
#include <NextExpected.hpp>
#include <helper.hpp>
#include <logger.hpp>
#include <optimizeOrigin.hpp>
#include <results.hpp>
#include <xyz2defects.hpp>
#include <xyzReader.hpp>

#include <atomic>
#include <iostream>
#include <nanoflann.hpp>
#include <unordered_set>

// Optional per-thread snapshot for the HCP partial verifier. No second file read.
static thread_local int captureHcpAtoms = 0;
static thread_local bool hcpCaptureReady = false;
static thread_local std::vector<double> hcpAtoms;
// Interleaved Cartesian ideal site and actual atom, six doubles per site.
static thread_local std::vector<double> hcpOccupiedSites;
static thread_local double hcpBox[6] = {};
extern "C" void pyHcpCapture(int enabled) {
  captureHcpAtoms = enabled;
  hcpCaptureReady = false;
  hcpAtoms.clear();
  hcpOccupiedSites.clear();
}
extern "C" size_t pyHcpAtomCount() { return hcpAtoms.size() / 3; }
extern "C" const double *pyHcpAtoms() { return hcpAtoms.data(); }
extern "C" size_t pyHcpOccupiedCount() { return hcpOccupiedSites.size() / 6; }
extern "C" const double *pyHcpOccupiedSites() { return hcpOccupiedSites.data(); }
extern "C" const double *pyHcpBox() { return hcpBox; }
// Capture mode 3: the native HCP field measurement (hcpField.cpp) consumes the
// frame inside AnuVikar; Python receives no atom array.
int avi::hcpCaptureMode() { return captureHcpAtoms; }
bool avi::hcpTakeCapture(std::vector<double> &atoms, std::vector<double> &sites, double box[6]) {
  if (captureHcpAtoms != 3 || !hcpCaptureReady) return false;
  atoms.swap(hcpAtoms);
  sites.swap(hcpOccupiedSites);
  hcpAtoms.clear();
  hcpOccupiedSites.clear();
  for (int d = 0; d < 6; d++) box[d] = hcpBox[d];
  return true;
}

#define IFPRLLEXEC

avi::DefectRes atoms2defectsRef(
    std::vector<std::pair<avi::Coords, size_t>> ref,
    std::tuple<avi::xyzFileStatus, std::vector<std::pair<avi::Coords, size_t>>,
               std::vector<std::vector<double>>>
        stAtoms,
    avi::InputInfo &info, avi::ExtraInfo &extraInfo, const avi::Config &config);

template <class T, class DataSource, typename _DistanceType = T,
          typename IndexType = uint32_t>
struct L2_Simple_Adaptor {
  using ElementType = T;
  using DistanceType = _DistanceType;

  const DataSource &data_source;

  L2_Simple_Adaptor(const DataSource &_data_source)
      : data_source(_data_source) {}

  DistanceType evalMetric(const T *a, const IndexType b_idx,
                          size_t size) const {
    DistanceType result = DistanceType();
    return data_source.kdtree_distance(a, b_idx);
  }

  template <typename U, typename V>
  DistanceType accum_dist(const U a, const V b, const size_t) const {
    return (a - b) * (a - b);
  }
};

struct PointCloudAdaptor2 {

  const std::vector<std::pair<avi::Coords, size_t>> &points;
  avi::Coords boxSize;

  explicit PointCloudAdaptor2(
      const std::vector<std::pair<avi::Coords, size_t>> &points,
      avi::Coords boxSize)
      : points{points}, boxSize{boxSize} {}

  // Must return the number of data points
  inline size_t kdtree_get_point_count() const { return points.size(); }

  // Returns the distance between the point at index 'idx_p' and the query point
  // 'query'
  inline double kdtree_distance(const double *p1, const size_t idx_p)
      const { //, const size_t /*idx_q*/, size_t /*size*/) const {
    const std::array<double, 3> &p2 = points[idx_p].first;
    const double dx = p2[0] - p1[0];
    const double dy = p2[1] - p1[1];
    const double dz = p2[2] - p1[2];
    return (dx * dx + dy * dy + dz * dz);

    /*
        const double dx_periodic = fmin(fabs(dx), fabs(dx - boxSize[0]));
        const double dy_periodic = fmin(fabs(dy), fabs(dy - boxSize[1]));
        const double dz_periodic = fmin(fabs(dz), fabs(dz - boxSize[2]));

        if (dx_periodic < fabs(dx)) {
          int x = 0;
        }

        return (dx_periodic * dx_periodic + dy_periodic * dy_periodic +
       dz_periodic * dz_periodic);
        */
  }

  // Returns the dim'th component of the idx'th point in the class
  inline double kdtree_get_pt(const size_t idx, int dim) const {
    return points[idx].first[dim];
  }

  // Optional bounding-box computation: return false to default to a standard
  // bbox computation loop
  template <class BBOX> bool kdtree_get_bbox(BBOX & /*bb*/) const {
    return false;
  }
};

avi::xyzFileStatus avi::skipFrame(avi::InputInfo &info,
                                  avi::ExtraInfo &extraInfo,
                                  std::istream &infile, avi::frameStatus fs) {
  avi::xyzFileStatus fl =
      (info.xyzFileType == avi::XyzFileType::lammpsDisplacedCompute)
          ? skipFrameDisplaced(info, extraInfo, infile, fs)
          : skipFrameAtoms(info, extraInfo, infile, fs);
  return fl;
}

// TODO import from printJson
auto strSimulationCodeD(avi::XyzFileType code) {
  return (code == avi::XyzFileType::cascadesDbLikeCols) ? "cascadesDbLikeCols"
         : (code == avi::XyzFileType::lammpsWithStdHeader)
             ? "lammpsWithStdHeader"
         : (code == avi::XyzFileType::parcasWithStdHeader)
             ? "parcasWithStdHeader"
         : (code == avi::XyzFileType::lammpsDisplacedCompute) ? "lammpsDisp"
                                                              : "generic-XYZ";
}

auto getThresh(const avi::InputInfo &info, const double &factor) {
  auto tempFactor = 1.0 + (info.temperature - 900) / 10000;
  if (tempFactor < 1.0)
    tempFactor = 1.0;
  return (factor * info.latticeConst) * tempFactor;
}

// tells if two coordinates are equal within epsilon = 1e-6 range
auto cmpApprox(const avi::Coords &c1, const avi::Coords &c2) {
  // constexpr auto epsilon = std::numeric_limits<double>::epsilon();
  auto epsilon = 1e-2;
  for (auto i : {0, 1, 2}) {
    if (fabs(c1[i] - c2[i]) > epsilon)
      return (c1[i] > c2[i]) ? 1 : -1;
  }
  return 0;
}

// tells if a coordinate exists in vector of coordinates. The equality is
// measured by cmpApprox
/*
auto existAnchorVac(const std::array<double, 3> &t,
                    const std::vector<std::array<double, 3>> &v) {
  auto it = std::lower_bound(
      begin(v), end(v), t,
      [](const std::array<double, 3> &a, const std::array<double, 3> &b) {
        if (cmpApprox(a, b) < 0) return true;
        return false;
      });
  if (it != std::end(v) && cmpApprox(*it, t) == 0) return true;
  return false;
}
*/

// tells if a coordinate exists in vector of coordinates + bool. The equality is
// measured by cmpApprox
auto existAnchorInter(const avi::Coords &t,
                      const std::vector<std::tuple<avi::Coords, bool>> &v) {
  auto temp = std::make_tuple(t, false);
  auto it =
      std::lower_bound(begin(v), end(v), temp,
                       [](const std::tuple<avi::Coords, bool> &a,
                          const std::tuple<avi::Coords, bool> &b) {
                         if (cmpApprox(std::get<0>(a), std::get<0>(b)) < 0)
                           return true;
                         return false;
                       });
  if (it != std::end(v) && cmpApprox(std::get<0>(*it), t) == 0)
    return true;
  return false;
}

// sets the surviving flag of an interstitial and vacancy if they are closer
// than a threshold
auto clean(
    std::vector<std::tuple<avi::Coords, avi::Coords, bool, size_t>> &inter,
    std::vector<std::tuple<avi::Coords, bool>> &vac, double latticeConst,
    avi::Coords box) {
  const auto &thresh = latticeConst * latticeConst; // * sqrt(3) / 2;
  for (size_t i = 0; i < vac.size(); ++i) {
    if (!std::get<1>(vac[i]))
      continue;
    auto min = thresh + 1e-6;
    size_t minj = 0;
    for (size_t j = 0; j < inter.size(); ++j) {
      if (!std::get<2>(inter[j]))
        continue;
      auto dist =
          avi::calcDistSqr(std::get<0>(vac[i]), std::get<1>(inter[j]), box);
      if (dist < min) {
        min = dist;
        minj = j;
      }
    }
    if (min < thresh) {
      std::get<1>(vac[i]) = false;
      std::get<2>(inter[minj]) = false;
    }
  }
}

std::tuple<avi::xyzFileStatus, avi::dispCoords,
           std::vector<std::vector<double>>>
getDisplacedAtomsTime(avi::InputInfo &info, avi::ExtraInfo &extraInfo,
                      const avi::Config &config, std::istream &infile,
                      avi::frameStatus &fs) {
  using avi::Coords;
  using std::get;
  using std::string;
  using std::tuple;
  using std::vector;
  std::tuple<avi::xyzFileStatus, avi::dispCoords,
             std::vector<std::vector<double>>>
      res;
  auto &atoms = std::get<1>(res);
  // std::array<std::vector<avi::Coords>, 2> atoms;
  //  const auto latConst = info.latticeConst;
  std::string line;
  // read file and apply object
  std::array<avi::Coords, 2> c;
  std::vector<double> ec;
  avi::lineStatus ls;
  auto origin = avi::StaticCoords{{info.originX, info.originY, info.originZ}};
  auto latConst = info.latticeConst;
  auto obj = avi::AddOffset{latConst, info.structure, origin, info.latticeConstC};
  auto fn = [&latConst](double x) { return x * latConst; };
  auto latticizer = false; // TODO: make it configurable
  std::get<0>(res) = avi::xyzFileStatus::eof;
  while (std::getline(infile, line)) {
    std::tie(ls, c, ec) = avi::getCoordDisplaced(line, info.extraColumnStart,
                                                 info.extraColumnEnd);
    if (ls == avi::lineStatus::coords && fs == avi::frameStatus::inFrame) {
      auto vacC = c[0];
      if (latticizer) {
        vacC = std::get<0>(obj(c[0]));
        std::transform(begin(vacC), end(vacC), begin(vacC), fn);
      }
      atoms.vacs.emplace_back(std::move(vacC));
      atoms.sias.emplace_back(std::make_pair(c[1], atoms.sias.size()));
      if (!ec.empty())
        get<2>(res).emplace_back(ec);
    } else if (ls == avi::lineStatus::frameBorder) {
      if (fs != avi::frameStatus::prelude) {
        fs = avi::frameStatus::inFrame;
        if (config.allFrames) {
          std::get<0>(res) = avi::xyzFileStatus::reading;
          break;
        }
        atoms.vacs.clear();
        atoms.sias.clear();
        get<2>(res).clear();
        if (!config.allFrames)
          avi::Logger::inst().log_warning(
              info.xyzFilePath + ", " + extraInfo.infile + ": " +
              " Multiple frames in file. Reading last one.");
      }
      fs = avi::frameStatus::inFrame;
    }
  }
  return res;
}

void writeXyz(std::string filePath, std::vector<avi::offsetCoords> &positions) {
  std::ofstream outfile{filePath};
  outfile << positions.size();
  outfile << "\nItems: xi yi zi offset x y z index\n";
  for (auto &pos : positions) {
    auto &c = std::get<0>(pos);
    //    c[0] = std::fmod(c[0], 100.0);
    //    c[1] = std::fmod(c[1], 100.0);
    //    c[2] = std::fmod(c[2], 100.0);
    outfile << " " << c[0] << " " << c[1] << " " << c[2];
    outfile << " " << std::get<1>(pos) << " ";
    auto &c2 = std::get<2>(pos);
    outfile << " " << c2[0] << " " << c2[1] << " " << c2[2];
    outfile << " " << std::get<3>(pos) << "\n";
  }
  outfile.close();
}

void writeDefects(std::string filePath, avi::DefectVecT defects) {
  std::ofstream outfile{filePath};
  outfile << defects.size();
  outfile << "\nItems: x y z isIntersitial index isSurviving\n";
  for (auto &pos : defects) {
    auto &c = std::get<0>(pos);
    outfile << " " << c[0] << " " << c[1] << " " << c[2];
    outfile << " " << std::get<1>(pos) << " ";
    auto &c2 = std::get<2>(pos);
    outfile << " " << std::get<3>(pos) << "\n";
  }
  outfile.close();
}

std::tuple<avi::xyzFileStatus, std::vector<std::pair<avi::Coords, size_t>>,
           std::vector<std::vector<double>>>
getRefAtoms(avi::InputInfo &info, avi::ExtraInfo &extraInfo,
            const avi::Config &config, std::istream &infile,
            avi::frameStatus &fs) {
  using avi::Coords;
  using avi::strAr;
  using std::get;
  using std::string;
  using std::tuple;
  using std::vector;
  std::tuple<avi::xyzFileStatus, vector<std::pair<avi::Coords, size_t>>,
             std::vector<std::vector<double>>>
      res; // for all the atoms along with nearest closest sites and offset
  // Updating info if not present
  if (info.xyzFileType == avi::XyzFileType::lammpsWithStdHeader) {
    auto isInFrame = avi::getBoxLammps(infile, info);
    if (isInFrame) {
      fs = avi::frameStatus::inFrame;
    }
  }
  std::string line;
  // read file and apply object
  Coords c{{0.0, 0.0, 0.0}};
  std::vector<double> ec;
  avi::lineStatus ls;
  std::get<0>(res) = avi::xyzFileStatus::eof;
  while (std::getline(infile, line)) {
    std::tie(ls, c, ec) = avi::getCoord(line, fs, info, extraInfo);
    // TODO: add ec to props
    if (ls == avi::lineStatus::coords && fs == avi::frameStatus::inFrame) {
      get<1>(res).emplace_back(c, get<1>(res).size());
      get<2>(res).emplace_back(ec);
    } else if (ls == avi::lineStatus::inFrameCoords) {
      get<1>(res).emplace_back(c, get<1>(res).size());
      get<2>(res).emplace_back(ec);
    } else if (ls == avi::lineStatus::frameBorder) {
      if (fs != avi::frameStatus::prelude) {
        fs = avi::frameStatus::inFrame;
        if (config.allFrames && !std::get<1>(res).empty()) {
          std::get<0>(res) = avi::xyzFileStatus::reading;
          break;
        }
        if (!std::get<1>(res).empty() && config.allFrames == 0) {
          // std::cout << "Atoms before clearing: " << atoms[0][0] << ", " <<
          // atoms[0][1] << ", " << atoms[0][2] << '\n';
          avi::Logger::inst().log_warning(
              info.xyzFilePath + ", " + extraInfo.infile + ": " +
              " Multiple frames in file. Going to read last one.");
        }
        std::get<1>(res).clear();
      }
      fs = avi::frameStatus::inFrame;
      // atoms.clear(); // Ignoring the frame before this one
    }
  }
  return res;
}

std::tuple<avi::xyzFileStatus, std::vector<std::pair<avi::Coords, size_t>>>
avi::getRefFrame(avi::InputInfo &info, avi::ExtraInfo &extraInfo,
                 std::istream &infile, avi::frameStatus &fs) {
  using avi::Coords;
  using avi::strAr;
  using std::get;
  using std::string;
  using std::tuple;
  using std::vector;
  std::tuple<avi::xyzFileStatus, vector<std::pair<avi::Coords, size_t>>>
      res; // for all the atoms along with nearest closest sites and offset
  std::string line;
  const auto &latConst = info.latticeConst;
  size_t factor = (info.structure == "bcc") ? 2 : 4;
  if (info.ncellX > 0)
    std::get<1>(res).reserve(info.ncellX * info.ncellY * info.ncellZ * factor);
  if (info.xyzFileType == avi::XyzFileType::lammpsWithStdHeader) {
    auto isInFrame = avi::getBoxLammps(infile, info);
    if (isInFrame) {
      // std::cout <<"changing to inframe: ";
      fs = avi::frameStatus::inFrame;
      std::getline(infile, line);
    }
  }
  // read file and apply object
  Coords c{{0.0, 0.0, 0.0}};
  std::vector<double> ec;
  avi::lineStatus ls;
  std::get<0>(res) = avi::xyzFileStatus::eof;
  while (std::getline(infile, line)) {
    // std::cout <<"ln: " << line << std::endl;
    std::tie(ls, c, ec) = avi::getCoord(line, fs, info, extraInfo);
    // TODO: add ec to props
    if (ls == avi::lineStatus::coords && fs == avi::frameStatus::inFrame) {
      // std::cout <<"coords & inframe: " << c[0] << std::endl;
      get<1>(res).emplace_back(c, get<1>(res).size());
    } else if (ls == avi::lineStatus::inFrameCoords) {

      // std::cout <<"inframeCoords: " << c[0] << std::endl;
      get<1>(res).emplace_back(c, get<1>(res).size());
    } else if (ls == avi::lineStatus::frameBorder) {
      if (fs != avi::frameStatus::prelude) {
        // std::cout <<"frameBorder & not prelude: " << std::endl;
        //  Only break if we've actually read some atoms
        if (!get<1>(res).empty()) {
          std::get<0>(res) = avi::xyzFileStatus::reading;
          avi::Logger::inst().log_info(info.xyzFilePath + ", " +
                                       extraInfo.infile + ": " +
                                       " Read first frame.");
          break;
        }
        // If no atoms yet, this might be the comment line after atom count,
        // continue reading
        fs = avi::frameStatus::inFrame;
      } else {
        // First frame border encountered (e.g., atom count line)
        fs = avi::frameStatus::inFrame;
        // atoms.clear(); // Ignoring the frame before this one
      }
    }
  }
  // std::cout << "\nstarting." << std::get<1>(res).size() << std::endl;
  //  If we read atoms but reached end of file, set status to reading (not eof)
  if (!std::get<1>(res).empty() &&
      std::get<0>(res) == avi::xyzFileStatus::eof) {
    std::get<0>(res) = avi::xyzFileStatus::reading;
  }
  return res;
}

std::tuple<avi::xyzFileStatus, std::vector<std::pair<avi::Coords, size_t>>>
avi::getRefFrameFromFile(avi::InputInfo &info, avi::ExtraInfo &extraInfo) {
  using avi::Coords;
  using std::get;
  using std::vector;

  std::tuple<avi::xyzFileStatus, vector<std::pair<avi::Coords, size_t>>> res;

  avi::Logger::inst().log_info("Attempting to open reference file: " +
                               info.refXyzFilePath);

  // Open the reference file
  std::ifstream refFile{info.refXyzFilePath};
  if (!refFile.is_open()) {
    avi::Logger::inst().log_error(
        "Failed to open reference file (is_open returned false): " +
        info.refXyzFilePath);
    std::get<0>(res) = avi::xyzFileStatus::eof;
    return res;
  }

  if (refFile.bad()) {
    avi::Logger::inst().log_error("Reference file opened but badbit is set: " +
                                  info.refXyzFilePath);
    std::get<0>(res) = avi::xyzFileStatus::eof;
    return res;
  }

  avi::Logger::inst().log_info(
      "Reference file opened successfully, now reading...");

  // Read the reference frame using the existing getRefFrame function
  avi::frameStatus fs = avi::frameStatus::prelude;
  res = avi::getRefFrame(info, extraInfo, refFile, fs);

  refFile.close();

  avi::Logger::inst().log_info(
      "Loaded reference from file: " + info.refXyzFilePath + " with " +
      std::to_string(std::get<1>(res).size()) + " atoms");

  return res;
}

std::tuple<avi::xyzFileStatus, std::vector<avi::offsetCoords>,
           std::vector<std::vector<double>>>
getAtomsTime(avi::InputInfo &info, avi::ExtraInfo &extraInfo,
             const avi::Config &config, std::istream &infile,
             avi::frameStatus &fs) {
  using avi::Coords;
  using avi::strAr;
  using std::get;
  using std::string;
  using std::tuple;
  using std::vector;
  bool multipleFrames = false;
  vector<Coords>
      atoms; // for all the atoms along with nearest closest sites and offset
  std::tuple<avi::xyzFileStatus, vector<avi::offsetCoords>,
             std::vector<std::vector<double>>>
      res; // for all the atoms along with nearest closest sites and offset
  const auto &latConst = info.latticeConst;
  size_t factor = 1;
  if (info.structure[0] == 'b' || info.structure[0] == 'f') {
    factor = (info.structure[0] == 'b') ? 2 : 4;
  }
  if (info.ncellX > 0)
    atoms.reserve(info.ncellX * info.ncellY * info.ncellZ * factor);
  if (info.xyzFileType == avi::XyzFileType::lammpsWithStdHeader) {
    auto isInFrame = avi::getBoxLammps(infile, info);
    if (isInFrame) {
      fs = avi::frameStatus::inFrame;
    }
  }
  std::string line;

  // read file and apply object
  Coords c{{0.0, 0.0, 0.0}};
  std::vector<double> ec;
  avi::lineStatus ls;
  std::get<0>(res) = avi::xyzFileStatus::eof;
  // std::cout<<"xyzColumn start " << info.xyzColumnStart << std::endl;
  // std::cout<<"extraColumn start " << info.extraColumnStart << '\n';
  while (std::getline(infile, line)) {
    std::tie(ls, c, ec) = avi::getCoord(line, fs, info, extraInfo);
    // TODO: add ec to props
    if (ls == avi::lineStatus::coords && fs == avi::frameStatus::inFrame) {
      atoms.emplace_back(c);
      get<2>(res).emplace_back(ec);
    } else if (ls == avi::lineStatus::inFrameCoords) {
      atoms.emplace_back(c);
      get<2>(res).emplace_back(ec);
    } else if (ls == avi::lineStatus::frameBorder) {
      if (fs != avi::frameStatus::prelude) {
        fs = avi::frameStatus::inFrame;
        if (config.allFrames && !atoms.empty()) {
          std::get<0>(res) = avi::xyzFileStatus::reading;
          break;
        }
        if (!atoms.empty() && config.allFrames == 0) {
          // std::cout << "Atoms before clearing: " << atoms[0][0] << ", " <<
          // atoms[0][1] << ", " << atoms[0][2] << '\n';
          multipleFrames = true;
          avi::Logger::inst().log_warning(
              info.xyzFilePath + ", " + extraInfo.infile + ": " +
              " Multiple frames in file. Going to read last one.");
        }
        atoms.clear();
      }
      fs = avi::frameStatus::inFrame;
      // atoms.clear(); // Ignoring the frame before this one
    }
  }
  // std::cout <<"atoms here: " << atoms.size() << '\n';
  if (atoms.empty())
    return res;
  if (captureHcpAtoms && !multipleFrames && !config.allFrames &&
      info.xyzFileType == avi::XyzFileType::lammpsWithStdHeader) {
    hcpCaptureReady = true;
    if (captureHcpAtoms == 1 || captureHcpAtoms == 3) {
      hcpAtoms.reserve(atoms.size() * 3);
      for (const auto &atom : atoms)
        for (double x : atom) hcpAtoms.push_back(x);
    }
    for (int d = 0; d < 3; ++d) hcpBox[d] = info.boxMin[d];
    hcpBox[3] = info.boxSizeX; hcpBox[4] = info.boxSizeY; hcpBox[5] = info.boxSizeZ;
  }
  // Explicit orthorhombic repetition counts are analysis inputs, not a
  // cube-root estimate. Infer only missing values, for every structure.
  const double sitesPerCell = info.structure[0] == 'b' ? 2.0 : 4.0;
  const int estimatedCells = std::max(1, (int)std::round(std::cbrt(atoms.size() / sitesPerCell)));
  if (info.ncellX <= 0) info.ncellX = estimatedCells;
  if (info.ncellY <= 0) info.ncellY = estimatedCells;
  if (info.ncellZ <= 0) info.ncellZ = estimatedCells;

  // ── Lattice parameter estimation ─────────────────────────────────────────
  // Strategy 1: derive from LAMMPS box dimensions (already parsed from header).
  // For HCP: boxX = ncell*a, boxY = ncell*a*sqrt(3), boxZ = ncell*c.
  // For BCC/FCC: all axes give the same a.
  if (info.structure[0] == 'h' && info.boxSizeX > 0.0 && info.boxSizeZ > 0.0 &&
      info.ncellX > 0) {
    double estA = info.boxSizeX / info.ncellX;
    double estC = info.boxSizeZ / info.ncellZ;
    if (info.latticeConst < 0.0)  info.latticeConst  = estA;
    if (info.latticeConstC < 0.0) info.latticeConstC = estC;
    if (info.covera < 0.0)        info.covera        = estC / estA;
  }
  // Strategy 2: histogram-based estimation (generic XYZ without box header).
  if (info.latticeConst < 0.0) {
    auto lp = avi::estimateLatParamsFromCoords(atoms, info.structure);
    if (lp[0] > 0.0) info.latticeConst  = lp[0];
    if (lp[1] > 0.0 && info.structure[0] == 'h') {
      if (info.latticeConstC < 0.0) info.latticeConstC = lp[1];
    }
  }

  // For non-HCP (BCC/FCC): secondary lattice constant from box/ncell (existing logic).
  auto secLatConst = (info.structure[0] != 'h' && info.boxSizeX > 0.0 && info.isPerfect)
                         ? info.boxSizeX / info.ncellX
                         : -1.0;
  if (secLatConst > 0.0 && std::fabs(info.latticeConst - secLatConst) < 1e-3) {
    secLatConst = -1.0;
  }
  if (info.latticeConst < 0.0) {
    info.latticeConst = secLatConst;
    secLatConst = -1.0;
  }
  // If covera is set, derive latticeConstC from final latticeConst.
  if (info.structure[0] == 'h' && info.covera > 0.0 && info.latticeConstC < 0.0) {
    info.latticeConstC = info.latticeConst * info.covera;
  }
  // std::cout << "lat const: " << info.latticeConst << '\n';
  // std::cout << "origin type : " << info.originType << '\n';
  std::vector<std::tuple<avi::StaticCoords, double, std::string, int>> combos;
  if (info.originType > 0) {
    auto originEstimated = avi::estimateOrigin(atoms, info.latticeConst,
                                               info.structure, info.latticeConstC);
    combos.emplace_back(
        avi::StaticCoords{
            {originEstimated[0], originEstimated[1], originEstimated[2]}},
        info.latticeConst, "estimated origin, given latConst", 0);
    if (secLatConst > 0.0) {
      auto originEstimatedSec = avi::estimateOrigin(atoms, secLatConst,
                                                    info.structure, info.latticeConstC);
      combos.emplace_back(
          avi::StaticCoords{{originEstimatedSec[0], originEstimatedSec[1],
                             originEstimatedSec[2]}},
          secLatConst, "estimated originSec, boxSize/ncell latconst", 0);
    }
  }
  if ((secLatConst > 0.0 && info.originType == 0) || info.originType == 2) {
    combos.emplace_back(
        avi::StaticCoords{{info.originX, info.originY, info.originZ}},
        info.latticeConst, "given origin, given latconst", 0);
    if (secLatConst > 0.0)
      combos.emplace_back(
          avi::StaticCoords{{info.originX, info.originY, info.originZ}},
          secLatConst, "given origin, boxSize/ncell latconst", 0);
  }
  if (!combos.empty()) {
    auto leastIndex = 0;
    if (combos.size() > 1) {
      auto leastInterThresh = std::numeric_limits<int>::max();
      auto thresh = getThresh(info, config.thresholdFactor);
      for (size_t i = 0; i < combos.size(); i++) {
        auto curOrigin = std::get<0>(combos[i]);
        auto curLatConst = std::get<1>(combos[i]);
        auto curLatConstC = (info.covera > 0.0) ? (curLatConst * info.covera) : info.latticeConstC;
        auto obj = avi::AddOffset{curLatConst, info.structure, curOrigin, curLatConstC};
        std::get<3>(combos[i]) = std::count_if(
            begin(atoms), end(atoms), [&obj, thresh](const auto &it) {
              return std::get<1>(obj(it)) > thresh;
            });
        avi::Logger::inst().log_debug(
            std::get<2>(combos[i]) + " origin, latconst " + strAr(curOrigin) +
            ", " + std::to_string(curLatConst) + " : nThreshold " +
            std::to_string(std::get<3>(combos[i])));
        if (std::get<3>(combos[i]) < leastInterThresh) {
          leastIndex = i;
          leastInterThresh = std::get<3>(combos[i]);
        }
      }
    }
    if (combos.size() > 1 &&
        info.originType ==
            1 && // estimated origin but two lattice constants, one given, one
                 // from boxdimensions & unit-cells
        (secLatConst > 0.0 &&
         std::fabs(info.latticeConst - secLatConst) > 1e-2)) {
      auto mx = std::max(std::get<3>(combos[0]), std::get<3>(combos[1]));
      if (mx > 1.1 * std::get<3>(combos[leastIndex])) {
        const std::string msgPre =
            (leastIndex == 0)
                ? "given value of box-size might not be exact."
                : "given value of lattice constant might not be exact";
        if (leastIndex == 0) {
          avi::Logger::inst().log_warning(
              info.xyzFilePath + ", " + extraInfo.infile + ": " + msgPre +
              "Difference in given lattice constant & box-size based lattice "
              "constant caused difference in"
              "displaced atom values: " +
              std::to_string(std::get<3>(combos[0])) + ", " +
              std::to_string(std::get<3>(combos[1])) +
              "lattice constants (given, calc): " +
              std::to_string(info.latticeConst) + ", " +
              std::to_string(secLatConst));
        } else {
          avi::Logger::inst().log_warning(
              info.xyzFilePath + ", " + extraInfo.infile + ": reverse " +
              msgPre +
              "Difference in given lattice constant & box-size based lattice "
              "constant caused difference in"
              "displaced atom values: " +
              std::to_string(std::get<3>(combos[0])) + ", " +
              std::to_string(std::get<3>(combos[1])) +
              "lattice constants (given, calc): " +
              std::to_string(info.latticeConst) + ", " +
              std::to_string(secLatConst));
        }
      }
    }
    info.originX = std::get<0>(combos[leastIndex])[0];
    info.originY = std::get<0>(combos[leastIndex])[1];
    info.originZ = std::get<0>(combos[leastIndex])[2];
    info.latticeConst = std::get<1>(combos[leastIndex]);
    if (info.covera > 0.0) {
      info.latticeConstC = info.latticeConst * info.covera;
    }
  }
  std::get<1>(res).reserve(atoms.size());
  auto origin = avi::StaticCoords{{info.originX, info.originY, info.originZ}};
  auto obj = avi::AddOffset{info.latticeConst, info.structure, origin, info.latticeConstC};
  // std::cout << "latInfo: " << info.latticeConst << ", " << info.structure <<
  // ", " << origin[0] << ", " << origin[1] << ", " << origin[2] << '\n';
  std::transform(begin(atoms), end(atoms), std::back_inserter(std::get<1>(res)),
                 obj);
  auto &atoms1 = std::get<1>(res);
  /*
    auto lower = avi::StaticCoords{{0,0,0}};
    for (auto i = 0; i < 3; i++) {
      const auto mn = std::min_element(
          begin(atoms1), end(atoms1), [i](const auto &ao, const auto &bo) {
            const auto &a = std::get<0>(ao);
            const auto &b = std::get<0>(bo);
            return (a[i] < b[i]);
          });
      lower[i] = std::get<0>(*mn)[i];
    }
    */
  auto ncellAr = std::array<int, 3>{{info.ncellX, info.ncellY, info.ncellZ}};
  // Use 4dp-rounded origin to match AddOffset's internal rounding; avoids
  // epsilon misses like fmod(100.9730 - 0.973048, 100) = 99.999952 not wrapping.
  avi::StaticCoords origin4dp{{
      std::floor(origin[0] * 10000.0) / 10000.0,
      std::floor(origin[1] * 10000.0) / 10000.0,
      std::floor(origin[2] * 10000.0) / 10000.0}};
  if (info.ncellX > 0 || info.ncellY > 0 ||
      info.ncellZ > 0) { // wrapping around boundary
    for (auto &pos : atoms1) {
      auto &c = std::get<0>(pos);
      for (int i = 0; i < 3; i++) {
        if (ncellAr[i] > 0) {
          // Wrap fractional anchor into [origin, origin+N) correctly for any
          // origin. fmod can return negative in C++ when dividend is negative.
          // Every orthogonal HCP basis coordinate is an exact multiple of
          // 1/6 relative to the origin. AddOffset's 4dp rounding can give
          // different anchors to periodic images of ONE lattice site. Those
          // tiny differences break exact lexicographic sorting before the
          // approximate WS comparison and create whole planes of vacancies.
          // Restore the discrete lattice key before wrapping, not the atoms.
          if (info.structure[0] == 'h') {
            c[i] = avi::hcpPeriodicAnchor(c[i], origin4dp[i], ncellAr[i]);
            continue;
          }
          double rel = std::fmod(c[i] - origin4dp[i], (double)ncellAr[i]);
          if (rel < 0.0) rel += (double)ncellAr[i];
          c[i] = rel + origin4dp[i];
          c[i] = std::round(c[i] * 10.0) / 10.0;
        }
      }
    }
  }
  if (info.boxSizeX < 0.0 && info.isPerfect) {
    info.boxSizeX = info.latticeConst * info.ncellX;
    info.boxSizeY = info.latticeConst * info.ncellY;
    info.boxSizeZ = info.latticeConst * info.ncellZ;
  }
  return res;
}

avi::DefectRes avi::xyz2defectsTime(
    avi::InputInfo &mainInfo, avi::ExtraInfo &extraInfo,
    const avi::Config &config, std::istream &infile, avi::frameStatus &fs,
    const std::vector<std::pair<avi::Coords, size_t>> &refFrame,
    avi::FaultStreamRes *fault, avi::RowAssignRes *rows) {
  auto isFallback = (fs == avi::frameStatus::prelude) &&
                    mainInfo.xyzFileType != avi::XyzFileType::generic;
  if (mainInfo.isRef) {
    auto atoms2 = getRefAtoms(mainInfo, extraInfo, config, infile, fs);
    if (std::get<1>(atoms2).empty()) {
      return std::make_tuple(std::get<0>(atoms2), ErrorStatus::xyzFileReadError,
                             avi::DefectVecT{}, std::vector<int>{},
                             std::vector<std::vector<double>>{});
    }
    mainInfo.nAtomsRead = (long long)std::get<1>(atoms2).size();
    return atoms2defectsRef(refFrame, atoms2, mainInfo, extraInfo, config);
  }
  auto atoms = getAtomsTime(mainInfo, extraInfo, config, infile, fs);
  /*
  if (mainInfo.isRef) {
    auto offCoords = std::get<1>(atoms);
    std::vector<std::pair<avi::Coords, size_t>> atoms2;
    for (auto &pos : offCoords) {
      atoms2.emplace_back(std::get<2>(pos), atoms2.size());
    }
    avi::atoms2defectsRef(refFrame, atoms2, mainInfo, extraInfo, config);
  }
  */
  if (std::get<1>(atoms).empty() && isFallback) {
    infile.clear();
    infile.seekg(0);
    auto temp = mainInfo.xyzFileType;
    mainInfo.xyzFileType = avi::XyzFileType::generic;
    if (mainInfo.xyzColumnStart < 0)
      mainInfo.xyzColumnStart = 0;
    atoms = getAtomsTime(mainInfo, extraInfo, config, infile, fs);
    if (!std::get<1>(atoms).empty()) {
      Logger::inst().log_warning(
          extraInfo.infile + ": " + mainInfo.xyzFilePath +
          ": Default file format " + strSimulationCodeD(temp) +
          " is not correct. Fallback to generic reading works.");
    } else {
      mainInfo.xyzFileType = temp;
    }
  }
  // std::cout << "\natoms: " << atoms.second.size() << '\n';
  // std::cout << "\nxyzCol: " << mainInfo.xyzColumnStart << '\n';
  if (std::get<1>(atoms).empty())
    return std::make_tuple(std::get<0>(atoms), ErrorStatus::xyzFileReadError,
                           avi::DefectVecT{}, std::vector<int>{},
                           std::vector<std::vector<double>>{});
  mainInfo.nAtomsRead = (long long)std::get<1>(atoms).size();
  return atoms2defects(atoms, mainInfo, extraInfo, config, fault, rows);
}

avi::DefectRes avi::displaced2defectsTime(avi::InputInfo &mainInfo,
                                          avi::ExtraInfo &extraInfo,
                                          const avi::Config &config,
                                          std::istream &infile,
                                          avi::frameStatus &fs) {
  auto atoms = getDisplacedAtomsTime(mainInfo, extraInfo, config, infile, fs);
  if (std::get<1>(atoms).vacs.empty())
    return std::make_tuple(std::get<0>(atoms), ErrorStatus::noError,
                           avi::DefectVecT{}, std::vector<int>{},
                           std::vector<std::vector<double>>{});
  avi::Coords box{{mainInfo.boxSizeX, mainInfo.boxSizeY, mainInfo.boxSizeZ}};
  return avi::displacedAtoms2defects(atoms, mainInfo, box, config);
}

/*
void testIt(std::vector<std::tuple<avi::Coords, double, avi::Coords>>
atoms, avi::NextExpected n) { std::ofstream f{"junk_got.txt"}; for (auto it
: atoms) { for (auto jt: std::get<0>(it)) { f << jt << " ";
    }
    f << " | ";
    for (auto jt: std::get<2>(it)) {
      f << jt << " ";
    }
    f << '\n';
  }
  f.close();
  std::ofstream fe{"junk_expected.txt"};
  for (auto jt: n.cur()) {
    fe << jt << " ";
  }
  fe << '\n';
  while (!n.allMax()) {
   n.increment();
   for (auto jt: n.cur()) {
      fe << jt << " ";
    }
    fe << " | ";
   for (auto jt: n.minCur()) {
      fe << jt << " ";
    }
    fe << " | ";
    for (auto jt: n.maxCur()) {
      fe << jt << " ";
    }
    fe << '\n';
   }
  fe.close();
}
*/

avi::Coords avi::getInitialMax(const avi::Coords &origin,
                               const avi::Coords &maxes) {
  auto maxes1 = maxes;
  constexpr auto epsilon = 1e-2;
  for (auto i = 0; i < 3; i++) {
    if (maxes[i] - origin[i] - (int(maxes[i] - origin[i])) < epsilon) {
      maxes1[i] = maxes[i];
      // maxes2[i] = maxes[i] - 0.5;
    } else {
      maxes1[i] = maxes[i] - 0.5;
      // maxes2[i] = maxes[i];
    }
  }
  return maxes1;
}

avi::Coords avi::getInitialMaxFcc(const avi::Coords &origin,
                                  const avi::Coords &maxes) {
  auto maxes1 = maxes;
  constexpr auto epsilon = 1e-2;
  // for (auto i = 2; i < 3; i++) {
  auto i = 2;
  if (maxes[i] - origin[i] - (int(maxes[i] - origin[i])) < epsilon) {
    maxes1[i] = maxes[i];
    // maxes2[i] = maxes[i] - 0.5;
  } else {
    maxes1[i] = maxes[i] - 0.5;
    // maxes2[i] = maxes[i];
  }
  //}
  return maxes1;
}

void setCenter(avi::ExtraInfo &extraInfo, avi::Coords minC, avi::Coords maxC,
               double latConst) {
  if (!extraInfo.isPkaGiven) {
    extraInfo.xrec = ((maxC[0] - minC[0]) / 2.0 + minC[0]) * latConst;
    extraInfo.yrec = ((maxC[1] - minC[1]) / 2.0 + minC[1]) * latConst;
    extraInfo.zrec = ((maxC[2] - minC[2]) / 2.0 + minC[2]) * latConst;
  }
}
/*
void writeXyz(std::string filePath, std::vector<avi::offsetCoords> &positions) {
  std::ofstream outfile{filePath};
  outfile << positions.size();
  outfile << "\nItems: xi yi zi offset x y z index\n";
  for (auto& pos : positions) {
    auto &c = std::get<0>(pos);
    c[0] = std::fmod(c[0], 100.0);
    c[1] = std::fmod(c[1], 100.0);
    c[2] = std::fmod(c[2], 100.0);
    outfile << " " << c[0] << " " << c[1] << " " << c[2];
    outfile << " " << std::get<1>(pos) << " ";
    auto &c2 = std::get<2>(pos);
    outfile << " " << c2[0] << " " << c2[1] << " " << c2[2];
    outfile << " " << std::get<3>(pos) << "\n";
  }
  outfile.close();
}
*/

avi::DefectRes avi::atoms2defects(
    std::tuple<avi::xyzFileStatus, std::vector<avi::offsetCoords>,
               std::vector<std::vector<double>>>
        stAtoms,
    avi::InputInfo &info, avi::ExtraInfo &extraInfo,
    const avi::Config &config, avi::FaultStreamRes *fault,
    avi::RowAssignRes *rows) {
  using avi::Coords;
  using std::get;
  using std::tuple;
  using std::vector;
  bool isExtraCol =
      (!(std::get<2>(stAtoms)).empty() && !std::get<2>(stAtoms)[0].empty());
  bool isIncludeId = isExtraCol || info.extraColumnStart == -2;
  if (info.structure == "hcp") {
    avi::Logger::inst().log_warning(
        "HCP perfect lattice scanning (atoms2defects) is not fully "
        "implemented. Use displaced atoms input mode or check results "
        "carefully.");
  }
  auto &atoms = std::get<1>(stAtoms);
  // Structure flags for lattice iteration
  bool isBcc = (info.structure == "bcc");
  bool isFcc = (info.structure == "fcc");
  bool isHcp = (info.structure == "hcp");
  const bool fullPeriodicHcp = isHcp && !config.isIgnoreBoundaryDefects &&
      info.ncellX > 0 && info.ncellY > 0 && info.ncellZ > 0;
  /*
  writeXyz("./atomWithOffsets.xyz", atoms);
  if (info.ncellX > 0 || info.ncellY > 0 || info.ncellZ > 0) { // wrapping
  around boundary for (auto& pos : atoms) { auto &c = std::get<0>(pos); if
  (info.ncellX > 0) c[0] = std::fmod(c[0], info.ncellX); if (info.ncellY > 0)
  c[1] = std::fmod(c[1], info.ncellY); if (info.ncellZ > 0) c[2] =
  std::fmod(c[2], info.ncellZ);
    }
  }
  writeXyz("./atomWithOffsets_wrapped.xyz", atoms);
  */
  // HCP row-consistent assignment: one in-memory step on the nearest-site
  // anchors and offsets, before the sort and the Wigner-Seitz walk.
  if (rows != nullptr && config.rowAssignMode != 0 && isHcp) {
    if (fullPeriodicHcp) {
      avi::rowAssignment(atoms, info, config, *rows);
    } else {
      rows->enabled = true;
      rows->status = "skipped:not_full_periodic_hcp";
    }
  }
  std::sort(begin(atoms), end(atoms));
  // Group the final assigned anchors, retaining exactly the singly occupied
  // sites, including atoms at zero displacement. Anchors use HCP cell units.
  // Parent-only HCP measurements use the coordinates already retained above.
  // Avoid building the separate six-double single-site array in that mode.
  const bool parentsOnly = captureHcpAtoms == 3 && (avi::hcpFieldSettings().mode & 16);
  if (isHcp && captureHcpAtoms && hcpCaptureReady && !parentsOnly) {
    hcpOccupiedSites.clear();
    hcpOccupiedSites.reserve(atoms.size() * 6);
    const double scale[3] = {info.latticeConst, info.latticeConst * std::sqrt(3.0),
                             info.latticeConstC};
    for (size_t i = 0; i < atoms.size();) {
      size_t j = i + 1;
      while (j < atoms.size() && cmpApprox(std::get<0>(atoms[i]), std::get<0>(atoms[j])) == 0) ++j;
      if (j == i + 1) {
        for (int d = 0; d < 3; ++d) hcpOccupiedSites.push_back(std::get<0>(atoms[i])[d] * scale[d]);
        for (double x : std::get<2>(atoms[i])) hcpOccupiedSites.push_back(x);
      }
      i = j;
    }
  }
  // std::cout << "\natoms: " << std::get<0>(atoms[0])[0] << " | " <<
  // std::get<0>(atoms[atoms.size() - 1])[0] << '\n';
  const auto minmax = std::minmax_element(
      begin(atoms), end(atoms), [](const auto &ao, const auto &bo) {
        const auto &a = std::get<0>(ao);
        const auto &b = std::get<0>(bo);
        return (a[0] + a[1] + a[2]) < (b[0] + b[1] + b[2]);
      });
  auto firstRow = std::get<0>(*(minmax.first));
  auto lastRow = std::get<0>(*(minmax.second));
  
  if (isHcp) {
    for (const auto &a : atoms) {
      const auto &c = std::get<0>(a);
      for (int i = 0; i < 3; i++) {
        firstRow[i] = std::min(firstRow[i], c[i]);
        lastRow[i] = std::max(lastRow[i], c[i]);
      }
    }
  }

  auto maxes = lastRow;
  auto maxesInitial = (isBcc) ? avi::getInitialMax(firstRow, maxes)
                              : avi::getInitialMaxFcc(firstRow, maxes);
  
  auto maxesFinal = (isBcc || isHcp) ? maxes : maxesInitial;
  
  if (isHcp) {
    // For HCP, we want to include all sites in the spanned cells.
    // The sites can be at integer or half-integer offsets.
    // Using floor(diff - eps) + 0.5 ensures we cover exactly N cells
    // and include their 0.5-offset sites, while being robust to noise.
    constexpr double eps = 1e-3;
    for (int i = 0; i < 3; i++) {
      maxes[i] = firstRow[i] + std::floor(lastRow[i] - firstRow[i] - eps) + 0.5;
    }
    maxesFinal = maxes;
  }

  if (fullPeriodicHcp) {
    // Count the complete known periodic lattice, including empty boundary
    // rows. Observed atom extrema cannot define the reference-site inventory.
    // In particular, HCP's largest y basis offset is 2/3, not 1/2.
    const int cells[3] = {info.ncellX, info.ncellY, info.ncellZ};
    const double origin[3] = {info.originX, info.originY, info.originZ};
    const double offsets[3] = {.5, 2./3., .5};
    for (int dim=0; dim<3; ++dim) {
      firstRow[dim] = std::floor(origin[dim]*10000.)/10000.;
      maxes[dim] = firstRow[dim]+cells[dim]-1+offsets[dim];
    }
    lastRow = maxes;
    maxesFinal = maxes;
  }
  
  avi::NextExpected nextExpected{firstRow, maxes, (isHcp ? maxes : maxesInitial), maxesFinal};

  if (isHcp) {
    auto roundTo = 10000.0;
    avi::Coords hcpOrigin{{
        std::floor(info.originX * roundTo) / roundTo,
        std::floor(info.originY * roundTo) / roundTo,
        std::floor(info.originZ * roundTo) / roundTo}};
    nextExpected.setHcpOrigin(hcpOrigin);
    nextExpected.incrementHcp();
  }

  setCenter(extraInfo, firstRow, lastRow, info.latticeConst);
  std::tuple<double, Coords, Coords, size_t> pre;
  bool isPre = false;
  const auto latConst = info.latticeConst;
  const auto thresh = getThresh(
      info, config.thresholdFactor); // for rough interstitial threshold
  vector<tuple<double, Coords, Coords, size_t>>
      interThresh; // interstitials based on rough thresh
  // FCC fault-patch stream (optional): sub-threshold displaced atoms
  const bool faultOn = fault != nullptr && config.faultPatchStream && isFcc;
  const auto faultThresh = faultOn ? getThresh(info, config.faultThresholdFactor) : 0.0;
  vector<tuple<double, Coords, Coords, size_t>> faultCand;
  vector<avi::FaultNode> faultNodes;
  // unit modes 1/2: displacement of every singly occupied site
  avi::FaultSiteMap faultSites;
  const bool faultSiteMapOn = faultOn && config.faultUnitMode != 0;
  const Coords faultBox{{info.boxSizeX, info.boxSizeY, info.boxSizeZ}};
  if (faultSiteMapOn)
    faultSites.init({{info.ncellX, info.ncellY, info.ncellZ}},
                    Coords{{std::floor(info.originX * 10000.0) / 10000.0,
                            std::floor(info.originY * 10000.0) / 10000.0,
                            std::floor(info.originZ * 10000.0) / 10000.0}},
                    info.latticeConst);
  vector<tuple<Coords, Coords, bool, size_t>> interstitials;
  vector<tuple<Coords, bool>> vacancies;
  std::vector<int> vacSias;
  std::vector<std::vector<double>> ids;
  vector<tuple<Coords, Coords, bool, size_t>> freeInterstitials;
  const auto boundaryThresh = (config.isIgnoreBoundaryDefects) ? 0.501 : 0.00;
  auto boundaryDist = [](Coords ar, Coords mn, Coords mx) {
    auto res = 1.0;
    for (size_t i = 0; i < ar.size(); i++) {
      auto dist1 = ar[i] - mn[i];
      auto dist2 = mx[i] - ar[i];
      auto m = std::min(dist1, dist2);
      if (m < res)
        res = m;
    }
    return res;
  };
  auto boundaryPred = [fullPeriodicHcp](Coords ar, Coords min, Coords max, double thresh) {
    // Periodic HCP sites have already been wrapped to integer sixths. The
    // serialized 2/3-basis coordinate can round above the continuous maximum.
    if (fullPeriodicHcp) return false;
    for (size_t i = 0; i < ar.size(); i++) {
      if (ar[i] - thresh < min[i] || ar[i] + thresh > max[i]) {
        return true;
      }
    }
    return false;
  };
  const auto &extraFactor = config.extraDefectsSafetyFactor;
  std::string errMsg = "";
  if (!(Logger::inst().mode() & LogMode::info))
    errMsg =
        "from \"" + info.xyzFilePath + "\", \"" + extraInfo.infile + "\": ";

  /**
   * Wigner-Seitz (WS) Cell Analysis Loop
   * ------------------------------------
   * This algorithm iterates through the actual atom coordinates (sorted) and compares
   * them against an ideal, unperturbed reference lattice (`nextExpected`).
   * 
   * It determines defect structures based on cell occupancy:
   *  - 1 atom per site (cmpRes == 0): Normal bulk atom.
   *  - 0 atoms per site (cmpRes > 0): Vacancy (the ideal site was skipped).
   *  - 2+ atoms per site (cmpRes < 0): Interstitial grouping (e.g., split-interstitials).
   * 
   * A state variable `pre` tracks the immediately preceding "clean" atom to allow
   * for the detection of split-interstitial pairs (triads of 1 dummy vacancy + 2 SIAs)
   * when consecutive atoms map to the exact same ideal lattice anchor.
   */
  for (const auto &row : atoms) {
    Coords ar = get<0>(row);
    double curOffset = get<1>(row);
    Coords c = std::get<2>(row);
    size_t id = std::get<3>(row);
    // auto tcur = nextExpected.cur();
    const auto cmpRes = cmpApprox(ar, nextExpected.cur());
    // Further occupants of the final site are still interstitials after
    // advancing the reference iterator to its end sentinel.
    if (nextExpected.allMax() && !(fullPeriodicHcp && cmpRes < 0))
      break;
    // threshold
    // std::cout << ar[0] << ", " << config.isAddThresholdDefects << '\n';
    if (config.isAddThresholdDefects && curOffset > thresh) {
      interThresh.emplace_back(curOffset, ar, c, get<3>(row));
    } else if (faultOn && curOffset > faultThresh && curOffset <= thresh) {
      faultCand.emplace_back(curOffset, ar, c, get<3>(row));
    }
    if (faultSiteMapOn) {
      Coords dsp{{c[0] - ar[0] * latConst, c[1] - ar[1] * latConst, c[2] - ar[2] * latConst}};
      for (int t = 0; t < 3; t++)
        if (faultBox[t] > 0) dsp[t] -= faultBox[t] * std::round(dsp[t] / faultBox[t]);
      faultSites.add(ar, dsp);
    }
    // clean
    using vecB = std::vector<std::tuple<Coords, double, Coords>>;
    
    if (cmpRes == 0) {
      // 1. PERFECT MATCH: The atom maps exactly to the expected, unoccupied lattice site.
      // We assume it's a normal bulk atom. We save its state in `pre` just in case the
      // *very next* atom attempts to claim this exact same lattice site (a split-interstitial).
      if (isBcc)
        nextExpected.increment();
      else if (isHcp)
        nextExpected.incrementHcp();
      else
        nextExpected.incrementFcc();
      pre = std::make_tuple(curOffset, ar, c, id);
      isPre = true;
    } else if (cmpRes > 0) {
      // 2. GAP DETECTED (Vacancies): The atom maps to a lattice site *after* the expected one.
      // This means the intervening ideal lattice sites were completely empty.
      // We iterate through those skipped sites and record them as structural vacancies.
      vecB res;
      while (cmpApprox(ar, nextExpected.cur()) > 0 &&
             cmpApprox(nextExpected.cur(), lastRow) <= 0 &&
             !nextExpected.allMax()) {
        if (!boundaryPred(nextExpected.cur(), nextExpected.minCur(),
                          nextExpected.maxCur(), boundaryThresh)) {
          vacSias.emplace_back(interstitials.size());
          vacancies.emplace_back(nextExpected.cur(), true);
          // avi::Logger::inst().log_debug("vac: " + strAr(nextExpected.cur()) +
          // " coord: " + strAr(ar));
          if (config.safeRunChecks &&
              vacancies.size() * extraFactor > atoms.size()) {
            Logger::inst().log_error(
                errMsg +
                "not processing since too many vacancies, this might be due to "
                "wrong inputs like latticeConst, boxDim or corrupt xyz file. "
                "(v): " +
                std::to_string(vacancies.size()));
            return std::make_tuple(std::get<0>(stAtoms),
                                   ErrorStatus::vacOverflow, DefectVecT{},
                                   vector<int>{}, ids);
          }
        }
        if (isBcc)
          nextExpected.increment();
        else if (isHcp)
          nextExpected.incrementHcp();
        else
          nextExpected.incrementFcc();
      }
      
      // Advance past the newly occupied site for the next iteration
      if (isBcc)
        nextExpected.increment();
      else if (isHcp)
        nextExpected.incrementHcp();
      else
        nextExpected.incrementFcc();
        
      // Crucial State Tracking Update: Even though there was a vacancy gap before this atom,
      // this atom is now legitimately occupying the current site. We must record it as `pre`
      // so it can pair with a subsequent atom to form a split-interstitial if necessary.
      pre = std::make_tuple(curOffset, ar, c, id);
      isPre = true;
    } else {
      // 3. COLLISION (Interstitials): cmpRes < 0 means the current atom is mapped
      // to a lattice site that has *already been evaluated*. This implies multiple
      // atoms are crowding a single Wigner-Seitz cell.
      vecB res;
      
      // CASE A: Standard Split-Interstitial (Triad Formation)
      // If the *immediately preceding* atom was at this exact same site, we group
      // them into a triad: 1 dummy vacancy + 2 interstitial atoms.
      if (isPre && std::get<1>(pre) == ar) {
        // The atom furthest from the ideal site is marked as the "true" surviving SIA.
        auto isPreReal = std::get<0>(pre) > curOffset;
        vacancies.emplace_back(ar, false); // Add a dummy vacancy (marked false)
        // Add the previous atom as an SIA
        interstitials.emplace_back(std::get<1>(pre), std::get<2>(pre),
                                   isPreReal, std::get<3>(pre));
        // Add the current atom as an SIA
        interstitials.emplace_back(
            ar, c, !isPreReal,
            id); 
        // Bind them together in the vacancy grouping index
        vacSias.push_back(interstitials.size());
      } else {
        // We aren't making a new triad. Check fallback conditions.
        if (!boundaryPred(ar, nextExpected.minCur(), nextExpected.maxCur(),
                          boundaryThresh)) {
                          
          // CASE B: Appending to an existing cluster
          // If we already established a vacancy group at this exact anchor, and a 
          // 3rd (or 4th) atom arrives at the same site, just append it to the group.
          if (vacSias.size() > 0 && cmpApprox(std::get<1>(pre), ar) == 0) {
            interstitials.emplace_back(ar, c, true, id);
            vacSias[vacSias.size() - 1] = interstitials.size();
          } else {
            // CASE C: Free Interstitial
            // The continuity was broken (e.g., this atom maps to a site evaluated long ago).
            // It has no dummy vacancy to pair with, so it is recorded as a standalone SIA.
            if ((curOffset < thresh) &&
                boundaryPred(ar, nextExpected.minCur(), nextExpected.maxCur(),
                             thresh)) {
              Logger::inst().log_info(errMsg +
                                      " boundary SIA with lesser offset");
            } else {
                freeInterstitials.emplace_back(ar, c, true, id);
              }
            // std::cout << "\n interstitial wo pre: " << c[0] << c[1] << c[2]
            // << std::endl;
          }
        }
      }
      
      // End of collision branch: Consume the `pre` state.
      // This prevents subsequent atoms from accidentally forming new triads 
      // with a `pre` atom that has already been converted into an interstitial.
      if (config.safeRunChecks &&
          interstitials.size() * extraFactor > atoms.size()) {
        Logger::inst().log_error(
            errMsg +
            "not processing since too many interstitials, this might be due to "
            "wrong inputs like latticeConst, boxDim or corrupt xyz file. "
            "(i): " +
            std::to_string(interstitials.size()));
        return std::make_tuple(std::get<0>(stAtoms), ErrorStatus::siaOverflow,
                               DefectVecT{}, vector<int>{}, ids);
      }
      isPre = false;
    }
  }
  if (fullPeriodicHcp) {
    // An empty final site (or row) has no later atom to trigger the ordinary
    // vacancy-gap branch. Drain the remaining reference sites explicitly.
    while (!nextExpected.allMax()) {
      vacSias.emplace_back(interstitials.size());
      vacancies.emplace_back(nextExpected.cur(), true);
      nextExpected.incrementHcp();
    }
  }
  if (config.safeRunChecks) {
    if (interstitials.size() * extraFactor > atoms.size() ||
        vacancies.size() * extraFactor > atoms.size()) {
      Logger::inst().log_error(
          errMsg +
          "not processing since too many interstitials and vacancies, this may "
          "be due to wrong inputs like latticeConst, boxDim or corrupt xyz "
          "file. (i, v): " +
          std::to_string(interstitials.size()) + ", " +
          std::to_string(vacancies.size()));
      return std::make_tuple(std::get<0>(stAtoms), ErrorStatus::defectOverflow,
                             DefectVecT{}, vector<int>{}, ids);
    }
    if (interThresh.size() > extraFactor * interstitials.size()) {
      Logger::inst().log_error(
          errMsg +
          "not processing since number of threshold based displaced atoms are "
          "excessive, this may be due to "
          "inputs like latticeConst, boxDim or corrupt xyz file.  (i, v, "
          "interThresh): " +
          std::to_string(interstitials.size()) + ", " +
          std::to_string(vacancies.size()) + ", " +
          std::to_string(interThresh.size()));
      return std::make_tuple(std::get<0>(stAtoms), ErrorStatus::threshOverflow,
                             DefectVecT{}, vector<int>{}, ids);
    }
    if (interstitials.size() != vacancies.size()) {
      if ((int(interstitials.size()) / int(vacancies.size())) > extraFactor) {

        avi::Logger::inst().log_warning(
            errMsg +
            "sia and vacancy counts are different (i, v, "
            "interTresh): " +
            std::to_string(interstitials.size()) + ", " +
            std::to_string(vacancies.size()) + ", " +
            std::to_string(interThresh.size()));
      } else {
        avi::Logger::inst().log_debug(
            "sia and vacancy counts are different (i, v, "
            "interThresh): " +
            std::to_string(interstitials.size()) + ", " +
            std::to_string(vacancies.size()) + ", " +
            std::to_string(interThresh.size()));
      }
      if (interstitials.size() * (extraFactor / 10) < vacancies.size() ||
          vacancies.size() * (extraFactor / 10) < interstitials.size()) {

        avi::Logger::inst().log_error(errMsg +
                                      "not processing since the difference in "
                                      "sia and vacancy is too big (i, v, "
                                      "interThresh): " +
                                      std::to_string(interstitials.size()) +
                                      ", " + std::to_string(vacancies.size()) +
                                      ", " +
                                      std::to_string(interThresh.size()));
        return std::make_tuple(std::get<0>(stAtoms),
                               ErrorStatus::siaVacDiffOverflow, DefectVecT{},
                               vector<int>{}, ids);
      }
    }
  }
  // std::cout<<"\ninterstitials: " << interstitials.size() << '\n';
  // std::cout<<"\nvacancies: " << vacancies.size() << '\n';
  // std::cout<<"\ninterThresh: " << interThresh.size() << '\n';
  avi::DefectVecT defects;
  defects.reserve(2 * vacancies.size());
  auto vacCleanSave = vacancies;
  const Coords anchorPeriods{{latConst,
      isHcp ? latConst * std::sqrt(3.0) : latConst,
      isHcp ? info.latticeConstC : latConst}};
  auto anchor2coord = [&anchorPeriods](Coords c) {
    for (size_t d = 0; d < 3; ++d) c[d] *= anchorPeriods[d];
    return c;
  };
  auto count = 1;
  for (auto &it : vacancies) std::get<0>(it) = anchor2coord(std::get<0>(it));
  /*
  std::cout <<"\nis: \n";
  for(auto &it: interstitials) {
    std::cout<<get<1>(it)[0] << ", " << get<1>(it)[1] << '\n';
  }
  std::cout <<"\nvs: \n";
  for(auto &it: vacancies) {
    std::cout<<get<0>(it)[0] << ", " << get<0>(it)[1] << '\n';
  }
  std::cout <<"\nvacSias: \n";
  for(auto &it: vacSias) {
    std::cout<<it <<'\n';
  }
  */
  for (auto it : freeInterstitials) {
    interstitials.push_back(it);
  }
  avi::Coords box{{info.boxSizeX, info.boxSizeY, info.boxSizeZ}};
  clean(interstitials, vacancies, info.latticeConst, box); // clean again
  std::vector<int> vacSiasNu;
  // NOTE: vacSiasNu stores cumulative END indices in `defects` for each
  // lattice-site group (vacancy + associated interstitial(s)).
  // It is NOT a per-defect membership list.
  // Example: if a group spans defect indices [611, 614), the stored marker is
  // 614. Downstream `co_defects` users reconstruct segments using consecutive
  // boundaries: [pre, cur).
  for (auto i = 0; i < vacancies.size(); i++) {
    auto &it = vacancies[i];
    defects.emplace_back(std::move(std::get<0>(it)), false, count++,
                         std::get<1>(it));
    // std::cout << "I is " << i << ": ";
    for (auto j = (i > 0) ? vacSias[i - 1] : 0; j < vacSias[i]; j++) {
      // std::cout << j << ", ";
      auto &jt = interstitials[j];
      defects.emplace_back(std::move(get<1>(jt)), true, count++, get<2>(jt));
      if (isIncludeId)
        ids.push_back(std::vector<double>{double(get<3>(jt))});
      if (isExtraCol) {
        auto &dst = ids[ids.size() - 1];
        auto &src = std::get<2>(stAtoms)[get<3>(jt)];
        dst.insert(dst.end(), src.begin(), src.end());
      }
    }
    // std::cout << '\n';
    // Push end-boundary for the current vacancy-led group.
    vacSiasNu.push_back(defects.size());
  }
  /*
  std::cout <<"\ndefects: \n";
  for(auto &it: defects) {
    std::cout<<get<0>(it)[0] << ", " << get<0>(it)[1] << '\n';
  }
  */
  int extraDefects = 0;
  int maxExtraDefects = interstitials.size() * 2;
  if (maxExtraDefects > interThresh.size())
    maxExtraDefects = interThresh.size();
  std::nth_element(begin(interThresh), begin(interThresh) + maxExtraDefects,
                   end(interThresh), [](const auto &a, const auto &b) {
                     return std::get<0>(a) > std::get<0>(b);
                   });
  auto existFreeInterstitialCoord =
      [](const Coords &c,
         const vector<tuple<Coords, Coords, bool, size_t>> &freeIs) {
        return std::any_of(begin(freeIs), end(freeIs),
                           [&c](const auto &fi) {
                             return cmpApprox(get<1>(fi), c) == 0;
                           });
      };
  int skippedInterThreshBecauseFreeSia = 0;
  for (const auto &it : interThresh) {
    // Threshold pair insertion should not duplicate a coordinate that is
    // already tracked as free SIA. Otherwise the same physical point appears
    // twice with conflicting surviving flags.
    if (existFreeInterstitialCoord(get<2>(it), freeInterstitials)) {
      skippedInterThreshBecauseFreeSia++;
      continue;
    }
    if (!existAnchorInter(std::get<1>(it), vacCleanSave)) {
      extraDefects++;
      if (config.safeRunChecks && extraDefects > maxExtraDefects)
        continue;
      if (faultOn)
        faultNodes.push_back(avi::FaultNode{anchor2coord(get<1>(it)), get<2>(it),
                                            get<0>(it), 1});
      defects.emplace_back(anchor2coord(std::move(get<1>(it))), false, count++,
                           false);
      defects.emplace_back(std::move(get<2>(it)), true, count++, false);
      if (isIncludeId)
        ids.push_back(std::vector<double>{double(get<3>(it))});
      if (isExtraCol) {
        auto &dst = ids[ids.size() - 1];
        auto &src = std::get<2>(stAtoms)[get<3>(it)];
        dst.insert(dst.end(), src.begin(), src.end());
      }
      vacSiasNu.emplace_back(defects.size());
    }
  }
  if (faultOn) {
    // Same filters as the threshold pairs above; these atoms are reported only
    // inside accepted fault patches and are never added to the defects.
    for (const auto &it : faultCand) {
      if (existFreeInterstitialCoord(get<2>(it), freeInterstitials)) continue;
      if (existAnchorInter(std::get<1>(it), vacCleanSave)) continue;
      faultNodes.push_back(avi::FaultNode{anchor2coord(get<1>(it)), get<2>(it),
                                          get<0>(it), 2});
      fault->nCandidates++;
    }
    fault->enabled = true;
    fault->tLow = faultThresh;
    fault->tHigh = thresh;
    fault->tolMag = config.faultTolMag;
    fault->tolDeg = config.faultTolDeg;
    fault->minUnits = config.faultMinUnits;
    const Coords originCart{{info.originX * latConst, info.originY * latConst,
                             info.originZ * latConst}};
    avi::faultPatchStream(faultNodes, box, latConst, originCart, *fault,
                          config.faultUnitMode, config.faultRequireOpposite,
                          faultSiteMapOn ? &faultSites : nullptr);
    if (config.faultUnitMode == 1 && !fault->jumps.empty()) {
      std::vector<Coords> positions;
      positions.reserve(atoms.size());
      for (const auto &atom : atoms) positions.push_back(std::get<2>(atom));
      avi::measureStackingRegistry(positions, box, latConst, *fault);
    }
  }
  // The Frank measurement takes ownership of the frame after the stacking measurement.
  avi::frankKeepAtoms(atoms, info, isFcc);
  atoms.clear();
  if (skippedInterThreshBecauseFreeSia > 0) {
    Logger::inst().log_warning(
        "Skipped " + std::to_string(skippedInterThreshBecauseFreeSia) +
        " threshold interstitial(s) due to coordinate overlap with free SIAs.");
  }
  for (const auto &jt : freeInterstitials) {
    defects.emplace_back(std::move(get<1>(jt)), true, count++, get<2>(jt));
    if (isIncludeId)
      ids.push_back(std::vector<double>{double(get<3>(jt))});
    if (isExtraCol) {
      auto &dst = ids[ids.size() - 1];
      auto &src = std::get<2>(stAtoms)[get<3>(jt)];
      dst.insert(dst.end(), src.begin(), src.end());
    }
  }
  if (config.safeRunChecks && extraDefects > interstitials.size()) {

    if (extraDefects > maxExtraDefects) {
      Logger::inst().log_warning(
          errMsg +
          "Some threshold based defects ignored. Too many threshold based "
          "defects. (i, v, extraI): " +
          std::to_string(interstitials.size()) + ", " +
          std::to_string(vacancies.size()) + ", " +
          std::to_string(extraDefects));
    } else {
      Logger::inst().log_debug(
          "Too many threshold based defects. (i, v, extraI): " +
          std::to_string(interstitials.size()) + ", " +
          std::to_string(vacancies.size()) + ", " +
          std::to_string(extraDefects));
    }
  }
  // Returned `vacSiasNu` is serialized as `co_defects` in JSON.
  return std::make_tuple(std::get<0>(stAtoms), ErrorStatus::noError,
                         std::move(defects), std::move(vacSiasNu),
                         std::move(ids));
}

struct PointCloudAdaptor4Clean {

  const avi::DefectVecT &points;
  avi::Coords boxSize;

  explicit PointCloudAdaptor4Clean(const avi::DefectVecT &points,
                                   avi::Coords boxSize)
      : points{points}, boxSize{boxSize} {}

  // Must return the number of data points
  inline size_t kdtree_get_point_count() const { return points.size(); }

  // Returns the distance between the point at index 'idx_p' and the query point
  // 'query'
  inline double kdtree_distance(const double *p1, const size_t idx_p)
      const { //, const size_t /*idx_q*/, size_t /*size*/) const {
    using avi::DefectTWrap::coords;
    const auto &p0 = coords(points[idx_p]);
    const double dx = p0[0] - p1[0];
    const double dy = p0[1] - p1[1];
    const double dz = p0[2] - p1[2];

    const double dx_periodic = fmin(fabs(dx), fabs(dx - boxSize[0]));
    const double dy_periodic = fmin(fabs(dy), fabs(dy - boxSize[1]));
    const double dz_periodic = fmin(fabs(dz), fabs(dz - boxSize[2]));

    return (dx_periodic * dx_periodic + dy_periodic * dy_periodic +
            dz_periodic * dz_periodic);
  }

  // Returns the dim'th component of the idx'th point in the class
  inline double kdtree_get_pt(const size_t idx, int dim) const {
    return avi::DefectTWrap::coords(points[idx])[dim];
  }

  // Optional bounding-box computation: return false to default to a standard
  // bbox computation loop
  template <class BBOX> bool kdtree_get_bbox(BBOX & /*bb*/) const {
    return false;
  }
};

auto cleanDisplaced(avi::DefectVecT &defects, double thresh_, avi::Coords box) {
  using avi::DefectTWrap::coords;
  using avi::DefectTWrap::isInterstitial;
  using avi::DefectTWrap::isSurviving;
  auto thresh = thresh_ * thresh_; // * sqrt(3) / 2;

  typedef nanoflann::KDTreeSingleIndexAdaptor<
      L2_Simple_Adaptor<double, PointCloudAdaptor4Clean>,
      PointCloudAdaptor4Clean, 3>
      KDTree;
  PointCloudAdaptor4Clean pointCloud(defects, box);
  KDTree kdTree(3, pointCloud);
  kdTree.buildIndex();
  std::vector<nanoflann::ResultItem<uint32_t, double>> matches;
  matches.reserve(6);
  nanoflann::SearchParameters params;
  params.sorted = true;
  std::for_each(IFPRLLEXEC begin(defects), end(defects),
                [&defects, &kdTree, thresh, &matches, &params](auto &defect) {
                  matches.clear();
                  if (!isInterstitial(defect) || !isSurviving(defect))
                    return;
                  const auto &p = coords(defect);
                  const size_t nMatches =
                      kdTree.radiusSearch(&p[0], thresh, matches, params);
                  for (size_t i = 0; i < nMatches; i++) {
                    auto j = matches[i].first;
                    if (isInterstitial(defects[j]) || !isSurviving(defects[j]))
                      continue;
                    isSurviving(defect, false);
                    isSurviving(defects[j], false);
                  }
                });
}

struct PointCloudAdaptor {

  const std::vector<avi::Coords> &points;
  avi::Coords boxSize;

  explicit PointCloudAdaptor(const std::vector<avi::Coords> &points,
                             avi::Coords boxSize)
      : points{points}, boxSize{boxSize} {}

  // Must return the number of data points
  inline size_t kdtree_get_point_count() const { return points.size(); }

  // Returns the distance between the point at index 'idx_p' and the query point
  // 'query'
  inline double kdtree_distance(const double *p1, const size_t idx_p)
      const { //, const size_t /*idx_q*/, size_t /*size*/) const {
    const std::array<double, 3> &p2 = points[idx_p];
    const double dx = p2[0] - p1[0];
    const double dy = p2[1] - p1[1];
    const double dz = p2[2] - p1[2];
    return (dx * dx + dy * dy + dz * dz);

    /*
        const double dx_periodic = fmin(fabs(dx), fabs(dx - boxSize[0]));
        const double dy_periodic = fmin(fabs(dy), fabs(dy - boxSize[1]));
        const double dz_periodic = fmin(fabs(dz), fabs(dz - boxSize[2]));

        if (dx_periodic < fabs(dx)) {
          int x = 0;
        }

        return (dx_periodic * dx_periodic + dy_periodic * dy_periodic +
       dz_periodic * dz_periodic);
        */
  }

  // Returns the dim'th component of the idx'th point in the class
  inline double kdtree_get_pt(const size_t idx, int dim) const {
    return points[idx][dim];
  }

  // Optional bounding-box computation: return false to default to a standard
  // bbox computation loop
  template <class BBOX> bool kdtree_get_bbox(BBOX & /*bb*/) const {
    return false;
  }
};

avi::DefectRes
avi::displacedAtoms2defects(std::tuple<avi::xyzFileStatus, avi::dispCoords,
                                       std::vector<std::vector<double>>>
                                statoms,
                            const avi::InputInfo &info, avi::Coords box,
                            const avi::Config &config) {
  using avi::Coords;
  using std::get;
  using std::tuple;
  using std::vector;
  bool isExtraCol =
      (!(std::get<2>(statoms)).empty() && !std::get<2>(statoms)[0].empty());
  bool isIncludeId = isExtraCol; // || info.extraColumnStart == -2;
  avi::DefectVecT defects;
  auto &atoms = std::get<1>(statoms);
  const auto &latticeConst = info.latticeConst;
  constexpr auto epsilon = 1e-4;
  double nn_val = (std::sqrt(3) * latticeConst) / 2;
  if (info.structure == "fcc")
    nn_val = (std::sqrt(2) * latticeConst) / 2;
  else if (info.structure == "hcp")
    nn_val = latticeConst;
  const auto nn = nn_val + epsilon;
  const auto threshDist = config.thresholdFactor * latticeConst + 1e-4;
  const auto threshDistSqr = threshDist * threshDist;
  // TODO: add threshold based defects
  const auto recombDist =
      latticeConst * 1.2; // latticeConst; //0.345 * latticeConst + 1e-4;
  const auto recombDistSqr = recombDist * recombDist;
  std::vector<int> freeIs;
  // TODO: !add threshold based defects (configurable as before)
  // TODO: !fix more than 2 in *2
  // TODO: use kd-tree
  // TODO: improve checks for hcp etc. structures and change latticize etc.
  // accordingly
  // TODO: !make the following code configurable for now
  /*
  const auto sortHelper = [](const std::array<double, 3> &c1, const
  std::array<double, 3> &c2) { return cmpApprox(c1, c2) < 0;
  };
  sort( atoms.vacs.begin(), atoms.vacs.end(), sortHelper);
  const auto areEq = [](const std::array<double, 3> &c1, const
  std::array<double, 3> &c2) { return cmpApprox(c1, c2) == 0;
  };
  atoms.vacs.erase(unique(atoms.vacs.begin(), atoms.vacs.end(), areEq),
  atoms.vacs.end());
  */
  const auto &siaIn = atoms.sias;
  const auto &vacIn = atoms.vacs;
  const auto &threshBig = recombDistSqr;
  const auto &threshSmall = threshDistSqr * 0.8;

  std::vector<double> distVac2(siaIn.size());
  std::vector<int> vacOcc_(siaIn.size());

  typedef nanoflann::KDTreeSingleIndexAdaptor<
      L2_Simple_Adaptor<double, PointCloudAdaptor>, PointCloudAdaptor, 3>
      KDTree;
  PointCloudAdaptor pointCloud(vacIn, box);
  KDTree kdTree(3, pointCloud);
  kdTree.buildIndex();
  const size_t numNeighbors = 1;
  std::vector<u_int32_t> neighborIndices(numNeighbors);
  std::vector<double> neighborDistances(numNeighbors);

  std::for_each(IFPRLLEXEC begin(siaIn), end(siaIn),
                [&kdTree, &neighborDistances, &neighborIndices, numNeighbors,
                 &distVac2, &vacOcc_](const auto &sia) {
                  kdTree.knnSearch(&sia.first[0], numNeighbors,
                                   &neighborIndices[0], &neighborDistances[0]);
                  distVac2[sia.second] = neighborDistances[0];
                  vacOcc_[sia.second] = neighborIndices[0];
                });
  /*
  for (const auto& sia : siaIn) {
      double minDistance = std::numeric_limits<double>::max();
      int minIndex = -1;
      for (int i = 0; i < vacIn.size(); ++i) {
          double distance = avi::calcDistSqr(sia.first, vacIn[i], box);
          if (distance < minDistance) {
              minDistance = distance;
              minIndex = i;
          }
      }
      distVac2.push_back(minDistance);
      vacOcc_.push_back(minIndex);
  }
  */
  // Calculate vacOcc, freeSias, vacOccUnique
  std::vector<int> vacOcc;
  vacOcc.reserve(vacOcc_.size());
  std::vector<int> freeSias;
  // std::vector<int> vacOccUnique;
  std::unordered_map<int, int> vacOccUniqueMap;
  std::vector<int> siaThresh;
  // std::vector<std::tuple<avi::Coords, avi::Coords, double>> siaThreshFull;
  for (int i = 0; i < distVac2.size(); ++i) {
    if (distVac2[i] < threshBig) {
      vacOcc.push_back(vacOcc_[i]);
      vacOccUniqueMap[vacOcc_[i]]++;
      // vacOccUniqueSet.insert(vacOcc_[i]);
      if (config.isAddThresholdDefects && distVac2[i] > threshDistSqr) {
        auto dst = distVac2[i];
        // auto thrsh = threshDistSqr;
        auto s = siaIn[i];
        auto v = vacIn[vacOcc_[i]];
        siaThresh.push_back(i);
        // siaThreshFull.emplace_back(s.first, v, dst);
      }
    } else {
      freeSias.push_back(i);
    }
  }

  std::vector<int> vac;
  std::vector<int> vacRecomb;
  std::vector<int> indexOfVacRecomb;
  std::vector<double> vacRecombInverted;

  for (int i = 0; i < vacIn.size(); ++i) {
    if (vacOccUniqueMap.find(i) == vacOccUniqueMap.end()) {
      vac.push_back(i);
    }
  }

  for (auto index : vacOccUniqueMap) {
    if (index.second > 1) {
      vacRecomb.push_back(index.first);
    }
  }

  // std::copy_if(vacOccUniqueMap.begin(), vacOccUniqueMap.end(),
  // std::back_inserter(vacRecomb),
  //[&](std::pair<int, int> indexCount) { return vacOccUniqueMap[index] > 1; });

  std::sort(IFPRLLEXEC begin(vacRecomb), end(vacRecomb));

  indexOfVacRecomb.reserve(vacRecomb.size());
  vacRecombInverted.reserve(vacRecomb.size());
  for (int i = 0; i < vacOcc_.size(); ++i) {
    if (std::find(vacRecomb.begin(), vacRecomb.end(), vacOcc_[i]) !=
        vacRecomb.end()) {
      indexOfVacRecomb.push_back(i);
      vacRecombInverted.push_back(vacOcc_[i]);
    }
  }

  std::vector<int> sortOrder(indexOfVacRecomb.size());
  std::iota(sortOrder.begin(), sortOrder.end(), 0);
  std::sort(IFPRLLEXEC sortOrder.begin(), sortOrder.end(), [&](int i1, int i2) {
    return vacRecombInverted[i1] < vacRecombInverted[i2];
  });

  std::vector<int> sia(indexOfVacRecomb.size());
  std::transform(IFPRLLEXEC sortOrder.begin(), sortOrder.end(), sia.begin(),
                 [&](int i) { return indexOfVacRecomb[i]; });

  std::vector<int> vacRecombNonUnique(vacRecombInverted.size());
  std::transform(sortOrder.begin(), sortOrder.end(), vacRecombNonUnique.begin(),
                 [&](int i) { return vacRecombInverted[i]; });

  std::vector<int> latticeSiteGroups;
  std::vector<std::vector<double>> ids;
  if (isIncludeId)
    ids.reserve(vacRecomb.size() * 2 + freeSias.size());
  latticeSiteGroups.reserve(vacRecomb.size());
  defects.reserve(vacRecomb.size() * 3 + freeSias.size() + vac.size());
  for (int i = 0, k = 0; i < vacRecomb.size(); i++) {
    const auto &vc = vacIn[vacRecomb[i]];
    auto maxDist = avi::calcDistSqr(vc, siaIn[sia[k]].first, box);
    auto maxIndex = k;
    auto minDist = maxDist;
    auto minIndex = k;
    for (int j = k + 1; vacRecombNonUnique[j] == vacRecombNonUnique[j - 1];
         j++) { // TODO: fix *2 for more than two cases
      auto dist2 = avi::calcDistSqr(vc, siaIn[sia[j]].first, box);
      // std::cout << dist2 << " | " << minDist << '\n';
      if (dist2 > maxDist) {
        maxDist = dist2;
        maxIndex = j;
      }
      if (dist2 < minDist) {
        minDist = dist2;
        minIndex = j;
      }
    }
    int j = k;
    // std::cout << minDist << ", " << threshSmall << '\n';
    if (minDist < threshSmall) {
      for (; j < vacRecombNonUnique.size() &&
             (j == k || vacRecombNonUnique[j] == vacRecombNonUnique[j - 1]);
           j++) {
        if (j != minIndex) {
          freeIs.push_back(sia[j]);
        }
      }
    } else {
      defects.emplace_back(vc, false, defects.size() + 1, false);
      for (; j < vacRecombNonUnique.size() &&
             (j == k || vacRecombNonUnique[j] == vacRecombNonUnique[j - 1]);
           j++) {
        defects.emplace_back(siaIn[sia[j]].first, true, defects.size() + 1,
                             maxIndex == j);
        if (isIncludeId)
          ids.push_back(std::vector<double>{double(sia[j])});
        if (isExtraCol) {
          auto &dst = ids[ids.size() - 1];
          auto &src = std::get<2>(statoms)[ids[ids.size() - 1][0]];
          dst.insert(dst.end(), src.begin(), src.end());
        }
      }
      latticeSiteGroups.push_back(defects.size());
    }
    k = j;
  }
  if (config.isAddThresholdDefects) {
    std::vector<int> siaThreshExcl, vacThreshExcl;
    std::unordered_set<int> siaSet{begin(sia), end(sia)};
    for (int i = 0; i < siaThresh.size(); ++i) {
      auto it = siaThresh[i];
      auto dst = distVac2[it];
      if (siaSet.find(it) == siaSet.end() && distVac2[it] > threshDistSqr) {
        siaThreshExcl.push_back(it);
        vacThreshExcl.push_back(vacOcc_[it]);
      }
    }
    // std::vector<int> siaThreshExcl, vacThreshExcl;
    for (int i = 0, k = 0; i < siaThreshExcl.size(); i++) {
      defects.emplace_back(vacIn[vacThreshExcl[i]], false, defects.size() + 1,
                           false);
      defects.emplace_back(siaIn[siaThreshExcl[i]].first, true,
                           defects.size() + 1, false);
      if (isIncludeId)
        ids.push_back(std::vector<double>{double(siaThreshExcl[i])});
      if (isExtraCol) {
        auto &dst = ids[ids.size() - 1];
        auto &src = std::get<2>(statoms)[ids[ids.size() - 1][0]];
        dst.insert(dst.end(), src.begin(), src.end());
      }
    }
    latticeSiteGroups.push_back(defects.size());
  }
  for (auto it : freeIs) {
    defects.emplace_back(atoms.sias[it].first, true, defects.size() + 1,
                         true); // interstitial
    if (isIncludeId)
      ids.push_back(std::vector<double>{double(it)});
    if (isExtraCol) {
      auto &dst = ids[ids.size() - 1];
      auto &src = std::get<2>(statoms)[ids[ids.size() - 1][0]];
      dst.insert(dst.end(), src.begin(), src.end());
    }
  }
  std::for_each(vac.begin(), vac.end(), [&](int index) {
    defects.emplace_back(vacIn[index], false, defects.size() + 1,
                         true); // vacancy
  });
  cleanDisplaced(defects, recombDist, box);
  return std::make_tuple(std::get<0>(statoms), avi::ErrorStatus::noError,
                         std::move(defects), std::move(latticeSiteGroups), ids);
}

avi::DefectRes
displacedAtoms2defects(std::tuple<avi::xyzFileStatus, avi::dispCoords,
                                  std::vector<std::vector<double>>>
                           statoms,
                       const avi::InputInfo &info, avi::Coords box,
                       const avi::Config &config) {
  using avi::Coords;
  using std::get;
  using std::tuple;
  using std::vector;
  bool isExtraCol =
      (!(std::get<2>(statoms)).empty() && !std::get<2>(statoms)[0].empty());
  bool isIncludeId = isExtraCol; // || info.extraColumnStart == -2;
  avi::DefectVecT inter, vac, defects;
  auto &atoms = std::get<1>(statoms);
  const auto &latticeConst = info.latticeConst;
  constexpr auto epsilon = 1e-4;
  double nn_val = (std::sqrt(3) * latticeConst) / 2;
  if (info.structure == "fcc")
    nn_val = (std::sqrt(2) * latticeConst) / 2;
  else if (info.structure == "hcp")
    nn_val = latticeConst;
  const auto nn = nn_val + epsilon;
  const auto threshDist = config.thresholdFactor * latticeConst + 1e-4;
  const auto threshDistSqr = threshDist * threshDist;
  const auto recombDist =
      latticeConst * 1.2; // latticeConst; //0.345 * latticeConst + 1e-4;
  const auto recombDistSqr = recombDist * recombDist;
  const auto vacGroupDist = nn;
  const auto vacGroupDistSqr = vacGroupDist * vacGroupDist;
  const auto maxSqrDist =
      (recombDistSqr > vacGroupDistSqr) ? recombDistSqr : vacGroupDistSqr;
  std::vector<int> freeIs;
  const auto sortHelper = [](const avi::Coords &c1, const avi::Coords &c2) {
    return cmpApprox(c1, c2) < 0;
  };
  sort(atoms.vacs.begin(), atoms.vacs.end(), sortHelper);
  const auto areEq = [](const avi::Coords &c1, const avi::Coords &c2) {
    return cmpApprox(c1, c2) == 0;
  };
  atoms.vacs.erase(unique(atoms.vacs.begin(), atoms.vacs.end(), areEq),
                   atoms.vacs.end());
  std::vector<std::vector<std::pair<double, int>>> vacSias(atoms.vacs.size());
  std::vector<std::vector<int>> siaVacsFull(atoms.sias.size());
  for (auto is = 0; is < atoms.sias.size(); is++) {
    auto minDist = maxSqrDist;
    auto minDistIndex = -1;
    for (auto iv = 0; iv < atoms.vacs.size(); iv++) {
      auto disp = avi::calcDistSqr(atoms.sias[is].first, atoms.vacs[iv], box);
      if (disp < maxSqrDist)
        siaVacsFull[is].push_back(iv); // = disp;
      if (disp < minDist) {
        minDist = disp;
        minDistIndex = iv;
      }
    }
    if (minDistIndex >= 0) {
      vacSias[minDistIndex].push_back(std::make_pair(minDist, is));
    } else {
      freeIs.push_back(is);
    }
  }
  for (auto i = 0; i < vacSias.size(); i++) {
    std::sort(begin(vacSias[i]), end(vacSias[i]));
  }
  /*
  std::cout << "siaFull: \n";
  for (auto is = 0; is < siaVacsFull.size(); is++) {
    for (const auto &jt : atoms[1][is]) std::cout << jt << ", ";
    std::cout << ": \n";
    for (const auto &kt : siaVacsFull[is]) {
      auto iv = kt;
      if (iv < 0) continue;
      std::cout << "\t";
      for (const auto &jt : atoms[0][iv]) std::cout << jt << ", ";
      std::cout << "\n";
    }
    std::cout << "---\n";
  }
  std::cout << "vacSias before : \n";
  for (auto iv = 0; iv < vacSias.size(); iv++) {
    for (const auto &jt : atoms[0][iv]) std::cout << jt << ", ";
    std::cout << ": \n";
    for (const auto &kt : vacSias[iv]) {
      auto is = kt.second;
      if (is < 0) continue;
      std::cout << "\t";
      for (const auto &jt : atoms[1][is]) std::cout << jt << ", ";
      std::cout << "\n";
    }
    std::cout << "---\n";
  }
  */
  for (auto iv = 0; iv < vacSias.size(); iv++) {
    for (auto j = 1; j < vacSias[iv].size(); j++) {
      auto is = vacSias[iv][j].second;
      for (auto vac : siaVacsFull[is]) {
        if (vac == iv || !vacSias[vac].empty())
          continue;
        auto disp =
            avi::calcDistSqr(atoms.sias[is].first, atoms.vacs[vac], box);
        vacSias[vac].push_back(std::make_pair(disp, is));
        vacSias[iv][j].second = -1;
      }
    }
  }

  /*
  std::cout << "atoms[0]: \n";
  for (auto it : atoms[0]) {
    for (auto jt : it) std::cout << jt << ", ";
    std::cout << '\n';
  }
  std::cout << "atoms[1]: \n";
  for (auto it : atoms[1]) {
    for (auto jt : it) std::cout << jt << ", ";
    std::cout << '\n';
  }
  auto temp = 0;
  std::cout << "vacSias: \n";
  for (auto it : vacSias) {
    for (auto jt : it) std::cout << jt.first << ", " << jt.second << "; ";
    std::cout << temp++ << "---\n";
  }
  std::cout << "vacSias after : \n";
  for (auto iv = 0; iv < vacSias.size(); iv++) {
    for (const auto &jt : atoms[0][iv]) std::cout << jt << ", ";
    std::cout << ": \n";
    for (const auto &kt : vacSias[iv]) {
      std::cout << "\t";
      auto is = kt.second;
      if (is < 0) continue;
      for (const auto &jt : atoms[1][is]) std::cout << jt << ", ";
      std::cout << "\n";
    }
    std::cout << "---\n";
  }
  */
  std::vector<int> latticeSiteGroups;
  // std::vector<size_t> ids; // TODO fill these
  std::vector<std::vector<double>> ids; // TODO fill these
  latticeSiteGroups.reserve(vacSias.size());
  for (auto i = 0; i < vacSias.size(); i++) {
    if (vacSias[i].size() == 1 && vacSias[i][0].first < threshDistSqr)
      continue;
    std::sort(begin(vacSias[i]), end(vacSias[i]));
    bool isAnnihilated =
        (!vacSias[i].empty() && vacSias[i][0].first < recombDistSqr);
    // std::cout << i << ": " << vacSias[i].size() << '\n' << std::flush;
    defects.emplace_back(atoms.vacs[i], false, defects.size() + 1,
                         !isAnnihilated); // vacancy
    if (!vacSias[i].empty()) {
      defects.emplace_back(atoms.sias[vacSias[i][0].second].first, true,
                           defects.size() + 1, !isAnnihilated); // interstitial
      if (isIncludeId)
        ids.push_back(std::vector<double>{double(vacSias[i][0].second)});
      if (isExtraCol) {
        auto &dst = ids[ids.size() - 1];
        auto &src = std::get<2>(statoms)[ids[ids.size() - 1][0]];
        dst.insert(dst.end(), src.begin(), src.end());
      }
    }
    auto j = 1;
    for (; j < vacSias[i].size() && vacSias[i][j].first < vacGroupDistSqr;
         j++) {
      auto is = vacSias[i][j].second;
      if (is < 0)
        continue;
      defects.emplace_back(atoms.sias[is].first, true, defects.size() + 1,
                           true); // interstitial
      if (isIncludeId)
        ids.push_back(std::vector<double>{double(is)});
      if (isExtraCol) {
        auto &dst = ids[ids.size() - 1];
        auto &src = std::get<2>(statoms)[ids[ids.size() - 1][0]];
        dst.insert(dst.end(), src.begin(), src.end());
      }
    }
    for (; j < vacSias[i].size(); j++) {
      auto is = vacSias[i][j].second;
      if (is < 0)
        continue;
      freeIs.push_back(is);
    }
    // std::cout << defects.size() << '\n';
    latticeSiteGroups.push_back(defects.size());
  }
  for (auto it : freeIs) {
    defects.emplace_back(atoms.sias[it].first, true, defects.size() + 1,
                         true); // interstitial
    if (isIncludeId)
      ids.push_back(std::vector<double>{double(it)});
    if (isExtraCol) {
      auto &dst = ids[ids.size() - 1];
      auto &src = std::get<2>(statoms)[ids[ids.size() - 1][0]];
      dst.insert(dst.end(), src.begin(), src.end());
    }
  }
  /*
  std::cout << "latticeGroups: \n";
  for (auto it : latticeSiteGroups) {
    std::cout << it << ", ";
  }
  std::cout << '\n';
  */
  // std::cout <<"finnal defects size: " << defects.size() << '\n';
  return std::make_tuple(std::get<0>(statoms), avi::ErrorStatus::noError,
                         std::move(defects), std::move(latticeSiteGroups), ids);
}

// Augment the dataset with periodic images
void augmentWithPeriodicImages(
    std::vector<std::pair<avi::Coords, size_t>> &points,
    const avi::InputInfo &info) {
  avi::Coords boxSize{{info.boxSizeX, info.boxSizeY, info.boxSizeZ}};
  auto thresh = info.latticeConst * 2;
  auto sz = points.size();
  for (int k = 0; k < sz; k++) {
    auto const &ar = points[k].first;
    std::vector<avi::Coords> allCoords;
    for (size_t i = 0; i < ar.size(); i++) {
      if (ar[i] < info.boxMin[i] + thresh) {
        auto cur = ar;
        cur[i] = ar[i] + boxSize[i];
        auto szi = allCoords.size();
        for (int j = 0; j < szi; j++) {
          auto cur = allCoords[j];
          cur[i] = ar[i] + boxSize[i];
          allCoords.push_back(cur);
        }
        allCoords.push_back(cur);
      } else if (ar[i] > info.boxMax[i] - thresh) {
        auto cur = ar;
        cur[i] = ar[i] - boxSize[i];
        auto szi = allCoords.size();
        for (int j = 0; j < szi; j++) {
          auto cur = allCoords[j];
          cur[i] = ar[i] - boxSize[i];
          allCoords.push_back(cur);
        }
        allCoords.push_back(cur);
      }
    }
    for (auto c : allCoords)
      points.emplace_back(c, points[k].second);
  }
}

avi::DefectRes atoms2defectsRef(
    // int avi::atoms2defectsRef(
    std::vector<std::pair<avi::Coords, size_t>> ref,
    std::tuple<avi::xyzFileStatus, std::vector<std::pair<avi::Coords, size_t>>,
               std::vector<std::vector<double>>>
        stAtoms,
    avi::InputInfo &info, avi::ExtraInfo &extraInfo,
    const avi::Config &config) {
  using avi::Coords;
  using std::get;
  using std::tuple;
  using std::vector;

  auto &fs = std::get<0>(stAtoms);
  auto &atoms = std::get<1>(stAtoms);
  auto &ec = std::get<2>(stAtoms);

  constexpr auto epsilon = 1e-4;

  size_t factor = (info.structure == "bcc") ? 2 : 4;
  if (info.ncellX < 0) {
    info.ncellX = std::round(std::cbrt(atoms.size() / factor));
    info.ncellY = info.ncellX;
    info.ncellZ = info.ncellX;
  }
  if (info.latticeConst <= epsilon) {
    info.latticeConst = info.boxSizeX / info.ncellX;
  }
  const auto latticeConst = info.latticeConst;
  const auto threshDist = config.thresholdFactor * latticeConst + epsilon;
  const auto threshDistSqr = threshDist * threshDist;

  bool isExtraCol =
      (!(std::get<2>(stAtoms)).empty() && !std::get<2>(stAtoms)[0].empty());
  bool isIncludeId = isExtraCol || info.extraColumnStart == -2;

  augmentWithPeriodicImages(ref, info);
  auto s = ref.size();
  /*
    // TODO: add threshold based defects
    const auto recombDist = latticeConst*1.2;//latticeConst; //0.345 *
    latticeConst + 1e-4; const auto recombDistSqr = recombDist * recombDist;
    std::vector<int> freeIs;
    // TODO: !add threshold based defects (configurable as before)
    // TODO: !fix more than 2 in *2
    // TODO: use kd-tree
    // TODO: improve checks for hcp etc. structures and change latticize etc.
    accordingly
    // TODO: !make the following code configurable for now
    const auto sortHelper = [](const std::array<double, 3> &c1, const
    std::array<double, 3> &c2) { return cmpApprox(c1, c2) < 0;
    };
    sort( atoms.vacs.begin(), atoms.vacs.end(), sortHelper);
    const auto areEq = [](const std::array<double, 3> &c1, const
    std::array<double, 3> &c2) { return cmpApprox(c1, c2) == 0;
    };
    atoms.vacs.erase(unique(atoms.vacs.begin(), atoms.vacs.end(), areEq),
    atoms.vacs.end());
    */

  avi::Coords box{{info.boxSizeX, info.boxSizeY, info.boxSizeZ}};
  typedef nanoflann::KDTreeSingleIndexAdaptor<
      L2_Simple_Adaptor<double, PointCloudAdaptor2>, PointCloudAdaptor2, 3>
      KDTree;
  PointCloudAdaptor2 pointCloud(ref, box);
  KDTree kdTree(3, pointCloud);
  kdTree.buildIndex();

  std::vector<double> distVac2(atoms.size());
  std::vector<size_t> vacOcc_(atoms.size(), 0);
  std::vector<std::atomic_int> occupancyAr(atoms.size());
  for (auto &o : occupancyAr)
    o.store(0, std::memory_order_relaxed); // TODO parallelize

  const size_t numNeighbors = 1;
  std::vector<u_int32_t> neighborIndices(numNeighbors);
  std::vector<double> neighborDistances(numNeighbors);

  std::for_each(
      IFPRLLEXEC begin(atoms), end(atoms),
      [&atoms, &box, &ref, &kdTree, &neighborDistances, &neighborIndices,
       numNeighbors, &distVac2, &vacOcc_, &occupancyAr](const auto &sia) {
        kdTree.knnSearch(&sia.first[0], numNeighbors, &neighborIndices[0],
                         &neighborDistances[0]);
        auto neighIndex = ref[neighborIndices[0]].second;
        distVac2[sia.second] = neighborDistances[0];
        vacOcc_[sia.second] = neighIndex;
        if (neighborIndices[0] > atoms.size()) {
          auto &check = sia.first;
          auto &check2 = ref[neighIndex].first;
          auto dist = avi::calcDist(check, check2);
          auto dist2 = avi::calcDist(check, check2, box);
          auto dist3 = avi::calcDistSqr(check, check2, box);
          auto x = 0;
        }
        occupancyAr[neighIndex].fetch_add(1, std::memory_order_relaxed);
      });

  auto min = info.boxMin; // avi::Coords{{ref[0][0], ref[0][1], ref[0][2]}};
  auto max = info.boxMax; //::Coords{{ref[0][0], ref[0][1], ref[0][2]}};

  const auto thresh = (config.isIgnoreBoundaryDefects) ? latticeConst : 0.00;
  auto atBoundary = [min, max, thresh](avi::Coords ar) {
    for (size_t i = 0; i < ar.size(); i++) {
      if (ar[i] - thresh < min[i] || ar[i] + thresh > max[i]) {
        return true;
      }
    }
    return false;
  };

  std::unordered_set<size_t> vacancyIndices;
  for (size_t i = 0; i < occupancyAr.size(); ++i) {
    auto oc = occupancyAr[i].load();
    if (oc == 0 && !atBoundary(ref[i].first)) {
      /*
std::cout << "Adding " << ref[i][0] << ", " << ref[i][1] << ", " << ref[i][2]
<< " | isBoundary " << atBoundary(ref[i])
<< " | Max " << max[0] << ", " << max[1] << ", " << max[2] << std::endl;
*/
      vacancyIndices.insert(i);
    }
  }

  std::unordered_map<size_t, std::vector<std::pair<double, size_t>>>
      interstitialIndices;
  std::vector<std::pair<size_t, size_t>> siaThresh;
  for (size_t idx = 0; idx < vacOcc_.size(); ++idx) {
    if (occupancyAr[vacOcc_[idx]].load() > 1 && !atBoundary(atoms[idx].first) &&
        !atBoundary(ref[vacOcc_[idx]].first)) {
      interstitialIndices[vacOcc_[idx]].emplace_back(distVac2[idx], idx);
    } else if (distVac2[idx] > threshDistSqr && !atBoundary(atoms[idx].first)) {
      siaThresh.emplace_back(vacOcc_[idx], idx);
    }
  }

  avi::Logger::inst().log_info(
      "Found defects (v,i,t): " + std::to_string(vacancyIndices.size()) + ", " +
      std::to_string(interstitialIndices.size()) + ", " +
      std::to_string(siaThresh.size()));

  std::vector<int> latticeSiteGroups;
  std::vector<std::vector<double>> ids;
  if (isIncludeId)
    ids.reserve(interstitialIndices.size() * 3 + siaThresh.size());
  latticeSiteGroups.reserve(interstitialIndices.size() * 3 +
                            vacancyIndices.size() + siaThresh.size());

  avi::DefectVecT defects;
  defects.reserve(interstitialIndices.size() * 3 + vacancyIndices.size() +
                  siaThresh.size());

  for (auto &x : interstitialIndices) {
    defects.emplace_back(ref[x.first].first, false, defects.size() + 1, false);
    std::sort(std::begin(x.second), std::end(x.second));
    int i = 0;
    if (x.second.size() < 2)
      continue;
    for (; i < x.second.size() - 1; i++) {
      // x.second[i] = 3;
      // defects.emplace_back(avi::Coords{}, true, defects.size()+1, false);
      // std::cout<<x.second[i].second << " || " << atoms.size() << std::endl;
      defects.emplace_back(atoms[x.second[i].second].first, true,
                           defects.size() + 1, false);
      if (isIncludeId)
        ids.push_back(
            std::vector<double>{double(atoms[x.second[i].second].second)});
      if (isExtraCol) {
        auto &dst = ids[ids.size() - 1];
        auto &src = ec[atoms[x.second[i].second].second];
        dst.insert(dst.end(), src.begin(), src.end());
      }
    }
    defects.emplace_back(atoms[x.second[i].second].first, true,
                         defects.size() + 1, true);
    if (isIncludeId)
      ids.push_back(
          std::vector<double>{double(atoms[x.second[i].second].second)});
    if (isExtraCol) {
      auto &dst = ids[ids.size() - 1];
      auto &src = ec[atoms[x.second[i].second].second];
      dst.insert(dst.end(), src.begin(), src.end());
    }
    latticeSiteGroups.push_back(defects.size());
  }

  for (auto siaT : siaThresh) {
    defects.emplace_back(ref[siaT.first].first, false, defects.size() + 1,
                         false);
    defects.emplace_back(atoms[siaT.second].first, true, defects.size() + 1,
                         false);
    if (isIncludeId)
      ids.push_back(std::vector<double>{double(atoms[siaT.second].second)});
    if (isExtraCol) {
      auto &dst = ids[ids.size() - 1];
      auto &src = ec[atoms[siaT.second].second];
      dst.insert(dst.end(), src.begin(), src.end());
    }
    latticeSiteGroups.push_back(defects.size());
  }
  for (auto vac : vacancyIndices)
    defects.emplace_back(ref[vac].first, false, defects.size() + 1, true);

  /*
  std::cout<< "Mn, Mx: "<< min[0] << ", " << max[0] << std::endl;
  std::cout<< "Ref defects: "<< vacancyIndices.size() << ", " <<
  interstitialIndices.size() << std::endl; std::cout<< "================\n";
  std::cout<< ref.size() << std::endl << std::endl;
  for (auto vac = 0; vac < atoms.size(); vac++) std::cout<< vac << " 1 " <<
  ref[vac].first[0] << " " << ref[vac].first[1] << " " << ref[vac].first[2] <<
  '\n'; for (auto vac = atoms.size(); vac < ref.size(); vac++) std::cout<< vac
  << " 2 " << ref[vac].first[0] << " " << ref[vac].first[1] << " " <<
  ref[vac].first[2] << '\n';
  */
  /*
   writeDefects("defects.xyz", defects);
   std::cout<< vacancyIndices.size() + interstitialIndices.size() << '\n';
   auto i = 0;
   for (auto vac : vacancyIndices) std::cout<< i++ << " 1 " << ref[vac].first[0]
   << " " << ref[vac].first[1] << " " << ref[vac].first[2] << '\n'; for (auto pr
   : interstitialIndices) { std::cout<< i++ << " 3 " << ref[pr.first].first[0]
   << " " << ref[pr.first].first[1] << " " << ref[pr.first].first[2] << '\n';
     for (auto sia : pr.second)
           std::cout<< i++ << " 2 " << atoms[sia.second].first[0] << " " <<
   atoms[sia.second].first[1] << " " << atoms[sia.second].first[2] << " " <<
   sia.first << " " << avi::calcDistSqr(atoms[sia.second].first,
   ref[pr.first].first, box) << '\n';
   }
   std::cout<< "================\n";
   */
  return std::make_tuple(fs, avi::ErrorStatus::noError, std::move(defects),
                         std::move(latticeSiteGroups), ids);
}
