/*!
 * @file
 * helper functions for general usage
 * */

#ifndef HELPER_ANUVIKAR_HPP
#define HELPER_ANUVIKAR_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <logger.hpp>
#include <string>
#include <unordered_map>
#include <vector>

namespace avi {
namespace invars {
  // static constexpr double kB = 8.6173303e-5;
  static constexpr double epsilon = 1e-6;
  static const double pi = 4 * std::atan(1);
  static constexpr int minClusterPoints = 6;
  static constexpr int minClusterSize = 2;
} // namespace !invars

enum class readStatus : bool { fail, success };

enum class XyzFileType : int {
  generic,
  cascadesDbLikeCols,
  parcasWithStdHeader,
  lammpsWithStdHeader,
  lammpsDisplacedCompute
};

enum class ErrorStatus : int {
  inputFileMissing,
  InputFileincomplete,
  inputFileReadError,
  xyzFileDefectsProcessingError,
  xyzFileMissing,
  xyzFileOpenError,
  xyzFileReadError,
  unknownSimulator,
  unknownError,
  noError,
  vacOverflow,
  siaOverflow,
  defectOverflow,
  threshOverflow,
  siaVacDiffOverflow
};

enum class xyzFileStatus : bool {
  reading,
  eof,
};

std::string errToStr(ErrorStatus err);

struct InputInfo {
  int ncellX{-1};
  int ncellY{-1};
  int ncellZ{-1};
  double boxSizeX{-1.0};
  double boxSizeY{-1.0};
  double boxSizeZ{-1.0};
  double latticeConst{-1.0};
  double latticeConstC{-1.0}; // for HCP
  double covera{-1.0};        // for HCP
  double originX{0.0};
  double originY{0.0};
  double originZ{0.0};
  int originType{1}; // 0->only given, 1-> only estimated, 2-> both
  double temperature{0.0};
  int xyzColumnStart{-1};
  XyzFileType xyzFileType{XyzFileType::generic};
  std::string xyzFilePath{""};
  std::string structure{"bcc"};
  int extraColumnStart{-1};
  int extraColumnEnd{-1};
  int frameStart{0};
  int frameEnd{0};
  int framePeriod{1};
  bool isPerfect{true};
  bool isRef{false};
  std::string refXyzFilePath{""};
  // atoms of the frame AnuVikar read (output n_atoms_read; -1 = not counted)
  long long nAtomsRead{-1};
  // int latConstType{0}; // 0->only given, 1-> only optimized, 2-> both
  std::array<double,3> boxMin{{-1.0,-1.0,-1.0}};
  std::array<double,3> boxMax{{-1.0, -1.0, -1.0}};
};

struct ExtraInfo {
  double energy;
  double simulationTime;
  // For distribution around PKA
  bool isPkaGiven{false};
  bool es{true};
  double xrec{0.0};
  double yrec{0.0};
  double zrec{0.0};
  double rectheta{0.0};
  double recphi{0.0};
  std::string id{};
  std::string substrate;
  std::string infile;
  std::string tags;
  std::string potentialUsed;
  std::string author;
};

struct Config {
  int allFrames{0};
  bool onlyDefects{false};
  bool isFindDistribAroundPKA{true};
  bool isFindClusterFeatures{true};
  bool filterZeroSizeClusters{false};
  bool isIgnoreBoundaryDefects{true};
  bool isAddThresholdDefects{true};
  bool safeRunChecks{true};
  double thresholdFactor{0.345};
  double extraDefectsSafetyFactor{50.0};
  // FCC stacking-fault patch stream (default off; ignored for other structures)
  bool faultPatchStream{false};
  double faultThresholdFactor{0.10};
  double faultTolMag{0.30};
  double faultTolDeg{25.0};
  int faultMinUnits{6};
  int faultUnitMode{1};            // 0 nodes only + sense gate, 1 all neighbours, 2 three-site mean
  bool faultRequireOpposite{false}; // sense gate for modes 1/2
  // HCP row-consistent assignment (rowAssignment.hpp): 0 off, 1 auto.
  // Default off here; the Python entry point selects it.
  int rowAssignMode{0};
  double rowAssignT0{0.45};        // candidate offset threshold (A)
  double rowAssignLink{3.9};       // region link length (A)
  double rowAssignAcceptDeg{8.0};  // region: median pair angle to T*
  double rowAssignApplyDeg{16.0};  // chain: median pair angle to T*
  int rowAssignMinPairs{4};
  bool rowAssignRecordAtoms{false};
  // row targets: 0 any site (min perpendicular distance to a row line, sites
  // within +-2 cells); 1 own site or the zigzag out-of-plane neighbours of the
  // own row (hops along the row only)
  int rowAssignTargets{1};
  // decision: 0 region (median pair angle of the region <= acceptDeg);
  // 1 local (each chain of the region's axis applied when its own median pair
  // angle <= pairDeg; region needs >= minPairs such pairs and the vacancy guard)
  int rowAssignDecision{0};
  double rowAssignPairDeg{8.0};
  // decision 2 (patch): aligned and pair-less chains of T* joined within link;
  // a patch is applied when it holds >= this many aligned pairs
  int rowAssignPatchPairs{4};
  int logMode{avi::LogMode::warning | avi::LogMode::error};
  std::string logFilePath{"log-avi-cpp.txt"};
  std::string outputJSONFilePath{"cascades-data.json"};
};

using StaticCoords = std::array<double, 3>;
using Coords = StaticCoords;
//using Coords = std::vector<float>;

// Every basis offset is a whole number of `parts` of the cell: halves for bcc
// and fcc, sixths for orthogonal hcp. Use that integer as the periodic key so
// independently rounded images cannot split one lattice site.
static inline double periodicAnchor(double anchor, double origin4dp, int cells, int parts) {
  const auto period = static_cast<long long>(parts) * cells;
  auto key = std::llround((anchor - origin4dp) * parts) % period;
  if (key < 0) key += period;
  return std::round((origin4dp + key / double(parts)) * 10000.0) / 10000.0;
}

static inline double hcpPeriodicAnchor(double anchor, double origin4dp, int cells) {
  return periodicAnchor(anchor, origin4dp, cells, 6);
}

static inline double calcDistSqr(Coords a, Coords b) {
  double dist = 0.0;
  for (auto i : {0, 1, 2}) {
    dist += (a[i] - b[i]) * (a[i] - b[i]);
  }
  return dist;
}

static inline double calcDist(avi::Coords a, avi::Coords b) {
  return std::sqrt(calcDistSqr(a, b));
}

static inline double calcDistSqr(Coords a, Coords b, Coords box) {
  double dist = 0.0;
  for (auto i : {0, 1, 2}) {
    auto diff = fabs(a[i] - b[i]);
    if (box[i] > 0 && diff > box[i]/2) {
      diff = box[i] - diff;
    }
    dist += (diff) * (diff);
  }
  return dist;
}

static inline double calcDist(avi::Coords a, avi::Coords b, Coords box) {
  return std::sqrt(calcDistSqr(a, b, box));
}

static inline double calcDistSqr(Coords a, Coords b, Coords box, double lim) {
  double dist = 0.0;
  for (auto i : {0, 1, 2}) {
    auto diff = fabs(a[i] - b[i]);
    if (box[i] > 0 && diff > box[i]/2) {
      diff = box[i] - diff;
    }
    if (diff > lim || dist > lim) return lim;
    dist += (diff) * (diff);
  }
  return dist;
}

// write standard array as comma separated values
template <class T, size_t n>
auto writeStdAr(const std::array<T, n> &ar, std::ostream &outfile) {
  size_t count = 0;
  for (const auto &x : ar) {
    outfile << x;
    if (count++ < (ar.size() - 1)) outfile << ", ";
  }
};

// write standard vector as comma separated values
template <class T>
void writeVector(const std::vector<T> &ar, std::ostream &outfile) {
  size_t count = 0;
  for (const auto &x : ar) {
    outfile << x;
    if (count++ < (ar.size() - 1)) outfile << ", ";
  }
};

// left trim the given string
static inline void ltrim(std::string &s) {
  s.erase(s.begin(), std::find_if(s.begin(), s.end(),
                                  [](int ch) { return !std::isspace(ch); }));
}

// right trim the given string
static inline void rtrim(std::string &s) {
  s.erase(std::find_if(s.rbegin(), s.rend(),
                       [](int ch) { return !std::isspace(ch); })
              .base(),
          s.end());
}

// trim a string from both ends and return as a new string
static inline auto trim(std::string s) {
  ltrim(s);
  rtrim(s);
  return s;
}

// replace a matched string from a string
static inline bool replaceStr(std::string &fromStr, const std::string &match,
                              const std::string &to) {
  size_t start_pos = fromStr.find(match);
  if (start_pos == std::string::npos) return false;
  fromStr.replace(start_pos, match.length(), to);
  return true;
}

// trim from left and remove parcas comments
// parcas comments are defined as: characters followed by a space in a value
static inline std::string removeParcasComments(std::string s) {
  ltrim(s);
  s.erase(
      std::find_if(s.begin(), s.end(), [](int ch) { return std::isspace(ch); }),
      s.end());
  return s;
}

template <typename T, size_t s> auto strAr(std::array<T, s> ar) {
  std::string res;
  for (auto it : ar) {
    res += std::to_string(it) + " ";
  }
  return res;
}

} // namespace avi
#endif
