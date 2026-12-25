/*!
 * @file
 * FCC stacking-fault patch stream (optional, default off).
 *
 * Sub-threshold displaced atoms (t_low < offset <= t) and the ordinary
 * threshold pairs form the node set. A unit is a nearest-neighbour bond of two
 * nodes across a {111} layer whose displacement difference is one in-plane
 * 1/6<112> (Shockley) with the two atoms moving in opposite senses. Units of
 * one plane, one layer pair and one signed variant that are in-plane
 * neighbours form a patch; patches with at least minUnits units are accepted.
 * Only nodes of accepted patches are reported (tagged, never counted as
 * defects).
 * */
#ifndef FAULTPATCHES_ANUVIKAR_HPP
#define FAULTPATCHES_ANUVIKAR_HPP

#include <array>
#include <vector>

#include <helper.hpp>

namespace avi {

// kind: 1 = ordinary threshold pair (also present in coords), 2 = sub-threshold
struct FaultNode {
  Coords site;
  Coords atom;
  double offset;
  int kind;
};

// Accepted interlayer jump classes (data): class 0 = Shockley, in-plane
// 1/6<112> of the {111} crossed by the bond (forms patches); class 1 =
// perfect, in-plane 1/2<110> (only measured inside/next to Shockley patches,
// where both partials have passed). A bond is tested class by class in table
// order and takes the first class it passes.
struct JumpClass {
  const char *name;
  std::vector<std::array<int, 3>> vectors; // signed integer triples, sorted
  int denominator;                         // vector = a/denominator * triple
  bool formsPatches;
};
const std::vector<JumpClass> &faultJumpClasses();

struct FaultUnit {
  int lo;       // node index (lower layer along the plane normal)
  int up;       // node index (upper layer)
  int plane;    // index into the four {111} normals
  int variant;  // index into the class's vectors
  int cls;      // jump class index
  double mag;   // |J| / |class vector| (Shockley: a/sqrt6)
  double ang;   // degrees from the variant
  Coords mid;   // bond midpoint
  bool opp{false};                     // the two sides move in opposite senses along the variant
  std::array<int, 3> avg{{-1, -1, -1}}; // unit mode 2: the averaged side's three sites
};

// Displacement of every singly occupied FCC site (unit modes 1 and 2): filled
// in the Wigner-Seitz pass from each atom's offset to its site.
struct FaultSiteMap {
  std::array<long, 3> n2{{0, 0, 0}};  // 2 * cells per axis (half-lattice keys)
  Coords o4{{0, 0, 0}};               // origin (lattice units, 4 dp as the WS pass)
  double a{0.0};
  std::vector<float> d;
  std::vector<unsigned char> cnt;
  void init(std::array<int, 3> cells, Coords origin4dp, double latConst);
  bool keyOf(const Coords &anchorLattice, std::array<long, 3> &k) const;
  void add(const Coords &anchorLattice, const Coords &disp);
  // displacement of the site at key k (wrapped); false unless singly occupied
  bool get(std::array<long, 3> k, Coords &disp, Coords &site) const;
};

// Raw interlayer jump of one tested nearest-neighbour bond (unit mode 1): no
// class, magnitude-window or angle test. Recorded when |J| >= tLow, the same
// displacement that makes an atom a node. SAVI reads these on the glide planes
// of a perfect loop to measure the fault content of each side.
struct FaultJump {
  Coords mid;                  // bond midpoint (site midpoint)
  std::array<int, 3> bond;     // site offset first -> second, half-lattice units
  Coords J;                    // displacement(second) - displacement(first), A
};

struct FaultPatch {
  int plane;
  int variant;
  double height;   // mean bond-midpoint height along the normal (A)
  long layerPair;  // index of the {111} layer pair (midplane index)
  std::vector<int> units;
  std::vector<int> nodes;
  // perfect-class units in the patch's layer pair, chained to the patch:
  // (variant oriented along this patch's normal, unit indices)
  std::vector<std::pair<int, std::vector<int>>> inner;
};

// Open-bond measurement at a reversed close-packed interface.
struct StackingTriangle {
  Coords mid;
  std::array<int, 3> normal; // signed from the centre towards the other layer
  double residual;           // largest bond error, in Shockley steps
};

struct FaultStreamRes {
  bool registryMeasured{false};
  std::vector<StackingTriangle> registry;
  bool enabled{false};
  double tLow{0.0};
  double tHigh{0.0};
  double tolMag{0.0};
  double tolDeg{0.0};
  int minUnits{0};
  int unitMode{0};
  bool requireOpposite{true};
  size_t nCandidates{0};  // sub-threshold atoms passing the pair filters
  size_t nNodes{0};       // candidates + ordinary threshold pairs
  size_t nUnits{0};       // all units before the patch test
  std::vector<size_t> nUnitsByClass;
  // every tested jump: |J| / (a/sqrt6) in bins of 0.1 (last bin: >= 3.0), and
  // for |J| within tol_mag of a/sqrt6 the angle to the nearest in-plane
  // 1/6<112> in bins of 5 deg (last: >= 45)
  std::vector<size_t> jHist, angHist;
  size_t nPatches{0};     // all patches before the size test
  int largestRejected{0};
  std::vector<FaultNode> nodes;    // nodes of accepted patches only
  std::vector<FaultUnit> units;    // units of accepted patches only
  std::vector<FaultPatch> patches; // accepted patches, largest first
  std::vector<std::array<double, 6>> sampledSites; // reference xyz and minimum-image displacement, A
  std::vector<std::array<size_t, 2>> jumpSites;   // first and second site for each retained raw jump
  std::vector<FaultJump> jumps;    // every tested bond with |J| >= tLow (mode 1)
};

void measureStackingRegistry(const std::vector<Coords> &positions, const Coords &box,
                             double lattice, FaultStreamRes &out);

// signed <112> integer triples, sorted lexicographically (index = variant)
const std::vector<std::array<int, 3>> &faultVariants112();
// the four {111} normals as integer triples, in the order used for `plane`
const std::array<std::array<int, 3>, 4> &faultNormals111();

// unitMode 0: bonds between nodes only, opposite sense required (original);
// 1: each node against all its nearest neighbours across a {111} (any
// offset), gate on J only; 2: as 1 but the other side is the mean of the three
// neighbours in the adjacent layer. requireOpposite adds the sense gate to 1/2.
void faultPatchStream(const std::vector<FaultNode> &nodes, const Coords &box,
                      double latConst, const Coords &originCart,
                      FaultStreamRes &out, int unitMode = 0,
                      bool requireOpposite = true,
                      const FaultSiteMap *siteMap = nullptr);

} // namespace avi

#endif // FAULTPATCHES_ANUVIKAR_HPP
