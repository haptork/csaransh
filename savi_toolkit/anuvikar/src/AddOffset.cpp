/*!
 * @file
 * src for AddOffset class.
 * */
#include "AddOffset.hpp"
#include <cmath>
#include <helper.hpp>
#include <iostream>

bool avi::AddOffset::_isUnitcell(double x, double y, double z, double l,
                                 std::array<double, 3> origin) {
  double pos[3] = {x, y, z};
  using avi::invars::epsilon;
  for (int i = 0; i < 3; i++) {
    if (!(pos[i] >= (origin[i] * l - epsilon) &&
          pos[i] <= (origin[i] * l + l + epsilon)))
      return false;
  }
  return true;
}

/*
 * The bcc lattice can be seen as formed of two simple lattices interwoven.
 * The only positions we want to know are origins of these two simple lattices.
 * First one is at the origin of the bcc lattice and the other one is the body
 * centered atom of the first unitcell.
 * */
void avi::AddOffset::_bccUnitcell() {
  _sites.clear();
  _sites.emplace_back(std::array<long double, 3>{{0.0, 0.0, 0.0}});
  _sites.emplace_back(std::array<long double, 3>{{0.5, 0.5, 0.5}});
  for (auto &it : _sites) {
    for (auto &jt : it) {
      jt *= _latConst;
    }
  }
}

/*
 * The fcc lattice can be seen as formed of four simple lattices interwoven.
 * The only positions we want to know are origins of these four simple lattices.
 * Since, here we are not computing these four coordinates first we can't return
 * after first four like we do in bcc. The complete unitcell is thus added.
 * TODO: Test thoroughly
 * */
void avi::AddOffset::_fccUnitcell() {
  _sites.clear();
  _sites.emplace_back(std::array<long double, 3>{{0.0, 0.0, 0.0}});
  _sites.emplace_back(std::array<long double, 3>{{0.5, 0.5, 0.0}});
  _sites.emplace_back(std::array<long double, 3>{{0.5, 0.0, 0.5}});
  _sites.emplace_back(std::array<long double, 3>{{0.0, 0.5, 0.5}});
  for (auto &it : _sites) {
    for (auto &jt : it) {
      jt *= _latConst;
    }
  }
}

/*
 * The HCP lattice has 2 atoms per unit cell.
 * Atom 1: (0, 0, 0)
 * Atom 2: (1/3, 2/3, 1/2) in reduced coordinates
 * For proper HCP, we need to handle the non-orthogonal cell.
 * Here we use an orthogonal approximation with a rectangular box.
 * The x-axis is along [1 0 0], y-axis along [0 1 0] direction.
 * In Cartesian: Atom 1 at (0, 0, 0)
 *               Atom 2 at (a/2, a*sqrt(3)/6, c/2) for ideal HCP
 * NOTE: This assumes an orthogonalized HCP cell as used in MD simulations.
 */
void avi::AddOffset::_hcpUnitcell() {
  _sites.clear();
  // Orthorhombicized HCP representation with periods:
  // x = a, y = sqrt(3)*a, z = c.
  // The primitive 2-site basis plus half-cell translation forms 4 sites.
  const long double s3 = std::sqrt(3.0L);
  const long double y1 = (s3 / 6.0L) * _latConst;      // 1/6 of y-period
  const long double y2 = (s3 / 2.0L) * _latConst;      // 1/2 of y-period
  const long double y3 = (2.0L * s3 / 3.0L) * _latConst; // 2/3 of y-period
  _sites.emplace_back(std::array<long double, 3>{{0.0L, 0.0L, 0.0L}});
  _sites.emplace_back(
      std::array<long double, 3>{{0.5L * _latConst, y1, 0.5L * _latConstC}});
  _sites.emplace_back(
      std::array<long double, 3>{{0.5L * _latConst, y2, 0.0L}});
  _sites.emplace_back(
      std::array<long double, 3>{{0.0L, y3, 0.5L * _latConstC}});
}

/**
 * calculate shorter of the distance between two points considering a periodic
 * boundary of a given size. The distance shorter of the two distances (direct
 * and mirror / through periodic boundary) is considered and information about
 * this is stored in the output parameter mirror.
 **/
double avi::AddOffset::_calcDistMirror(std::array<long double, 3> a,
                                       std::array<long double, 3> b,
                                       std::array<long double, 3> size,
                                       std::array<int, 3> &mirror) {
  long double res = 0;
  for (int i = 0; i < 3; i++) {
    long double dist = fabs(a[i] - b[i]);
    if (dist > size[i] * 0.5) {
      dist = size[i] - dist;
      mirror[i] = (b[i] > a[i]) ? 1 : -1;
    } else {
      mirror[i] = 0;
    }
    res += dist * dist;
  }
  return std::sqrt(res);
}

std::array<long double, 3> avi::AddOffset::_axisPeriods() const {
  if (_isHcp && _latConstC > 0.0) {
    return std::array<long double, 3>{
        {_latConst, _latConst * std::sqrt(3.0L), _latConstC}};
  }
  return std::array<long double, 3>{{_latConst, _latConst, _latConst}};
}

avi::AddOffset::AddOffset(double latConst, std::string lattice,
                          std::array<double, 3> origin, double latConstC) {
  _origin = std::array<long double, 3>{{origin[0], origin[1], origin[2]}};
  _latConst = latConst;
  _latConstC = latConstC;
  if (lattice[0] == 'b') {
    _bccUnitcell();
  } else if (lattice[0] == 'f') {
    _fccUnitcell();
  } else if (lattice[0] == 'h') {
    _isHcp = true;
    // For HCP, we need c lattice constant
    // If not set externally, use ideal c/a = 1.633
    if (_latConstC <= 0) {
      _latConstC = (long double)latConst * 1.633L; // Ideal c/a ratio
    }
    _hcpUnitcell();
  } else {
    // TODO log error
  }
}

// constexpr bool debug = false;
std::tuple<std::array<double, 3>, double, std::array<double, 3>, size_t>
avi::AddOffset::operator()(const std::array<double, 3> &c) {
  std::array<long double, 3> coords{{c[0], c[1], c[2]}};
  std::array<long double, 3> modCoords;
  std::array<long double, 3> divCoords;
  std::array<double, 3> cellPos;
  const auto axisPeriod = _axisPeriods();
  for (int i = 0; i < 3; i++) {
    long double orig = coords[i] - (_origin[i] * axisPeriod[i]);
    modCoords[i] = std::fmod(orig, axisPeriod[i]);
    if (modCoords[i] < 0) modCoords[i] += axisPeriod[i];
    // Derive the quotient from the SAME remainder. Near an exact lattice
    // boundary, division can round up to an integer while fmod still returns
    // period-epsilon (e.g. 9.4956 / 3.1652 on arm64). Combining floor of that
    // quotient with the mirror correction then shifts the anchor by one cell.
    divCoords[i] = std::round((orig - modCoords[i]) / axisPeriod[i]);
  }
  auto min = -1.;
  std::array<int, 3> mirror;
  for (auto it : _sites) {
    auto temp = _calcDistMirror(it, modCoords, axisPeriod, mirror);
    if (temp < min || min == -1) {
      min = temp;
      for (int i = 0; i < 3; i++) {
        cellPos[i] =
            //(divCoords[i] + mirror[i] + it[i] + _origin[i]) / _latConst;
            (divCoords[i] + mirror[i] + it[i] / axisPeriod[i]) + _origin[i];
        cellPos[i] = floorf(cellPos[i] * roundOffTo) / roundOffTo;
      }
    }
  }
  return std::make_tuple(cellPos, min, c, id++);
}
