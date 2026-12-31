#include <NextExpected.hpp>
#include <iostream>

const avi::Coords &avi::NextExpected::increment() {
  avi::Coords &c = _cur;
  constexpr auto epsilon = 1e-4;
  for (auto i : {2, 1, 0}) {
    if (c[i] < (_maxCur[i] - epsilon)) { // normal coordinate increment
      if (i > 0) {
        c[i] += 1.0;
      } else { // if (i == 0)
        c[i] += 0.5;
        //  ========== resetting min and max
        for (auto j = 0; j <= 2; ++j) {
          if (std::fabs(_minCur[j] - _min[j]) < epsilon) {
            _minCur[j] = _minCur[j] + 0.5;
          } else {
            _minCur[j] = _minCur[j] - 0.5;
          }
          if (std::fabs(_maxCur[j] - _max[j]) < epsilon) {
            _maxCur[j] = _maxCur[j] - 0.5;
          } else {
            _maxCur[j] = _maxCur[j] + 0.5;
          }
        }
        //  ============
      }
      for (auto j = i + 1; j <= 2; ++j) {
        c[j] = _minCur[j];
      }
      return c;
    }
  }
  //  TODO: enquire when does it reach here
  bool flag = false;
  for (int i = 0; i < _max.size(); i++) {
    if (_maxCur[i] != _max[i]) {
      flag = true;
    }
  }
  if (flag) {
    for (int i = 0; i < _max.size(); i++) {
      _maxCur[i] = _max[i];
      _minCur[i] = _min[i] + 0.5;
    }
    c[0] = _maxCur[0];
    c[1] = _minCur[1];
    c[2] = _minCur[2];
  }
  return c;
}

const avi::Coords &avi::NextExpected::incrementFcc() {
  avi::Coords &c = _cur;
  constexpr auto epsilon = 1e-4;
  if (c[2] < (_maxCur[2] - epsilon)) {
    c[2] += 1.0;
  } else if (c[1] < (_maxCur[1] - epsilon)) {
    c[1] += 0.5;
    int j = 2;
    if (std::fabs(_minCur[j] - _min[j]) < epsilon) {
      _minCur[j] = _minCur[j] + 0.5;
    } else {
      _minCur[j] = _minCur[j] - 0.5;
    }
    if (std::fabs(_maxCur[j] - _max[j]) < epsilon) {
      _maxCur[j] = _maxCur[j] - 0.5;
    } else {
      _maxCur[j] = _maxCur[j] + 0.5;
    }
    c[2] = _minCur[j];
  } else if (c[0] < (_maxCur[0] - epsilon)) {
    c[0] += 0.5;
    c[1] = _minCur[1];
    c[2] = _minCur[2];
  } else {
    bool flag = false;
    for (int i = 0; i < _max.size(); i++) {
      if (_maxCur[i] != _max[i]) {
        flag = true;
      }
    }
    if (flag) {
      for (int i = 0; i < _max.size(); i++) {
        _maxCur[i] = _max[i];
        _minCur[i] = _min[i] + 0.5;
      }
      c[0] = _maxCur[0];
      c[1] = _minCur[1];
      c[2] = _minCur[2];
    }
    return c;
  }
  return c;
}

/*
 * HCP lattice iteration for Wigner-Seitz defect analysis.
 *
 * The orthorhombic HCP supercell has 4 atoms per unit cell with fractional
 * sub-lattice offsets (relative to origin):
 *   S0: (0,   0,   0  )
 *   S1: (0.5, 1/6, 0.5)
 *   S2: (0.5, 1/2, 0  )
 *   S3: (0,   2/3, 0.5)
 *
 * All four sub-lattices advance independently: each site is
 *   origin[d] + offsets[s][d] + k   (k = 0, 1, 2, ...)
 * across integer unit-cell indices k.  The iterator maintains one cursor per
 * sub-lattice and at each step emits whichever active cursor is lexicographically
 * smallest, ensuring the overall output is in sorted (x,y,z) order matching
 * the sorted atom list in atoms2defects.
 *
 * The origin must be set via setHcpOrigin() before the first call.
 * The first call triggers initialization (_hcpInit); subsequent calls advance.
 * When all sub-lattices are exhausted, _cur is set to _maxFinal as sentinel.
 */
const avi::Coords &avi::NextExpected::incrementHcp() {
  constexpr auto epsilon = 1e-4;
  // Sub-lattice fractional offsets in each dimension (x, y, z).
  // y-shifts: 1/6, 1/2, 2/3 of the orthorhombic y-period (sqrt(3)*a).
  constexpr double hcpYShift1 = 1.0 / 6.0;
  constexpr double hcpYShift2 = 0.5;
  constexpr double hcpYShift3 = 2.0 / 3.0;
  constexpr double offsets[4][3] = {
      {0.0, 0.0,        0.0 },
      {0.5, hcpYShift1, 0.5 },
      {0.5, hcpYShift2, 0.0 },
      {0.0, hcpYShift3, 0.5 }};

  // Advance one sub-lattice cursor in lex order (z innermost, x outermost).
  // Returns false when the sub-lattice is exhausted.
  auto advanceSeq = [&](avi::Coords &c, const avi::Coords &minL,
                        const avi::Coords &maxL) -> bool {
    if (c[2] < (maxL[2] - epsilon)) { c[2] += 1.0; return true; }
    c[2] = minL[2];
    if (c[1] < (maxL[1] - epsilon)) { c[1] += 1.0; return true; }
    c[1] = minL[1];
    if (c[0] < (maxL[0] - epsilon)) { c[0] += 1.0; return true; }
    return false;
  };

  auto inBounds = [&](const avi::Coords &c) -> bool {
    return c[0] >= _min[0] - epsilon && c[1] >= _min[1] - epsilon &&
           c[2] >= _min[2] - epsilon && c[0] <= _maxFinal[0] + epsilon &&
           c[1] <= _maxFinal[1] + epsilon && c[2] <= _maxFinal[2] + epsilon;
  };

  // Lexicographic comparison with epsilon tolerance.
  auto lessLex = [&](const avi::Coords &a, const avi::Coords &b) -> bool {
    if (a[0] < b[0] - epsilon) return true;
    if (a[0] > b[0] + epsilon) return false;
    if (a[1] < b[1] - epsilon) return true;
    if (a[1] > b[1] + epsilon) return false;
    return a[2] < b[2] - epsilon;
  };

  if (!_hcpInit) {
    // For each sub-lattice s, find the starting fractional position >= _min.
    // Position formula: _hcpOrigin[d] + offsets[s][d] + k  (k integer).
    // Smallest k satisfying position >= _min: k = ceil(_min - origin - offset).
    for (int s = 0; s < 4; ++s) {
      for (int d = 0; d < 3; ++d) {
        double cellIdx = std::ceil((_min[d] - _hcpOrigin[d] - offsets[s][d]) - epsilon);
        _hcpSeq[s][d] = _hcpOrigin[d] + offsets[s][d] + cellIdx;
      }
    }
    for (int i = 0; i < 4; ++i)
      _hcpActive[i] = inBounds(_hcpSeq[i]);
    // Emit the lexicographically smallest active starting point.
    int bestInit = -1;
    for (int i = 0; i < 4; ++i) {
      if (!_hcpActive[i]) continue;
      if (bestInit < 0 || lessLex(_hcpSeq[i], _hcpSeq[bestInit]))
        bestInit = i;
    }
    if (bestInit >= 0) {
      _cur = _hcpSeq[bestInit];
      _hcpCurrentSeq = bestInit;
    }
    _hcpInit = true;
    return _cur;
  }

  // Compute per-sub-lattice min/max fractional positions from _hcpOrigin + offsets.
  // These are recomputed each call from _min/_maxFinal so the iterator remains
  // stateless with respect to origin changes (though origin is fixed in practice).
  std::array<avi::Coords, 4> mins{}, maxs{};
  for (int s = 0; s < 4; ++s) {
    for (int d = 0; d < 3; ++d) {
      double minIdx = std::ceil((_min[d] - _hcpOrigin[d] - offsets[s][d]) - epsilon);
      mins[s][d] = _hcpOrigin[d] + offsets[s][d] + minIdx;
      double maxIdx = std::floor((_maxFinal[d] - _hcpOrigin[d] - offsets[s][d]) + epsilon);
      maxs[s][d] = _hcpOrigin[d] + offsets[s][d] + maxIdx;
    }
  }

  // Advance the sub-lattice that was just emitted.
  if (_hcpCurrentSeq >= 0 && _hcpCurrentSeq < 4 && _hcpActive[_hcpCurrentSeq]) {
    _hcpActive[_hcpCurrentSeq] =
        advanceSeq(_hcpSeq[_hcpCurrentSeq], mins[_hcpCurrentSeq],
                   maxs[_hcpCurrentSeq]) &&
        inBounds(_hcpSeq[_hcpCurrentSeq]);
  }

  // Emit the lexicographically smallest among all still-active cursors.
  int bestIdx = -1;
  for (int i = 0; i < 4; ++i) {
    if (!_hcpActive[i]) continue;
    if (bestIdx < 0 || lessLex(_hcpSeq[i], _hcpSeq[bestIdx]))
      bestIdx = i;
  }
  if (bestIdx >= 0) {
    _cur = _hcpSeq[bestIdx];
    _hcpCurrentSeq = bestIdx;
  } else {
    // All sub-lattices exhausted; set sentinel so allMax() returns true.
    _cur = _maxFinal;
  }
  return _cur;
}

// Sites of one cell on the planes x = 0 and x = 1/2, as (y, z) rows sorted by y.
static const std::vector<std::array<double, 2>> &cellRows(char lattice, int half) {
  using Rows = std::array<std::vector<std::array<double, 2>>, 2>;
  static const Rows bcc{{{{{0., 0.}}}, {{{.5, .5}}}}};
  static const Rows fcc{{{{{0., 0.}}, {{.5, .5}}}, {{{0., .5}}, {{.5, 0.}}}}};
  static const Rows hcp{{{{{0., 0.}}, {{2. / 3., .5}}}, {{{1. / 6., .5}}, {{.5, 0.}}}}};
  return (lattice == 'h' ? hcp : lattice == 'f' ? fcc : bcc)[half];
}

avi::Coords avi::NextExpected::periodicSite() const {
  const auto &row = cellRows(lattice, _walk[0] % 2)[_walk[2]];
  return Coords{{_min[0] + 0.5 * _walk[0], _min[1] + _walk[1] + row[0],
                 _min[2] + _walk[3] + row[1]}};
}

void avi::NextExpected::setPeriodic(Coords origin, std::array<int, 3> cells) {
  _min = origin;
  _cells = cells;
  _walk = {{0, 0, 0, 0}};
  _cur = periodicSite();
}

const avi::Coords &avi::NextExpected::nextPeriodic() {
  if (++_walk[3] >= _cells[2]) {
    _walk[3] = 0;
    if (++_walk[2] >= int(cellRows(lattice, _walk[0] % 2).size())) {
      _walk[2] = 0;
      if (++_walk[1] >= _cells[1]) {
        _walk[1] = 0;
        ++_walk[0];
      }
    }
  }
  if (allMax()) // sentinel after the last site
    for (int d = 0; d < 3; ++d) _cur[d] = _min[d] + _cells[d];
  else
    _cur = periodicSite();
  return _cur;
}

const avi::Coords &avi::NextExpected::next() {
  if (_cells[0] > 0) return nextPeriodic();
  return lattice == 'h' ? incrementHcp() : lattice == 'f' ? incrementFcc() : increment();
}
