/*!
 * @file
 * helper functions for general usage
 * */

#ifndef NEXTEXPECTED_ANUVIKAR_HPP
#define NEXTEXPECTED_ANUVIKAR_HPP

#include <helper.hpp>

namespace avi {
struct NextExpected {
private:
  Coords _min, _max, _minCur, _maxCur, _maxFinal;
  Coords _cur;
  std::array<Coords, 4> _hcpSeq{};
  std::array<bool, 4> _hcpActive{{false, false, false, false}};
  bool _hcpInit{false};
  int _hcpCurrentSeq{0};
  Coords _hcpOrigin{{0.0, 0.0, 0.0}};
  // Complete periodic lattice: x half-plane, y cell, row in that cell, z cell.
  std::array<int, 3> _cells{{0, 0, 0}};
  std::array<int, 4> _walk{{0, 0, 0, 0}};
  const Coords &nextPeriodic();
  Coords periodicSite() const;

public:
  NextExpected(Coords mn, Coords mx, Coords maxCur)
      : _min{mn}, _max{mx}, _cur{mn}, _minCur{mn}, _maxCur{maxCur},
        _maxFinal{mx} {}

  NextExpected(Coords mn, Coords mx, Coords maxCur, Coords maxFinal)
      : _min{mn}, _max{mx}, _cur{mn}, _minCur{mn}, _maxCur{maxCur},
        _maxFinal{maxFinal} {}

  void setHcpOrigin(Coords origin) { _hcpOrigin = origin; }

  NextExpected() = default;
  auto min() const { return _min; }
  auto max() const { return _max; }
  auto minCur() const { return _minCur; }
  auto maxCur() const { return _maxCur; }
  const Coords &cur() const { return _cur; }
  bool allMax() const {
    if (_cells[0] > 0) return _walk[0] >= 2 * _cells[0];
    constexpr auto epsilon = 1e-4; // std::numeric_limits<double>::epsilon();
    for (size_t i = 0; i < _cur.size(); i++) {
      if ((_cur[i] + epsilon) < _maxFinal[i])
        return false;
    }
    return true;
  }
  const Coords &increment();
  const Coords &incrementFcc();
  const Coords &incrementHcp();
  /// Walk every site of the periodic lattice from `origin`, in sorted order.
  void setPeriodic(Coords origin, std::array<int, 3> cells);
  /// Next expected site of `lattice` ('b', 'f' or 'h').
  const Coords &next();
  char lattice{'b'};
  int mode{0};
};
} // namespace avi
#endif
