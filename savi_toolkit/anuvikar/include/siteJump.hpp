#ifndef ANUVIKAR_SITE_JUMP_HPP
#define ANUVIKAR_SITE_JUMP_HPP

#include <helper.hpp>

namespace avi {
// Shared by the FCC Frank measurement and HCP site profiles. Each caller
// supplies the sheet centre, layer spacing and signed normal projection.
struct SiteJump {
  std::array<Coords, 3> sumP{}, sumM{};
  std::array<int, 3> nP{}, nM{};

  void add(const Coords &u, double z, double h, double band) {
    for (int i = 0; i < 3; ++i) {
      const double depth = (i + 1) * h;
      if (std::fabs(z - depth) < band * h) {
        ++nP[i];
        for (int t = 0; t < 3; ++t) sumP[i][t] += u[t];
      }
      if (std::fabs(z + depth) < band * h) {
        ++nM[i];
        for (int t = 0; t < 3; ++t) sumM[i][t] += u[t];
      }
    }
  }

  Coords meanDifference(int i) const {
    Coords diff{};
    if (nP[i] && nM[i])
      for (int t = 0; t < 3; ++t)
        diff[t] = sumP[i][t] / nP[i] - sumM[i][t] / nM[i];
    return diff;
  }
};
} // namespace avi
#endif
