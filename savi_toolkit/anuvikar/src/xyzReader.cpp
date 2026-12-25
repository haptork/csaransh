/*!
 * @file
 * functions to read parcas input file and xyz file and use other
 * functions to get the results and print them.
 * */

#include <string>
#include <vector>
#include <tuple>

#include <cluster2features.hpp>
#include <helper.hpp>
#include <xyzReader.hpp>

avi::lineStatus skipCoordDisplaced(const std::string &line) {
  auto first = std::find_if(begin(line), end(line),
                            [](int ch) { return !std::isspace(ch); });
  if (first == std::end(line))
    return avi::lineStatus::garbage; // possibly blank line
  auto second =
      std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
  std::string word{first, second};
  if (word == "ITEM:") {
    first = std::find_if(second, end(line), [](int ch) { return !std::isspace(ch); });
    second = std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    word = std::string{first, second};
    if (word == "ENTRIES") {
      return avi::lineStatus::frameBorder;
    }
  }
  return avi::lineStatus::garbage;
}

avi::xyzFileStatus avi::skipFrameDisplaced(avi::InputInfo &info, avi::ExtraInfo &extraInfo, std::istream &infile, avi::frameStatus fs) {
  using avi::Coords;
  avi::xyzFileStatus res;
  std::string line;
  avi::lineStatus ls;
  res = avi::xyzFileStatus::eof;
  while (std::getline(infile, line)) {
    ls = skipCoordDisplaced(line);
    if (ls == avi::lineStatus::frameBorder) {
      //if (fs != avi::frameStatus::prelude) {
        fs = avi::frameStatus::inFrame;
        res = avi::xyzFileStatus::reading;
      //}
      break;
    }
  }
  return res;
}

avi::xyzFileStatus avi::skipFrameAtoms(avi::InputInfo &info, avi::ExtraInfo &extraInfo, std::istream &infile, avi::frameStatus fs) {
  using avi::Coords;
  avi::xyzFileStatus res;
  std::string line;
  avi::lineStatus ls;
  res = avi::xyzFileStatus::eof;
  while (std::getline(infile, line)) {
    auto x = getCoord(line, fs, info, extraInfo);
    ls = std::get<0>(x);
    if (ls == avi::lineStatus::frameBorder) {
      //if (fs != avi::frameStatus::prelude) {
        fs = avi::frameStatus::inFrame;
        res = avi::xyzFileStatus::reading;
      //}
      break;
    }
  }
  return res;
}

std::tuple<avi::lineStatus, avi::Coords, std::vector<double>>
avi::getCoordGeneric(const std::string &line, const avi::frameStatus &fs, int columnStart, int ecStart, int ecEnd) {
  avi::Coords c{{0.,0.,0.}};
  std::vector<double> ec;
  auto first = std::begin(line);
  auto second = std::begin(line);
  auto curC = 1;
  for (; curC < columnStart; ++curC) {
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    if (first >= second) {
      return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
    }
    if (ecStart <= curC && ecEnd >= curC) {
      try {
        auto curVal = std::stod(std::string{first, second});
        ec.push_back(curVal);
      } catch (const std::invalid_argument &) {
        return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
      } catch (const std::out_of_range &) {
        return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
      }
    }
  }
  const auto maxTry = columnStart > 0 ? 3 : avi::maxColumnsTry;  // if column start is given then three index after that are coordinates else try max
  for (auto i = 0; i < maxTry; ++i) {
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });

    if (first >= second) {
      if (i > 2) return std::make_tuple(avi::lineStatus::inFrameCoords, c, ec);
      return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
    }
    try {
      auto curVal = std::stod(std::string{first, second});
      if (i > 2) {
        c[0] = c[1]; c[1] = c[2]; c[2] = curVal; 
      } else {
        c[i] = curVal;
      }
    } catch (const std::invalid_argument &) {
      if (i > 2) return std::make_tuple(avi::lineStatus::inFrameCoords, c, ec);
      return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
    } catch (const std::out_of_range &) {
      if (i > 2) return std::make_tuple(avi::lineStatus::inFrameCoords, c, ec);
      return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
    }
    curC++;
  }
  for (; curC <= ecEnd; curC++) {
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    if (first >= second) {
      return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
    }
    if (ecStart <= curC) {
      try {
        auto curVal = std::stod(std::string{first, second});
        ec.push_back(curVal);
      } catch (const std::invalid_argument &) {
        return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
      } catch (const std::out_of_range &) {
        return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
      }
    }
  }
  return std::make_tuple(avi::lineStatus::inFrameCoords, c, ec);
}

std::tuple<avi::lineStatus, avi::Coords, std::vector<double>>
avi::getCoordCdb(const std::string &line, const avi::frameStatus &fs,
             const std::string &substrate, int columnStart, int ecStart, int ecEnd) {
  using avi::lineStatus;
  avi::Coords c{{0.,0.,0.}};
  std::vector<double> ec;
  auto first = std::find_if(begin(line), end(line),
                            [](int ch) { return !std::isspace(ch); });
  if (first == std::end(line))
    return std::make_tuple(lineStatus::garbage, c, ec); // possibly blank line
  auto second =
      std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
  std::string word{first, second};
  if (word.size() != substrate.size()) {
    // we can return garbage here and continue with adding in the same frame
    // however frameBorder is assumed for anything else to handle the files with
    // multiple frames.
    return std::make_tuple(lineStatus::frameBorder, c, ec);
  }
  for (auto i = 0; i < word.size(); i++) {
    if (std::tolower(word[i]) != std::tolower(substrate[i])) {
      // we can return garbage here ...
      return std::make_tuple(lineStatus::frameBorder, c, ec);
    }
  }
  if (columnStart <= 1) columnStart = 2;
  for (int i = 1; i < columnStart; ++i) {
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    if (first >= second) return std::make_tuple(lineStatus::garbage, c, ec);
  }
  for (int i = 0; i < 3 && first < second; ++i) {
    try {
      c[i] = std::stod(std::string{first, second});
    } catch (const std::invalid_argument &) {
      return std::make_tuple(lineStatus::garbage, c, ec);
    } catch (const std::out_of_range &) {
      return std::make_tuple(lineStatus::garbage, c, ec);
    }
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    if (first >= second && i < 2) return std::make_tuple(lineStatus::garbage, c, ec);
  }
  int curC = columnStart + 3;
  for (; curC <= ecEnd; curC++) {
    if (ecStart <= curC) {
      try {
        auto curVal = std::stod(std::string{first, second});
        //std::cout << "curC, val:" << curC << ", " << curVal << '\n';
        ec.push_back(curVal);
      } catch (const std::invalid_argument &) {
        return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
      } catch (const std::out_of_range &) {
        return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
      }
    }
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    if (first >= second) {
      return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
    }
  }
  return std::make_tuple(lineStatus::inFrameCoords, c, ec);
}

std::tuple<avi::lineStatus, avi::Coords, std::vector<double>>
avi::getCoord(const std::string &line, const avi::frameStatus &fs,
                   const avi::InputInfo &info,
                   const avi::ExtraInfo &extraInfo) {
  return (info.xyzFileType == avi::XyzFileType::cascadesDbLikeCols)
             ? getCoordCdb(line, fs, extraInfo.substrate, info.xyzColumnStart, info.extraColumnStart, info.extraColumnEnd)
             : (info.xyzFileType == avi::XyzFileType::lammpsWithStdHeader)
                   ? getCoordLammps(line, fs, info.xyzColumnStart, info.extraColumnStart, info.extraColumnEnd)
                   : (info.xyzFileType == avi::XyzFileType::parcasWithStdHeader)
                      ? getCoordParcas(line, fs, info.xyzColumnStart, info.extraColumnStart, info.extraColumnEnd)
                      : getCoordGeneric(line, fs, info.xyzColumnStart, info.extraColumnStart, info.extraColumnEnd);
}

/*
preconditions:
 -if extra columns are needed then xyzStartCol can not be 0 (auto)
*/
std::tuple<avi::lineStatus, avi::Coords, std::vector<double>>
avi::getCoordLammps(const std::string &line,
                         const avi::frameStatus &fs, int columnStart, int ecStart, int ecEnd) {
  avi::Coords c{{0.,0.,0.}};
  std::vector<double> ec;
  auto first = std::find_if(begin(line), end(line),
                            [](int ch) { return !std::isspace(ch); });
  if (first == std::end(line))
    return std::make_tuple(avi::lineStatus::garbage,
                          c, ec); // possibly blank line
  auto second =
      std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
  std::string word{first, second};
  if (word == "ITEM:" || word == "TIMESTEP:") {
    return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
  }
  if (fs != avi::frameStatus::inFrame) { // Not checking always in favor of
                                              // efficiency but if the xyz file
                                              // has more than a single frame it
                                              // will be a mess
    auto first_temp = first;
    auto second_temp = second;
    while (first_temp != std::end(line) && first_temp < second_temp) {
      std::string word{first_temp, second_temp};
      if (word == "ITEM:" || word == "TIMESTEP:")
        return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
      first_temp = std::find_if(second_temp, end(line),
                                [](int ch) { return !std::isspace(ch); });
      second_temp = std::find_if(first_temp, end(line),
                                 [](int ch) { return std::isspace(ch); });
    }
  }
  auto curC = 1;
  for (; curC < columnStart; ++curC) {
    if (ecStart <= curC && ecEnd >= curC) {
      try {
        auto curVal = std::stod(std::string{first, second});
        ec.push_back(curVal);
      } catch (const std::invalid_argument &) {
        return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
      } catch (const std::out_of_range &) {
        return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
      }
    }
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    if (first >= second) {
      return std::make_tuple(avi::lineStatus::garbage, c, ec);
    }
  }
  auto maxTry = columnStart > 0 ? 3 : avi::maxColumnsTry;  // if column start is given then three index after that are coordinates else try max
  auto coordColumn = 0;
  for (auto i = 0; i < maxTry && first < second; ++i) {
    try {
      auto curVal = std::stod(std::string{first, second});
      if (coordColumn > 2) {
        c[0] = c[1]; c[1] = c[2]; c[2] = curVal; 
      } else {
        c[coordColumn] = curVal;
      }
      coordColumn++;
    } catch (const std::invalid_argument &) {
      coordColumn = 0;
    } catch (const std::out_of_range &) {
      coordColumn = 0;
    }
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    curC++;
  }
  if (coordColumn <= 2) return std::make_tuple(avi::lineStatus::garbage, c, ec);
  for (; curC <= ecEnd; curC++) {
    if (ecStart <= curC) {
      try {
        auto curVal = std::stod(std::string{first, second});
        ec.push_back(curVal);
      } catch (const std::invalid_argument &) {
        return std::make_tuple(avi::lineStatus::garbage, c, ec);
      } catch (const std::out_of_range &) {
        return std::make_tuple(avi::lineStatus::garbage, c, ec);
      }
    }
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    if (first >= second && curC < ecEnd) {
      return std::make_tuple(avi::lineStatus::garbage, c, ec);
    }
  }
  return std::make_tuple(avi::lineStatus::coords, c, ec);
  
}

std::tuple<avi::lineStatus, avi::Coords, std::vector<double>>
avi::getCoordParcas(const std::string &line,
                         const avi::frameStatus &fs, int columnStart, int ecStart, int ecEnd) {
  avi::Coords c{{0.,0.,0.}};
  std::vector<double> ec;
  auto first = std::find_if(begin(line), end(line),
                            [](int ch) { return !std::isspace(ch); });
  if (first == std::end(line))
    return std::make_tuple(avi::lineStatus::garbage,
                          c, ec); // possibly blank line
  if (std::isdigit(*first) && columnStart != 1)
    return std::make_tuple(avi::lineStatus::garbage,
                          c, ec); // possibly first line with frame number
  auto second =
      std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
  std::string word{first, second};
  if (word == "Frame" || word == "boxsize") {
    return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
  }
  if (columnStart == 0) columnStart = 2;
  auto curC = 2;
  for (; curC < columnStart; ++curC) {
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    if (first >= second) {
      return std::make_tuple(avi::lineStatus::garbage, c, ec);
    }
    if (ecStart <= curC && ecEnd >= curC) {
      try {
        auto curVal = std::stod(std::string{first, second});
        ec.push_back(curVal);
      } catch (const std::invalid_argument &) {
        return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
      } catch (const std::out_of_range &) {
        return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
      }
    }
  }
  int start = 0;
  if (columnStart == 1) {
    try {
      c[0] = std::stod(word);
    } catch (const std::invalid_argument &) {
      return std::make_tuple(avi::lineStatus::garbage, c, ec);
    } catch (const std::out_of_range &) {
      return std::make_tuple(avi::lineStatus::garbage, c, ec);
    }
    start = 1;
  }
  auto maxTry = 3;  // three index after column start
  int colN = start;
  for (; colN < maxTry; ++colN) {
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    curC++;
    if (first >= second) break;
    try {
      auto curVal = std::stod(std::string{first, second});
      if (colN > 2) {
        c[0] = c[1]; c[1] = c[2]; c[2] = curVal; 
      } else {
        c[colN] = curVal;
      }
    } catch (const std::invalid_argument &) {
      return std::make_tuple(avi::lineStatus::garbage, c, ec);
    } catch (const std::out_of_range &) {
      return std::make_tuple(avi::lineStatus::garbage, c, ec);
    }
  }
  if (colN <= 2) return std::make_tuple(avi::lineStatus::garbage, c, ec);
  for (; curC <= ecEnd; curC++) {
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    if (first >= second) {
      return std::make_tuple(avi::lineStatus::garbage, c, ec);
    }
    if (ecStart <= curC) {
      try {
        auto curVal = std::stod(std::string{first, second});
        ec.push_back(curVal);
      } catch (const std::invalid_argument &) {
        return std::make_tuple(avi::lineStatus::garbage, c, ec);
      } catch (const std::out_of_range &) {
        return std::make_tuple(avi::lineStatus::garbage, c, ec);
      }
    }
  }
  return std::make_tuple(avi::lineStatus::coords, c, ec);
}

/*
preconditions:
 -if extra columns are needed then xyzStartCol can not be 0 (auto)
*/
bool avi::getBoxLammps(std::istream &infile, avi::InputInfo &info) {
  avi::frameStatus bfs = avi::frameStatus{avi::frameStatus::prelude};
  avi::Coords res{{0.,0.,0.}};
  int curIndex = 0;
  std::string line{};
  while(std::getline(infile, line)) {
    auto first = std::find_if(begin(line), end(line),
                              [](int ch) { return !std::isspace(ch); });
    if (first == std::end(line)) continue;
    auto second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    std::string word{first, second};
    if (word == "ITEM:") {
      first = std::find_if(second, end(line), [](int ch) { return !std::isspace(ch); });
      second = std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
      word = std::string{first, second};
      if (word == "BOX") {
        bfs = avi::frameStatus::inFrame;
      }
      continue;
    }
    if (bfs == avi::frameStatus::inFrame) {
      double bounds[2];
      int curC = 0;
      for (; curC < 2; ++curC) {
          try {
            auto curVal = std::stod(std::string{first, second});
            bounds[curC] = curVal;
          } catch (const std::invalid_argument &) {
            break;
          } catch (const std::out_of_range &) {
            break;
          }
          first = std::find_if(second, end(line),
                             [](int ch) { return !std::isspace(ch); });
          second =
              std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
          if (first >= second) {
            curC += 1;
            break;
          }
      }
      //std::cout << "Inside finding box: " << curC << " -- " << bounds[0] << std::endl;
      if (curC == 2) { // success
        res[curIndex] = bounds[1] - bounds[0];
        info.boxMin[curIndex] = bounds[0];
        info.boxMax[curIndex] = bounds[1];
        curIndex++;
	      if (curIndex > 2) break;
      } else {
	      break;
      }
    }
  }
  if (res[0] > 1e-4 && res[1] > 1e-4 && res[2] > 1e-4) {
    info.boxSizeX = res[0];
    info.boxSizeY = res[1];
    info.boxSizeZ = res[2];
    double latC = 0;
    int nLat = 0;
    if (info.latticeConst <= avi::invars::epsilon) {
      if (info.ncellX > 0) { latC += res[0] / info.ncellX; nLat += 1; }
      if (info.ncellY > 0) { latC += res[1] / info.ncellY; nLat += 1; }
      if (info.ncellZ > 0) { latC += res[2] / info.ncellZ; nLat += 1; }
      if (latC > 1e-4) info.latticeConst = (latC / nLat);
    }
  }
  //std::cout << info.boxSizeX << ", " << info.ncellX << std::endl;
  return (bfs == avi::frameStatus::inFrame);
}

std::tuple<avi::lineStatus, std::array<avi::Coords, 2>, std::vector<double>>
avi::getCoordDisplaced(const std::string &line, int ecStart, int ecEnd) {
  std::array<avi::Coords, 2> c;
  std::vector<double> ec; // extra columns
  auto first = std::find_if(begin(line), end(line),
                            [](int ch) { return !std::isspace(ch); });
  if (first == std::end(line))
    return std::make_tuple(avi::lineStatus::garbage,
                          c, ec); // possibly blank line
  auto second =
      std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
  std::string word{first, second};
  if (word == "ITEM:") {
    first = std::find_if(second, end(line), [](int ch) { return !std::isspace(ch); });
    second = std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    word = std::string{first, second};
    if (word == "ENTRIES") {
      return std::make_tuple(avi::lineStatus::frameBorder, c, ec);
    } else {
      return std::make_tuple(avi::lineStatus::garbage, c, ec);
    }
  }
  for (auto j = 0; j < 2; ++j) {
    c[j] = avi::Coords{{0.0,0.0,0.0}};
    for (auto i = 0; i < 3; ++i) {
      first = std::find_if(second, end(line),
                           [](int ch) { return !std::isspace(ch); });
      second = std::find_if(first, end(line),
                            [](int ch) { return std::isspace(ch); });
      if (first >= second)
        return std::make_tuple(avi::lineStatus::garbage, c, ec);
      try {
        c[j][i] = std::stod(std::string{first, second});
      } catch (const std::invalid_argument &) {
        return std::make_tuple(avi::lineStatus::garbage, c, ec);
      } catch (const std::out_of_range &) {
        return std::make_tuple(avi::lineStatus::garbage, c, ec);
      }
    }
  }
  auto curC = 1;
  if (ecStart == -2) ecStart = 1;
  if ((ecStart > 0 && ecEnd == -1) || ecEnd == -2) ecEnd = 9999;
  for (; curC <= ecEnd; curC++) {
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    if (first >= second) {
      if (ecStart == 1 && ecEnd == 9999) {
        return std::make_tuple(avi::lineStatus::coords, c, ec);
      } else {
        return std::make_tuple(avi::lineStatus::garbage, c, ec);
      }
    }
    if (ecStart <= curC) {
      try {
        auto curVal = std::stod(std::string{first, second});
        ec.push_back(curVal);
      } catch (const std::invalid_argument &) {
        return std::make_tuple(avi::lineStatus::garbage, c, ec);
      } catch (const std::out_of_range &) {
        return std::make_tuple(avi::lineStatus::garbage, c, ec);
      }
    }
  }
  return std::make_tuple(avi::lineStatus::coords, c, ec);
}
