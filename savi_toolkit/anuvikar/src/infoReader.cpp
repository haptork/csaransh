#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>

#include <helper.hpp>
#include <infoReader.hpp>
#include <printJson.hpp>
#include <results.hpp>
#include <xyz2defects.hpp>

// Forward declarations for helper functions
std::array<std::string, 2> separateDirAndFile(std::string path);
std::array<std::string, 2> separateFileAndExt(std::string fname);

std::tuple<avi::ErrorStatus, avi::InputInfo, avi::ExtraInfo>
avi::cookInfos(std::string xyzfileName, avi::infoFrom infoStatus) {
  std::string infileName, tag;
  auto es = avi::ErrorStatus::noError;
  auto info = InputInfo{};
  auto extraInfo = ExtraInfo{};
  auto isInfo = true;
  if (infoStatus == infoFrom::stdinOrFile || infoStatus == infoFrom::file) {
    std::tie(infileName, tag) = avi::getInfileFromXyzfile(xyzfileName);
    if (!infileName.empty()) {
      bool status;
      avi::XyzFileType sc{avi::XyzFileType::generic};
      std::tie(sc, status) = avi::getSimulationCode(infileName);
      if (status) {
        std::tie(info, extraInfo, isInfo) =
            (sc == avi::XyzFileType::parcasWithStdHeader)
                ? avi::extractInfoParcas(infileName, tag)
                : avi::extractInfoLammps(infileName, tag);
        if (isInfo) {
          info.xyzFilePath = xyzfileName;
          info.xyzFileType = sc;
          return std::make_tuple(avi::ErrorStatus::noError, info, extraInfo);
        } else {
          es = avi::ErrorStatus::InputFileincomplete;
        }
      } else {
        es = avi::ErrorStatus::unknownSimulator;
      }
    } else {
      es = avi::ErrorStatus::inputFileMissing;
    }
  }
  if (infoStatus == infoFrom::stdinOrFile || infoStatus == infoFrom::stdin) {
    std::tie(info, extraInfo, isInfo) = avi::infoFromStdIn();
    // Ensure fallback-to-stdin mode still processes the CLI XYZ argument.
    info.xyzFilePath = xyzfileName;
    if (!isInfo) {
      if (es == avi::ErrorStatus::noError) {
        es = avi::ErrorStatus::unknownError;
      } else {
        es = avi::ErrorStatus::noError;
      }
    }
    return std::make_tuple(avi::ErrorStatus::noError, info, extraInfo);
  }
  return std::make_tuple(es, info, extraInfo);
  // if (isDefaultInfo) Logger::inst().log_info("Found input file " +
  // infileName);
}

std::tuple<avi::ErrorStatus, avi::InputInfo, avi::ExtraInfo>
avi::cookInfos(std::string xyzfileName, std::string inputFileName) {
  auto es = avi::ErrorStatus::noError;
  auto info = InputInfo{};
  auto extraInfo = ExtraInfo{};
  auto isInfo = true;

  if (inputFileName.empty()) {
    // No input file specified, fall back to the auto-detection method
    return avi::cookInfos(xyzfileName, avi::infoFrom::stdinOrFile);
  }

  // Use the explicitly specified input file
  bool status;
  avi::XyzFileType sc{avi::XyzFileType::generic};
  std::tie(sc, status) = avi::getSimulationCode(inputFileName);

  if (!status) {
    return std::make_tuple(avi::ErrorStatus::unknownSimulator, info, extraInfo);
  }

  // Extract base filename without extension for tag
  auto dirFile = separateDirAndFile(xyzfileName);
  auto fnameExt = separateFileAndExt(dirFile[1]);
  auto tag = fnameExt[0];

  std::tie(info, extraInfo, isInfo) =
      (sc == avi::XyzFileType::parcasWithStdHeader)
          ? avi::extractInfoParcas(inputFileName, tag)
          : avi::extractInfoLammps(inputFileName, tag);

  if (!isInfo) {
    return std::make_tuple(avi::ErrorStatus::InputFileincomplete, info,
                           extraInfo);
  }

  info.xyzFilePath = xyzfileName;
  info.xyzFileType = sc;

  return std::make_tuple(avi::ErrorStatus::noError, info, extraInfo);
}

std::array<std::string, 2> separateDirAndFile(std::string path) {
  std::size_t dirPos = path.find_last_of("/");
  std::string dir{""};
  std::string file = path;
  if (dirPos != std::string::npos) {
    dir = path.substr(0, dirPos);
    file = path.substr(dirPos + 1);
  }
  return std::array<std::string, 2>{{dir, file}};
}

std::array<std::string, 2> separateFileAndExt(std::string path) {
  std::size_t extPos = path.find_last_of(".");
  std::string fname;
  if (extPos != std::string::npos)
    fname = path.substr(0, extPos);
  else
    return std::array<std::string, 2>{{path, fname}};
  std::string ext = path.substr(extPos + 1);
  return std::array<std::string, 2>{{fname, ext}};
}

std::pair<std::string, std::string>
avi::getInfileFromXyzfile(std::string xyzfile) {
  auto dirFile = separateDirAndFile(xyzfile);
  auto fnameExt = separateFileAndExt(dirFile[1]);
  auto addum = (dirFile[0].length() > 0) ? "/" : "";
  auto origFnameExt = dirFile[1];
  auto origFname = fnameExt[0];
  avi::replaceStr(dirFile[1], "fpos", "md");
  avi::replaceStr(fnameExt[0], "fpos", "md");
  auto filePaths = std::array<std::string, 7>{
      {dirFile[0] + addum + fnameExt[0] + ".in",
       dirFile[0] + addum + dirFile[1] + ".in",
       dirFile[0] + addum + origFnameExt + ".in",
       dirFile[0] + addum + origFname + ".in", dirFile[0] + addum + "avi.in",
       "avi.in", dirFile[0] + addum + "common_input.in"}};
  for (const auto &filePath : filePaths) {
    std::ifstream infile(filePath);
    if (!infile.bad() && infile.is_open()) {
      infile.close();
      return std::make_pair(filePath, origFnameExt);
    }
    if (infile.is_open())
      infile.close();
  }
  return std::make_pair(std::string{}, origFnameExt);
}

// extract information from input file
std::tuple<avi::InputInfo, avi::ExtraInfo, bool>
avi::extractInfoLammps(std::string fpath, std::string ftag) {
  std::ifstream infile(fpath);
  avi::InputInfo mainInfo;
  avi::ExtraInfo extraInfo;
  if (infile.bad() || !infile.is_open()) {
    return std::make_tuple(mainInfo, extraInfo, false);
  }
  std::string line;
  int xyzrec{0};
  bool careAboutAngles = false;
  auto isOrigin = 0;
  avi::Coords velocity{{0.0, 0.0, 0.0}};
  while (std::getline(infile, line)) {
    auto eq =
        std::find_if(begin(line), end(line), [](int ch) { return ch == '='; });
    if (eq != std::end(line)) {
      auto cmd = trim(std::string{std::begin(line), eq});
      ++eq;
      auto val = removeParcasComments(trim(std::string{eq, std::end(line)}));
      if (cmd == "substrate") {
        extraInfo.substrate = val;
      } else if (cmd == "isPerfect" || cmd == "is_perfect") {
        mainInfo.isPerfect = std::stoi(val);
      } else if (cmd == "isRef" || cmd == "is_ref") {
        mainInfo.isRef = std::stoi(val);
      } else if (cmd == "refXyzFilePath" || cmd == "ref_xyz_file_path") {
        mainInfo.refXyzFilePath = val;
      } else if (cmd == "boxSizeX" || cmd == "box_size_x") {
        mainInfo.boxSizeX = std::stod(val);
      } else if (cmd == "boxSizeY" || cmd == "box_size_y") {
        mainInfo.boxSizeY = std::stod(val);
      } else if (cmd == "boxSizeZ" || cmd == "box_size_z") {
        mainInfo.boxSizeZ = std::stod(val);
      } else if (cmd == "boxSize" || cmd == "box_size") {
        mainInfo.boxSizeX = std::stod(val);
        mainInfo.boxSizeY = std::stod(val);
        mainInfo.boxSizeZ = std::stod(val);
      } else if (cmd == "latticeConstant" || cmd == "lattice_const" || cmd == "lat_param") {
        mainInfo.latticeConst = std::stod(val);
      } else if (cmd == "latticeConstantC" || cmd == "c" || cmd == "lattice_const_c" || cmd == "lat_param_c") {
        mainInfo.latticeConstC = std::stod(val);
      } else if (cmd == "covera" || cmd == "c_over_a" || cmd == "ca_ratio") {
        mainInfo.covera = std::stod(val);
      } else if (cmd == "ncellX" || cmd == "n_cells_x") {
        mainInfo.ncellX = std::stoi(val);
      } else if (cmd == "ncellY" || cmd == "n_cells_y") {
        mainInfo.ncellY = std::stoi(val);
      } else if (cmd == "ncellZ" || cmd == "n_cells_z") {
        mainInfo.ncellZ = std::stoi(val);
      } else if (cmd == "ncell" || cmd == "n_cells") {
        mainInfo.ncellX = std::stoi(val);
        if (mainInfo.ncellY < 0)
          mainInfo.ncellY = mainInfo.ncellX;
        if (mainInfo.ncellZ < 0)
          mainInfo.ncellZ = mainInfo.ncellX;
      } else if (cmd == "recen" || cmd == "pka_energy") {
        extraInfo.energy = std::stod(val);
      } else if (cmd == "xrec" || cmd == "pka_x") {
        extraInfo.xrec = std::stod(val);
        xyzrec++;
      } else if (cmd == "yrec" || cmd == "pka_y") {
        extraInfo.yrec = std::stod(val);
        xyzrec++;
      } else if (cmd == "zrec" || cmd == "pka_z") {
        extraInfo.zrec = std::stod(val);
        xyzrec++;
      } else if (cmd == "vx" || cmd == "pka_vx") {
        velocity[0] = std::stod(val);
        careAboutAngles = true;
      } else if (cmd == "vy" || cmd == "pka_vy") {
        velocity[1] = std::stod(val);
        careAboutAngles = true;
      } else if (cmd == "vz" || cmd == "pka_vz") {
        velocity[2] = std::stod(val);
        careAboutAngles = true;
      } else if (cmd == "offset") {
        mainInfo.originX = std::stod(val);
        mainInfo.originY = std::stod(val);
        mainInfo.originZ = std::stod(val);
        isOrigin = 3;
      } else if (cmd == "offsetX" || cmd == "origin_x") {
        mainInfo.originX = std::stod(val);
        isOrigin++;
      } else if (cmd == "offsetY" || cmd == "origin_y") {
        mainInfo.originY = std::stod(val);
        isOrigin++;
      } else if (cmd == "offsetZ" || cmd == "origin_z") {
        mainInfo.originZ = std::stod(val);
        isOrigin++;
      } else if (cmd == "temp") {
        mainInfo.temperature = std::stod(val);
      } else if (cmd == "es") {
        extraInfo.es = (val == "true" || val == "yes");
      } else if (cmd == "offsetToUse") {
        if (val == "0")
          mainInfo.originType = 0;
        if (val == "1")
          mainInfo.originType = 1;
        if (val == "2")
          mainInfo.originType = 2;
      } else if (cmd == "author") {
        extraInfo.author = val;
      } else if (cmd == "potentialUsed" || cmd == "potential_used") {
        extraInfo.potentialUsed = val;
      } else if (cmd == "xColumn" || cmd == "xyz_column_start") {
        mainInfo.xyzColumnStart = std::stoi(val);
      } else if (cmd == "structure") {
        mainInfo.structure = val;
      } else if (cmd == "frameStart" || cmd == "frame_start") {
        mainInfo.frameStart = std::stoi(val);
      } else if (cmd == "frameEnd" || cmd == "frame_end") {
        mainInfo.frameEnd = std::stoi(val);
      } else if (cmd == "framePeriod" || cmd == "frame_period") {
        mainInfo.framePeriod = std::stoi(val);
      } else if (cmd == "extraColumn" || cmd == "extra_column_start") {
        if (mainInfo.extraColumnStart == -1) { // start only
          mainInfo.extraColumnStart = std::stoi(val);
          mainInfo.extraColumnEnd = mainInfo.extraColumnStart;
        } else {
          mainInfo.extraColumnEnd = std::stoi(val);
          ;
        }
      } else if (cmd == "rectheta" || cmd == "pka_theta") {
        extraInfo.rectheta = std::stod(val);
      } else if (cmd == "recphi" || cmd == "pka_phi") {
        extraInfo.recphi = std::stod(val);
      }
      /*
            } else if (cmd == "latConstToUse") {
              if (val == "0") mainInfo.latConstType = 0;
              if (val == "1") mainInfo.latConstType = 1;
              if (val == "2") mainInfo.latConstType = 2;
      */
    }
  }
  infile.close();
  if (isOrigin == 3)
    mainInfo.originType = 0;
  extraInfo.isPkaGiven = (xyzrec >= 3) ? true : false;
  if (mainInfo.ncellX > 0 && mainInfo.isPerfect) {
    mainInfo.boxSizeX = mainInfo.latticeConst * mainInfo.ncellX;
    mainInfo.boxSizeY = mainInfo.latticeConst * mainInfo.ncellY;
    mainInfo.boxSizeZ = mainInfo.latticeConst * mainInfo.ncellZ;
  }
  if (mainInfo.xyzColumnStart == -1 && mainInfo.extraColumnStart > -1) {
    return std::make_tuple(mainInfo, extraInfo, false);
  }
  extraInfo.infile = fpath;
  extraInfo.rectheta =
      (careAboutAngles) ? std::atan(velocity[1] / velocity[0]) : 0.0;
  extraInfo.recphi =
      (careAboutAngles) ? std::atan(velocity[2] / velocity[0]) : 0.0;
  return std::make_tuple(mainInfo, extraInfo, true);
}

std::string readStr(std::string msg) {
  std::string buffer;
  std::cout << msg;
  std::getline(std::cin, buffer);
  return buffer;
}

template <size_t N>
std::pair<bool, std::array<double, N>> readAr(std::string msg) {
  auto line = readStr(msg);
  std::array<double, N> res;
  if (line.empty())
    return std::make_pair(false, res);
  auto first = std::find_if(begin(line), end(line),
                            [](int ch) { return !std::isspace(ch); });
  if (first == std::end(line))
    return std::make_pair(false, res); // possibly blank line
  auto second =
      std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
  try {
    res[0] = std::stod(std::string{first, second});
    for (int i = 1; i < N; ++i)
      res[i] = res[0];
  } catch (const std::invalid_argument &) {
    return std::make_pair(false, res);
  } catch (const std::out_of_range &) {
    return std::make_pair(false, res);
  }
  for (int i = 1; i < N; ++i) {
    first = std::find_if(second, end(line),
                         [](int ch) { return !std::isspace(ch); });
    second =
        std::find_if(first, end(line), [](int ch) { return std::isspace(ch); });
    if (first >= second)
      return std::make_pair(true, res);
    try {
      res[i] = std::stod(std::string{first, second});
    } catch (const std::invalid_argument &) {
      return std::make_pair(false, res);
    } catch (const std::out_of_range &) {
      return std::make_pair(false, res);
    }
  }
  return std::make_pair(true, res);
}

double readDouble(std::string msg) {
  auto buffer = readStr(msg);
  if (buffer.empty())
    return 0.0;
  double res = 0.0;
  try {
    res = std::stod(buffer);
  } catch (const std::invalid_argument &) {
    std::cout << "Input is not valid number.";
    buffer.clear();
  } catch (const std::out_of_range &) {
    std::cout << "Input is not valid number.";
    buffer.clear();
  }
  return res;
}

int readInt(std::string msg) {
  auto buffer = readStr(msg);
  if (buffer.empty())
    return 0;
  int res = 0;
  try {
    res = std::stoi(buffer);
  } catch (const std::invalid_argument &) {
    std::cout << "Input is not valid number.";
    buffer.clear();
  } catch (const std::out_of_range &) {
    std::cout << "Input is not valid number.";
    buffer.clear();
  }
  return res;
}

std::string toLowerStr(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

bool parseBoolWithDefault(const std::string &raw, bool defaultVal) {
  auto v = toLowerStr(avi::trim(raw));
  if (v.empty()) return defaultVal;
  if (v == "y" || v == "yes" || v == "true" || v == "1") return true;
  if (v == "n" || v == "no" || v == "false" || v == "0") return false;
  std::cout << "Input is not a valid boolean. Using default.\n";
  return defaultVal;
}

avi::XyzFileType parseXyzType(const std::string &raw) {
  auto v = toLowerStr(avi::trim(raw));
  if (v.empty()) return avi::XyzFileType::generic;
  // Backward compatibility with old numeric prompt values.
  if (v == "1") return avi::XyzFileType::generic;
  if (v == "2" || v == "lammps" || v == "lammps-xyz" || v == "lammps_with_std_header")
    return avi::XyzFileType::lammpsWithStdHeader;
  if (v == "3" || v == "parcas" || v == "parcas_with_std_header")
    return avi::XyzFileType::parcasWithStdHeader;
  if (v == "4" || v == "cascadesdb" || v == "cascadesdblikecols" || v == "cascades_db_like_cols")
    return avi::XyzFileType::cascadesDbLikeCols;
  if (v == "5" || v == "displaced" || v == "lammps-disp" || v == "lammps_displaced_compute")
    return avi::XyzFileType::lammpsDisplacedCompute;
  std::cout << "Input xyz_file_type is not recognized. Using default: generic.\n";
  return avi::XyzFileType::generic;
}

std::tuple<avi::InputInfo, avi::ExtraInfo, bool> avi::infoFromStdIn() {
  avi::InputInfo mainInfo;
  avi::ExtraInfo extraInfo;
  std::string buffer;
  std::cout << "\rInput file missing. Please provide simulation details.\n";
  std::cout << "Press Enter to use the default value shown in brackets.\n";

  mainInfo.isRef =
      parseBoolWithDefault(readStr("Is first frame a reference frame? [n]: "), false);

  // Lattice constant is now optional: can be auto-derived from box dims or
  // coordinate histograms.  Prompt with [auto] and accept empty input.
  {
    std::string msg = mainInfo.isRef
        ? "Lattice constant [auto]: "
        : "Lattice constant [auto from box/histogram]: ";
    buffer = readStr(msg);
    if (!buffer.empty()) {
      try {
        mainInfo.latticeConst = std::stod(buffer);
      } catch (const std::invalid_argument &) {
        std::cout << "Input is not a valid number. Will auto-estimate.\n";
      } catch (const std::out_of_range &) {
        std::cout << "Input is not a valid number. Will auto-estimate.\n";
      }
    }
    // latticeConst stays -1 → auto-estimated in getAtomsTime
  }

  std::cout << "Optional details (press Enter to skip / use auto):\n";
  auto structure = readStr("Crystal structure (bcc/fcc/hcp) [bcc]: ");
  if (!structure.empty()) mainInfo.structure = structure;

  // For HCP: c lattice constant (auto-derived from box if not given).
  if (mainInfo.structure[0] == 'h') {
    buffer = readStr("HCP c lattice constant [auto]: ");
    if (!buffer.empty()) {
      try {
        mainInfo.latticeConstC = std::stod(buffer);
      } catch (...) {
        std::cout << "Input is not a valid number. Will auto-estimate.\n";
      }
    }
  }

  auto origin = readAr<3>("Simulation origin offset x y z [auto]: ");
  mainInfo.originType = origin.first ? 0 : 1;
  if (origin.first) {
    mainInfo.originX = origin.second[0];
    mainInfo.originY = origin.second[1];
    mainInfo.originZ = origin.second[2];
  }
  auto substrate = readStr("Material / substrate symbol (e.g. W, Fe): ");
  if (!substrate.empty()) extraInfo.substrate = substrate;
  extraInfo.energy = readDouble("PKA energy in keV [0]: ");
  mainInfo.temperature = readDouble("Temperature in K [0]: ");
  extraInfo.author = readStr("Author name [blank]: ");
  extraInfo.potentialUsed = readStr("Interatomic potential used [blank]: ");
  extraInfo.es = parseBoolWithDefault(
      readStr("Electronic stopping enabled? [y]: "), true);

  std::cout << "Simulation code / XYZ format options:\n";
  std::cout << "  1) generic\n";
  std::cout << "  2) lammps\n";
  std::cout << "  3) parcas\n";
  std::cout << "  4) cascadesDb\n";
  std::cout << "  5) displaced\n";
  mainInfo.xyzFileType = parseXyzType(readStr(
      "Choose simulation code (name or number) [1]: "));
  buffer = readStr("Column index where x starts (1-based; x y z are consecutive) [auto]: ");
  if (!buffer.empty()) {
    try {
      mainInfo.xyzColumnStart = std::stoi(buffer);
    } catch (const std::invalid_argument &) {
      std::cout << "Input is not a valid integer. Using default -1.\n";
      mainInfo.xyzColumnStart = -1;
    } catch (const std::out_of_range &) {
      std::cout << "Input is not a valid integer. Using default -1.\n";
      mainInfo.xyzColumnStart = -1;
    }
  } else {
    mainInfo.xyzColumnStart = -1;
  }

  buffer = readStr("Extra data start column [none]: ");
  if (!buffer.empty()) {
    try {
      mainInfo.extraColumnStart = std::stoi(buffer);
      auto ecEnd = readStr("Extra data end column [same as start]: ");
      if (ecEnd.empty()) {
        mainInfo.extraColumnEnd = mainInfo.extraColumnStart;
      } else {
        mainInfo.extraColumnEnd = std::stoi(ecEnd);
      }
    } catch (const std::invalid_argument &) {
      std::cout << "Invalid extra column value. Ignoring extra columns.\n";
      mainInfo.extraColumnStart = -1;
      mainInfo.extraColumnEnd = -1;
    } catch (const std::out_of_range &) {
      std::cout << "Invalid extra column value. Ignoring extra columns.\n";
      mainInfo.extraColumnStart = -1;
      mainInfo.extraColumnEnd = -1;
    }
  }
  return std::make_tuple(mainInfo, extraInfo, true);
}

// extract information from input file
std::tuple<avi::InputInfo, avi::ExtraInfo, bool>
avi::extractInfoParcas(std::string fpath, std::string ftag) {
  std::ifstream infile(fpath);
  avi::InputInfo mainInfo;
  avi::ExtraInfo extraInfo;
  if (!infile.bad() && infile.is_open()) {
    std::string line;
    auto count = 0;
    while (std::getline(infile, line)) {
      auto i = line.find('=');
      if (i == 9) {
        auto cmd = trim(line.substr(0, 9));
        if (cmd == "substrate") {
          extraInfo.substrate = removeParcasComments(line.substr(10));
          count++;
        } else if (cmd == "box(1)") {
          mainInfo.boxSizeX = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "box(2)") {
          mainInfo.boxSizeY = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "box(3)") {
          mainInfo.boxSizeZ = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "ncell(1)") {
          mainInfo.ncellX = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "ncell(2)") {
          mainInfo.ncellY = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "ncell(3)") {
          mainInfo.ncellZ = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "recen") {
          extraInfo.energy =
              (std::stod(removeParcasComments(line.substr(10)))) / 1000.0;
          count++;
        } else if (cmd == "xrec") {
          extraInfo.xrec = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "yrec") {
          extraInfo.yrec = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "zrec") {
          extraInfo.zrec = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "rectheta") {
          extraInfo.rectheta = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "recphi") {
          extraInfo.recphi = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "offset(1)") {
          mainInfo.originX = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "offset(2)") {
          mainInfo.originY = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "offset(3)") {
          mainInfo.originZ = std::stod(removeParcasComments(line.substr(10)));
          count++;
        } else if (cmd == "temp") {
          mainInfo.temperature =
              std::stod(removeParcasComments(line.substr(10)));
          count++;
        }
      }
    }
    mainInfo.structure = "bcc"; // TODO: extend for fcc, without assumption
    infile.close();
    if (count == 17) { // got all the info
      mainInfo.latticeConst = mainInfo.boxSizeX / mainInfo.ncellX;
      extraInfo.isPkaGiven = true;
      extraInfo.infile = fpath;
      return std::make_tuple(mainInfo, extraInfo, true);
    }
    return std::make_tuple(mainInfo, extraInfo, false);
  }
  return std::make_tuple(mainInfo, extraInfo, false);
}

std::pair<avi::XyzFileType, bool> avi::getSimulationCode(std::string fname) {
  std::ifstream infile(fname);
  if (!infile.bad() && infile.is_open()) {
    std::string line;
    auto lineNo = 0;
    constexpr auto maxLinesToLook = 10;
    std::vector<std::string> keyWords{
        "CASCADESDBLIKECOLS", "PARCAS", "LAMMPS-XYZ", "LAMMPS-DISP", "XYZ",
    };
    std::vector<avi::XyzFileType> codes{
        avi::XyzFileType::cascadesDbLikeCols,
        avi::XyzFileType::parcasWithStdHeader,
        avi::XyzFileType::lammpsWithStdHeader,
        avi::XyzFileType::lammpsDisplacedCompute,
        avi::XyzFileType::generic,
    };
    while (std::getline(infile, line) && lineNo++ < maxLinesToLook) {
      for (size_t i = 0; i < keyWords.size(); i++) {
        auto pos = line.find(keyWords[i]);
        if (pos != std::string::npos)
          return std::make_pair(codes[i], true);
      }
    }
  }
  return std::make_pair(avi::XyzFileType::generic, false);
}
