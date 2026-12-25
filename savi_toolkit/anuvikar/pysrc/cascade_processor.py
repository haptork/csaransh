import os
from ctypes import c_bool, c_int, c_double, c_char_p, cdll, Structure, c_void_p, cast, c_size_t, POINTER
import xmltodict
import json
import urllib.request
from pathlib import Path
import shutil
import sys
import logging

# utilities
# -------------------------------------------------

def _downloadFile(fileUrl, dirPath, fileName):
    if not os.path.exists(dirPath) or not os.path.isdir(dirPath):
        print("Data directory :", dirPath, "is not valid")
        return ""
    filePath = os.path.join(dirPath, fileName)
    if os.path.exists(filePath):
        return filePath
    tmpSuffix = "_tmp_pydownload"
    tmpFilePath = os.path.join(dirPath, fileName + tmpSuffix)
    print('Beginning file download: ' + fileUrl)
    try:
        urllib.request.urlretrieve(fileUrl, tmpFilePath)
    except:
        if os.path.exists(tmpFilePath):
            os.remove(tmpFilePath)
        print("Error while downloading: ", sys.exc_info()[0])
        raise
    else:
        os.rename(tmpFilePath, filePath)
        print('Downloaded')
    return filePath


def _unzipFile(dirPath, filePath, archiveName):
    archiveNameWoExt = archiveName.split('.')[0]
    destDirPath = os.path.join(dirPath, archiveNameWoExt)
    if not (os.path.isdir(destDirPath) and os.path.exists(destDirPath)):
        os.mkdir(destDirPath)
    else:
        print("Directory " + destDirPath +
              " already exists. Continuing without unzipping, assuming that it already contains files.")
        return destDirPath
    print("Unzipping to ", destDirPath)
    tmpSuffix = "_tmp_pydownload"
    tmpDirPath = destDirPath + tmpSuffix
    try:
        shutil.unpack_archive(filePath, tmpDirPath)
    except:
        if os.path.exists(tmpDirPath):
            shutil.rmtree(tmpDirPath)
        print("Error while Unzipping: ", sys.exc_info()[0])
        return ""
    else:
        os.rename(tmpDirPath, destDirPath)
        print('Unzipped.')
    return destDirPath


def _getAllFilesWithPrefixSuffix(rootDirPath, prefixes=[], suffixes=["xyz"], excludePrefixes=["./", "init"], excludeSuffixes=[]):
    res = []
    # dirpath, dirnames, filenames
    for dirpath, _, filenames in os.walk(rootDirPath):
        for f in filenames:
            toAdd = True
            for prefix in prefixes:
                if not f.startswith(prefix):
                    toAdd = False
            for suffix in suffixes:
                if not f.endswith(suffix):
                    toAdd = False
            for excludePrefix in excludePrefixes:
                if f.startswith(excludePrefix):
                    toAdd = False
            for excludeSuffix in excludeSuffixes:
                if f.endswith(excludeSuffix):
                    toAdd = False
            if toAdd:
                res.append(os.path.join(dirpath, f))
    return res


def xmlFileToDict(fname):
    f = open(fname, 'r')
    xmlStr = f.read()
    di = xmltodict.parse(xmlStr)
    return di

# cpp call specific internal
# -------------------------------------------------


class _InputInfoCpp(Structure):
    _fields_ = [("ncellX", c_int),
                ("ncellY", c_int),
                ("ncellZ", c_int),
                ("boxSizeX", c_double),
                ("boxSizeY", c_double),
                ("boxSizeZ", c_double),
                ("latticeConst", c_double),
                ("originX", c_double),
                ("originY", c_double),
                ("originZ", c_double),
                ("originType", c_int),
                ("temperature", c_double),
                ("xyzColumnStart", c_int),
                ("extraColumnStart", c_int),
                ("extraColumnEnd", c_int),
                ("frameStart", c_int),
                ("frameEnd", c_int),
                ("framePeriod", c_int),
                ("isPerfect", c_bool),
                ("isRef", c_bool),
                ("refXyzFilePath", c_char_p),
                ("xyzFileType", c_char_p),
                ("xyzFilePath", c_char_p),
                ("structure", c_char_p),
                ("latticeConstC", c_double),
                ("covera", c_double)
                ]


class _ExtraInfoCpp(Structure):
    _fields_ = [("energy", c_double),
                ("simulationTime", c_double),
                ("isPkaGiven", c_bool),
                ("es", c_bool),
                ("xrec", c_double),
                ("yrec", c_double),
                ("zrec", c_double),
                ("rectheta", c_double),
                ("recphi", c_double),
                ("id", c_char_p),
                ("substrate", c_char_p),
                ("infile", c_char_p),
                ("tags", c_char_p),
                ("potentialUsed", c_char_p),
                ("author", c_char_p)
                ]


class _ConfigCpp(Structure):
    _fields_ = [("onlyDefects", c_bool),
                ("isFindDistribAroundPKA", c_bool),
                ("isFindClusterFeatures", c_bool),
                ("filterZeroSizeClusters", c_bool),
                ("isIgnoreBoundaryDefects", c_bool),
                ("isAddThresholdInterstitials", c_bool),
                ("safeRunChecks", c_bool),
                ("allFrames", c_int),
                ("thresholdFactor", c_double),
                ("extraDefectsSafetyFactor", c_double),
                ("logMode", c_int),
                ("logFilePath", c_char_p),
                ("outputJSONFilePath", c_char_p)
                ]


class _FaultConfigCpp(Structure):
    # FCC stacking-fault patch stream (pyProcessFileFault); see get_fault_config.
    _fields_ = [("thresholdFactor", c_double),
                ("tolMag", c_double),
                ("tolDeg", c_double),
                ("minUnits", c_int),
                ("unitMode", c_int),
                ("requireOpposite", c_int)]


_FAULT_DEFAULTS = dict(fault_threshold_factor=0.10, fault_tol_mag=0.30,
                       fault_tol_deg=25.0, fault_min_units=6, fault_unit_mode=1,
                       fault_require_opposite=False)


def _fault_config(config):
    """ctypes block for the FCC fault-patch stream. Keys (all optional):
    fault_threshold_factor (lower displacement threshold / a, default 0.10),
    fault_tol_mag (| |J| - a/sqrt6 | / (a/sqrt6), 0.30), fault_tol_deg (angle
    to the in-plane 1/6<112>, 25), fault_min_units (patch size, 6),
    fault_unit_mode (default 1; 0: bonds between candidates with the opposite-sense gate;
    1: each candidate against all its nearest neighbours across {111}, gate on
    the jump J only; 2: as 1 with the three-site mean of the other layer),
    fault_require_opposite (sense gate for modes 1/2, default False)."""
    f = _FaultConfigCpp()
    f.thresholdFactor = float(config.get('fault_threshold_factor', _FAULT_DEFAULTS['fault_threshold_factor']))
    f.tolMag = float(config.get('fault_tol_mag', _FAULT_DEFAULTS['fault_tol_mag']))
    f.tolDeg = float(config.get('fault_tol_deg', _FAULT_DEFAULTS['fault_tol_deg']))
    f.minUnits = int(config.get('fault_min_units', _FAULT_DEFAULTS['fault_min_units']))
    f.unitMode = int(config.get('fault_unit_mode', _FAULT_DEFAULTS['fault_unit_mode']))
    f.requireOpposite = int(bool(config.get('fault_require_opposite', _FAULT_DEFAULTS['fault_require_opposite'])))
    return f


def _frank_jump_switch(lib, config, info):
    """FCC Frank jump across single-sign sheets (``frank_jump``; AnuVikar
    emits ``frank_jump``). Keys: frank_jump (bool), frank_jump_min_population
    (16), frank_jump_signs (1 vacancy sheets, 2 interstitial, 3 both; 1).
    Set before the call, reset after; a library without it is skipped."""
    if not config.get("frank_jump", False) or str(info.get("structure", "")).lower() != "fcc":
        return False
    if not hasattr(lib, "pyFrankJumpConfig"):
        return False
    lib.pyFrankJumpConfig.argtypes = [c_int, c_int, c_int]
    lib.pyFrankJumpConfig.restype = None
    lib.pyFrankJumpConfig(1, int(config.get("frank_jump_min_population", 16)),
                          int(config.get("frank_jump_signs", 1)))
    return True


class _RowAssignConfigCpp(Structure):
    # HCP row-consistent assignment (pyProcessFileRowAssignment).
    _fields_ = [("mode", c_int),
                ("t0", c_double),
                ("link", c_double),
                ("acceptDeg", c_double),
                ("applyDeg", c_double),
                ("minPairs", c_int),
                ("recordAtoms", c_int),
                ("targets", c_int),
                ("decision", c_int),
                ("pairDeg", c_double),
                ("patchPairs", c_int)]


_ROW_ASSIGN_DEFAULTS = dict(row_assign_t0=0.45, row_assign_link=3.9, row_assign_accept_deg=8.0,
                            row_assign_apply_deg=16.0, row_assign_min_pairs=4,
                            row_assign_record_atoms=False, row_assign_targets='row',
                            row_assign_decision='region', row_assign_pair_deg=8.0,
                            row_assign_patch_pairs=4)


def _row_assign_config(config):
    """ctypes block for the HCP row-consistent assignment. Keys (all optional):
    row_assign_t0 (candidate offset, A, 0.45), row_assign_link (region link, A,
    3.9), row_assign_accept_deg (region median pair angle to the axis, 8),
    row_assign_apply_deg (chain median pair angle, 16), row_assign_min_pairs (4),
    row_assign_record_atoms (list re-assigned atom indices, False),
    row_assign_targets ('row': own site or the zigzag out-of-plane neighbours of
    the own row; 'any': any site, minimal perpendicular distance to a row line),
    row_assign_decision ('region': region median pair angle <= accept_deg;
    'local': chains whose own median pair angle <= pair_deg; 'patch': aligned and
    pair-less chains joined within link, a patch applied with >= patch_pairs aligned
    pairs), row_assign_pair_deg (8), row_assign_patch_pairs (4)."""
    r = _RowAssignConfigCpp()
    get = lambda k: config.get(k, _ROW_ASSIGN_DEFAULTS[k])
    r.mode = 1
    r.t0 = float(get('row_assign_t0'))
    r.link = float(get('row_assign_link'))
    r.acceptDeg = float(get('row_assign_accept_deg'))
    r.applyDeg = float(get('row_assign_apply_deg'))
    r.minPairs = int(get('row_assign_min_pairs'))
    r.recordAtoms = int(bool(get('row_assign_record_atoms')))
    targets = {'any': 0, 'row': 1}
    decisions = {'region': 0, 'local': 1, 'patch': 2}
    if get('row_assign_targets') not in targets or get('row_assign_decision') not in decisions:
        raise ValueError("row_assign_targets must be 'any'|'row', row_assign_decision 'region'|'local'|'patch'")
    r.targets = targets[get('row_assign_targets')]
    r.decision = decisions[get('row_assign_decision')]
    r.pairDeg = float(get('row_assign_pair_deg'))
    r.patchPairs = int(get('row_assign_patch_pairs'))
    return r


# Config keys of the HCP entry points removed in WP 8 (pyProcessFileHcpRows /
# HcpColumns / HcpComponentColumns); rejected so an old config cannot run silently.
_REMOVED_HCP_KEYS = ("hcp_row_direction", "hcp_column_assignment", "hcp_component_columns")


def _row_assignment_mode(config):
    mode = str(config.get('row_assignment', 'off')).lower()
    if mode not in ('auto', 'off'):
        raise ValueError("row_assignment must be 'auto' or 'off' at the AnuVikar level")
    return mode


# Translation maps: Python snake_case -> C++ camelCase field names
_PYTHON_TO_CPP_INFO = {
    'n_cells_x': 'ncellX', 'n_cells_y': 'ncellY', 'n_cells_z': 'ncellZ',
    'box_size_x': 'boxSizeX', 'box_size_y': 'boxSizeY', 'box_size_z': 'boxSizeZ',
    'lat_param': 'latticeConst', 'lat_c': 'latticeConstC',
    'ca_ratio': 'covera',
    'origin_x': 'originX', 'origin_y': 'originY', 'origin_z': 'originZ',
    'origin_type': 'originType',
    'xyz_column_start': 'xyzColumnStart',
    'extra_column_start': 'extraColumnStart', 'extra_column_end': 'extraColumnEnd',
    'frame_start': 'frameStart', 'frame_end': 'frameEnd', 'frame_period': 'framePeriod',
    'is_perfect': 'isPerfect', 'is_ref': 'isRef',
    'ref_xyz_file_path': 'refXyzFilePath',
    'xyz_file_type': 'xyzFileType', 'xyz_file': 'xyzFilePath',
}
_PYTHON_TO_CPP_EXTRA = {
    'sim_time': 'simulationTime', 'has_pka': 'isPkaGiven',
    'potential': 'potentialUsed',
    'pka_theta': 'rectheta', 'pka_phi': 'recphi',
    'pka_x': 'xrec', 'pka_y': 'yrec', 'pka_z': 'zrec',
    'input_source': 'infile',
}
_PYTHON_TO_CPP_CONFIG = {
    'only_defects': 'onlyDefects',
    'find_distrib_around_pka': 'isFindDistribAroundPKA',
    'find_cluster_features': 'isFindClusterFeatures',
    'filter_zero_size_clusters': 'filterZeroSizeClusters',
    'ignore_boundary_defects': 'isIgnoreBoundaryDefects',
    'add_threshold_interstitials': 'isAddThresholdInterstitials',
    'safe_run_checks': 'safeRunChecks',
    'all_frames': 'allFrames',
    'threshold_factor': 'thresholdFactor',
    'extra_defects_safety_factor': 'extraDefectsSafetyFactor',
    'log_mode': 'logMode',
    'log_file_path': 'logFilePath',
    'output_json_file_path': 'outputJSONFilePath',
    'anuvikar_lib': 'anuvikarLib',
}

# Combined reverse map: C++ field name -> Python snake_case key
_CPP_TO_PYTHON = {}
for _m in (_PYTHON_TO_CPP_INFO, _PYTHON_TO_CPP_EXTRA, _PYTHON_TO_CPP_CONFIG):
    for _py, _cpp in _m.items():
        _CPP_TO_PYTHON[_cpp] = _py


def _cookInfoForCpp(info, infoCpp):
    for field, ctype in infoCpp._fields_:
        # Try the C++ field name directly first, then check Python snake_case keys
        if field in info:
            val = info[field]
        else:
            # Search reverse map for a Python key that maps to this C++ field
            py_key = _CPP_TO_PYTHON.get(field)
            if py_key and py_key in info:
                val = info[py_key]
            else:
                continue
        curValue = str.encode(str(val)) if ctype == c_char_p else val
        setattr(infoCpp, field, curValue)
    return infoCpp

# API or scraping CascadesDB
# -------------------------------------------------


def _getHtmlPage(url):
    fp = urllib.request.urlopen(url)
    mybytes = fp.read()
    mystr = mybytes.decode("utf8")
    fp.close()
    return (mystr)


def _cookQueryUrl(author="", doi="", material="", tempRange=["", ""], energyRange=["", ""], archiveName=""):
    tempRange = [str(x) for x in tempRange]
    energyRange = [str(x) for x in energyRange]
    baseUrl = "https://cascadesdb.org/cdbmeta/"
    queryStr = "?attribution__person__name=" + author
    queryStr += "&attribution__publication_doi=" + doi
    queryStr += "&material__chemical_formula=" + material
    queryStr += "&initial_temperature_gte=" + tempRange[0]
    queryStr += "&initial_temperature_lte=" + tempRange[1]
    queryStr += "&energy__gte=" + energyRange[0]
    queryStr += "&energy__lte=" + energyRange[1]
    queryStr += "&archive_name=" + archiveName
    return baseUrl+queryStr


def _extractXmlNumbers(queryUrl):
    pageNumber = 1
    res = []
    while(True):
        htmlPage = _getHtmlPage(queryUrl + "&page=" + str(pageNumber))
        curRes = []
        for line in htmlPage.split():
            needle = 'href="/cdbmeta/cdbrecord/xml/'
            index = line.find(needle)
            if (index == -1):
                continue
            startIndex = index + len(needle)
            endIndex = line[startIndex:].find('/')
            if (endIndex == -1):
                continue
            curRes.append(int(line[startIndex:startIndex+endIndex]))
        if curRes[0] in res:
            break
        res += curRes
        if len(curRes) < 10:
            break
        pageNumber += 1
    print("Total meta files satisfying the query: ", len(res))
    return res


def _downloadMetaFileXml(fileNumber, dirPath):
    baseUrl = "https://cascadesdb.org/cdbmeta/cdbrecord/xml/"
    fileUrl = baseUrl + str(fileNumber)
    filePath = _downloadFile(fileUrl, dirPath, str(fileNumber) + ".xml")
    return filePath


def _downloadAndUnzipXyzFiles(metaFilePath, dirPath):
    meta = xmlFileToDict(metaFilePath)
    archiveName = meta['cdbml']['cdbrecord']['data']['archive_name']
    baseUrl = "https://cascadesdb.org/data/cdb/"
    #baseUrl = "https://cascadesdb.iaea.org/data/cdb/"
    archiveUrl = baseUrl + archiveName
    expectedDir = os.path.join(dirPath, archiveName.split('.')[0])
    if (os.path.isdir(expectedDir) and os.path.exists(expectedDir)):
        print("Directory " + expectedDir +
              " already exists. Continuing without download & unzip.")
        return expectedDir
    print("for metaFile: ", metaFilePath)
    filePath = ''
    try:
      filePath = _downloadFile(archiveUrl, dirPath, archiveName)
    except:
      print('error downloading')
    #return filePath
    return _unzipFile(dirPath, filePath, archiveName)

# helper functions
# -------------------------------------------------


def _sanitizeCppRes(res):
    res = res.decode().replace('\n', '')
    return json.loads(res)

def _giveId(res, id):
    if type(res) == dict: res['id'] = id
    if type(res) == list:
        for cascade in res:
            cascade['id'] = id
            id += 1

def _validateMetaInfo(metaInfo):
    if metaInfo['has_surface'] == 'false' and metaInfo['initially_perfect'] == 'true' and (metaInfo['material']['structure'] == 'bcc' or metaInfo['material']['structure'] == 'fcc' or metaInfo['material']['structure'] == 'hcp'):
        return (True, "")
    if metaInfo['has_surface'] == 'true':
        return (False, "Anuvikar currently does not analyse cascades with 'has_surface' true value i.e. with surface defects.")
    if metaInfo['initially_perfect'] == 'false':
        return (False, "Anuvikar currently does not analyse cascades with 'initially_perfect' false value.")
    return (False, "Anuvikar currently only analyses bcc/fcc/hcp while this cascade is " + metaInfo['material']['structure'])

def _validateInfo(info, extraInfo):
    validXyzFileTypes = ["GENERIC", "CASCADESDBLIKECOLS",
                         "PARCAS", "LAMMPS-XYZ", "LAMMPS-DISP"]
    origin_type = info.get('origin_type')
    xyz_file_type = info.get('xyz_file_type')
    if origin_type < 0 or origin_type > 2:
        print("Valid values of origin type are : 0 (use given origin only), 1 (estimated origin), 2 (try both use best of the two)")
        return False
    if not xyz_file_type.upper() in validXyzFileTypes:
        print("Valid values of xyzFileTypes are:",
              ", ".join(validXyzFileTypes))
        return False
    return True


def _validateConfig(config):
    log_mode = config.get('log_mode')
    if log_mode > 15:
        print("Valid value of logmode is in range 1 to 15")
        return False
    return True

# user functions
# -------------------------------------------------


def get_default_config(*logModes):
    """Gives a default configuration dictionary.
    Returns
    -------
    a configuration dictionary that can be modified later. It has following fields:

    "anuvikar_lib" : path to anuvikar c++ library most probably compiled with cmake
    "hcp_full_basal_scan": Acquire verified full basal spans in HCP perfect-only mode (default: False).
    "only_defects" : Switch - Compute only the defect coordinates (default: False)
    "find_distrib_around_pka": Switch - compute distribution around pka if pka coordinates are given (default: True)
    "find_cluster_features": Switch - find cluster features that can be used for pattern matching and classification of clusters later (default: True)
    "filter_zero_size_clusters": Switch - Ignore clusters that have zero surviving defects. The defects in these clusters are all added by threshold based algorithm (default: False)
    "ignore_boundary_defects": Switch - Ignore defects appearing in the unit cells at the boundary. Useful since defects appear at boundary due to PBC if origin / offset is not given properly in MD simulations, one condition where it can be set to False is if offset / origin is 0.25 in bcc (default: True)
    "add_threshold_interstitials": Switch - Add threshold based interstitials over the one found using W-S like algorithm (default: True)
    "safe_run_checks": Check and ignore files with anomalous number or proportion of defects (default: True)
    "threshold_factor": threshold factor for threshold based interstitials (threshol value will be factor * latticeConstant), applicable only if threshold based interstitials are allowed. (default: 0.345)
    "extra_defects_safety_factor": safety factor for checks, lower value implies stricter checks to ignore files. Only matters if safety checks are not disabled altogether. (default: 50.0),
    "log_mode": as set by input parameters (default: warning and error (2 + 4 = 6))
    "log_file_path": (default log-anuvikar-pp-cpp.txt)
    "output_json_file_path": only needed if saving json file, (default cascades-data-py.json)

    Parameters
    ---------
    *logModes: can be any combination of the following strings:
    "none", "info", "warning", "error", "debug", "all"
    enabling the logging for those messages.
    example call: get_default_config("info", "warning", "error")


    """
    config = {
        "version": "1.0",
        "anuvikar_lib": "./_build/libanuvikar_shared.so",
        "only_defects": False,
        "find_distrib_around_pka": True,
        "find_cluster_features": True,
        "filter_zero_size_clusters": False,
        "ignore_boundary_defects": True,
        "add_threshold_interstitials": True,
        "safe_run_checks": True,
        "all_frames": 0,
        "threshold_factor": 0.345,
        "extra_defects_safety_factor": 60.0,
        "log_mode": 6,
        "log_file_path": "log_anuvikar_py.txt",
        "output_json_file_path": "cascades-data-py.json",
        "hcp_full_basal_scan": False,
        # HCP row-consistent assignment inside AnuVikar: 'auto' | 'off'
        # (HCP with full periodic cell counts only; ignored otherwise).
        "row_assignment": "auto"
    }
    if logModes:
        config['log_mode'] = 0
        for logMode in logModes:
            if logMode.lower() == "none":
                config['log_mode'] = 0
            elif logMode.lower() == "info":
                config['log_mode'] |= 1
            elif logMode.lower() == "warning":
                config['log_mode'] |= 2
            elif logMode.lower() == "error":
                config['log_mode'] |= 4
            elif logMode.lower() == "debug":
                config['log_mode'] |= 8
            elif logMode.lower() == "all":
                config['log_mode'] = 15
    return config


def write_results_json(res, config):
    """writes json file with config in "meta" and cascades in "data" keys,
       the output filename is same as config['output_json_file_path']
    """
    di = {"meta": config, "data": res}
    out_path = config.get('output_json_file_path', config.get('outputJSONFilePath'))
    f = open(out_path, "w")
    json.dump(di, f)
    f.close()


# user functions for processing with custom info
# -------------------------------------------------


def process_xyz_file(info, extraInfo, config):
    """processes cascade xyz file given info

    Returns
    -------
    a dictionary that corresponds to the cascade with various
    attibutes such as n_defects (number of defects), maxClusterSize, clusters,
    coords (coordinares of defects (x, y, z, isInterstitial, clusterId, isSurviving)). More on the structure of
    the cascade dictionary can be found in the documentation or can be explored with anuvikar web app.

    Parameters
    -----------
    info: info obtained from get_info_templates and modified. xyz_file_path must be set. input_file may also be set.
    extraInfo: info obtained from get_info_templates (and possibly modified)
    config : configuration obtained from get_default_config (and possibly modified)
    """


    if not _validateConfig(config) or not _validateInfo(info, extraInfo):
        return False, ""
    isSuccess = True
    anuvikar_lib = config.get("anuvikar_lib", config.get("anuvikarLib"))
    lib = cdll.LoadLibrary(anuvikar_lib)
    removed = [k for k in _REMOVED_HCP_KEYS if config.get(k) not in (None, False)]
    if removed:
        raise ValueError(f"{', '.join(removed)}: the legacy HCP entry points were removed; "
                         "use row_assignment 'auto' | 'off'")
    row_args = ()
    is_hcp = str(info.get("structure", "")).lower() == "hcp"
    rows_auto = _row_assignment_mode(config) == 'auto' and is_hcp
    if config.get("fault_patch_stream", False) and str(info.get("structure", "")).lower() == "fcc":
        # FCC only; for other structures the option is ignored (plain entry).
        if not hasattr(lib, "pyProcessFileFault"):
            raise RuntimeError("Selected AnuVikar library lacks the fault-patch stream; rebuild it")
        process_entry = lib.pyProcessFileFault
        row_args = (_fault_config(config),)
    elif rows_auto:
        # Row-consistent assignment decided and applied inside AnuVikar.
        if not hasattr(lib, "pyProcessFileRowAssignment"):
            raise RuntimeError("Selected AnuVikar library lacks the row assignment entry point; rebuild it")
        process_entry = lib.pyProcessFileRowAssignment
        row_args = (_row_assign_config(config),)
    else:
        process_entry = lib.pyProcessFile
    basal_scan = is_hcp and config.get("hcp_full_basal_scan", False)
    field_mode = int(config.get("hcp_field_mode", 17 if basal_scan else 9))
    if is_hcp and config.get("hcp_native_field") and field_mode & 128:
        if not hasattr(lib, "pyHcpDirectWindowVersion") or lib.pyHcpDirectWindowVersion() < 1:
            raise RuntimeError("Direct HCP displacement needs AnuVikar with pyHcpDirectWindowVersion. Rebuild AnuVikar.")
    if basal_scan and field_mode & 16:
        if not hasattr(lib, "pyHcpCompositeFieldVersion") or lib.pyHcpCompositeFieldVersion() < 2:
            raise RuntimeError("Rebuild AnuVikar to enable hcp_full_basal_scan in perfect-only mode")
        field_mode |= 32
        if not field_mode & 3:
            field_mode |= 1  # Defect windows by default.
    use_field = config.get("hcp_native_field") or basal_scan
    capture = is_hcp and (bool(config.get("hcp_capture_atoms")) or basal_scan)
    if use_field:
        capture = capture and hasattr(lib, "pyHcpFieldConfig")
        if field_mode & 16:
            capture = capture and hasattr(lib, "pyHcpCompositeFieldVersion")
    capture_available = capture and hasattr(lib, "pyHcpCapture")
    # Native HCP field (hcpField.cpp): AnuVikar measures the frame it read and
    # Python receives field records and local atom windows for mixed-rim bond circuits.
    native_field = capture_available and use_field and hasattr(lib, "pyHcpFieldConfig")
    if capture_available:
        lib.pyHcpCapture.argtypes = [c_int]
        lib.pyHcpCapture(3 if native_field else (2 if config.get("hcp_capture_sites_only") else 1))
    if native_field:
        lib.pyHcpFieldConfig.argtypes = [c_int, c_int]
        lib.pyHcpFieldConfig(1, field_mode)
    process_entry.restype = c_void_p
    frank_on = _frank_jump_switch(lib, config, info)  # FCC Frank jump (optional)
    resStr = ''
    res = None
    try:
      res = process_entry(_cookInfoForCpp(info, _InputInfoCpp()), _cookInfoForCpp(
        extraInfo, _ExtraInfoCpp()), _cookInfoForCpp(config, _ConfigCpp()), *row_args)
      resStr = _sanitizeCppRes(cast(res, c_char_p).value)
      if native_field and isinstance(resStr, dict):
        resStr['_hcp_native_lib'] = anuvikar_lib
      if capture_available and not native_field and isinstance(resStr, dict):
        lib.pyHcpAtomCount.restype = c_size_t
        lib.pyHcpAtoms.restype = POINTER(c_double)
        lib.pyHcpBox.restype = POINTER(c_double)
        count = lib.pyHcpAtomCount()
        ptr, box = lib.pyHcpAtoms(), lib.pyHcpBox()
        if hasattr(lib, "pyHcpOccupiedCount"):
            import numpy as np
            lib.pyHcpOccupiedCount.restype = c_size_t
            lib.pyHcpOccupiedSites.restype = POINTER(c_double)
            n = lib.pyHcpOccupiedCount()
            if n:
                data = np.ctypeslib.as_array(lib.pyHcpOccupiedSites(), shape=(n * 6,)).copy().reshape(n, 6)
                resStr['_hcp_occupied_snapshot'] = data
        resStr['_hcp_atom_snapshot'] = dict(
            positions=(np.ctypeslib.as_array(ptr, shape=(count*3,)).copy().reshape(count,3)
                       if count and hasattr(lib, 'pyHcpOccupiedCount') else
                       [[ptr[3*i+j] for j in range(3)] for i in range(count)]),
            origin=[box[j] for j in range(3)], lengths=[box[j+3] for j in range(3)])
    except:
      resStr = "Error while cpp processing"
      isSuccess = False
      return isSuccess, resStr
    finally:
      lib.dalloc.argtypes = [c_void_p]
      if res: lib.dalloc(res)
      if frank_on: lib.pyFrankJumpConfig(0, 16, 1)
      if capture_available: lib.pyHcpCapture(0)
      if native_field: lib.pyHcpFieldConfig(0, 1)
    if type(resStr) == dict and len(resStr['error']) > 0: return False, resStr['error']
    return isSuccess, resStr


def process_xyz_dir(xyzDir, info, extraInfoOrig, config, idStartIndex=0, onlyProcessTop = 0, prefix=[], suffix=["xyz"], excludePrefix=["init", "."], excludeSuffix=[]):
    """processes cascades from a directory given info objects

    Returns
    -------
    a list of processed cascades, each item is a dictionary that corresponds to a cascade with varioush
    attibutes such as n_defects (number of defects), maxClusterSize, clusters,
    coords (coordinares of defects (x, y, z, isInterstitial, clusterId, isSurviving)). More on the structure of
    the cascade dictionary can be found in the documentation or can be explored with anuvikar web app.

    Parameters
    -----------
    xyzDir: directory path where all the input files and xyz files are
    info: info obtained from get_info_templates and modified (xyz_file_path, input_file can be left as default)
    extraInfoOrig: info obtained from get_info_templates (and possibly modified)
    config : configuration obtained from get_default_config (and possibly modified)
    idStartIndex (optional): if appending to list that already has cascades then set as cascades
                             in the list, this is to ensure id is unique for each cascade in a list,
                             important only if you view cascades in anuvikar web-app(default: 0)
    onlyProcessTop (optional): return if number of processed cascades are equal to or more than this value
    prefix (optional): a list of prefixes for xyz files in the archive, only files that start with one of the prefixes will be included in processing. (default: [])
    suffix (optional): a list of suffixes for xyz files in the archive, only files that end with one of the suffixes will be included in processing. (default: ["xyz"])
    excludePrefix (optional): a list of prefixes for non xyz files in the archive, files that start with one of these prefixes will NOT be included in processing. (default: ["init", "."])
    excludeSuffix (optional): a list of suffixes for non xyz files in the archive, files that end with one of the suffixes will NOT be included in processing. (default: [""])
    """


    if not(os.path.isdir(xyzDir) and os.path.exists(xyzDir)):
        return False, "Error in xyz directory path"
    xyzFiles = _getAllFilesWithPrefixSuffix(
        xyzDir, prefix, suffix, excludePrefix, excludeSuffix)
    print(str(len(xyzFiles)) + " xyz files")
    res = []
    extraInfo = extraInfoOrig.copy()
    preId = str(extraInfo['id']) + '-' if len(extraInfo['id']) > 0  else ""
    print(preId)
    for i, xyzFile in enumerate(xyzFiles):
        print("processing " + str(i + 1) + ": " + xyzFile)
        extraInfo['id'] = preId + str(idStartIndex + i + 1)
        info["xyz_file"] = xyzFile
        extraInfo["input_source"] = xyzFile
        isSuccess, curRes = process_xyz_file(info, extraInfo, config)
        if (isSuccess):
            if type(curRes) == dict: res.append(curRes)
            elif type(curRes) == list: res += curRes
        else:
            print(curRes)
        if onlyProcessTop > 0 and len(res) >= onlyProcessTop:
            break
    return True, res


def get_info_templates():
    """ Get default inputs to process an xyz file.

    Returns
    -------
    inputInfo and extraInfo dictionary. Below is the description of each key.

    InputInfo
    ---------
    xyz_file_path (required): path to xyz file.
    box_size_(x/y/z) : boxsize, leave to default if not known. Required if lattice_const is not known.
    lattice_const : latticeConstant. Required if box_size is not known.
    n_cells_(x/y/z) (optional): number of cells, leave to default if not known.
    origin_(x/y/z) (optional): fractional origin along each lattice axis, not Angstroms.
    For BCC/FCC multiply by a to obtain Cartesian offsets; for orthorhombic HCP
    the axis periods are (a, sqrt(3)*a, c). Convert a physical box-origin shift
    by dividing each component by its corresponding period.
    origin_type (optional): 1 for autoinfer (default), 0 for take only what is given, 2 for try given and inferred both.
    temperature (optional)
    xyz_file_type (optional): can be parcas, lammps-xyz, lammps-disp or cascadesdblikecols (if file is downloaded or compliant with cascades db columns "element x y z" format)
    structure (optional): only bcc is valid as of current implementation.

    ExtraInfo (all optional)
    ----------
    is_pka_given (is pka coorinate is known for the simulation)
    es (is electronic stopping is included in the simulation)
    pka_x/pka_y/pka_z: coordinates of PKA
    pka_theta/pka_phi: angles of PKA
    substrate: element or material e.g. Fe or W.
    """
    inputInfo = {
        "n_cells_x": -1,
        "n_cells_y": -1,
        "n_cells_z": -1,
        "box_size_x": -1.0,
        "box_size_y": -1.0,
        "box_size_z": -1.0,
        "lat_param": -1.0,
        "origin_x": 0.0,
        "origin_y": 0.0,
        "origin_z": 0.0,
        "origin_type": 1,
        "temperature": 0.0,
        "xyz_column_start": -1,
        "extra_column_start": -1,
        "extra_column_end": -1,
        "frame_start": -1,
        "frame_end": -1,
        "frame_period": 1,
        "is_perfect": True,
        "is_ref": False,
        "ref_xyz_file_path": "",
        "xyz_file_type": "CASCADESDBLIKECOLS",
        "xyz_file": "",
        "structure": "bcc",
        "lat_c": -1.0,
        "ca_ratio": -1.0
    }
    extraInfo = {
        "energy": 0.0,
        "sim_time": 0.0,
        "has_pka": False,
        "es": True,
        "pka_x": 0.0,
        "pka_y": 0.0,
        "pka_z": 0.0,
        "pka_theta": 0.0,
        "pka_phi": 0.0,
        "id": "",
        "substrate": "",
        "input_source": "",
        "tags": "",
        "potential": "",
        "author": ""
    }
    return inputInfo, extraInfo

# user functions for processing with only xyzFileName assuming input files are present
# -------------------------------------------------


def process_xyz_with_input_file(xyzFilePath, config, id = 1):
    """processes cascade xyz file assuming input (.in) files exist.

    Returns
    -------
    a dictionary that corresponds to the cascade with various
    attibutes such as n_defects (number of defects), maxClusterSize, clusters,
    coords (coordinares of defects (x, y, z, isInterstitial, clusterId, isSurviving)). More on the structure of
    the cascade dictionary can be found in the documentation or can be explored with anuvikar web app.

    Parameters
    -----------
    xyzFilePath: path to the xyz file (input file should also be there with either same name replacing
                 xyz extension with .in or with name "common_input.in" must be there.
                 "common_input.in" can be in current directory as well. Input files can be PARCAS or Lammps xyz / displaced atom, for more check the format of input file check examples)
    config : configuration obtained from get_default_config (and possibly modified)
    id : id to be assigned to the file, if appending to and existing cascades results then this must be len(cascades) + 1
    """


    if not _validateConfig(config):
        return False, ""
    anuvikar_lib = config.get("anuvikar_lib", config.get("anuvikarLib"))
    lib = cdll.LoadLibrary(anuvikar_lib)
    lib.pyProcessFileWoInfo.restype = c_void_p
    res = lib.pyProcessFileWoInfo(
        c_char_p(xyzFilePath.encode()), _cookInfoForCpp(config, _ConfigCpp()))
    resDi = _sanitizeCppRes(cast(res, c_char_p).value)
    lib.dalloc.argtypes = [c_void_p]
    lib.dalloc(res)
    _giveId(resDi, id)
    return True, resDi


def process_xyz_dir_with_input_files(xyzDir, config, idStartIndex=0, onlyProcessTop = 0, prefix=[], suffix=["xyz"], excludePrefix=["init", "."], excludeSuffix=[]):
    """processes cascades from a directory assuming input (.in) files exist.

    Returns
    -------
    a list of processed cascades, each item is a dictionary that corresponds to a cascade with varioush
    attibutes such as n_defects (number of defects), maxClusterSize, clusters,
    coords (coordinares of defects (x, y, z, isInterstitial, clusterId, isSurviving)). More on the structure of
    the cascade dictionary can be found in the documentation or can be explored with anuvikar web app.

    Parameters
    -----------
    xyzDir: directory path where all the input files and xyz files are
    config : configuration obtained from get_default_config (and possibly modified)
    idStartIndex (optional): if appending to list that already has cascades then set as cascades
                             in the list, this is to ensure id is unique for each cascade in a list,
                             important only if you view cascades in anuvikar web-app(default: 0)
    onlyProcessTop (optional): return if number of processed cascades are equal to or more than this value
    prefix (optional): a list of prefixes for xyz files in the archive, only files that start with one of the prefixes will be included in processing. (default: [])
    suffix (optional): a list of suffixes for xyz files in the archive, only files that end with one of the suffixes will be included in processing. (default: ["xyz"])
    excludePrefix (optional): a list of prefixes for non xyz files in the archive, files that start with one of these prefixes will NOT be included in processing. (default: ["init", "."])
    excludeSuffix (optional): a list of suffixes for non xyz files in the archive, files that end with one of the suffixes will NOT be included in processing. (default: [""])
    """


    if not(os.path.isdir(xyzDir) and os.path.exists(xyzDir)):
        return False, "Error in xyz directory path"
    xyzFiles = _getAllFilesWithPrefixSuffix(
        xyzDir, prefix, suffix, excludePrefix, excludeSuffix)
    print(str(len(xyzFiles)) + " xyz files")
    res = []
    for i, xyzFile in enumerate(xyzFiles):
        print("processing " + str(i + 1) + ": " + xyzFile)
        isSuccess, curRes = process_xyz_with_input_file(xyzFile, config)
        if (isSuccess):
            _giveId(curRes, idStartIndex + i + 1)
            if type(curRes) == dict: res.append(curRes)
            elif type(curRes) == list: res += curRes
        else:
            print(curRes)
        if onlyProcessTop > 0 and len(res) >= onlyProcessTop: break
    return True, res

# user functions for processing with cascades-db meta files
# -------------------------------------------------


def processXyzFilesInDirGivenMetaFile(metaFilePath, xyzDir, config, idStartIndex=0, onlyProcessTop = 0, prefix=[], suffix=["xyz"], excludePrefix=["init", "."], excludeSuffix=[], isRemoveDirectoryFromNames = -1):
    """queries, downloads and processes cascades from cascadesDB.

    Returns
    -------
    a dictionary that corresponds to the cascade with various
    attibutes such as n_defects (number of defects), maxClusterSize, clusters,
    coords (coordinares of defects (x, y, z, isInterstitial, clusterId, isSurviving)). More on the structure of
    the cascade dictionary can be found in the documentation or can be explored with anuvikar web app.

    Parameters
    -----------
    metaFilePath: path to the xml meta file in the cascadesdb format
    xyzDir: directory path where all the meta files and xyz files will be
              downloaded (if not already there), keeping the same directory
              for download will make sure that the data is downloaded only once
    config : configuration obtained from get_default_config (and possibly modified)
    idStartIndex (optional): if appending to list that already has cascades then set as cascades
                             in the list, this is to ensure id is unique for each cascade in a list,
                             important only if you view cascades in anuvikar web-app(default: 0)
    onlyProcessTop (optional): return if number of processed cascades are equal to or more than this value
    prefix (optional): a list of prefixes for xyz files in the archive, only files that start with one of the prefixes will be included in processing. (default: [])
    suffix (optional): a list of suffixes for xyz files in the archive, only files that end with one of the suffixes will be included in processing. (default: ["xyz"])
    excludePrefix (optional): a list of prefixes for non xyz files in the archive, files that start with one of these prefixes will NOT be included in processing. (default: ["init", "."])
    excludeSuffix (optional): a list of suffixes for non xyz files in the archive, files that end with one of the suffixes will NOT be included in processing. (default: [""])
    """

    if not(os.path.isdir(xyzDir) and os.path.exists(xyzDir)):
        return False, "Error in xyz directory path"
    meta = xmlFileToDict(metaFilePath)
    metaInfo = meta['cdbml']['cdbrecord']
    isValid, err = _validateMetaInfo(metaInfo)
    if not isValid:
        return False, metaFilePath + ": " + err
    xyzFiles = _getAllFilesWithPrefixSuffix(
        xyzDir, prefix, suffix, excludePrefix, excludeSuffix)
    print(str(len(xyzFiles)) + " xyz files corresponding to meta file " + metaFilePath)
    res = []
    for i, xyzFile in enumerate(xyzFiles):
        print("processing " + str(i + 1) + ": " + xyzFile)
        info, extraInfo = getInfoFromMeta(metaInfo, metaFilePath, xyzFile)
        extraInfo['id'] += "-" + str(idStartIndex + i + 1)
        isSuccess, curRes = process_xyz_file(info, extraInfo, config)
        if (isSuccess):
            if isRemoveDirectoryFromNames > 0:
              curRes['infile'] = curRes['infile'][isRemoveDirectoryFromNames:-4]
              curRes['xyzFilePath'] = curRes['xyzFilePath'][isRemoveDirectoryFromNames:]
            res.append(curRes)
        else:
            print(curRes)
            logging.error(metaFilePath + ", " + xyzFile + ": " + curRes)
        if onlyProcessTop > 0 and len(res) >= onlyProcessTop: break
    return True, res


def processMetaFileNumbers(metaFileNumbers, dirPath, config, idStartIndex = 0, onlyProcessTop = 0, prefix=[], suffix=["xyz"], excludePrefix=["init", "."], excludeSuffix=[]):
    """queries, downloads and processes cascades from cascadesDB.

    Returns
    -------
    a list of processed cascades, each item is a dictionary that corresponds to a cascade with varioush
    attibutes such as n_defects (number of defects), maxClusterSize, clusters,
    coords (coordinares of defects (x, y, z, isInterstitial, clusterId, isSurviving)). More on the structure of
    the cascade dictionary can be found in the documentation or can be explored with anuvikar web app.

    Parameters
    -----------
    metaFileNumbers: a list of meta file numbers that can be retrieved based on filters with queryCdbTodownloadMetaFilesXmlAndXyz or queryCdbForMetaFileNumbers (if downloaded).
    dirPath : directory path where all the meta files and xyz files will be
              downloaded (if not already there), keeping the same directory
              for download will make sure that the data is downloaded only once
    config : configuration obtained from get_default_config (and possibly modified)
    idStartIndex (optional): if appending to list that already has cascades then set as cascades
                             in the list, this is to ensure id is unique for each cascade in a list,
                             important only if you view cascades in anuvikar web-app(default: 0)
    onlyProcessTop (optional): return if number of processed cascades are equal to or more than this value
    prefix (optional): a list of prefixes for xyz files in the archive, only files that start with one of the prefixes will be included in processing. (default: [])
    suffix (optional): a list of suffixes for xyz files in the archive, only files that end with one of the suffixes will be included in processing. (default: ["xyz"])
    excludePrefix (optional): a list of prefixes for non xyz files in the archive, files that start with one of these prefixes will NOT be included in processing. (default: ["init", "."])
    excludeSuffix (optional): a list of suffixes for non xyz files in the archive, files that end with one of the suffixes will NOT be included in processing. (default: [""])
    """

    if not(os.path.isdir(dirPath) and os.path.exists(dirPath)):
        return False, "Error in directory path"
    res = []
    metaFilePaths = []
    xyzDirs = []
    for metaFileNumber in metaFileNumbers:
        metaFilePath = _downloadMetaFileXml(metaFileNumber, dirPath)
        xyzDir = _downloadAndUnzipXyzFiles(metaFilePath, dirPath)
        metaFilePaths.append(metaFilePath)
        xyzDirs.append(xyzDir)
    for metaFilePath, xyzDir in zip(metaFilePaths, xyzDirs):
        isSuccess, curRes = processXyzFilesInDirGivenMetaFile(
            metaFilePath, xyzDir, config, len(res) + idStartIndex, onlyProcessTop, prefix, suffix, excludePrefix, excludeSuffix)
        if (isSuccess):
            res += curRes
        else:
            print(curRes)
        if onlyProcessTop > 0 and len(res) >= onlyProcessTop: break
    return True, res


def queryCdbToProcess(baseDirPathToDownload, config, idStartIndex = 0, onlyProcessTop = 0, author="", doi="", material="", tempRange=["", ""], energyRange=["", ""], archiveName="", prefix=[], suffix=["xyz"], excludePrefix=["init", "."], excludeSuffix=[]):
    """queries, downloads and processes cascades from cascadesDB.

    Returns
    -------
    a list of processed cascades, each item is a dictionary that corresponds to a cascade with varioush
    attibutes such as n_defects (number of defects), maxClusterSize, clusters,
    coords (coordinares of defects (x, y, z, isInterstitial, clusterId, isSurviving)). More on the structure of
    the cascade dictionary can be found in the documentation or can be explored with anuvikar web app.

    Parameters
    -----------
    baseDirPathToDownload : directory path where all the meta files and xyz files will be
                            downloaded, keeping the same directory for download will make sure that the
                            data is downloaded only once
    config : configuration obtained from get_default_config (and possibly modified)
    idStartIndex (optional): if appending to list that already has cascades then set as cascades
                             in the list, this is to ensure id is unique for each cascade in a list,
                             important only if you view cascades in anuvikar web-app(default: 0)
    onlyProcessTop (optional): return if number of processed cascades are equal to or more than this value
    author (optional): author name to look for in the cascadesDB, comparison is not exact, similar strings are matched (default: "")
    doi (optional): doi to look for in the cascadesDB (default: "")
    material (optional): material to look for in the cascadesDB e.g. Fe, W (default: "")
    tempRange (optional): a list with two values of temperature in Kelvin for more than
                          equal to and less than equal for filtering the data , e.g. [300, 500]
                          will match all the cascades with 300K to 500K, [300, 300] will only match 300K,
                          ["", 500] will match less than 500K (default: ["", ""])
    energyRange (optional): a list with two values of energy of PKA in keV for more than
                            equal to and less than equal for filtering the data , e.g. [1, 5]
                            will match all the cascades with 1keV to 5keV, [1, 1] will only match 1keV,
                            ["", 5] will match less than 5keV (default: ["", ""])

    archiveName (optional): archive name to look for in the cascadesDB, comparison is not exact, similar strings are matched (default: "")
    prefix (optional): a list of prefixes for xyz files in the archive, only files that start with one of the prefixes will be included in processing. (default: [])
    suffix (optional): a list of suffixes for xyz files in the archive, only files that end with one of the suffixes will be included in processing. (default: ["xyz"])
    excludePrefix (optional): a list of prefixes for non xyz files in the archive, files that start with one of these prefixes will NOT be included in processing. (default: ["init", "."])
    excludeSuffix (optional): a list of suffixes for non xyz files in the archive, files that end with one of the suffixes will NOT be included in processing. (default: [""])
    """
    if not(os.path.isdir(baseDirPathToDownload) and os.path.exists(baseDirPathToDownload)):
        return False, "Error in directory path"
    fileNumbers = _extractXmlNumbers(_cookQueryUrl(
        author, doi, material, tempRange, energyRange, archiveName))
    print(len(fileNumbers), "satisfy the query.")
    metaFilePaths = []
    xyzDirs = []
    for fileNumber in fileNumbers:
        metaFilePath = _downloadMetaFileXml(fileNumber, baseDirPathToDownload)
        xyzDir = _downloadAndUnzipXyzFiles(metaFilePath, baseDirPathToDownload)
        metaFilePaths.append(metaFilePath)
        xyzDirs.append(xyzDir)
    res = []
    for metaFilePath, xyzDir in zip(metaFilePaths, xyzDirs):
        isSuccess, curRes = processXyzFilesInDirGivenMetaFile(
            metaFilePath, xyzDir, config, len(res) + idStartIndex, onlyProcessTop, prefix, suffix, excludePrefix, excludeSuffix)
        if (isSuccess):
            res += curRes
        else:
            print(curRes)
        if onlyProcessTop > 0 and len(res) >= onlyProcessTop: break
    return True, res


# other utility functions for helping with processing cascades db
# -------------------------------------------------


def queryCdbForMetaFileNumbers(author="", doi="", material="", tempRange=["", ""], energyRange=["", ""], archiveName=""):
    """queries cascades from cascadesDB.

    Returns
    -------
    a list of meta file numbers that satisfy the input filters

    Parameters
    -----------
    author (optional): author name to look for in the cascadesDB, comparison is not exact, similar strings are matched (default: "")
    doi (optional): doi to look for in the cascadesDB (default: "")
    material (optional): material to look for in the cascadesDB e.g. Fe, W (default: "")
    tempRange (optional): a list with two values of temperature in Kelvin for more than
                          equal to and less than equal for filtering the data , e.g. [300, 500]
                          will match all the cascades with 300K to 500K, [300, 300] will only match 300K,
                          ["", 500] will match less than 500K (default: ["", ""])
    energyRange (optional): a list with two values of energy of PKA in keV for more than
                            equal to and less than equal for filtering the data , e.g. [1, 5]
                            will match all the cascades with 1keV to 5keV, [1, 1] will only match 1keV,
                            ["", 5] will match less than 5keV (default: ["", ""])

    archiveName (optional): archive name to look for in the cascadesDB, comparison is not exact, similar strings are matched (default: "")
    """

    return _extractXmlNumbers(_cookQueryUrl(author, doi, material, tempRange, energyRange, archiveName))


def queryCdbTodownloadMetaFilesXml(baseDirPathToDownload, author="", doi="", material="", tempRange=["", ""], energyRange=["", ""], archiveName=""):
    """queries cascades from cascadesDB.

    Returns
    -------
    a list with meta file paths that satisfy the input filters

    Parameters
    -----------
    baseDirPathToDownload : directory path where all the meta files and xyz files will be
                            downloaded, keeping the same directory for download will make sure that the
                            data is downloaded only once
    author (optional): author name to look for in the cascadesDB, comparison is not exact, similar strings are matched (default: "")
    doi (optional): doi to look for in the cascadesDB (default: "")
    material (optional): material to look for in the cascadesDB e.g. Fe, W (default: "")
    tempRange (optional): a list with two values of temperature in Kelvin for more than
                          equal to and less than equal for filtering the data , e.g. [300, 500]
                          will match all the cascades with 300K to 500K, [300, 300] will only match 300K,
                          ["", 500] will match less than 500K (default: ["", ""])
    energyRange (optional): a list with two values of energy of PKA in keV for more than
                            equal to and less than equal for filtering the data , e.g. [1, 5]
                            will match all the cascades with 1keV to 5keV, [1, 1] will only match 1keV,
                            ["", 5] will match less than 5keV (default: ["", ""])

    archiveName (optional): archive name to look for in the cascadesDB, comparison is not exact, similar strings are matched (default: "")
    """

    fileNumbers = _extractXmlNumbers(_cookQueryUrl(
        author, doi, material, tempRange, energyRange, archiveName))
    print(len(fileNumbers), "satisfy the query.")
    metaFilePaths = []
    for fileNumber in fileNumbers:
        filePath = _downloadMetaFileXml(fileNumber, baseDirPathToDownload)
        metaFilePaths.append(filePath)
    return metaFilePaths


def queryCdbTodownloadMetaFilesXmlAndXyz(baseDirPathToDownload, author="", doi="", material="", tempRange=["", ""], energyRange=["", ""], archiveName=""):
    """queries cascades from cascadesDB.

    Returns
    -------
    two lists with meta file paths and corresponding xyz directory that satisfy the input filters

    Parameters
    -----------
    baseDirPathToDownload : directory path where all the meta files and xyz files will be
                            downloaded, keeping the same directory for download will make sure that the
                            data is downloaded only once
    author (optional): author name to look for in the cascadesDB, comparison is not exact, similar strings are matched (default: "")
    doi (optional): doi to look for in the cascadesDB (default: "")
    material (optional): material to look for in the cascadesDB e.g. Fe, W (default: "")
    tempRange (optional): a list with two values of temperature in Kelvin for more than
                          equal to and less than equal for filtering the data , e.g. [300, 500]
                          will match all the cascades with 300K to 500K, [300, 300] will only match 300K,
                          ["", 500] will match less than 500K (default: ["", ""])
    energyRange (optional): a list with two values of energy of PKA in keV for more than
                            equal to and less than equal for filtering the data , e.g. [1, 5]
                            will match all the cascades with 1keV to 5keV, [1, 1] will only match 1keV,
                            ["", 5] will match less than 5keV (default: ["", ""])

    archiveName (optional): archive name to look for in the cascadesDB, comparison is not exact, similar strings are matched (default: "")
    """

    fileNumbers = _extractXmlNumbers(_cookQueryUrl(
        author, doi, material, tempRange, energyRange, archiveName))
    print(len(fileNumbers), "satisfy the query.")
    metaFilePaths = []
    xyzFilePaths = []
    for fileNumber in fileNumbers:
        metaFilePath = _downloadMetaFileXml(fileNumber, baseDirPathToDownload)
        xyzFilePath = _downloadAndUnzipXyzFiles(
            metaFilePath, baseDirPathToDownload)
        metaFilePaths.append(metaFilePath)
        xyzFilePaths.append(xyzFilePath)
    return metaFilePaths, xyzFilePaths


def getInfoFromMeta(metaInfo, metaFilePath, xyzFilePath):
    """ returns info and extrainfo cooked from the input metaFile. These info can be used to process a cascade"""
    info, extraInfo = get_info_templates()
    extraInfo["energy"] = float(metaInfo['PKA']['energy']['#text'])  # assuming kev (TODO check)
    extraInfo['sim_time'] = float(metaInfo['sim_time']['#text'])
    extraInfo["substrate"] = metaInfo['material']['formula']
    potUsed = metaInfo['interatomic_potential']['uri']
    cdborg = "https://cascadesdb.org/potential/"
    if (potUsed.startswith(cdborg)): potUsed = "P" + potUsed[len(cdborg):]# + "-cdbpot"
    cdborg = "https://cascadesdb.iaea.org/potential/"
    if (potUsed.startswith(cdborg)): potUsed = "P" + potUsed[len(cdborg):]# + "-cdbpot"
    extraInfo["potential"] = potUsed
    extraInfo["es"] = metaInfo['electronic_stopping'].lower() == "true"
    extraInfo["has_pka"] = False
    extraInfo["input_source"] = metaFilePath
    extraInfo["tags"] = metaInfo['data']['archive_name']
    extraInfo["author"] = metaInfo['attribution']['@id'] + "-" + metaInfo['attribution']['name']
    extraInfo["id"] = metaInfo['@id']
    info["lat_param"] = float(
        metaInfo['material']['lattice_parameters']['a']['#text'])
    info["box_size_x"] = float(metaInfo['simulation_box']
                            ['box_X_length']['#text'])
    info["box_size_y"] = float(metaInfo['simulation_box']
                            ['box_Y_length']['#text'])
    info["box_size_z"] = float(metaInfo['simulation_box']
                            ['box_Z_length']['#text'])
    info["n_cells_x"] = -1  # int(extraInfo["boxSize"] / info["lat_param"])
    info["n_cells_y"] = -1  # int(extraInfo["boxSize"] / info["lat_param"])
    info["n_cells_z"] = -1  # int(extraInfo["boxSize"] / info["lat_param"])
    info["origin_type"] = 1
    info["temperature"] = float(metaInfo['initial_temperature']['#text'])
    info["structure"] = metaInfo['material']['structure']
    info["xyz_file"] = xyzFilePath
    info["xyz_file_type"] = "CASCADESDBLIKECOLS"
    return info, extraInfo

def mpiProcessXyzFilesInDirGivenInfo(xyzDir, info, extraInfoOrig, config, idStartIndex=0, onlyProcessTop = 0, prefix=[], suffix=["xyz"], excludePrefix=["init", "."], excludeSuffix=[], outFileName = ""):
    """processes cascades from a directory given info objects

    Returns
    -------
    a list of processed cascades, each item is a dictionary that corresponds to a cascade with varioush
    attibutes such as n_defects (number of defects), maxClusterSize, clusters,
    coords (coordinares of defects (x, y, z, isInterstitial, clusterId, isSurviving)). More on the structure of
    the cascade dictionary can be found in the documentation or can be explored with anuvikar web app.

    Parameters
    -----------
    xyzDir: directory path where all the input files and xyz files are
    info: info obtained from get_info_templates and modified (xyz_file_path, input_file can be left as default)
    extraInfoOrig: info obtained from get_info_templates (and possibly modified)
    config : configuration obtained from get_default_config (and possibly modified)
    idStartIndex (optional): if appending to list that already has cascades then set as cascades
                             in the list, this is to ensure id is unique for each cascade in a list,
                             important only if you view cascades in anuvikar web-app(default: 0)
    onlyProcessTop (optional): return if number of processed cascades are equal to or more than this value
    prefix (optional): a list of prefixes for xyz files in the archive, only files that start with one of the prefixes will be included in processing. (default: [])
    suffix (optional): a list of suffixes for xyz files in the archive, only files that end with one of the suffixes will be included in processing. (default: ["xyz"])
    excludePrefix (optional): a list of prefixes for non xyz files in the archive, files that start with one of these prefixes will NOT be included in processing. (default: ["init", "."])
    excludeSuffix (optional): a list of suffixes for non xyz files in the archive, files that end with one of the suffixes will NOT be included in processing. (default: [""])
    """
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if not(os.path.isdir(xyzDir) and os.path.exists(xyzDir)):
        return False, "Error in xyz directory path"
    xyzFiles = _getAllFilesWithPrefixSuffix(
        xyzDir, prefix, suffix, excludePrefix, excludeSuffix)
    files_per_process = len(xyzFiles) // size
    remainder = len(xyzFiles) % size
    if rank < remainder:
        start_index = rank * (files_per_process + 1)
        end_index = start_index + files_per_process + 1
    else:
        start_index = rank * files_per_process + remainder
        end_index = start_index + files_per_process
    xyzFiles = xyzFiles[start_index:end_index]
    print("from", rank, ": ", str(len(xyzFiles)) + " xyz files")
    res = []
    extraInfo = extraInfoOrig.copy()
    preId = str(extraInfo['id']) + '-' if len(extraInfo['id']) > 0  else ""
    print(preId)
    for i, xyzFile in enumerate(xyzFiles):
        print("processing " + str(i + 1) + ": " + xyzFile)
        extraInfo['id'] = preId + str(idStartIndex + i + 1)
        info["xyz_file"] = xyzFile
        extraInfo["input_source"] = xyzFile
        isSuccess, curRes = process_xyz_file(info, extraInfo, config)
        if (isSuccess):
            res.append(curRes)
        else:
            print(curRes)
        if onlyProcessTop > 0 and len(res) >= onlyProcessTop:
            break
    allRes = comm.gather(res, root=0)
    if rank == 0 and outFileName != "":
        print("Writing results to ", outFileName)
        with open(outFileName, 'w') as f:
            json.dump(allRes, f)
    return True, allRes


def ippProcessXyzFilesInDirGivenInfo(xyzDir, info, extraInfoOrig, config, view, idStartIndex=0, onlyProcessTop = 0, prefix=[], suffix=["xyz"], excludePrefix=["init", "."], excludeSuffix=[], outFileName = ""):
    """processes cascades from a directory given info objects

    Returns
    -------
    a list of processed cascades, each item is a dictionary that corresponds to a cascade with varioush
    attibutes such as n_defects (number of defects), maxClusterSize, clusters,
    coords (coordinares of defects (x, y, z, isInterstitial, clusterId, isSurviving)). More on the structure of
    the cascade dictionary can be found in the documentation or can be explored with anuvikar web app.

    Parameters
    -----------
    xyzDir: directory path where all the input files and xyz files are
    info: info obtained from get_info_templates and modified (xyz_file_path, input_file can be left as default)
    extraInfoOrig: info obtained from get_info_templates (and possibly modified)
    config : configuration obtained from get_default_config (and possibly modified)
    idStartIndex (optional): if appending to list that already has cascades then set as cascades
                             in the list, this is to ensure id is unique for each cascade in a list,
                             important only if you view cascades in anuvikar web-app(default: 0)
    onlyProcessTop (optional): return if number of processed cascades are equal to or more than this value
    prefix (optional): a list of prefixes for xyz files in the archive, only files that start with one of the prefixes will be included in processing. (default: [])
    suffix (optional): a list of suffixes for xyz files in the archive, only files that end with one of the suffixes will be included in processing. (default: ["xyz"])
    excludePrefix (optional): a list of prefixes for non xyz files in the archive, files that start with one of these prefixes will NOT be included in processing. (default: ["init", "."])
    excludeSuffix (optional): a list of suffixes for non xyz files in the archive, files that end with one of the suffixes will NOT be included in processing. (default: [""])
    """
    if not(os.path.isdir(xyzDir) and os.path.exists(xyzDir)):
        return False, "Error in xyz directory path"
    xyzFiles = _getAllFilesWithPrefixSuffix(
        xyzDir, prefix, suffix, excludePrefix, excludeSuffix)
    print(str(len(xyzFiles)) + " xyz files")
    res = []
    extraInfo = extraInfoOrig.copy()
    preId = str(extraInfo['id']) + '-' if len(extraInfo['id']) > 0  else ""
    if onlyProcessTop > 0: xyzFiles = xyzFiles[:onlyProcessTop]
    def processOne(iXyzFile):
        i = iXyzFile[0]
        xyzFile = iXyzFile[1]
        extraInfo['id'] = preId + str(idStartIndex + i + 1)
        info["xyz_file"] = xyzFile
        extraInfo["input_source"] = xyzFile
        print("processing " + str(i + 1) + ": " + xyzFile)
        isSuccess, curRes = process_xyz_file(info, extraInfo, config)
        return (isSuccess, curRes)
    res = view.map_sync(processOne, enumerate(xyzFiles))
    cascades = []
    for i, isSuccessCascade in enumerate(res):
        if isSuccessCascade[0]: cascades.append(isSuccessCascade[1])
        else: print("error in : ", i, isSuccessCascade[1])
    if outFileName != "":
       print("Writing results to ", outFileName)
       with open(outFileName, 'w') as f:
           json.dump(cascades, f)
    return cascades

def ippProcessXyzFileFramesGivenInfo(info, extraInfoOrig, config, view, idStartIndex=0, outFileName = "", isGather = 0):
    """processes cascades from a directory given info objects

    Returns
    -------
    a list of processed cascades, each item is a dictionary that corresponds to a cascade with varioush
    attibutes such as n_defects (number of defects), maxClusterSize, clusters,
    coords (coordinares of defects (x, y, z, isInterstitial, clusterId, isSurviving)). More on the structure of
    the cascade dictionary can be found in the documentation or can be explored with anuvikar web app.

    Parameters
    -----------
    xyzFilePath: file path of the xyz file
    info: info obtained from get_info_templates and modified (xyz_file_path, input_file can be left as default)
    extraInfoOrig: info obtained from get_info_templates (and possibly modified)
    config : configuration obtained from get_default_config (and possibly modified)
    idStartIndex (optional): if appending to list that already has cascades then set as cascades
                             in the list, this is to ensure id is unique for each cascade in a list,
                             important only if you view cascades in anuvikar web-app(default: 0)
    onlyProcessTop (optional): return if number of processed cascades are equal to or more than this value
    """
    xyz_path = info.get('xyz_file', info.get('xyzFilePath'))
    if not(os.path.exists(xyz_path)):
        return False, "Error in xyz file path"
    all_frames = config.get('all_frames', config.get('allFrames'))
    totalFrames = all_frames
    size = len(view.client.ids)
    framesPerProcess = totalFrames // size
    remainder = totalFrames % size
    limits = []
    for rank in range(size):
      if rank < remainder:
          startIndex = rank * (framesPerProcess + 1)
          endIndex = startIndex + framesPerProcess + 1
      else:
          startIndex = rank * framesPerProcess + remainder
          endIndex = startIndex + framesPerProcess
      limits.append((rank, startIndex, endIndex))
    def processOne(rankLimits):
        rank = rankLimits[0]
        startI = rankLimits[1]
        endI = rankLimits[2]
        info['frame_start'] = startI
        info['frame_end'] = endI
        print("from", rank, ": ", str(startI) + " to " + str(endI))
        extraInfo = extraInfoOrig.copy()
        preId = str(extraInfo['id']) + '-' if len(extraInfo['id']) > 0  else ""
        extraInfo['id'] = preId + str(idStartIndex + startI + 1)
        return process_xyz_file(info, extraInfo, config)
    res = view.map_sync(processOne, limits)
    cascades = []
    for i, isSuccessCascade in enumerate(res):
        if isSuccessCascade[0]:
            if type(isSuccessCascade[1]) == list:
                cascades += isSuccessCascade[1]
            else:
                cascades.append(isSuccessCascade[1])
        else: print("error in : ", i, isSuccessCascade[1])
    if outFileName != "":
       print("Writing results to ", outFileName)
       with open(outFileName, 'w') as f:
           json.dump(cascades, f)
    return cascades


    if (isSuccess):
        if type(curRes) == list:
            res = curRes
        else:
            res = [curRes]
    if isGather:
        allRes = comm.gather(res, root=0)
    else:
        allRes = res
    if outFileName != "" and (not isGather or (isGather and rank == 0)) :
        print("Writing results to ", outFileName)
        with open(outFileName, 'w') as f:
            json.dump(allRes, f)
    return True, allRes


def mpiProcessXyzFileFramesGivenInfo(info, extraInfoOrig, config, idStartIndex=0, outFileName = "", isGather = 0):
    """processes cascades from a directory given info objects

    Returns
    -------
    a list of processed cascades, each item is a dictionary that corresponds to a cascade with varioush
    attibutes such as n_defects (number of defects), maxClusterSize, clusters,
    coords (coordinares of defects (x, y, z, isInterstitial, clusterId, isSurviving)). More on the structure of
    the cascade dictionary can be found in the documentation or can be explored with anuvikar web app.

    Parameters
    -----------
    xyzFilePath: file path of the xyz file
    info: info obtained from get_info_templates and modified (xyz_file_path, input_file can be left as default)
    extraInfoOrig: info obtained from get_info_templates (and possibly modified)
    config : configuration obtained from get_default_config (and possibly modified)
    idStartIndex (optional): if appending to list that already has cascades then set as cascades
                             in the list, this is to ensure id is unique for each cascade in a list,
                             important only if you view cascades in anuvikar web-app(default: 0)
    onlyProcessTop (optional): return if number of processed cascades are equal to or more than this value
    """
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    xyz_path = info.get('xyz_file', info.get('xyzFilePath'))
    if not(os.path.exists(xyz_path)):
        return False, "Error in xyz file path"
    all_frames = config.get('all_frames', config.get('allFrames'))
    totalFrames = all_frames
    framesPerProcess = totalFrames // size
    remainder = totalFrames % size
    if rank < remainder:
        startIndex = rank * (framesPerProcess + 1)
        endIndex = startIndex + framesPerProcess + 1
    else:
        startIndex = rank * framesPerProcess + remainder
        endIndex = startIndex + framesPerProcess
    info['frame_start'] = startIndex
    info['frame_end'] = endIndex
    print("from", rank, ": ", str(startIndex) + " to " + str(endIndex))
    res = []
    extraInfo = extraInfoOrig.copy()
    preId = str(extraInfo['id']) + '-' if len(extraInfo['id']) > 0  else ""
    extraInfo['id'] = preId + str(idStartIndex + 1)
    isSuccess, curRes = process_xyz_file(info, extraInfo, config)
    res = []
    if (isSuccess):
        if type(curRes) == list:
            res = curRes
        else:
            res = [curRes]
    if isGather:
        allRes = comm.gather(res, root=0)
    else:
        allRes = res
    if outFileName != "" and (not isGather or (isGather and rank == 0)) :
        print("Writing results to ", outFileName)
        with open(outFileName, 'w') as f:
            json.dump(allRes, f)
    return True, allRes


# Backward-compatible aliases for renamed functions
getDefaultConfig = get_default_config
getDefaultInfos = get_info_templates
processXyzFileGivenInfo = process_xyz_file
processXyzFilesInDirGivenInfo = process_xyz_dir
processXyzFileWithInputFile = process_xyz_with_input_file
processXyzFilesInDirWithInputFiles = process_xyz_dir_with_input_files
writeResultsToJSON = write_results_json
