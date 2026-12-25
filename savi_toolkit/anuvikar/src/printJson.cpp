#include <cluster2features.hpp>
#include <printJson.hpp>
#include <results.hpp>
#include <sstream>
#include <iomanip>

void printClusterIds(const std::unordered_map<int, std::vector<int>> clusters,
                     std::ostream &outfile) {
  size_t i = 0;
  for (const auto &it : clusters) {
    outfile << '"' << it.first << "\":";
    outfile << "[";
    avi::writeVector(it.second, outfile);
    outfile << "]";
    if (i != clusters.size() - 1) outfile << ", ";
    outfile << "\n";
    ++i;
  }
}

void printClusterIVs(const std::unordered_map<int, int> clusters,
                     std::ostream &outfile) {
  size_t i = 0;
  for (const auto &it : clusters) {
    outfile << '"' << it.first << "\":";
    outfile << it.second;
    if (i != clusters.size() - 1) outfile << ", ";
    outfile << "\n";
    ++i;
  }
}

void printSingleFeat(const avi::featT &feats, std::ostream &outfile) {
  outfile << "\"dist\": ";
  outfile << "[";
  avi::writeStdAr(std::get<0>(feats), outfile);
  outfile << "],\n";
  outfile << "\"angle\": ";
  outfile << "[";
  avi::writeStdAr(std::get<1>(feats), outfile);
  /*
  outfile << "],\n";
  outfile << "\"adjNn2\": ";
  outfile << "[";
  avi::writeStdAr(std::get<2>(feats), outfile);
  */
  outfile << "]\n";
}

void printFeats(const std::unordered_map<int, avi::featT> &feats,
                std::ostream &outfile) {
  size_t count = 0;
  for (const auto &it : feats) {
    outfile << '"' << it.first << "\":";
    outfile << "{";
    printSingleFeat(it.second, outfile);
    outfile << "}";
    if (count++ != feats.size() - 1) outfile << ", ";
    outfile << "\n";
  }
}

auto strSimulationCode(avi::XyzFileType code) {
  return (code == avi::XyzFileType::cascadesDbLikeCols)
             ? "cascadesDbLikeCols"
             : (code == avi::XyzFileType::lammpsWithStdHeader)
                   ? "lammpsWithStdHeader"
                   : (code == avi::XyzFileType::parcasWithStdHeader)
                      ? "parcasWithStdHeader"
                      : (code == avi::XyzFileType::lammpsDisplacedCompute)
                        ? "lammpsDisp"
                        : "generic-XYZ";
}

std::string errorStr(avi::ErrorStatus err) {
  if (err == avi::ErrorStatus::inputFileMissing) {
    return "Could not read input file";
  } else if (err == avi::ErrorStatus::InputFileincomplete) {
    return "Input file doesn't have missing/incorrect info";
  } else if (err == avi::ErrorStatus::inputFileReadError) {
    return "Input file read error.";
  } else if (err == avi::ErrorStatus::xyzFileMissing) {
    return "Xyz file missing.";
  } else if (err == avi::ErrorStatus::xyzFileReadError) {
    return "Xyz file read err";
  } else if (err == avi::ErrorStatus::unknownSimulator) {
    return "Input file doesn't have LAMMPS/PARCAS/DISPLACED simulation input "
           "type";
  } else if (err == avi::ErrorStatus::xyzFileDefectsProcessingError) {
    return "XYZ file has too many defects or zero atoms";
  } else if (err == avi::ErrorStatus::vacOverflow) {
    return "Too many vacancies";
  } else if (err == avi::ErrorStatus::siaOverflow) {
    return "Too many Sias";
  } else if (err == avi::ErrorStatus::defectOverflow) {
    return "Too many defects";
  } else if (err == avi::ErrorStatus::threshOverflow) {
    return "Too many threshold based defects";
  } else if (err == avi::ErrorStatus::siaVacDiffOverflow) {
    return "Too big difference in sia & vacancy.";
  } else if (err == avi::ErrorStatus::noError) {
    return "";
  }
  return "Unknown error!";
}

void printExtraCols(std::vector<std::vector<double>> ec, std::ostream &outfile) {
  size_t i = 0;
  for (const auto &it : ec) {
    outfile << "[";
    avi::writeVector(it, outfile);
    outfile << "]";
    if (i != ec.size() - 1) outfile << ", ";
    ++i;
  }
}


// HCP row-consistent assignment provenance (only when requested).
void printRows(const avi::RowAssignRes &r, std::ostream &outfile) {
  outfile << ",\"row_assignment\": {\"mode\": \"auto\", \"status\": \"" << r.status << "\""
          << ", \"params\": {\"t0\": " << r.t0 << ", \"link\": " << r.link
          << ", \"accept_deg\": " << r.acceptDeg << ", \"apply_deg\": " << r.applyDeg
          << ", \"min_pairs\": " << r.minPairs << ", \"targets\": " << r.targets
          << ", \"decision\": " << r.decision << ", \"pair_deg\": " << r.pairDeg
          << ", \"patch_pairs\": " << r.patchPairs << "}"
          << ", \"n_atoms\": " << r.nAtoms << ", \"n_candidates\": " << r.nCandidates
          << ", \"n_switched\": " << r.nSwitched << ", \"n_regions\": " << r.nRegions
          << ", \"n_row_site_beyond_nn\": " << r.nRowSiteBeyondNn
          << ", \"n_moved_beyond_nn\": " << r.nMovedBeyondNn
          << ", \"n_site_conflicts\": " << r.nSiteConflicts
          << ", \"moved\": " << r.movedTotal << ", \"dV\": " << r.dVTotal
          << ", \"dX\": " << r.dXTotal << ", \"seconds\": " << r.seconds;
  outfile << ", \"regions\": [";
  for (size_t k = 0; k < r.regions.size(); k++) {
    const auto &R = r.regions[k];
    const auto &b = R.axes[R.best];
    if (k) outfile << ", ";
    outfile << "{\"centre\": [" << R.centre[0] << ", " << R.centre[1] << ", " << R.centre[2] << "]"
            << ", \"atoms\": " << R.nAtoms << ", \"first_atom\": " << R.firstAtom
            << ", \"V0\": " << R.V0 << ", \"X0\": " << R.X0
            << ", \"axis\": \"" << avi::rowAxisLabels[b.axis] << "\", \"axis_vector\": ["
            << avi::rowAxisDirs[b.axis][0] << ", " << avi::rowAxisDirs[b.axis][1] << ", "
            << avi::rowAxisDirs[b.axis][2] << "]"
            << ", \"m\": " << b.med << ", \"p90\": " << b.p90 << ", \"pairs\": " << b.nAll
            << ", \"aligned\": " << b.aligned << ", \"V_after\": " << R.V0 + b.dV;
    if (R.runner >= 0)
      outfile << ", \"runner_axis\": \"" << avi::rowAxisLabels[R.axes[R.runner].axis]
              << "\", \"runner_m\": " << R.axes[R.runner].med;
    else
      outfile << ", \"runner_axis\": null, \"runner_m\": null";
    outfile << ", \"accepted\": " << (R.accepted ? "true" : "false") << ", \"reason\": \""
            << R.reason << "\", \"moved\": " << R.moved << ", \"dV\": " << R.dV
            << ", \"dX\": " << R.dX << ", \"local_pairs\": " << R.localPairs << ", \"axes\": [";
    for (size_t q = 0; q < R.axes.size(); q++) {
      const auto &p = R.axes[q];
      if (q) outfile << ", ";
      outfile << "[\"" << avi::rowAxisLabels[p.axis] << "\", " << p.nAll << ", " << p.med
              << ", " << p.aligned << ", " << p.dV << "]";
    }
    outfile << "]}";
  }
  outfile << "]";
  if (r.recordAtoms) {
    outfile << ", \"moved_atoms\": [";
    for (size_t k = 0; k < r.movedAtoms.size(); k++) {
      const auto &m = r.movedAtoms[k];
      if (k) outfile << ", ";
      outfile << "[" << m.first << ", " << m.second[0] << ", " << m.second[1] << ", "
              << m.second[2] << "]";
    }
    outfile << "]";
    // diagnostic: [atom, region, axis, from(3), to(3), pos(3)], origin-relative A
    outfile << ", \"chain_detail\": [";
    for (size_t k = 0; k < r.chainDetail.size(); k++) {
      const auto &q = r.chainDetail[k];
      if (k) outfile << ", ";
      outfile << "[" << q.region << ", " << q.axis << ", " << q.dD << ", " << q.dV << ", " << q.atoms
              << ", " << (q.applied ? 1 : 0) << ", [";
      for (size_t i = 0; i < q.angs.size(); i++) outfile << (i ? ", " : "") << q.angs[i];
      outfile << "]]";
    }
    outfile << "]";
    outfile << ", \"moved_detail\": [";
    for (size_t k = 0; k < r.movedDetail.size(); k++) {
      const auto &m = r.movedDetail[k];
      if (k) outfile << ", ";
      outfile << "[" << m.atom << ", " << m.region << ", " << m.axis;
      for (const auto *v : {&m.from, &m.to, &m.pos})
        for (int i = 0; i < 3; i++) outfile << ", " << (*v)[i];
      outfile << "]";
    }
    outfile << "]";
  }
  outfile << "}\n";
}

// FCC fault-patch stream (only when requested): tagged nodes and patches.
void printFault(const avi::FaultStreamRes &f, std::ostream &outfile) {
  const auto &V = avi::faultVariants112();
  const auto &N = avi::faultNormals111();
  auto tri = [&outfile](const std::array<int, 3> &t) {
    outfile << "[" << t[0] << ", " << t[1] << ", " << t[2] << "]";
  };
  outfile << ",\"fault_stream\": {\"t_low\": " << f.tLow
          << ", \"t_high\": " << f.tHigh << ", \"tol_mag\": " << f.tolMag
          << ", \"tol_deg\": " << f.tolDeg << ", \"min_units\": " << f.minUnits
          << ", \"n_candidates\": " << f.nCandidates << ", \"n_nodes\": " << f.nNodes
          << ", \"n_units\": " << f.nUnits << ", \"n_patches_all\": " << f.nPatches
          << ", \"largest_rejected\": " << f.largestRejected
          << ", \"n_accepted\": " << f.patches.size() << ", \"unit_mode\": " << f.unitMode
          << ", \"require_opposite\": " << f.requireOpposite << ", \"j_hist\": [";
  avi::writeVector(f.jHist, outfile);
  outfile << "], \"ang_hist\": [";
  avi::writeVector(f.angHist, outfile);
  outfile << "], \"classes\": [";
  const auto &C = avi::faultJumpClasses();
  for (size_t c = 0; c < C.size(); c++) {
    outfile << "{\"name\": \"" << C[c].name << "\", \"denominator\": " << C[c].denominator
            << ", \"forms_patches\": " << C[c].formsPatches << ", \"n_units\": "
            << (c < f.nUnitsByClass.size() ? f.nUnitsByClass[c] : 0) << "}";
    if (c + 1 < C.size()) outfile << ", ";
  }
  outfile << "]}\n";
  // [site xyz, atom xyz, offset, kind]; kind 1 = threshold pair, 2 = sub-threshold
  outfile << ",\"fault_pairs\": [";
  for (size_t i = 0; i < f.nodes.size(); i++) {
    const auto &n = f.nodes[i];
    outfile << "[" << n.site[0] << ", " << n.site[1] << ", " << n.site[2] << ", "
            << n.atom[0] << ", " << n.atom[1] << ", " << n.atom[2] << ", "
            << n.offset << ", " << n.kind << "]";
    if (i + 1 < f.nodes.size()) outfile << ", ";
  }
  outfile << "]\n";
  outfile << ",\"fault_patches\": [";
  for (size_t p = 0; p < f.patches.size(); p++) {
    const auto &pt = f.patches[p];
    outfile << "{\"plane\": ";
    tri(N[pt.plane]);
    outfile << ", \"variant\": ";
    tri(V[pt.variant]);
    outfile << ", \"height\": " << pt.height << ", \"layer_pair\": " << pt.layerPair
            << ", \"n_units\": " << pt.units.size() << ", \"nodes\": [";
    avi::writeVector(pt.nodes, outfile);
    // units: [lower node, upper node, |J|/|b|, angle (deg), midpoint xyz, opposite sense]
    outfile << "], \"units\": [";
    for (size_t q = 0; q < pt.units.size(); q++) {
      const auto &u = f.units[pt.units[q]];
      outfile << "[" << u.lo << ", " << u.up << ", " << u.mag << ", " << u.ang << ", "
              << u.mid[0] << ", " << u.mid[1] << ", " << u.mid[2] << ", " << u.opp << "]";
      if (q + 1 < pt.units.size()) outfile << ", ";
    }
    // perfect-class units chained to the patch in its layer pair (variant in a/2)
    outfile << "], \"inner\": [";
    for (size_t g = 0; g < pt.inner.size(); g++) {
      outfile << "{\"variant\": ";
      tri(C[1].vectors[pt.inner[g].first]);
      outfile << ", \"class\": \"" << C[1].name << "\", \"units\": [";
      const auto &ids = pt.inner[g].second;
      for (size_t q = 0; q < ids.size(); q++) {
        const auto &u = f.units[ids[q]];
        outfile << "[" << u.lo << ", " << u.up << ", " << u.mag << ", " << u.ang << ", "
                << u.mid[0] << ", " << u.mid[1] << ", " << u.mid[2] << ", " << u.opp << "]";
        if (q + 1 < ids.size()) outfile << ", ";
      }
      outfile << "]}";
      if (g + 1 < pt.inner.size()) outfile << ", ";
    }
    outfile << "]}";
    if (p + 1 < f.patches.size()) outfile << ", ";
  }
  outfile << "]\n";
  // raw jumps: [midpoint xyz, bond offset (half-lattice), J xyz = d(second) - d(first)]
  outfile << ",\"fault_jumps\": [";
  for (size_t q = 0; q < f.jumps.size(); q++) {
    const auto &j = f.jumps[q];
    outfile << "[" << j.mid[0] << ", " << j.mid[1] << ", " << j.mid[2] << ", "
            << j.bond[0] << ", " << j.bond[1] << ", " << j.bond[2] << ", "
            << j.J[0] << ", " << j.J[1] << ", " << j.J[2] << "]";
    if (q + 1 < f.jumps.size()) outfile << ", ";
  }
  outfile << "]\n";
  if (f.unitMode == 1) {
    outfile << ",\"fcc_displacement_field\": {\"sites\":[";
    for (size_t i = 0; i < f.sampledSites.size(); ++i) {
      if (i) outfile << ",";
      const auto &v = f.sampledSites[i];
      outfile << "[" << v[0] << "," << v[1] << "," << v[2] << ","
              << v[3] << "," << v[4] << "," << v[5] << "]";
    }
    outfile << "],\"endpoints\":[";
    for (size_t i = 0; i < f.jumpSites.size(); ++i) {
      if (i) outfile << ",";
      outfile << "[" << f.jumpSites[i][0] << "," << f.jumpSites[i][1] << "]";
    }
    outfile << "]}\n";
  }
  if (f.registryMeasured) {
    outfile << ",\"fcc_stacking_registry\": [";
    for (size_t i = 0; i < f.registry.size(); ++i) {
      const auto &t = f.registry[i];
      if (i) outfile << ", ";
      outfile << "[" << t.mid[0] << ", " << t.mid[1] << ", " << t.mid[2]
              << ", " << t.normal[0] << ", " << t.normal[1] << ", " << t.normal[2]
              << ", " << t.residual << "]";
    }
    outfile << "]\n";
  }
}

void avi::resToKeyValue(std::ostream &outfile,
                             const avi::resultsT &res) {
  auto printDefects = [&outfile](const avi::DefectVecT &d) {
    size_t count = 0;
    for (const auto &x : d) {
      outfile << "[" << std::get<0>(x)[0] << ", " << std::get<0>(x)[1] << ", "
              << std::get<0>(x)[2] << ", " << std::get<1>(x) << ", "
              << std::get<2>(x) << ", " << std::get<3>(x) << "]";
      if (count++ < (d.size() - 1)) outfile << ", ";
    }
  };
  outfile << "\"error\":\"" << errorStr(res.err) << "\",\n"
          << "\"n_sia\":" << res.nSia << ",\n"
          << "\"n_vac\":" << res.nVac << ",\n"
          << "\"n_defects\":" << res.nDefects << ",\n"
          << "\"n_clusters\":" << res.nClusters << ",\n"
          << "\"max_sia_size\":" << res.maxClusterSizeI << ",\n"
          << "\"max_vac_size\":" << res.maxClusterSizeV << ",\n"
          << "\"max_cluster_size\":"
          << std::max(res.maxClusterSizeI, res.maxClusterSizeV) << ",\n"
          << "\"clust_frac_sia\":" << res.inClusterFractionI << ",\n"
          << "\"clust_frac_vac\":" << res.inClusterFractionV << ",\n"
          << "\"clust_frac\":"
          << (res.inClusterFractionI + res.inClusterFractionV) / 2.0 << ",\n";
  outfile << "\"coords\": [";
  printDefects(res.defects);
  outfile << "],\n";
  outfile << "\"clusters\": ";
  outfile << "{";
  printClusterIds(res.clusters, outfile);
  outfile << "}";
  outfile << ",\n";
  outfile << "\"cluster_sizes\": ";
  outfile << "{";
  printClusterIVs(res.clustersIV, outfile);
  outfile << "}";
  outfile << ",\n";
  outfile << "\"features\": ";
  outfile << "{";
  printFeats(res.feats, outfile);
  outfile << "}";
  outfile << ",\n";
  outfile << "\"co_defects\": [";
  avi::writeVector(res.coDefects, outfile);
  outfile << "],\n";
  outfile << "\"extra_cols\": [";
  printExtraCols(res.extraCols, outfile);
  outfile << "]\n";
  if (res.fault.enabled) printFault(res.fault, outfile);
  if (res.rows.enabled) printRows(res.rows, outfile);
  if (res.frank.enabled) avi::printFrankJump(res.frank, outfile);
  if (res.hcpField.enabled) avi::printHcpField(res.hcpField, outfile);
}

void avi::infoToKeyValue(std::ostream &outfile,
                              const avi::InputInfo &i,
                              const avi::ExtraInfo &ei) {
  outfile << "\"xyz_file\": \"" << i.xyzFilePath << "\",\n"
          << "\"id\": \"" << ei.id << "\",\n"
          << "\"substrate\": \"" << ei.substrate << "\",\n"
          << "\"code\": \"" << strSimulationCode(i.xyzFileType)
          << "\",\n"
          << "\"energy\":" << ei.energy << ",\n"
          << "\"structure\": \"" << i.structure << "\",\n"
          << "\"sim_time\":" << ei.simulationTime << ",\n"
          << "\"n_cells\": [" << i.ncellX << ", " << i.ncellY << ", "
	  << i.ncellZ << "],\n"
          << "\"n_atoms_read\": " << i.nAtomsRead << ",\n"
          << "\"box\": [" << i.boxSizeX << ", " << i.boxSizeY << ", "
	  << i.boxSizeZ << "],\n"
          << "\"origin\": [" << i.originX << ", " << i.originY << ", "
          << i.originZ << "],\n"
          << "\"pka_theta\":" << ei.rectheta << ",\n"
          << "\"pka_phi\":" << ei.recphi << ",\n"
          << "\"pka\": [" << ei.xrec << ", " << ei.yrec << ", "
          << ei.zrec << "],\n"
          << "\"xyz_col_start\":" << i.xyzColumnStart << ",\n"
          << "\"extra_col_range\": [" << i.extraColumnStart << ", " << i.extraColumnEnd << "],\n"
          << "\"lat_param\":" << i.latticeConst << ",\n"
          << "\"lat_c\":" << i.latticeConstC << ",\n"
          << "\"temperature\":" << i.temperature << ",\n"
          << "\"input_source\": \"" << ei.infile << "\",\n"
          << "\"tags\": \"" << ei.tags << "\",\n"
          << "\"potential\": \"" << ei.potentialUsed << "\",\n"
          << "\"author\": \"" << ei.author << "\",\n"
          << "\"has_pka\":" << ei.isPkaGiven << ",\n"
          << "\"es\":" << ei.es << ",\n"
          << "\"origin_type\":" << i.originType; // << ",\n";
}

void avi::configToKeyValue(std::ostream &outfile,
                                const avi::Config &c) {
  outfile << "\"version\": \"" << "1.0" << "\",\n"
          << "\"only_defects\": \"" << c.onlyDefects << "\",\n"
          << "\"find_distribution\": \"" << c.isFindDistribAroundPKA << "\",\n"
          << "\"find_cluster_features\": \"" << c.isFindClusterFeatures << "\",\n"
          << "\"ignore_boundary_defects\": \"" << c.isIgnoreBoundaryDefects << "\",\n"
          << "\"add_threshold_defects\": \""
          << c.isAddThresholdDefects << "\",\n"
          << "\"filter_zero_size_clusters\":" << c.filterZeroSizeClusters << ",\n"
          << "\"threshold_factor\":" << c.thresholdFactor << ",\n"
          << "\"log_mode\":" << c.logMode << ",\n"
          << "\"log_file_path\": \"" << c.logFilePath << "\",\n"
          << "\"output_json_file_path\": \"" << c.outputJSONFilePath << "\""; // << ",\n";
}

void avi::printJson(std::ostream &outfile, const avi::InputInfo &i,
                         const avi::ExtraInfo &ei,
                         const avi::resultsT &res) {
  outfile << std::fixed << std::setprecision(4);
  outfile << "{";
  outfile << "\"version\": \"1.0\",\n";
  avi::infoToKeyValue(outfile, i, ei);
  outfile << ",\n";
  avi::resToKeyValue(outfile, res);
  outfile << "}\n";
}
// const char * c = outfile.str().c_str();
