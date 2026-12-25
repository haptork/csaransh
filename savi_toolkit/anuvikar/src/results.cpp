/*!
 * @file
 * Finding different features like cluster size distribution, distance and
 * angles of defects from PKA origin.
 * */
#include <cmath>
#include <limits>
#include <unordered_map>
#include <vector>

#include <helper.hpp>
#include <results.hpp>

#include <iostream>

// group defects into clusters
avi::DefectVecT avi::groupDefects(const avi::DefectVecT &defects,
                                            const double &latticeConst, const avi::Coords &box) {
  // Cluster in three stages:
  // 1) Build core clusters from surviving defects (same-type merges only).
  // 2) Attach each non-surviving defect to nearest surviving core (if close).
  // 3) Reconcile nearby non-surviving defects into local components so a close
  //    transient neighborhood does not get split across different clusters.
  using namespace DefectTWrap;

  avi::DefectVecT grouped = defects;
  if (grouped.empty()) return grouped;

  const auto nn = (std::sqrt(3) * latticeConst) / 2 + avi::invars::epsilon;
  const auto nn1sqr = nn * nn; // 1NN squared (BCC: (sqrt(3)/2*a)^2 = 3/4*a^2)
  const auto attachSqr = (latticeConst * latticeConst) + avi::invars::epsilon;
  const auto coreSqr = (nn * nn) * 4;
  // Slightly tighter than surviving attachment distance for non-surviving
  // local-connectivity propagation.
  const auto nonSurvLinkSqr = attachSqr * 0.6;

  std::vector<int> surviving;
  surviving.reserve(grouped.size());
  for (int i = 0; i < static_cast<int>(grouped.size()); ++i) {
    if (isSurviving(grouped[i])) surviving.push_back(i);
  }

  // No surviving defects: there is no stable anchor for cluster assignment.
  // Mark everything non-clustered so downstream counters treat them as singles.
  if (surviving.empty()) {
    for (auto &d : grouped) clusterId(d, 0);
    return grouped;
  }

  // Disjoint-set for surviving core components.
  std::vector<int> parent(grouped.size(), -1);
  std::vector<int> rank(grouped.size(), 0);
  for (auto idx : surviving) parent[idx] = idx;

  auto findRoot = [&parent](int x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  auto unite = [&findRoot, &parent, &rank](int a, int b) {
    auto ra = findRoot(a);
    auto rb = findRoot(b);
    if (ra == rb) return;
    if (rank[ra] < rank[rb]) std::swap(ra, rb);
    parent[rb] = ra;
    if (rank[ra] == rank[rb]) rank[ra]++;
  };

  // Stage 1: surviving core connectivity (same-type only).
  for (size_t ai = 0; ai < surviving.size(); ++ai) {
    const int i = surviving[ai];
    for (size_t bi = ai + 1; bi < surviving.size(); ++bi) {
      const int j = surviving[bi];
      if (isInterstitial(grouped[i]) != isInterstitial(grouped[j])) continue;
      if (calcDistSqr(coords(grouped[i]), coords(grouped[j]), box, coreSqr) < coreSqr) {
        unite(i, j);
      }
    }
  }

  // Compact cluster IDs for surviving cores.
  std::unordered_map<int, int> rootToCluster;
  int nextClusterId = 1;
  for (auto idx : surviving) {
    auto root = findRoot(idx);
    auto it = rootToCluster.find(root);
    if (it == rootToCluster.end()) {
      it = rootToCluster.emplace(root, nextClusterId++).first;
    }
    clusterId(grouped[idx], it->second);
  }

  // Count surviving SIAs per cluster (used for "real cluster" checks below).
  std::unordered_map<int, int> clusterSiaCount;
  for (auto idx : surviving) {
    if (isInterstitial(grouped[idx]))
      clusterSiaCount[clusterId(grouped[idx])]++;
  }

  // Stage 2a: Attach surviving vacancies to the nearest real SIA cluster within
  // 1NN distance. These are non-core border points: they inherit the SIA cluster
  // ID but are not themselves used to attract further defects.
  // A single SIA (clusterSiaCount < minClusterSize) cannot capture vacancies.
  for (auto idx : surviving) {
    if (!isVacancy(grouped[idx])) continue;
    double best = std::numeric_limits<double>::max();
    int bestSiaCluster = -1;
    for (auto j : surviving) {
      if (!isInterstitial(grouped[j])) continue;
      const int cid = clusterId(grouped[j]);
      if (clusterSiaCount[cid] < avi::invars::minClusterSize) continue;
      const auto d2 = calcDistSqr(coords(grouped[idx]), coords(grouped[j]), box, nn1sqr);
      if (d2 < nn1sqr && d2 < best) {
        best = d2;
        bestSiaCluster = cid;
      }
    }
    if (bestSiaCluster >= 0) {
      clusterId(grouped[idx], bestSiaCluster);
    }
  }

  // Stage 2: nearest surviving-core attachment (provisional for non-surviving).
  // Isolated SIAs (clusterSiaCount < minClusterSize) do not absorb non-surviving
  // defects; only real clusters (SIA or VAC) act as anchors.
  std::vector<int> provisionalCluster(grouped.size(), 0);
  std::vector<double> provisionalDist(grouped.size(),
                                      std::numeric_limits<double>::max());
  for (auto idx : surviving) {
    provisionalCluster[idx] = clusterId(grouped[idx]);
    provisionalDist[idx] = 0.0;
  }
  for (int i = 0; i < static_cast<int>(grouped.size()); ++i) {
    if (isSurviving(grouped[i])) continue;
    double best = std::numeric_limits<double>::max();
    int bestSurv = -1;
    for (auto j : surviving) {
      // Single surviving SIAs must not absorb non-surviving defects.
      if (isInterstitial(grouped[j]) &&
          clusterSiaCount[clusterId(grouped[j])] < avi::invars::minClusterSize)
        continue;
      const auto d2 = calcDistSqr(coords(grouped[i]), coords(grouped[j]), box, attachSqr);
      if (d2 < attachSqr && d2 < best) {
        best = d2;
        bestSurv = j;
      }
    }
    if (bestSurv >= 0) {
      provisionalCluster[i] = clusterId(grouped[bestSurv]);
      provisionalDist[i] = best;
    }
  }

  // Stage 3: orphan non-surviving neighborhood reconciliation.
  // Only non-surviving defects that did not get a surviving-core assignment are
  // grouped here. This avoids pulling already-assigned points across clusters.
  std::vector<int> nonSurv;
  nonSurv.reserve(grouped.size());
  for (int i = 0; i < static_cast<int>(grouped.size()); ++i) {
    if (isSurviving(grouped[i])) continue;
    if (provisionalCluster[i] == 0)
      nonSurv.push_back(i);
  }

  std::vector<int> parentNs(grouped.size(), -1);
  std::vector<int> rankNs(grouped.size(), 0);
  for (auto idx : nonSurv) parentNs[idx] = idx;
  auto findNs = [&parentNs](int x) {
    while (parentNs[x] != x) {
      parentNs[x] = parentNs[parentNs[x]];
      x = parentNs[x];
    }
    return x;
  };
  auto uniteNs = [&findNs, &parentNs, &rankNs](int a, int b) {
    auto ra = findNs(a);
    auto rb = findNs(b);
    if (ra == rb) return;
    if (rankNs[ra] < rankNs[rb]) std::swap(ra, rb);
    parentNs[rb] = ra;
    if (rankNs[ra] == rankNs[rb]) rankNs[ra]++;
  };

  for (size_t ai = 0; ai < nonSurv.size(); ++ai) {
    const int i = nonSurv[ai];
    for (size_t bi = ai + 1; bi < nonSurv.size(); ++bi) {
      const int j = nonSurv[bi];
      if (calcDistSqr(coords(grouped[i]), coords(grouped[j]), box, nonSurvLinkSqr) <
          nonSurvLinkSqr) {
        uniteNs(i, j);
      }
    }
  }

  std::unordered_map<int, std::vector<int>> nsComponents;
  nsComponents.reserve(nonSurv.size());
  for (auto idx : nonSurv) {
    nsComponents[findNs(idx)].push_back(idx);
  }

  for (const auto &kv : nsComponents) {
    const auto &members = kv.second;
    int chosenCluster = 0;
    double best = std::numeric_limits<double>::max();

    // Attach orphan component to nearest already-assigned local anchor
    // (surviving or non-surviving) within nonSurvLink distance.
    for (auto idx : members) {
      for (int j = 0; j < static_cast<int>(grouped.size()); ++j) {
        if (provisionalCluster[j] <= 0) continue;
        const auto d2 = calcDistSqr(coords(grouped[idx]), coords(grouped[j]), box,
                                    nonSurvLinkSqr);
        if (d2 < nonSurvLinkSqr && d2 < best) {
          best = d2;
          chosenCluster = provisionalCluster[j];
        }
      }
    }

    if (chosenCluster == 0 && members.size() > 1) {
      chosenCluster = nextClusterId++;
    }
    for (auto idx : members) {
      provisionalCluster[idx] = chosenCluster;
    }
  }

  for (int i = 0; i < static_cast<int>(grouped.size()); ++i) {
    if (isSurviving(grouped[i])) continue;
    clusterId(grouped[i], provisionalCluster[i]);
  }

  // Stage 4: Post-merge pure SIA and pure VAC clusters if any of their defects are within 1NN.
  std::unordered_map<int, std::vector<int>> clusterToDefects;
  std::unordered_map<int, int> cSiaCount;
  std::unordered_map<int, int> cVacCount;

  for (int i = 0; i < static_cast<int>(grouped.size()); ++i) {
    int cid = clusterId(grouped[i]);
    if (cid <= 0) continue;
    clusterToDefects[cid].push_back(i);
    if (isSurviving(grouped[i])) {
      if (isInterstitial(grouped[i])) cSiaCount[cid]++;
      else cVacCount[cid]++;
    }
  }

  std::vector<int> validSiaClusters;
  std::vector<int> validVacClusters;

  for (const auto& kv : clusterToDefects) {
    int cid = kv.first;
    int sia = cSiaCount[cid];
    int vac = cVacCount[cid];
    
    // Must have at least 1 surviving defect to be considered a real cluster for post-merging
    if (sia + vac < 1) continue;

    int netSize = sia - vac;
    if (netSize >= 0) {
      validSiaClusters.push_back(cid);
    } else {
      validVacClusters.push_back(cid);
    }
  }

  std::unordered_map<int, std::vector<int>> adj;
  auto buildAdjacency = [&](const std::vector<int>& validClusters) {
    for (size_t i = 0; i < validClusters.size(); ++i) {
      int c1 = validClusters[i];
      for (size_t j = i + 1; j < validClusters.size(); ++j) {
        int c2 = validClusters[j];
        bool merged = false;
        for (int d1 : clusterToDefects[c1]) {
          for (int d2 : clusterToDefects[c2]) {
            if (calcDistSqr(coords(grouped[d1]), coords(grouped[d2]), box, nn1sqr) < nn1sqr) {
              adj[c1].push_back(c2);
              adj[c2].push_back(c1);
              merged = true;
              break;
            }
          }
          if (merged) break;
        }
      }
    }
  };

  buildAdjacency(validSiaClusters);
  buildAdjacency(validVacClusters);

  std::unordered_map<int, int> clusterRemap;
  std::vector<int> visitedStage4(nextClusterId, 0);
  auto applyCC = [&](const std::vector<int>& validClusters) {
    for (int cid : validClusters) {
      if (visitedStage4[cid]) continue;
      std::vector<int> comp;
      std::vector<int> q = {cid};
      visitedStage4[cid] = 1;
      size_t qIdx = 0;
      while (qIdx < q.size()) {
        int curr = q[qIdx++];
        comp.push_back(curr);
        auto it = adj.find(curr);
        if (it != adj.end()) {
          for (int neighbor : it->second) {
            if (!visitedStage4[neighbor]) {
              visitedStage4[neighbor] = 1;
              q.push_back(neighbor);
            }
          }
        }
      }
      if (comp.size() > 1) {
        int targetCid = comp[0];
        for (int c : comp) {
          clusterRemap[c] = targetCid;
        }
      }
    }
  };

  applyCC(validSiaClusters);
  applyCC(validVacClusters);

  for (int i = 0; i < static_cast<int>(grouped.size()); ++i) {
    int cid = clusterId(grouped[i]);
    if (clusterRemap.count(cid)) {
      clusterId(grouped[i], clusterRemap[cid]);
    }
  }

  return grouped;
}

// cluster id and their sizes
avi::ClusterSizeMapT
avi::clusterSizes(const avi::DefectVecT &defects) {
  avi::ClusterSizeMapT clusterSize;
  using namespace avi::DefectTWrap;
  for (const auto &it : defects) {
    clusterSize[clusterId(it)].all++;
    if (!isSurviving(it)) continue;
    if (isInterstitial(it))
      clusterSize[clusterId(it)].surviving++;
    else
      clusterSize[clusterId(it)].surviving--;
  }
  return clusterSize;
}

avi::ClusterIVMapT
avi::clusterIVType(const avi::ClusterIdMapT &a,
                        avi::ClusterSizeMapT &b) {
  avi::ClusterIVMapT res;
  for (const auto &it : a)
    res[it.first] = b[it.first].surviving;
  return res;
}

// ignore dumbbells or similar defects group from cluster list
void avi::ignoreSmallClusters(avi::DefectVecT &defects,
                                   avi::ClusterSizeMapT &clusterSize) {
  using namespace avi::DefectTWrap;
  using avi::invars::minClusterPoints;
  using avi::invars::minClusterSize;
  for (auto &it : defects) {

    if (abs(clusterSize[clusterId(it)].surviving) < minClusterSize
        && clusterSize[clusterId(it)].all < minClusterPoints) {

      if (clusterSize[clusterId(it)].surviving > 0) {
        clusterId(it, -1);
      } else {
        clusterId(it, 0); // setting clusterId of small ones to zero
      }
    }
  }
}

// cluster ids mapped to defect ids that the clusters have
avi::ClusterIdMapT
avi::clusterMapping(const avi::DefectVecT &defects) {
  using namespace avi::DefectTWrap;
  avi::ClusterIdMapT clusterIds;
  int i = 0;
  for (const auto &it : defects) {
    if (clusterId(it) > 0) {
      clusterIds[clusterId(it)].push_back(
          i); // adding cluster ids and defect index
    }
    ++i;
  }
  return clusterIds;
}

// fraction of defects in cluster
std::tuple<int, int, double, double>
avi::getNDefectsAndClusterFractions(const avi::DefectVecT &defects) {
  using namespace avi::DefectTWrap;
  auto inClusterI = 0;
  auto inClusterV = 0;
  auto singlesI = 0;
  auto singlesV = 0;
  for (const auto &it : defects) {
    if (!isSurviving(it)) continue;
    if (clusterId(it) <= 0) {
      if (isInterstitial(it))
        singlesI++;
      else
        singlesV++;
    } else {
      if (isInterstitial(it))
        inClusterI++;
      else
        inClusterV++;
    }
  }
  auto nSia = inClusterI + singlesI;
  auto nVac = inClusterV + singlesV;
  double inClusterFractionI =
      (nSia > 0) ? (double)(inClusterI)*100.0 / nSia : 0;
  double inClusterFractionV =
      (nVac > 0) ? (double)(inClusterV)*100.0 / nVac : 0;
  return std::make_tuple(nSia, nVac, inClusterFractionI, inClusterFractionV);
}

// cluster to cluster features mapping
avi::ClusterFeatMapT
avi::clusterFeatures(const avi::DefectVecT &defects,
                          const avi::ClusterIdMapT &clusters,
                          avi::ClusterSizeMapT &clusterCounts,
                          double latticeConst, avi::Coords box) {
  using namespace avi::DefectTWrap;
  avi::ClusterFeatMapT clusterFeats;
  using avi::invars::minClusterPoints;
  using avi::invars::minClusterSize;
  for (const auto &it : clusters) {
    if (abs(clusterCounts[it.first].surviving) < minClusterSize && clusterCounts[it.first].all < minClusterPoints) continue;
    std::vector<avi::Coords> clusterCoords;
    std::vector<bool> isI;
    for (const auto &jt : it.second) {
      auto x = coords(defects[jt]);
      clusterCoords.emplace_back(avi::Coords{{x[0], x[1], x[2]}});
      isI.push_back(isInterstitial(defects[jt]));
    }
    clusterFeats[it.first] =
        avi::pairHists(clusterCoords, isI, latticeConst, box);
  }
  return clusterFeats;
}

// maximum size of the interstitial and vacancy clusters
std::tuple<int, int>
avi::getMaxClusterSizes(avi::ClusterSizeMapT &clusterCounts,
                             const avi::ClusterIdMapT &clusters) {
  auto maxClusterSizeV = 0;
  auto maxClusterSizeI = 0;
  for (const auto &it : clusters) {
    const int sz = clusterCounts[it.first].surviving;
    if (sz > 0 && sz > maxClusterSizeI)
      maxClusterSizeI = sz;
    else if (sz < 0 && sz < maxClusterSizeV)
      maxClusterSizeV = sz;
  }
  return std::make_tuple(maxClusterSizeI, std::abs(maxClusterSizeV));
}
