import json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics.cluster import adjusted_rand_score
from sklearn.metrics.cluster import adjusted_mutual_info_score
from sklearn.neighbors import NearestNeighbors
from scipy.spatial import ConvexHull
import math
import sys
import os

import numba
import logging

# umap is optional: only used for the 2-D embedding of cluster features
# (isAdd2dPoint). It is heavy and, on NumPy 2.0, older umap-learn / pynndescent
# builds fail to import ("np.infty was removed"). Import it lazily so the whole
# pipeline still works without it — the embedding falls back to the first two
# feature dimensions (see classify_clusters).
try:
    import umap
    _HAS_UMAP = True
except Exception as _umap_err:  # ImportError, or np.infty AttributeError, etc.
    umap = None
    _HAS_UMAP = False
    logging.getLogger(__name__).info(
        "umap not available (%s); 2-D cluster embedding will fall back to the "
        "first two feature dimensions.", _umap_err)

from savi.venuFeat import getPointDefectLines, linesForCascade
from savi.samuh import addFullComponentInfo
from savi.stage_cache import get_or_build_lattice_groups

"""
Fits and applies PCA transformation to the given points.
Applies same transformation to other points given as second argument list.
"""


def find_eigen(points, others):
    pca = PCA(n_components=3)
    pca.fit(points)
    var = pca.explained_variance_ratio_.tolist()
    eigen_coords = pca.transform(points)
    other_trans = []
    for x in others:
        temp = pca.transform(x)
        temp = [[round(x[0], 4), round(x[1], 4), round(x[2], 4)]
                for x in temp.tolist()]
        other_trans.append(temp)
    eigen_coords = [[round(x[0], 4), round(x[1], 4), round(x[2], 4)]
                    for x in eigen_coords.tolist()]
    var = [round(x, 4) for x in var]
    return eigen_coords, var, other_trans


"""
  Applies PCA transformation to the whole cascade coordinates and PKA point.
"""


def transformCascade(coords, point):
    all_coords = np.asarray(coords)
    point = np.asarray([point])
    if (len(coords) < 3):
        return(all_coords.tolist(), point.tolist(), [0, 0, 0])
    all_coords = all_coords[:, 0:3]
    trans_coords, var, trans_others = find_eigen(all_coords, [point])
    trans_point = trans_others[0]
    return (trans_coords, trans_point, var)


"""
Applies DBSCAN to the vacancy and interstitial points separately
"""


def density_clustering(coords, trans_coords, thresh, min_samples = 3):
    vac_coords = []
    int_coords = []
    for i, x in enumerate(coords):
        if x[5] == 0:
            continue  # annihilated / psedo defect
        if x[3] == 0:
            vac_coords.append(trans_coords[i])
        else:
            int_coords.append(trans_coords[i])
    if len(vac_coords) == 0:
        labels_vac = []
    else:
        dbscan_vac = DBSCAN(eps=thresh, min_samples=min_samples).fit(vac_coords)
        labels_vac = dbscan_vac.labels_
    # interstitial labels are not returned; computing them crashed on SIA-free inputs (e.g. voids)
    return labels_vac

def add_eigen_and_subcascades(data): # distThresh = 8, sizeThresh = 0.6, minSamples = 3):
    distSizeSamples = [(8, 0.6, 4), (10, 0.5, 10), (10, 0.1, 2), (10, 0.4, 3), (8, 0.4, 5), (8, 0.1, 3), (6, 0.7, 2), (6, 0.8, 2), (6, 0.3, 1), (6, 0.0, 4)]
    nSubParams = (0, -3, 0, 0, 1, -1)
    for fdata in data:
        sys.stdout.write('to ' + fdata.get("input_source", fdata.get("infile", "?")) + ": " + fdata.get('xyz_file', fdata.get('xyzFilePath', '?')) + '\n')
        sys.stdout.flush()
        # eigen coords and variance for cascade
        pka = fdata['pka']
        eigen_coords, eigen_pka, var = transformCascade(fdata['coords'], pka)
        fdata['eigen_coords'] = eigen_coords
        fdata['eigen_pka'] = eigen_pka
        fdata['eigen_var'] = var
        # eigen coords and variance for each cluster
        eigen_features = {}
        for x in fdata['clusters']:
            if len(fdata['clusters'][x]) >= 3:
                c = [fdata['coords'][y][:3] for y in fdata['clusters'][x]]
                ec, ev, _ = find_eigen(c, [])
                eigen_features[x] = {'coords': ec, 'var': ev}
            else:
                eigen_features[x] = {'coords': [fdata['coords'][y][:3] for y in fdata['clusters'][x]], 'var': 1.0}
        fdata['eigen_features'] = eigen_features
        if len(fdata['coords']) == 0:
            fdata['eigen_coords'] = []
            fdata['eigen_pka'] = [round(x[0], 4) for x in fdata['eigen_pka']]
            fdata['dclust_coords'] = {}
            fdata['dclustI_count'] = 0
            fdata['dclustV_count'] = 0
            fdata['dclust_sec_impact'] = 0
            continue
        # density clustering
        fdata['dbscanImpact'] = []
        fdata['dbscan'] = []
        fdata['dclustV_count'] = []
        fdata['dclust_sec_impact'] = []
        for distThresh, sizeThresh, minSamples in distSizeSamples:
            labelsV = density_clustering(
                fdata['coords'], eigen_coords, distThresh*fdata['lat_param'], minSamples)
            indicesV = [i for i, x in enumerate(
                fdata['coords']) if x[3] == 0 and x[5] == 1]
            subsv = {}
            for i, x in enumerate(labelsV):
                if x == -1:
                    continue
                x = str(x) + "v"
                if not x in subsv:
                    subsv[x] = []
                subsv[x].append(indicesV[i])
            # sorting subsv by length
            lenV = []
            totalV = 0
            for x in subsv:
                lenV.append([len(subsv[x]), x])
                totalV += len(subsv[x])
            lenV.sort(reverse=True)
            # criterion to filter only substantial subcascades
            dclustNamesV = [x[1] for i, x in enumerate(lenV) if (
                x[0] / (totalV/len(lenV)) > sizeThresh and x[0] > minSamples) or (i < 2 and x[0] > minSamples)]
            dclustCoords = {}
            doLimit = len(dclustNamesV) > 1
            totalPoints = 0
            for x in subsv:
                if x in dclustNamesV and (not doLimit or len(subsv[x]) > minSamples):
                    dclustCoords[x] = subsv[x]
                    totalPoints += len(subsv[x])
            if 'dclust_coords' not in fdata: fdata['dclust_coords'] = dclustCoords
            fdata['dclustV_count'].append(len(dclustCoords))
            if fdata['dclustV_count'][-1] == 0 and fdata['n_defects'] > 0: fdata['dclustV_count'][-1] = 1
            dclust_len = [0, 0]
            if (len(lenV) > 0):
                dclust_len[0] = lenV[0][0]
            if (len(lenV) > 1):
                dclust_len[1] = lenV[1][0]
            fdata['dclust_sec_impact'].append(0)
            if (fdata['dclustV_count'][-1] > 1 and dclust_len[0] > 0):
                fdata['dclust_sec_impact'][-1] = dclust_len[1] * 100 / dclust_len[0]
            fdata['dbscanImpact'].append([(len(v)*1.0)/totalPoints for k,v in dclustCoords.items()])
        end = nSubParams[1] if nSubParams[1] != 0 else len(fdata['dclustV_count'])
        fdata['dbscan'] = sorted(fdata['dclustV_count'])[nSubParams[0]:end]
        fdata['nSub']= (np.round(np.mean(fdata['dbscan'])))

def dist(a, b):
    res = 0.0
    for x, y in zip(a, b):
        if (abs(x) > 1e-6):
            res += ((x - y)**2 * 1.0) / (1.0*x)
    return round(res, 4)

"""
Helper distance function for dimensionality reduction
"""
@numba.njit()
def chiSqr(x, y, startA, startB, endA, endB):  # brat_curtis
    numerator = 0.0
    denominator = 0.0
    for i, j in zip(range(startA, endA), range(startB, endB)):
        numerator += np.abs(x[i] - y[j])
        denominator += np.abs(x[i] + y[j])

    if denominator > 0.0:
        return float(numerator) / denominator
    else:
        return 0.0


"""
Distance function for dimensionality reduction
"""
@numba.njit()
def quad1(x, y):
    l = x.shape[0]
    a = chiSqr(x, y, 0, 0, 36, 36)
    d = chiSqr(x, y, 36, 36, l, l)
    preA = chiSqr(x, y, 0, 1, 35, 36)
    postA = chiSqr(x, y, 1, 0, 36, 35)
    preD = chiSqr(x, y, 36, 37, l - 1, l)
    postD = chiSqr(x, y, 37, 36, l, l - 1)
    return (0.5 * (preA + postA) + a + 0.9 * (0.1 * (preD + postD) + d)) / (2.0 + 1.2*0.9)


"""
Distance function for dimensionality reduction
"""
@numba.njit()
def quad(x, y):
    l = x.shape[0]
    a = chiSqr(x, y, 0, 0, 36, 36)
    d = chiSqr(x, y, 36, 36, l, l)
    preA = chiSqr(x, y, 0, 1, 35, 36)
    postA = chiSqr(x, y, 1, 0, 36, 35)
    preD = chiSqr(x, y, 36, 37, l - 1, l)
    postD = chiSqr(x, y, 37, 36, l, l - 1)
    wA = 1.2
    wD = 0.9
    wAs = 0.4
    wDs = 0.25
    cA = (wAs * (preA + postA) + a) * wA / (2.0 * wAs + 1.0)
    cD = (wDs * (preD + postD) + d) * wD / (2.0 * wDs + 1.0)
    return (cA + cD) / (wA + wD)


def clusterClassData(data):
    feat = []
    tag = []
    for i, x in enumerate(data):
        for y in x['features']:
            feat.append(x['features'][y]['angle'] + x['features'][y]['dist'])
            tag.append((i, y))
    return (feat, tag)


def quadCustom(wA, wD):
    def quad(x, y):
        l = x.shape[0]
        a = chiSqr(x, y, 0, 0, 36, 36)
        d = chiSqr(x, y, 36, 36, l, l)
        preA = chiSqr(x, y, 0, 1, 35, 36)
        postA = chiSqr(x, y, 1, 0, 36, 35)
        preD = chiSqr(x, y, 36, 37, l - 1, l)
        postD = chiSqr(x, y, 37, 36, l, l - 1)
        wAs = 0.4
        wDs = 0.25
        cA = (wAs * (preA + postA) + a) * wA / (2.0 * wAs + 1.0)
        cD = (wDs * (preD + postD) + d) * wD / (2.0 * wDs + 1.0)
        return (cA + cD) / (wA + wD)
    return quad


"""
Adds top 5 matching clusters for each cluster in the data
"""

def add_cluster_comparison(data, feat, tag):
    topsize = 5
    neigh = {}
    keys = ['angle', 'dist', 'all']
    quadAngle = quadCustom(1.0, 0.0)
    quadDist = quadCustom(0.0, 1.0)
    quadBoth = quad
    defaultK = topsize * 3 if topsize * 3 < len(feat) else len(feat) - 1
    neigh[keys[0]] = NearestNeighbors(defaultK, metric=quadAngle)
    neigh[keys[1]] = NearestNeighbors(defaultK, metric=quadDist)
    neigh[keys[2]] = NearestNeighbors(defaultK, metric=quadBoth)
    dists = {}
    neighbours = {}
    for key in neigh:
        if len(feat) == 0: continue
        neigh[key].fit(feat)
        dists[key], neighbours[key] = neigh[key].kneighbors()
    for index, (cascadeIndex, cid) in enumerate(tag):
        cascade = data[cascadeIndex]
        if not 'clust_cmp' in cascade:
            cascade['clust_cmp'] = {}
            cascade['clust_cmp_size'] = {}
            cascade['clust_cmp'][cid] = {}
            cascade['clust_cmp_size'][cid] = {}
        elif not cid in cascade['clust_cmp']:
            cascade['clust_cmp'][cid] = {}
            cascade['clust_cmp_size'][cid] = {}
        for key in neigh:
            if key not in dists:
              cascade['clust_cmp'][cid][key] = []
              cascade['clust_cmp_size'][cid][key] = []
            cascade['clust_cmp'][cid][key] = [(x, tag[y][0], tag[y][1]) for x, y in zip(
                dists[key][index][:topsize], neighbours[key][index][:topsize])]
            curLen = len(cascade['clusters'][cid])
            lenDiff = [(abs(curLen - len(data[tag[x][0]]['clusters'][tag[x][1]])), i)
                       for i, x in enumerate(neighbours[key][index])]
            lenDiff.sort()
            cascade['clust_cmp_size'][cid][key] = [
                (dists[key][index][x[1]], tag[neighbours[key][index][x[1]]][0], tag[neighbours[key][index][x[1]]][1]) for x in lenDiff[:topsize]]

def _ensure_defect_representation(cascades):
    """
    Ensure point-defect line representation fields exist for every cascade.

    This populates:
      - cascade['n_free_sia'] (legacy key name; contains free point-defect lines)
      - cascade['savi'] (container expected by downstream labeling/export)
    """
    for cascade in cascades:
        triads, pairs = get_or_build_lattice_groups(cascade)
        if 'n_free_sia' not in cascade:
            cascade['n_free_sia'] = getPointDefectLines(cascade, triads, pairs)
        if 'savi' not in cascade:
            cascade['savi'] = {}


def classify_clusters(
    data,
    feat,
    tag,
    isAdd2dPoint,
    method="standard",
    low_memory=False,
    cache_line_data=False,
    classification_backend="standard",
):
    classesData = [{}] # first item reserved for line-comp
    show_dim = []
    if len(feat) == 0:
        # No feature vectors to classify (e.g., no qualifying clusters).
        # Still ensure the defect representation is available for downstream
        # coordinate labeling and visualization.
        _ensure_defect_representation(data)
        return True
    rndSeed = 42
    #reduced_dim = umap.UMAP(n_components=2, n_neighbors=6, min_dist=0.40,
    #                        metric=quad, random_state=rndSeed).fit_transform(feat).tolist()
    if isAdd2dPoint and _HAS_UMAP:
      try:
        reduced_dim = umap.UMAP(n_components=2, n_neighbors=6, min_dist=0.40,
                            random_state=rndSeed).fit_transform(feat).tolist()
      except Exception:
        reduced_dim = np.array(feat)[:,:2].tolist()
    else:
      reduced_dim = np.array(feat)[:,:2].tolist()
    preId = -1
    for (tcas, tcid), dim in zip(tag,reduced_dim):
        cascade = data[tcas]
        sys.stdout.write('to ' + cascade.get("input_source", cascade.get("infile", "?")) + ": " + cascade.get('xyz_file', cascade.get('xyzFilePath', '?')) + '\n')

        if cascade['cluster_sizes'][tcid] < 2:
        #if cascade['cluster_sizes'][tcid] < 2 or len(cascade['clusters'][tcid]) > 3000:
          compLabel = "7-?"
          if cascade['cluster_sizes'][tcid] < 0: compLabel = "9-v"
          #else: print("-- ignoring", cascade['id'], cascade['xyz_file'], tcid, cascade['cluster_sizes'][tcid], cascade['input_source'], len(cascade['clusters'][tcid]), cascade['n_defects'])
          if not 'cluster_classes' in cascade: cascade['cluster_classes'] = {}
          if not 'savi' in cascade['cluster_classes']: cascade['cluster_classes']['savi'] = {}
          cascade['cluster_classes']['savi'][tcid] = {"morph":compLabel}
        else:
          if tcas != preId:
            preId = tcas
            triads, pairs = get_or_build_lattice_groups(cascade)
            if 'n_free_sia' not in cascade:
              cascade['n_free_sia'] = getPointDefectLines(cascade, triads, pairs)
          #print("adding savi info for", cascade['id'], cascade['xyz_file'], tcid, cascade['cluster_sizes'][tcid], cascade['input_source'], len(cascade['clusters'][tcid]))
          isSuccess = addFullComponentInfo(
              cascade,
              tcid,
              triads,
              pairs,
              method=method,
              low_memory=low_memory,
              cache_line_data=cache_line_data,
              reuse_line_data=True,
              classification_backend=classification_backend,
          )
          if not isSuccess:
            compLabel = "7-?"
            if not 'cluster_classes' in cascade: cascade['cluster_classes'] = {}
            if not 'savi' in cascade['cluster_classes']: cascade['cluster_classes']['savi'] = {}
            cascade['cluster_classes']['savi'][tcid] = {"morph":compLabel}
          #print(cascade['cluster_classes']['savi'][tcid]['morph'])
        cascade['cluster_classes']['savi'][tcid]['hdbpoint'] = dim
    _ensure_defect_representation(data)
    return True

def add_hull(data):
    for cascade in data:
        li = [x for x in cascade['coords'] if x[3] == 0 and x[5] == 1]
        li = [x[0:3] for x in li]
        cascade['hull_vol'] = 0.0
        cascade['hull_area'] = 0.0
        cascade['hull_density'] = 0.0
        cascade['hull_vertices'] = []
        cascade['hull_simplices'] = []
        cascade['hull_nvertices'] = 0
        cascade['hull_nsimplices'] = 0
        #cascade['hull_neigh'] = []
        if (len(li) < 4):
            continue
        try:
            hull = ConvexHull(li)
            cascade['hull_vol'] = round(hull.volume, 2)
            cascade['hull_area'] = round(hull.area, 2)
            cascade['hull_density'] = (cascade['n_defects'] / hull.volume)
            cascade['hull_vertices'] = hull.vertices.tolist()
            cascade['hull_simplices'] = hull.simplices.tolist()
            cascade['hull_nvertices'] = len(hull.vertices)
            cascade['hull_nsimplices'] = hull.nsimplex
        except:
            pass
            #cascade['hull_neigh'] = hull.neighbors.tolist()

def check_ids(cascades):
    uniqueIdCount = len(set([cascade['id'] for cascade in cascades]))
    if uniqueIdCount == len(cascades): return
    print("Duplicate Ids found. Resetting all ids...")
    logging.warning("Duplicate Ids found. Resetting all ids...")
    for i in range(len(cascades)):
        cascades[i]['id'] = i + 1

# top level user functions
# -------------------------

def get_basic_lines(cascade, cid):
    return linesForCascade(cascade, cid)

def enrich_cascades(
    cascades,
    isInit=True,
    isAddClusterComparison=False,
    isAddClassification=True,
    isAddDefectRepr=True,
    classification_method="standard",
    classification_low_memory=False,
    cache_line_data=False,
    classification_backend="standard",
):
    # Auto-migrate v0 (camelCase) cascades to v1.0 (snake_case) if needed
    try:
        from savi.migrate import migrate_one, detect_version
        cascades = [migrate_one(c) if detect_version(c) < "1.0" else c for c in cascades]
    except ImportError:
        pass
    if isInit:
      check_ids(cascades)
      print("Adding coordinates in eigen dimensions and convex hulls for cascades...")
      add_eigen_and_subcascades(cascades)
      add_hull(cascades)
      print('finished.')
    if isAddClusterComparison or isAddClassification:
      feat, tag = clusterClassData(cascades)
    # Defect representation is needed by downstream label/export regardless of
    # whether morphology classification is enabled.
    if isAddDefectRepr:
      _ensure_defect_representation(cascades)
    if isAddClusterComparison:
      print("Adding cluster comparison...")
      add_cluster_comparison(cascades, feat, tag)
      print('finished.')
      sys.stdout.flush()
    if isAddClassification:
      print("Defect morphology identification & classification...")
      isSuccess = classify_clusters(
          cascades,
          feat,
          tag,
          isAddDefectRepr,
          method=classification_method,
          low_memory=classification_low_memory,
          cache_line_data=cache_line_data,
          classification_backend=classification_backend,
      )
      if (isSuccess):
          print("finished.")
      else:
          logging.error("Finished with error!")
          print("finished with error!")
      sys.stdout.flush()
    return cascades

# backward-compatible aliases
validateForCdb = enrich_cascades
addEigenAndSubcascades = add_eigen_and_subcascades
clusterClasses = classify_clusters
addHull = add_hull
checkIds = check_ids
findEigen = find_eigen
addClusterCmp = add_cluster_comparison
densityClustering = density_clustering
getBasicLines = get_basic_lines
