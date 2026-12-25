"""
Analysis module for SaVi dislocation processing.

This module provides functions for analyzing dislocation data structures,
identifying components, and classifying defects.
"""
import logging
import numpy as np
import math
import networkx as nx
from collections import Counter
from itertools import compress
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.csgraph import connected_components

from .geo import Point, Line, Plane
from .lines_misc import forceAlign, cookLineAttrs
from .config import orientName, MAX_LINES
from .utils import makeSerializable, qualifyCycle
from .crystal_constants import (
    get_nn_distances_from_params,
    get_structure,
    get_angular_tolerances,
    get_disttol_multiplier,
    TOLPAR_MULT,
)
from .crystal_physics import get_crystal_physics, FAMILY_MAP_HCP, FAMILY_MAP_CUBIC
from .stage_cache import get_line_data, set_line_data

logger = logging.getLogger(__name__)


def get_nn_distances_cp(cascade):
    """
    Get nearest neighbor distances using CrystalPhysics engine.

    This function uses the CrystalPhysics engine for c/a-dependent calculations
    in HCP, providing more accurate neighbor distances than fixed multipliers.

    Args:
        cascade: Cascade dictionary with structure and lattice parameters

    Returns:
        Tuple of (nn1, nn2, nn3) distances
    """
    structure = get_structure(cascade)
    lattice_const = cascade['lat_param']

    if structure == 'hcp':
        # Use CrystalPhysics for accurate c/a-dependent distances
        cp = get_crystal_physics(cascade)
        nn1 = cp.get_nn_distance()

        # Calculate nn2 and nn3 from crystal physics parameters
        a = cp.a
        c = cp.c
        nn2_inplane = a * np.sqrt(3)
        nn2_interlayer = np.sqrt(a**2/3 + c**2/4)
        nn2 = min(nn2_inplane, nn2_interlayer)
        nn3 = np.sqrt(a**2/3 + c**2/4)

        return (nn1, nn2, nn3)
    else:
        # For cubic structures, use the standard function
        return get_nn_distances_from_params(lattice_const, structure)


# Above this many lines, getParallelGroups keeps the O(n)-memory per-row loop
# instead of densifying to (n, n); below it, the vectorized path is used.
_GP_VECTORIZE_MAX = 4000


def getParallelGroups(attrs, latticeConst, structure='bcc', method="standard"):
    """
    Identify parallel groups of lines.

    Args:
        attrs: Line attributes
        latticeConst: Lattice constant
        structure: Crystal structure ('bcc' or 'fcc')
        method: Method to use for calculation

    Returns:
        Tuple of (resultMat, countStrictPar, countStrictNon, labels, countPar, countNonPar, countBlocking)
    """
    matrix1 = attrs['adjacencyDistPar']
    matrix2 = attrs['adjacencyAngAligned']
    matrix3 = attrs['adjacencyLineType']
    matrix4 = attrs['adjacencyDist']
    resultMat = np.full(matrix1.shape, False, dtype=bool)
    resultMat2 = np.full(matrix1.shape, False, dtype=bool)
    resultMat3 = np.full(matrix1.shape, False, dtype=bool)
    # Get structure-aware constants
    ang_tols = get_angular_tolerances(structure)
    angleTol = ang_tols['angleTol_parallel']
    angleBlocking = ang_tols['angleBlocking']
    nn1_raw, nn2_raw, nn3_raw = get_nn_distances_from_params(latticeConst, structure)
    nn1 = math.ceil(nn1_raw)
    nn2 = math.ceil(nn2_raw)
    nn3 = math.ceil(nn3_raw)
    epsilon = 1e-6
    
    if attrs['nMain'] < 2:
        return resultMat, 0, np.array([]), np.array([]), np.array([]), np.array([]), np.array([])

    n = resultMat.shape[0]
    # Vectorized path: densify the four adjacency matrices once and do the row
    # logic with numpy broadcasting instead of a per-row `.toarray()` loop (same
    # result, ~10-30x faster). Guarded by size so we never allocate more than a
    # few (n,n) arrays — very large clusters fall back to the O(n)-memory loop.
    if n <= _GP_VECTORIZE_MAX:
        M1 = matrix1.toarray()                    # adjacencyDistPar (perp distance)
        M2 = matrix2.toarray()                    # adjacencyAngAligned
        M3 = matrix3.toarray().astype(bool)       # adjacencyLineType
        M4 = matrix4.toarray()                    # adjacencyDist

        angleMask = (M2 <= angleTol) & (M1 > epsilon) & M3
        # Per-row: minimum = ceil(max(min(masked M1), nn2) + 0.001).
        M1_masked = np.where(angleMask, M1, np.inf)
        row_min = M1_masked.min(axis=1)
        row_min = np.where(np.isfinite(row_min), row_min, nn2)
        minimum = np.ceil(np.maximum(row_min, nn2) + 0.001)   # (n,)
        resultMat = angleMask & (M1 <= minimum[:, None])       # rows with no mask stay all-False
        resultMat2 = (M4 <= nn3) & (M4 > epsilon) & (M2 > angleTol)
        resultMat3 = resultMat2 & (M2 > angleBlocking)
    else:
        for r_idx in range(n):
            angRow = matrix2[r_idx, :].toarray()
            distRow = matrix1[r_idx, :].toarray()
            angleMask = (angRow <= angleTol) & (distRow > epsilon) & (matrix3[r_idx, :]).toarray()

            angleMaskedDist = distRow[angleMask]
            if angleMaskedDist.shape[0] >= 1:
                minimum = math.ceil(max(min(angleMaskedDist), nn2) + 0.001)
                resultMat[r_idx, :] = (angleMask) & (distRow <= minimum)

            distRow2 = matrix4[r_idx, :].toarray()
            resultMat2[r_idx, :] = (distRow2 <= nn3) & (distRow2 > epsilon) & (angRow > angleTol)
            resultMat3[r_idx, :] = resultMat2[r_idx, :] & (angRow > angleBlocking)

    graph = csr_matrix(resultMat)
    n_components, labels = connected_components(csgraph=graph, directed=False, return_labels=True)
    resultMatAll = resultMat | resultMat.T
    resultMat2 = resultMat2 | resultMat2.T
    resultMat3 = resultMat3 | resultMat3.T

    # Row-wise neighbour counts (vectorized sum replaces the per-row loop).
    countPar = resultMatAll.sum(axis=1).astype(np.float64)
    countNonPar = resultMat2.sum(axis=1).astype(np.float64)
    countBlocking = resultMat3.sum(axis=1).astype(np.float64)
    countStrictPar = np.zeros(n)
    countStrictNonPar = np.zeros(n)

    return resultMat, countStrictPar, countStrictNonPar, labels, countPar, countNonPar, countBlocking

def definitelyParNonParGroup(countPar, countNonPar, countStrict, countStrictNon, componentLabels):
    """
    Classify components as parallel or non-parallel.
    
    Args:
        countPar: Count of parallel neighbors
        countNonPar: Count of non-parallel neighbors
        countStrict: Count of strict parallel neighbors
        countStrictNon: Count of strict non-parallel neighbors
        componentLabels: Labels for components
        
    Returns:
        Tuple of (parNonParCounts, parLabels, nonParLabels, npIndices, isAnyBig)
    """
    allLabels = set(componentLabels)
    parNonParCounts = {}
    parLabels = []
    nonParLabels = []
    npIndices = []
    isAnyBig = False
    
    for label in allLabels:
        indices = np.arange(len(componentLabels))[componentLabels == label]
        if len(indices) > 2:
            isAnyBig = True
        
        parCount = 0
        nonParCount = 0
        for i in indices:
            if (countPar[i] > countNonPar[i] and countPar[i] >= 1):
                parCount += 1
            else:
                nonParCount += 1
        
        parNonParCounts[label] = (parCount > 0 and parCount > nonParCount, parCount, nonParCount)
        if parNonParCounts[label][0] or len(indices) >= 3 or len(indices) > 0.5 * len(componentLabels):
            parLabels.append(label)
            for i in indices: npIndices.append(i)
        else:
            nonParLabels.append(label)
    
    return parNonParCounts, parLabels, nonParLabels, npIndices, isAnyBig

def checkDiInterstitialRing(curAttrs, ri, latticeConst, countPar, structure='bcc'):
    """
    Check if a pair of indices forms a di-interstitial ring.

    Args:
        curAttrs: Attributes dictionary
        ri: Indices of potential ring
        latticeConst: Lattice constant
        countPar: Count of parallel neighbors
        structure: Crystal structure ('bcc' or 'fcc')

    Returns:
        Boolean indicating if this is a di-interstitial ring
    """
    nn1, _, nn3 = get_nn_distances_from_params(latticeConst, structure)
    ang_tols = get_angular_tolerances(structure)

    if countPar[ri[0]] > 0 or countPar[ri[1]] > 0: return False
    if curAttrs['nPoints'][ri[0]] > 3 and curAttrs['nPoints'][ri[1]] > 3: return False
    if curAttrs['nPoints'][ri[0]] > 5 or curAttrs['nPoints'][ri[1]] > 5: return False

    isIt = abs(curAttrs['adjacencyDist'][ri[0],ri[1]] - nn1) < 0.01 or abs(curAttrs['adjacencyDist'][ri[0],ri[1]] - nn3) < 0.01
    angleTol = ang_tols['angleTol_ring']
    tolPar = nn1

    return isIt and curAttrs['adjacencyAng'][ri[0],ri[1]] > angleTol and curAttrs['adjacencyDistParOnly'][ri[0],ri[1]] < tolPar

def filterRingGroups1(attrs, probLabelNames, labels, latticeConst, structure='bcc'):
    """
    Filter and identify ring groups.

    Args:
        attrs: Attributes dictionary
        probLabelNames: Probable ring labels
        labels: Component labels
        latticeConst: Lattice constant
        structure: Crystal structure ('bcc' or 'fcc')

    Returns:
        Tuple of (resultMat, ringLabels, ringLabelNames, grouping, groupingPar, ringIndices)
    """
    matrix1 = attrs['adjacencyDist']
    matrix2 = attrs['adjacencyAng']
    matrix3 = attrs['adjacencyDistPar']
    mask = np.isin(labels, list(probLabelNames))
    strayIndices = np.arange(len(labels))[mask]
    resultMat = np.full(matrix1.shape, False, dtype=bool)
    resultMat2 = np.full(matrix1.shape, False, dtype=bool)
    # Get structure-aware constants
    nn1, _, nn3 = get_nn_distances_from_params(latticeConst, structure)
    ang_tols = get_angular_tolerances(structure)
    tol = 0.3
    ang1 = ang_tols['ang1']
    ang2 = ang_tols['ang2']
    tol2 = ang_tols['tol2']
    roots = []
    neighs = []
    grouping = np.zeros(len(labels), dtype=int)
    groupingPar = np.zeros(len(labels), dtype=int)
    epsilon = 1e-6
    
    n = len(labels)
    # Vectorized path (same result as the per-row `.toarray()` loop below). Stray
    # rows (== rows where `mask` is True) keep the full row; other rows are column-
    # filtered by `mask`. Guarded by size to bound peak (n,n) memory.
    if n <= _GP_VECTORIZE_MAX:
        M1 = matrix1.toarray()   # adjacencyDist
        M2 = matrix2.toarray()   # adjacencyAng
        M3 = matrix3.toarray()   # adjacencyDistPar
        distMask = (((M1 < (nn1 + tol)) & (M1 > (nn1 - tol))) |
                    ((M1 < (nn3 + tol)) & (M1 > (nn3 - tol))))
        angleMask2 = distMask & (M2 > 46)
        distMask2 = (M3 > epsilon) & (M3 < math.ceil(nn1)) & (M2 < 27)
        resultMat = angleMask2.copy()
        resultMat[~mask] &= mask[None, :]
        resultMat2 = distMask2.copy()
        resultMat2[~mask] &= mask[None, :]
        # grouping/groupingPar are populated only for stray rows.
        grp = (resultMat | resultMat.T).sum(axis=1)
        grpPar = (resultMat2 | resultMat2.T).sum(axis=1)
        grouping[mask] = grp[mask]
        groupingPar[mask] = grpPar[mask]
    else:
        for r_idx in range(n):
            distRow = matrix1[r_idx, :].toarray()
            angleRow = matrix2[r_idx, :].toarray()
            distRow2 = matrix3[r_idx, :].toarray()

            distMask = (((distRow < (nn1 + tol)) & (distRow > (nn1 - tol))) |
                        ((distRow < (nn3 + tol)) & (distRow > (nn3 - tol))))

            angleMask2 = distMask & ((angleRow > 46))

            distMask2 = (distRow2 > epsilon) & (distRow2 < math.ceil(nn1)) & (angleRow < 27)

            if r_idx in strayIndices:
                resultMat[r_idx, :] = angleMask2
                resultMat2[r_idx, :] = distMask2
            else:
                resultMat[r_idx, :] = mask & angleMask2
                resultMat2[r_idx, :] = mask & distMask2

        for r_idx in strayIndices:
            grouping[r_idx] = np.count_nonzero(resultMat[r_idx, :] | resultMat[:, r_idx])

        for r_idx in strayIndices:
            groupingPar[r_idx] = np.count_nonzero(resultMat2[r_idx, :] | resultMat2[:, r_idx])
    
    minGroupingTol = min(len(strayIndices) - 1, 2)
    maxGroupingTol = 6
    graph = csr_matrix(resultMat)
    n_components, ringLabels = connected_components(csgraph=graph, directed=False, return_labels=True)
    
    toDel = set()
    labelCounts = dict(Counter(ringLabels[:attrs['nMain']]))
    ringSet = set(ringLabels)
    
    for x in ringSet:
        if x not in labelCounts or labelCounts[x] == 1:
            toDel.add(x)
    
    ringSet = ringSet.difference(toDel)
    ringIndices = []
    ringLabelNames = []
    toDel = set()
    
    for x in ringSet:
        curRingIndices = np.arange(len(ringLabels))[ringLabels == x]
        nGood = len(curRingIndices)
        
        for y in curRingIndices:
            if grouping[y] > len(curRingIndices): nGood -= 1
        
        if nGood < len(curRingIndices) * 0.75: toDel.add(x)
        
        if x not in toDel:
            ringIndices.append(curRingIndices)
            ringLabelNames.append(x)
    
    ringSet = ringSet.difference(toDel)
    return resultMat, ringLabels, ringLabelNames, grouping, groupingPar, ringIndices

def filterRingGroupsByTriads(attrs, curIndices, latticeConst, structure='bcc'):
    """
    Filter ring groups by triads.

    Args:
        attrs: Attributes dictionary
        curIndices: Current indices
        latticeConst: Lattice constant
        structure: Crystal structure ('bcc' or 'fcc')

    Returns:
        List of cycles
    """
    matrix1 = attrs['adjacencyDist']
    matrix2 = attrs['adjacencyAng']
    matrix3 = attrs['adjacencyDistParOnly']
    mask = np.full(matrix1.shape[0], False)
    mask[curIndices] = True
    resultMat = np.full(matrix1.shape, False)
    # Get structure-aware constants
    nn1, _, nn3 = get_nn_distances_from_params(latticeConst, structure)
    tol = 0.3
    tolPar = TOLPAR_MULT * latticeConst
    
    for r_idx in curIndices:
        distRow = matrix1[r_idx, :].toarray()
        angleRow = matrix2[r_idx, :].toarray()
        distPar = matrix3[r_idx, :].toarray()
        distMask = mask & (distPar < tolPar) & (((distRow < (nn1 + tol)) & (distRow > (nn1 - tol)))
                         | ((distRow < (nn3 + tol)) & (distRow > (nn3 - tol))))
        angleMask = distMask & ((angleRow > 50))
        resultMat[r_idx, :] = angleMask
    
    resultMat = resultMat | resultMat.T
    G = nx.Graph(resultMat)
    cycles = nx.minimum_cycle_basis(G)
    return cycles

def findRings(curAttrs, ri, latticeConst, probRingNames, countPar, structure='bcc'):
    """
    Find rings in the data structure.

    Args:
        curAttrs: Attributes dictionary
        ri: Ring indices
        latticeConst: Lattice constant
        probRingNames: Probable ring names
        countPar: Count of parallel neighbors
        structure: Crystal structure ('bcc' or 'fcc')

    Returns:
        Tuple of (ringNames, ringIndices)
    """
    ringNames = []
    ringIndices = []

    for (curIndices, curName) in zip(ri, probRingNames):
        mnSize = curIndices.shape[0]
        if mnSize == 2:
            isRing = checkDiInterstitialRing(curAttrs, curIndices, latticeConst, countPar, structure)
            if isRing:
                ringNames.append(curName)
                ringIndices += curIndices.tolist()
                continue

        cycle = filterRingGroupsByTriads(curAttrs, curIndices, latticeConst, structure)
        len3 = 0
        for x in cycle:
            if qualifyCycle(x, curAttrs, latticeConst):
                len3 += 1
        
        if len3 > 0 and len3 >= len(cycle) * 0.4:
            ringNames.append(curName)
            ringIndices += curIndices.tolist()
        elif curIndices.shape[0] == 3:
            isThresh = -1
            for i, index in enumerate(curIndices):
                if index >= curAttrs['nMain']: isThresh = i
            
            if isThresh > -1:
                if isThresh != 2:
                    temp = curIndices[isThresh]
                    curIndices[isThresh] = curIndices[2]
                    curIndices[2] = temp
                
                isRing = checkDiInterstitialRing(curAttrs, curIndices, latticeConst, countPar, structure)
                if isRing:
                    ringNames.append(curName)
                    ringIndices += curIndices.tolist()

    return ringNames, ringIndices

def findRandomLabels(attrs, randomIndices, latticeConst, structure='bcc'):
    """
    Find random labels for lines.

    Args:
        attrs: Attributes dictionary
        randomIndices: Random indices
        latticeConst: Lattice constant
        structure: Crystal structure ('bcc' or 'fcc')

    Returns:
        Tuple of (labels, par, parRandom, trueRandom, single, ri)
    """
    matrix1 = attrs['adjacencyDist']
    matrix2 = attrs['adjacencyAngAligned']
    matrix3 = attrs['adjacencyDistPar']
    resultMat = np.full(matrix1.shape, False)
    mask = np.full(matrix1.shape[0], False)
    mask[randomIndices] = True
    # Get structure-aware constants
    ang_tols = get_angular_tolerances(structure)
    angleTol = ang_tols['angleTol_parallel']
    nn1, nn2, nn3 = get_nn_distances_from_params(latticeConst, structure)
    tol = 0.3
    epsilon = 0.000001
    
    for r_idx in randomIndices:
        distRow = matrix1[r_idx, :].toarray()
        angleRow = matrix2[r_idx, :].toarray()
        distMask = mask & (distRow > epsilon)
        distRow2 = matrix3[r_idx, :].toarray()
        distMask2 = mask & (distRow2 < math.ceil(nn2)) & (distRow2 > epsilon) & (angleRow <= angleTol)
        resultMat[r_idx, :] = distMask | distMask2
    
    graph = csr_matrix(resultMat)
    n_components, labels = connected_components(csgraph=graph, directed=False, return_labels=True)
    labels[~mask] = -1
    labelSet = set(labels)
    if -1 in labelSet:
        labelSet.remove(-1)
    
    labelCounts = dict(Counter(labels[:attrs['nMain']]))
    single = []
    par = []
    parRandom = []
    trueRandom = []
    ri = {'names':("single", "par", "parRandom", "random"), 'indices':[]}
    
    for x in labelSet:
        curIndices = np.arange(len(labels))[labels == x]
        if x not in labelCounts: continue
        if labelCounts[x] < 2:
            single.append(x)
            ri['indices'].append({x: (0, curIndices)})
            continue
        
        parCount = 0
        nonParCount = 0
        allMask = resultMat | resultMat.T
        
        for i in curIndices:
            angleRow = matrix2[i, :].toarray()
            countPar = np.count_nonzero((angleRow < 26) & allMask[i, :])
            countNonPar = np.count_nonzero((angleRow >= 26) & allMask[i, :])
            if countNonPar == 0 and countPar > countNonPar:
                parCount += 1
            else:
                nonParCount += 1
        
        typ = 1
        if nonParCount == 0 and parCount > nonParCount:
            par.append(x)
            typ = 1
        elif float(parCount) / float(nonParCount) > 0.8:
            parRandom.append(x)
            typ = 2
        else:
            trueRandom.append(x)
            typ = 3
        
        ri['indices'].append({x: (typ, curIndices)})
    
    return labels, par, parRandom, trueRandom, single, ri

def tagBigSmallStray(attrs, labels, multiplier=15, maxLimit=3):
    """
    Tag components as big, small, single, or stray.
    
    Args:
        attrs: Attributes dictionary
        labels: Component labels
        multiplier: Size multiplier
        maxLimit: Maximum size limit
        
    Returns:
        Tuple of (big, small, single, stray)
    """
    minLinesInGroup = 1
    big = set()
    small = set()
    single = set()
    stray = set()
    
    if attrs['nMain'] < 1 or len(labels) == 0: return big, small, single, stray
    if attrs['nMain'] == 1 and len(labels) > 0: return big, small, labels[0], stray
    
    if attrs['nMain'] > multiplier:
        minLinesInGroup = math.ceil(attrs['nMain'] / multiplier)
        if minLinesInGroup > maxLimit: minLinesInGroup = maxLimit
    
    labelCounts = dict(Counter(labels[:attrs['nMain']]))
    for label in set(labels):
        if label not in labelCounts:
            stray.add(label)
        elif labelCounts[label] == 1:
            single.add(label)
        elif labelCounts[label] > minLinesInGroup:
            big.add(label)
        else:
            small.add(label)
    
    return big, small, single, stray

def calcCentComps(components):
    """
    Calculate centrality of components.
    
    Args:
        components: List of components
        
    Returns:
        Array of component centralities
    """
    res = np.zeros(len(components))
    total = 0
    for i, compTypeList in enumerate(components):
        for comp in compTypeList:
            res[i] += len(comp[2])
            total += len(comp[2])
    
    if total != 0: res /= total
    return res

def findComponentClass(attrs, labels, components, lines, ringFreeIs):
    """
    Find the class of a component.
    
    Args:
        attrs: Attributes dictionary
        labels: Component labels
        components: List of components
        lines: List of lines
        ringFreeIs: Count of ring free interstitials
        
    Returns:
        Tuple of (class_id, class_name, orients)
    """
    sizesMain = np.array([len(list(filter(lambda y: y[0], x))) for x in components])
    centComps = calcCentComps(components)
    allParSizes = [(len(x[2]), x[3]) for x in components[0]]
    allParSizes.sort(key=lambda x: x[0], reverse=True)
    allRingSizes = [len(x[2]) for x in components[1]]
    allRingSizes.sort(reverse=True)
    allRandomSizes = [len(x[2]) for x in components[2]]
    allRandomSizes.sort(reverse=True)
    onlyParallel = sizesMain[0] > 0 and all(sizesMain[1:] == 0) and centComps[0] > 0.7
    nLineTol = 15
    
    orients = [x[1]['verdict'] for x in allParSizes]
    if onlyParallel:
        orientV = orients[0]
        alone = (sizesMain[0] == 1 or allParSizes[1][0] / allParSizes[0][0] < 0.2 and allParSizes[1][0] < 6)
        if alone:
            if ringFreeIs > 0:
                if allParSizes[0][0] < 10: return (1, "||-!", [orientV])
            allAlone = (sizesMain[0] == 1 and allParSizes[0][0] > 1 and centComps[0] > 0.95)
            if allAlone: return (1, "||", [orientV])
            return (1, "||-!", [orientV])
        return (1, "||//", orients)
    
    sizesAny = np.array([len(x) for x in components[0:3]])
    maxRingSize = 0 if len(allRingSizes) == 0 else allRingSizes[0]
    maxRandomSize = 0 if len(allRandomSizes) == 0 else allRandomSizes[0]
    
    if ringFreeIs > 0 and attrs['nMain'] < 3: return (2, "@", [])
    if centComps[1] > 0.4:
        if centComps[1] < 0.75 and centComps[0] > sum(centComps[2:]): return (3, "@||", orients[0])
        if centComps[1] < 0.75 and sum(sizesAny[2:]) >= 3: return (5, "@#", [])
        return (2, "@", [])
    
    if centComps[0] > 0.4 and allParSizes[0][0] > 2:
        if (ringFreeIs > 0 and sum(centComps[2:]) < 0.1) or centComps[1] > 0.3 or maxRingSize > 2:
            return (3, "||@", orients)
        
        stillParallel = len(allParSizes) > 0 and maxRingSize / allParSizes[0][0] < 0.4
        stillParallel = stillParallel and maxRandomSize / allParSizes[0][0] < 0.4 and allParSizes[0][0] > 3
        stillParallel = maxRandomSize < 5 and maxRingSize < 3
        
        if stillParallel:
            if centComps[2] > 0.5 and sizesMain[2] > 0: return (5, "||#", orients)
            if sizesMain[0] > 1: return (1, "||//", orients)
            allAlone = (sizesMain[0] == 1 and centComps[0] > 0.95)
            if allAlone: return (1, "||", [orients[0]])
            return (1, "||-!", [orients[0]])
        
        if (sizesAny[1] > 0) and centComps[1] <= 0.2:  return (5, "||#", orients)
    
    if (centComps[0] < 0.2 or allParSizes[0][0] <= 2) and sizesMain[1] == 0 and ringFreeIs == 0: return (4, "#", [])
    if sizesAny[1] > 0 or ringFreeIs > 0: return (5, "#@", [])
    if sizesMain[0] == 1:  return (5, "||#", orients)
    if sizesMain[0] > 1: return (1, "||//", orients)
    
    return (6, "?", orients)

def findDislocationDirection(comp, lines, consistency_ratio_threshold=2.0):
    """
    Find the direction of a dislocation using robust family voting.
    
    Uses explicit family_code (preferred) or burgers_family fallback.
    Returns: dict with family_code, burgers_family string, orient_full (tuple),
             orient (magnitude proxy if applicable), ratio_by_family (normalized)
    """
    res = {
        'family_code': 0,
        'burgers_family': None,
        'ratio': {},
        'verdict': None,          # string name of family
        'orient': (0, 0, 0, 0),   # magnitude proxy (4 or 3-length)
        'orient_full': None       # canonical signed indices (tuple)
    }

    # Extract component lines
    compLines = [lines[curLineIndex] for curLineIndex in comp[2] if curLineIndex < len(lines)]
    if not compLines:
        return res

    # Helper to get family code universally
    def _get_family_code(line):
        fa = line.get('forceAlign', {})
        if 'family_code' in fa:
            return int(fa['family_code'])
        # Fallback using global map
        fam = fa.get('burgers_family')
        # Structure check? Assume HCP map covers HCP keys, Cubic map covers Cubic keys
        if fam in FAMILY_MAP_HCP:
            return FAMILY_MAP_HCP[fam]
        return FAMILY_MAP_CUBIC.get(fam, 0)

    # Build family_code list
    family_codes = [_get_family_code(l) for l in compLines]
    counts = Counter(family_codes)
    total = len(compLines)

    # Most common family_code
    if counts:
        most_common_code, most_count = counts.most_common(1)[0]
        res['family_code'] = int(most_common_code)
        
        # Map back to string (reverse mapping)
        # Map back to string (reverse mapping)
        # Use structure context to resolve ambiguity (1 maps to both '<a>' and '100')
        from .lines_misc import get_current_crystal_physics
        cp = get_current_crystal_physics()
        structure = cp.structure if cp else 'bcc'
        
        rev_hcp = {v: k for k, v in FAMILY_MAP_HCP.items()}
        rev_cubic = {v: k for k, v in FAMILY_MAP_CUBIC.items()}
        
        if structure == 'hcp':
            res['burgers_family'] = rev_hcp.get(most_common_code, rev_cubic.get(most_common_code))
        else:
            res['burgers_family'] = rev_cubic.get(most_common_code, rev_hcp.get(most_common_code))
        
        res['ratio'] = {k: v/total for k, v in counts.items()}
        res['verdict'] = res['burgers_family']
    else:
        # Should not happen if compLines is not empty
        return res

    # Orientation consensus: pick most common 'typeSigned' or 'type4_canonical'
    signed_keys = []
    for l in compLines:
        fa = l.get('forceAlign', {})
        # Prefer typeSigned (canonical signed); fallback to type4_canonical
        if 'typeSigned' in fa and fa['typeSigned'] is not None:
            signed_keys.append(tuple(int(x) for x in fa['typeSigned']))
        elif 'type4_canonical' in fa and fa['type4_canonical'] is not None:
            signed_keys.append(tuple(int(x) for x in fa['type4_canonical']))
            
    if signed_keys:
        sk_counts = Counter(signed_keys)
        orient_full, orient_count = sk_counts.most_common(1)[0]
        
        # Check consistency vs runner-up
        runner_up_count = 0
        if len(sk_counts) > 1:
            runner_up_count = sk_counts.most_common(2)[1][1]
            
        if runner_up_count > 0 and (orient_count / runner_up_count) < consistency_ratio_threshold:
            # Inconsistent orientations -> ambiguous
            res['orient_full'] = None
            res['orient'] = (0,) * len(orient_full)
        else:
            res['orient_full'] = tuple(int(x) for x in orient_full)
            # Orient magnitude proxy: sum of absolute components (works as a quick label)
            res['orient'] = sum(abs(int(x)) for x in orient_full)

    # Variant -> parent table (HCP, FCC): a component joined through shared
    # parents carries the parent nearest to the resultant of its member axes.
    parent = parent_resultant_for_lines(compLines, structure)
    if parent is not None:
        apply_parent_resultant(res, parent)
    return res


def parent_resultant_for_lines(compLines, structure):
    """Resultant-rule record for a component, or None when it does not apply.

    Applies only with a variant -> parent table (HCP, FCC) and when every member is a
    table primitive and the members either carry more than one reading or any
    variant (half-step). Components of one straight direction are left alone.
    """
    from .parent_directions import has_parent_table, parent_table, line_reading
    if not has_parent_table(structure):
        return None
    from .lines_misc import get_current_crystal_physics
    table = parent_table(get_current_crystal_physics())
    if table is None or not compLines:
        return None
    names = [line_reading(l.get('forceAlign', {}), table) for l in compLines]
    known = [n for n in names if n is not None]
    if 2 * len(known) <= len(names):
        return None
    if len(set(known)) < 2 and not any(table.is_variant(n) for n in known):
        return None
    rec = table.resultant(known)
    rec['n_other_members'] = len(names) - len(known)
    return rec


def apply_parent_resultant(res, parent):
    """Write a resultant-rule record into a findDislocationDirection result."""
    fmap = FAMILY_MAP_HCP if len(parent['indices']) == 4 else FAMILY_MAP_CUBIC
    res['family_code'] = fmap.get(parent['burgers_family'], res.get('family_code', 0))
    res['burgers_family'] = parent['burgers_family']
    res['verdict'] = parent['burgers_family']
    res['orient_full'] = parent['indices']
    res['orient'] = sum(abs(int(x)) for x in parent['indices'])
    res['parent_resultant'] = parent
    return res

def getParNeighs(attrs, latticeConst, structure='bcc'):
    """
    Get parallel neighbor counts.

    Args:
        attrs: Attributes dictionary
        latticeConst: Lattice constant
        structure: Crystal structure ('bcc' or 'fcc')

    Returns:
        Array of parallel neighbor counts
    """
    matrix1 = attrs['adjacencyDistPar']
    matrix2 = attrs['adjacencyAngAligned']
    matrix3 = attrs['adjacencyLineType']
    matrix4 = attrs['adjacencyDist']
    resultMat = np.full(matrix1.shape, False)
    resultMat2 = np.full(matrix1.shape, False)
    resultMat3 = np.full(matrix1.shape, False)
    # Get structure-aware constants
    ang_tols = get_angular_tolerances(structure)
    angleTol = ang_tols['neighbor_angleTol']
    nn1, _, _ = get_nn_distances_from_params(latticeConst, structure)
    nn1 = nn1 + 0.02  # Small offset
    thresh = nn1
    if attrs['nMain'] < 2: 
        return resultMat, 0, np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
    
    for r_idx in range(resultMat.shape[0]):
        angRow = matrix2[r_idx, :]
        distRow = matrix1[r_idx, :]
        angleMask = (angRow <= angleTol) & (distRow > -0.1) & (matrix3[r_idx, :])
        if angleMask.shape[0] >= 1:
            resultMat[r_idx, :] = (angleMask) & (distRow <= thresh)
    
    graph = csr_matrix(resultMat)
    n_components, labels = connected_components(csgraph=graph, directed=False, return_labels=True)
    resultMatAll = resultMat | resultMat.T
    countPar = np.zeros(resultMat.shape[0])
    for r_idx in range(resultMat.shape[0]):
        countPar[r_idx] = np.count_nonzero(resultMatAll[r_idx, :])
    
    return countPar

def getLineTypes(lines, components):
    """
    Get types of lines in components.
    
    Args:
        lines: List of lines
        components: List of components
        
    Returns:
        Dictionary of line types
    """
    plotDataPrimary = []
    plotDataSecondary = []
    lineTypes = {}
    for i, comp in enumerate(components[1][0]):
        if not comp[0] or len(comp[2]) < 8: continue
        curType = [0, 0, 0, 0]
        for x in comp[2]:
            if x >= len(lines): continue
            cur = sum(lines[x]['forceAlign']['type1'])
            curType[cur] += 1
        finalType = 1
        if curType[1] > (sum(curType) * 0.8): finalType = 1
        elif curType[3] > (sum(curType) * 0.8): finalType = 3
        else: continue
        for x in comp[2]:
            if x >= len(lines): continue
            if sum(lines[x]['forceAlign']['type1']) != finalType: continue
            lineTypes[x] = finalType
    return lineTypes

def classesDataToSave(cluster_labels, show_dim, tag):
    """
    Convert cluster data to a format for saving.
    
    Args:
        cluster_labels: Labels for clusters
        show_dim: Dimension data to show
        tag: Tags for data points
        
    Returns:
        Tuple of (class_points, class_tags)
    """
    class_points = {}
    class_tags = {}
    for i, label in enumerate(cluster_labels):
        label = str(label)
        if not label in class_points:
            class_points[label] = [[], [], []]
            class_tags[label] = []
        class_points[label][0].append(show_dim[i][0])
        class_points[label][1].append(show_dim[i][1])
        class_points[label][2].append(0)
        class_tags[label].append(tag[i])
    return class_points, class_tags

def store_cluster_labels(lineFeat, components, lineComponents, curClassName, cascade, cid):
    """
    Add component information to a cascade.
    
    Args:
        lineFeat: Line features
        components: Components
        lineComponents: Line components
        curClassName: Current class name
        cascade: Cascade data
        cid: Cluster ID
    """
    unused = 0
    for i, line in enumerate(lineFeat['lines']):
        if i >= len(lineComponents): continue
        if not 'main' in line:
            unused += 1
            continue
        color = [int(lineComponents[i - unused][1][0]), int(lineComponents[i - unused][0])]
        line['color'] = color
        line['samuh_label'] = int(lineComponents[i - unused][0])

    lineFeat['cLinesT'] = []
    lineFeat['samuhLinesT'] = []
    for j, line in enumerate(lineFeat['linesT']):
        i = j + len(lineFeat['lines'])
        if i >= len(lineComponents): continue
        color = [int(lineComponents[i][1][0]), int(lineComponents[i][0])]
        label = int(lineComponents[i][0])
        lineFeat['cLinesT'].append(color)
        lineFeat['samuhLinesT'].append(label)
    
    if 'savi' not in cascade: cascade['savi'] = {}
    if cid not in cascade['savi']: cascade['savi'][cid] = {}
    cascade['savi'][cid]['samuh'] = makeSerializable(components)
    cascade['savi'][cid]['venu'] = lineFeat
    if not 'cluster_classes' in cascade: cascade['cluster_classes'] = {}
    if not 'savi' in cascade['cluster_classes']: cascade['cluster_classes']['savi'] = {}
    cascade['cluster_classes']['savi'][cid] = {"morph": curClassName}

def classify_cluster(
    cascade,
    cid,
    triads,
    pairs,
    method="standard",
    low_memory=False,
    cache_line_data=False,
    reuse_line_data=True,
    classification_backend="standard",
):
    """
    Process and add complete component information to the cascade.
    
    Args:
        cascade: Cascade data
        cid: Cluster ID
        triads: Dictionary of triad defects
        pairs: Dictionary of pair defects
        method: Method to use for calculation
        low_memory: Whether to use float16 (True) or float32 (False)
        cache_line_data: Cache computed per-cluster line data on cascade.
        reuse_line_data: Reuse cached per-cluster line data when present.
        classification_backend: Backend for line-neighborhood construction
            ('standard', 'fast', 'fast2', 'gpu', 'cuda')
        
    Returns:
        Boolean indicating success
    """
    from .utils import getTotalLines
    from .venuFeat import getLineFeat, lineFeatsForCluster
    
    if cascade['cluster_sizes'][cid] < 2: return False
    
    linesData = get_line_data(cascade, cid) if reuse_line_data else None
    if linesData is None:
        linesData = lineFeatsForCluster(cascade, cid, triads, pairs)
        if cache_line_data:
            set_line_data(cascade, cid, linesData)
    if len(linesData['lines']) > MAX_LINES:
        logger.warning(
            f"Too big defect, skipping {method} analysis for "
            f"{cascade['xyz_file']} - {cascade['input_source']}: {cid}"
        )
        return False
    
    lineFeat = getLineFeat(linesData, cascade['clusters'][cid])
    totalLines = getTotalLines(linesData['allLines'])
    attrs = cookLineAttrs(cascade, cid, linesData['lines'], linesData['pointsI'], totalLines, low_memory,
                          backend=classification_backend)

    # Use the chosen method for finding components
    components = findComponents(attrs, cascade, method)
    
    for comp in components[1][0]:
        comp.append(findDislocationDirection(comp, linesData['lines']))
    
    curClass = findComponentClass(attrs, *components)
    curClassName = str(curClass[0])+'-'+curClass[1]
    
    if curClass[0] == 1:
        # Fixed order (<a>, <c>, <c+a>, then the rest sorted): a set's order
        # follows PYTHONHASHSEED and made the label differ between runs.
        names = {str(x) if isinstance(x, str) else orientName[x] for x in curClass[2]}
        first = [n for n in ('<a>', '<c>', '<c+a>') if n in names]
        curClassName += '-'+'|'.join(first + sorted(names - set(first)))
    
    store_cluster_labels(lineFeat, components[1], components[2], curClassName, cascade, cid)
    return True

# Backward-compat aliases
addComponentInfo = store_cluster_labels
addFullComponentInfo = classify_cluster

def findComponents(curAttrs, cascade, method="standard"):
    """
    Find components in a cluster.

    Args:
        curAttrs: Attributes dictionary
        cascade: Cascade data
        method: Method to use for calculation

    Returns:
        Tuple of (result1, result2, result3, extraRings)
    """
    latticeConst = cascade['lat_param']
    structure = get_structure(cascade)
    adjPar, countStrictPar, countStrictNon, parLabels, countPar, countNonPar, countBlocking = getParallelGroups(curAttrs, latticeConst, structure, method)
    pNpCounts, pLabels, npLabels, ppIndices, isAnyBig = definitelyParNonParGroup(countPar, countNonPar, countStrictPar, countStrictNon, parLabels)

    if len(npLabels) > 0:
        adjRing, ringLabels, probRingNames, g1, g2, ri = filterRingGroups1(curAttrs, npLabels, parLabels, latticeConst, structure)
        ringLabelNames, ringIndices = findRings(curAttrs, ri, latticeConst, probRingNames, countPar, structure)
        mask = np.isin(parLabels, list(npLabels))
        mask[ringIndices] = False
        randomIndices = np.arange(len(parLabels))[mask]
        
        if len(pLabels) > 0 and len(ppIndices) > 4:
            countIfTol = 2
            parLabelInRandom = parLabels[randomIndices]
            newNpLabels = list()
            
            for curLabel in npLabels:
                whatever = parLabelInRandom == curLabel
                isGreaterThanTol = np.count_nonzero(whatever) >= countIfTol
                if isGreaterThanTol:
                    pLabels.append(curLabel)
                else:
                    newNpLabels.append(curLabel)
            
            npLabels = newNpLabels
            mask = np.isin(parLabels, list(npLabels))
            mask[ringIndices] = False
            randomIndices = np.arange(len(parLabels))[mask]
        
        randomLabels, par, parRandom, trueRandom, single, randomIndices = findRandomLabels(curAttrs, randomIndices, latticeConst, structure)
        offset = 0
        
        if len(randomLabels) > 0: offset = max(randomLabels) + 1
        ringLabelNames += offset
        
        for x, y in zip(ri, probRingNames):
            if y + offset not in ringLabelNames: continue
            randomLabels[x] = y + offset
            parLabels[x] = y + offset
        
        offset = 0
        if len(randomLabels) > 0: offset = max(randomLabels) + 1
        parLabels += offset
        pLabels += offset
        
        mask = np.isin(parLabels, list(pLabels))
        mask[ringIndices] = False
        randomLabels[mask] = parLabels[mask]
        
        big, small, single, stray = tagBigSmallStray(curAttrs, randomLabels)
        result1 = {}
        result2 = [[], [], [], [], [], []]
        
        for i, y in enumerate([pLabels, ringLabelNames, trueRandom, parRandom]):
            for x in y:
                if x in single or x in stray: continue
                isMain = x in big
                result1[x] = (i, isMain)
                result2[i].append([isMain, int(x), np.arange(len(randomLabels))[randomLabels==x]])
        
        for x in par:
            if x in single or x in stray: continue
            isMain = x in big
            result1[x] = (0, isMain)
            result2[0].append([isMain, int(x), np.arange(len(randomLabels))[randomLabels==x]])
        
        for x in single:
            result1[x] = (4, False)
            result2[4].append([False, int(x), np.arange(len(randomLabels))[randomLabels==x]])
        
        for x in stray:
            result1[x] = (5, False)
            result2[5].append([False, int(x), np.arange(len(randomLabels))[randomLabels==x]])
        
        result3 = [(x, result1[x], (p, q, r)) for x, p, q, r in zip(randomLabels, countPar, countNonPar, countBlocking)]
        extraRings = 0
        
        if curAttrs['nfreeIs'] > 0 and len(pLabels) <= 1 and extraRings < 1 and len(trueRandom) <= 1:
            extraRings = 1
        
        return (result1, result2, result3, extraRings)
    else:
        big, small, single, stray = tagBigSmallStray(curAttrs, parLabels)
        result1 = {}
        result2 = [[], [], [], [], [], []]
        
        for x in big:
            result1[x] = (0, True)
            result2[0].append([True, int(x), np.arange(len(parLabels))[parLabels==x]])
        
        for x in small:
            result1[x] = (0, False)
            result2[0].append([False, int(x), np.arange(len(parLabels))[parLabels==x]])
        
        for x in single:
            result1[x] = (4, False)
            result2[4].append([False, int(x), np.arange(len(parLabels))[parLabels==x]])
        
        for x in stray:
            result1[x] = (5, False)
            result2[5].append([False, int(x), np.arange(len(parLabels))[parLabels==x]])
        
        result3 = [(x, result1[x], (p, q, r)) for x, p, q, r in zip(parLabels, countPar, countNonPar, countBlocking)]
        nRings = 1 if curAttrs['nfreeIs'] > 0 and len(big) < 2 else 0
        
        return (result1, result2, result3, nRings)
