"""Variant -> parent Burgers directions: one mechanism, driven by a per-structure table.

A relaxed core primitive does not always lie along the lattice translation it
carries. In HCP a non-basal crowdion row zigzags through A-B nearest-neighbour
bonds, so a dumbbell on a [0001] or 1/3<11-23> row lies along a bond, a
*half-step* h_k = 1/6<20-23> (azimuth 60k+30 deg, rising c/2):

    h_k + h_{k-1} = (c+a)_k          (c+a)_k at azimuth 60k
    h_k + h_{k+3} = c

So a primitive read as h_k belongs to the rows (c+a)_k, (c+a)_{k+1} and c; a
straight (c+a)_k primitive only to (c+a)_k; a straight c primitive only to c.

The mechanism, independent of the lattice:
  (a) each snapped primitive direction (a *variant*) has a set of *parent*
      translations it can belong to;
  (b) two primitives with different variants are parallel-compatible when their
      parent sets intersect, and their perpendicular distance is measured about
      the shared parent direction;
  (c) a component's Burgers direction is the parent nearest to the resultant of
      its member axes, unless one variant is pure, in which case the variant's own
      partial Burgers vector is reported. Where a variant carries no Burgers
      vector of its own (FCC <411>), its parent must be evidenced first
      (``promote_variants``): variants not promoted keep the reading they had
      without the variant templates.

Only the table differs per structure. ``parent_table(cp)`` returns the HCP or
FCC table and None otherwise (BCC never reaches this module).

FCC: the dumbbells of a Frank loop span the inserted (or removed) {111} layer
in faulted registry and lie along 1/6<411> = 1/3<111> + 1/6<2-1-1>, 35.3 deg
from the layer normal; the in-plane parts of the three variants cancel, so
v_1 + v_2 + v_3 = 3 x 1/3<111>. Table: variants = the twelve <411> lines, each
with exactly one parent (the <111> it is 35.3 deg from), parents = the four
<111>, Burgers type 1/3<111> (Frank), no pure-variant partial (measured on
F02_Frank_I_d5.0: 349 axes on three <411>, 0.4 deg scatter, resultant 1.3 deg
from [111]). The HCP-only stages built on the table (cap pairing, pair-field
Burgers estimate) are switched by ``ParentTable.zigzag_rows``.

All vectors are Cartesian, every direction oriented to +z (a line has no sign).
"""
import numpy as np

# --------------------------------------------------------------------------
# HCP table data (4-index Miller-Bravais, canonical W > 0)
# --------------------------------------------------------------------------
HALF_STEP_4IDX = {  # 1/6<20-23>, azimuth 30 + 60(k-1)
    '<20-23>_1': (2, 0, -2, 3),
    '<20-23>_2': (0, 2, -2, 3),
    '<20-23>_3': (-2, 2, 0, 3),
    '<20-23>_4': (-2, 0, 2, 3),
    '<20-23>_5': (0, -2, 2, 3),
    '<20-23>_6': (2, -2, 0, 3),
}
HALF_STEP_COEFF = 1.0 / 6.0
HALF_STEP_FAMILY = '<c/2+p>'          # Frank partial b = c/2 + p
HALF_STEP_BURGERS_TYPE = '1/6<20-23>'

TRANSLATION_4IDX = {
    '<c>': (0, 0, 0, 1),
    '<c+a>_0': (2, -1, -1, 3),
    '<c+a>_1': (1, 1, -2, 3),
    '<c+a>_2': (-1, 2, -1, 3),
    '<c+a>_3': (-2, 1, 1, 3),
    '<c+a>_4': (-1, -1, 2, 3),
    '<c+a>_5': (1, -2, 1, 3),
}
TRANSLATION_COEFF = {'<c>': 1.0}
TRANSLATION_COEFF.update({k: 1.0 / 3.0 for k in TRANSLATION_4IDX if k != '<c>'})

# Resultant rule thresholds (component Burgers direction).
PURE_SHARE = 0.85        # dominant variant share for a pure-variant (partial) component
PURE_ANGLE_DEG = 5.0     # resultant within this angle of that variant


def vec4(uvtw, a, c):
    """Cartesian lattice vector of a 4-index direction [UVTW] (not normalised)."""
    u, v, t, w = (float(x) for x in uvtw)
    x = a * (u - 0.5 * v - 0.5 * t)
    y = a * np.sqrt(3.0) / 2.0 * (v - t)
    return np.array([x, y, w * c])


def _up(v):
    v = np.asarray(v, float)
    if v[2] < 0 or (v[2] == 0 and (v[0] < 0 or (v[0] == 0 and v[1] < 0))):
        v = -v
    return v


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _angle(u, v):
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(_unit(u), _unit(v))), 0.0, 1.0))))


class ParentTable:
    """Variant -> parent-direction table and the three rules built on it.

    variants : {name: Cartesian vector} snapped primitive directions that are not
               themselves parents (e.g. HCP half-steps)
    parents  : {name: Cartesian vector} lattice translations (Burgers directions)
    parent_sets : {variant name: iterable of parent names}; a parent's own set is
               {itself}
    indices  : {name: Miller(-Bravais) indices} for every variant and parent
    family / burgers_type : {name: label} reported when that name is the
               component's Burgers direction (pure variant or chosen parent)
    zigzag_rows : the parents are rows with two sites per translation (HCP c,
               c+a), so a loop's defects sit on two caps; enables the cap
               pairing and the pair-field Burgers estimate (polar about c)
    promote : None, or (min distinct variants, max resultant angle deg): a
               variant counts only inside a group of table primitives that
               carries at least that many variants of one parent with the
               resultant within that angle of it (FCC)
    shared_edge_scale : factor on the strict distance threshold for
               shared-parent edges (1 for HCP)
    identical_about_parent : identical *variant* readings are also joined by
               their distance about the parent instead of the strict test (FCC:
               every variant has a single parent, the habit-plane rows); parent
               readings keep the strict test
    """

    def __init__(self, variants, parents, parent_sets, indices, family, burgers_type,
                 pure_share=PURE_SHARE, pure_angle_deg=PURE_ANGLE_DEG, zigzag_rows=False,
                 promote=None, shared_edge_scale=1.0, identical_about_parent=False):
        self.variants = {k: np.asarray(v, float) for k, v in variants.items()}
        self.parents = {k: np.asarray(v, float) for k, v in parents.items()}
        self.sets = {k: frozenset(v) for k, v in parent_sets.items()}
        for p in self.parents:
            self.sets[p] = frozenset([p])
        self.indices = dict(indices)
        self.family = dict(family)
        self.burgers_type = dict(burgers_type)
        self.pure_share = pure_share
        self.pure_angle_deg = pure_angle_deg
        self.zigzag_rows = bool(zigzag_rows)
        self.promote = promote
        self.shared_edge_scale = float(shared_edge_scale)
        self.identical_about_parent = bool(identical_about_parent)

    # -- naming -----------------------------------------------------------
    def name_of(self, direction, tol_deg=1.0):
        """Name of the variant or parent a snapped direction equals, else None."""
        d = np.asarray(direction, float)
        if d.shape != (3,) or not np.all(np.isfinite(d)) or np.linalg.norm(d) == 0:
            return None
        best, best_ang = None, tol_deg
        for table in (self.variants, self.parents):
            for k in sorted(table):
                ang = _angle(d, table[k])
                if ang < best_ang:
                    best, best_ang = k, ang
        return best

    def parent_set(self, name):
        return self.sets.get(name, frozenset()) if name else frozenset()

    def is_variant(self, name):
        return bool(name) and name in self.variants

    def unit(self, name):
        v = self.variants.get(name)
        if v is None:
            v = self.parents[name]
        return _unit(_up(v))

    # -- (b) pair rule --------------------------------------------------
    def shared_parent(self, n1, n2):
        """Shared parent direction of two primitives with different readings, or None.

        When more than one parent is shared (adjacent HCP half-steps share c+a and
        c), the one along the pair's resultant is the row they zigzag along:
        h_k + h_{k-1} = (c+a)_k exactly.
        """
        common = self.parent_set(n1) & self.parent_set(n2)
        if not common:
            return None
        if len(common) == 1:
            return next(iter(common))
        s = _unit(self.unit(n1) + self.unit(n2))
        return max(sorted(common), key=lambda t: abs(np.dot(s, self.unit(t))))

    # -- (c) component rule ---------------------------------------------
    def resultant(self, names):
        """Burgers direction of a component from the resultant of member axes."""
        names = [n for n in names if n and (n in self.variants or n in self.parents)]
        if not names:
            return None
        counts = {}
        for n in names:
            counts[n] = counts.get(n, 0) + 1
        Ru = _unit(np.sum([self.unit(n) for n in names], axis=0))
        vc = sorted(((v, k) for k, v in counts.items() if k in self.variants), reverse=True)
        total = len(names)
        dominant = vc[0][1] if vc else None
        share = vc[0][0] / total if vc else 0.0
        runner = vc[1][0] / total if len(vc) > 1 else 0.0
        dom_angle = _angle(Ru, self.variants[dominant]) if dominant else None
        par_ang = {t: _angle(Ru, v) for t, v in self.parents.items()}
        nearest = min(sorted(par_ang), key=lambda t: par_ang[t])
        if (dominant is not None and dominant in self.burgers_type
                and share >= self.pure_share and dom_angle <= self.pure_angle_deg):
            label, angle, rule = dominant, dom_angle, 'pure_variant'
        else:
            label, angle, rule = nearest, par_ang[nearest], 'nearest_parent'
        return dict(
            rule=rule, label=label, indices=tuple(int(x) for x in self.indices[label]),
            burgers_family=self.family[label], burgers_type=self.burgers_type[label],
            angle_deg=float(angle), resultant=Ru.round(4).tolist(), n_members=total,
            variant_counts=dict(sorted(counts.items())),
            purity=float(share), runner_up_share=float(runner),
            dominant_variant=dominant,
            dominant_variant_angle_deg=None if dom_angle is None else float(dom_angle),
            nearest_parent=nearest, nearest_parent_angle_deg=float(par_ang[nearest]),
        )

    # -- (b)+(c) components that follow one shared parent -----------------
    def parent_components(self, names, strict_pairs, shared, min_size):
        """Resolve table primitives into components that each follow one parent.

        A component is a connected set of primitives that all carry one common
        parent P, joined by edges measured about P (or by the unchanged strict
        edges between identical readings), and whose resultant is P (or a pure
        variant). This is the parallel component generalised from "one
        direction" to "one parent": a single straight direction gives exactly
        the strict component, and a primitive bridging two parents (e.g. a
        stray half-step stacked on a c row between two c+a sheets) cannot fuse
        them.

        Candidates are formed for every parent and variant label; the largest
        consistent candidate is taken first, its members removed, and the rest
        re-resolved, so contested primitives go to the larger local domain.

        names        : per-line reading (None for lines outside the table)
        strict_pairs : (i, j) edges of the unchanged strict test
        shared       : (ii, jj, parents) from shared_parent_edges
        Returns a list of dicts {members, parent, resultant, edges}.
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        n = len(names)
        known = np.array([nm is not None for nm in names], dtype=bool)
        alive = known.copy()
        sp = np.asarray(list(strict_pairs), dtype=int).reshape(-1, 2)
        if self.identical_about_parent and len(sp):
            # variant pairs are measured about their parent (shared edges);
            # parent readings keep the strict test
            isv = np.array([self.is_variant(nm) for nm in names], dtype=bool)
            sp = sp[~(isv[sp[:, 0]] & isv[sp[:, 1]])]
        if len(sp):
            codes = {nm: k for k, nm in enumerate(sorted(set(nm for nm in names if nm is not None)))}
            code = np.array([codes.get(nm, -1) for nm in names])
            sp = sp[(code[sp[:, 0]] >= 0) & (code[sp[:, 0]] == code[sp[:, 1]])]
        labels = sorted(self.parents) + sorted(self.variants)
        carries = {P: np.array([nm is not None and (nm == P or P in self.parent_set(nm)) for nm in names],
                               dtype=bool) for P in labels}
        si, sj, sr = (np.asarray(x) for x in shared) if len(shared[0]) else (np.zeros(0, int),) * 2 + (np.zeros(0, object),)
        edges = {}
        for P in labels:
            c = carries[P]
            ks = c[sp[:, 0]] & c[sp[:, 1]] if len(sp) else np.zeros(0, bool)
            kh = (sr == P) if len(sr) else np.zeros(0, bool)
            edges[P] = (np.r_[sp[ks, 0], si[kh].astype(int)], np.r_[sp[ks, 1], sj[kh].astype(int)])

        def candidates(P):
            member = alive & carries[P]
            if member.sum() < min_size:
                return []
            ei, ej = edges[P]
            keep = member[ei] & member[ej] if len(ei) else np.zeros(0, bool)
            if not keep.any():
                return []
            g = coo_matrix((np.ones(int(keep.sum()), dtype=bool), (ei[keep], ej[keep])), shape=(n, n))
            _, lab = connected_components(g, directed=False)
            idx = np.nonzero(member)[0]
            lab_m = lab[idx]
            counts = np.bincount(lab_m)
            out_c = []
            for root in np.nonzero(counts >= min_size)[0]:
                comp = idx[lab_m == root]
                res = self.resultant([names[k] for k in comp])
                if res['label'] == P or res['rule'] == 'pure_variant':
                    out_c.append(((len(comp), -res['angle_deg']), P, comp, res))
            return out_c

        cache = {P: candidates(P) for P in labels}
        out = []
        while True:
            best = None
            for P in labels:
                for cand in cache[P]:
                    if best is None or cand[0] > best[0]:
                        best = cand
            if best is None:
                break
            _, P, comp, res = best
            inmem = np.zeros(n, dtype=bool)
            inmem[comp] = True
            ei, ej = edges[P]
            keep = inmem[ei] & inmem[ej] if len(ei) else np.zeros(0, bool)
            out.append(dict(members=comp.tolist(), parent=P, resultant=res,
                            edges=list(zip(ei[keep].tolist(), ej[keep].tolist()))))
            alive[comp] = False
            for Q in labels:
                if carries[Q][comp].any():
                    cache[Q] = candidates(Q)
        return out

    # -- parent evidence for variants without a Burgers vector (FCC) -------
    def promote_variants(self, names, anchors, box, dist_thresh):
        """Groups of table primitives (shared-parent edges) and whether their
        variants are promoted to the parent. Returns (promoted index set,
        records). Without ``promote`` every variant is promoted."""
        idx = [i for i, n in enumerate(names) if n is not None]
        if self.promote is None:
            return set(i for i in idx if self.is_variant(names[i])), []
        min_var, max_ang = self.promote
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        n = len(names)
        si, sj, _ = self.shared_parent_edges(names, anchors, box, dist_thresh)
        g = coo_matrix((np.ones(len(si), bool), (np.asarray(si, int), np.asarray(sj, int))), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        promoted, recs = set(), []
        for root in sorted(set(lab[idx])):
            mem = [i for i in idx if lab[i] == root]
            var = [i for i in mem if self.is_variant(names[i])]
            if not var:
                continue
            res = self.resultant([names[i] for i in mem])
            nvar = len(set(names[i] for i in var))
            ok = (nvar >= min_var and res['label'] in self.parents
                  and res['angle_deg'] <= max_ang
                  and all(res['label'] in self.parent_set(names[i]) for i in var))
            recs.append(dict(members=len(mem), n_variants=nvar, angle_deg=round(res['angle_deg'], 2),
                             parent=res['label'], counts=res['variant_counts'], promoted=bool(ok)))
            if ok:
                promoted.update(var)
        return promoted, recs

    # -- (b) applied to a line set ------------------------------------------
    def shared_parent_edges(self, names, anchors, box, dist_thresh, candidates=None):
        """Edges between primitives with different readings that share a parent.

        names     : per-line variant/parent name, or None (not in the table)
        anchors   : (n,3) point on each line (the anchor the strict test uses)
        candidates: optional (a, b) index arrays restricting the pairs tested
        Pairs with identical readings are left to the unchanged strict test
        unless ``identical_about_parent`` (then i < j within one reading).
        A pair gets one edge per common parent P whose perpendicular distance
        about P is below ``dist_thresh`` (adjacent half-steps share c+a and c).
        Returns (i, j, parent) lists with i < j.
        """
        keyed = {}
        for i, nm in enumerate(names):
            if nm:
                keyed.setdefault(nm, []).append(i)
        if sum(len(v) for v in keyed.values()) < 2 or (len(keyed) < 2 and not self.identical_about_parent):
            return [], [], []
        box = np.asarray(box, float).ravel()
        use_pbc = box.size >= 3 and np.all(box[:3] > 0)
        anchors = np.asarray(anchors, float)
        cand_set = None
        if candidates is not None:
            ca, cb = (np.asarray(x) for x in candidates)
            cand_set = set(zip(np.minimum(ca, cb).tolist(), np.maximum(ca, cb).tolist()))
        keys = sorted(keyed)
        out_i, out_j, out_r = [], [], []
        for p, k1 in enumerate(keys):
            for k2 in keys[p if (self.identical_about_parent and self.is_variant(k1)) else p + 1:]:
                common = sorted(self.parent_set(k1) & self.parent_set(k2))
                if not common:
                    continue
                A = np.asarray(keyed[k1])
                B = np.asarray(keyed[k2])
                d = anchors[A][:, None, :] - anchors[B][None, :, :]
                if use_pbc:
                    d = d - box[:3] * np.round(d / box[:3])
                for row in common:
                    u = self.unit(row)
                    perp2 = np.sum(np.cross(d, u) ** 2, axis=-1)
                    near = perp2 < dist_thresh * dist_thresh
                    if k1 == k2:
                        near &= A[:, None] < B[None, :]
                    ia, ib = np.nonzero(near)
                    for x, y in zip(A[ia].tolist(), B[ib].tolist()):
                        i, j = (x, y) if x < y else (y, x)
                        if cand_set is not None and (i, j) not in cand_set:
                            continue
                        out_i.append(i)
                        out_j.append(j)
                        out_r.append(row)
        return out_i, out_j, out_r


# --------------------------------------------------------------------------
# Per-structure tables
# --------------------------------------------------------------------------
def hcp_table(a, c):
    """HCP: half-steps 1/6<20-23> -> {(c+a)_k, (c+a)_{k+1}, c}; c+a and c are parents."""
    half = {k: HALF_STEP_COEFF * vec4(v, a, c) for k, v in HALF_STEP_4IDX.items()}
    trans = {k: TRANSLATION_COEFF[k] * vec4(v, a, c) for k, v in TRANSLATION_4IDX.items()}
    tol = 1e-6 * max(a, c)
    halves = list(half.values())

    def is_half(v):
        return any(np.linalg.norm(v - h) < tol or np.linalg.norm(v + h) < tol for h in halves)

    # Parent set of a half-step h: translations T with T - h itself a half-step.
    sets = {k: [t for t, T in trans.items() if is_half(T - h)] for k, h in half.items()}
    indices = dict(HALF_STEP_4IDX)
    indices.update(TRANSLATION_4IDX)
    family = {k: HALF_STEP_FAMILY for k in half}
    family.update({k: ('<c>' if k == '<c>' else '<c+a>') for k in trans})
    btype = {k: HALF_STEP_BURGERS_TYPE for k in half}
    btype.update({k: ('<0001>' if k == '<c>' else '1/3<11-23>') for k in trans})
    return ParentTable(half, trans, sets, indices, family, btype, zigzag_rows=True)


# --------------------------------------------------------------------------
# FCC table data (3-index; names of the <111> parents are those of the cubic
# direction templates in crystal_physics.py)
# --------------------------------------------------------------------------
FCC_PARENT_111 = {
    '<111>_1': (1, 1, 1),
    '<111>_2': (1, 1, -1),
    '<111>_3': (1, -1, 1),
    '<111>_4': (-1, 1, 1),
}


def _fcc_variants_411():
    """The twelve <411> lines, three per <111> parent p: p + 3 p_i e_i."""
    out, parent_of = {}, {}
    k = 0
    for pname, p in FCC_PARENT_111.items():
        for i in range(3):
            v = list(p)
            v[i] *= 4
            k += 1
            out[f'<411>_{k}'] = tuple(v)
            parent_of[f'<411>_{k}'] = pname
    return out, parent_of


FCC_DUMBBELL_411, FCC_411_PARENT = _fcc_variants_411()
FCC_FRANK_BURGERS_TYPE = '1/3<111>'
FCC_SHARED_EDGE_SCALE = (1.0 + np.sqrt(3.0)) / 2.0   # midway between in-plane nn and 2nd shell
# A line snaps to <411> only within this angle. Measured on SAVI's Frank-loop
# lines (F02_Frank_I d2/3/5, line directions): relaxed median 0.4-0.7 deg, p95
# 2.6-3.2 deg; 300 K p95 6.2-6.7, p99 8.0-8.6, max 9.2-12.4 deg (6 of 2906 lines
# beyond 10). Lines 15.8-17.5 deg from <411> that are merely nearer to <411>
# than to <221> (thermal F01_V vacancy lines) keep their old reading.
FCC_411_SNAP_TOL_DEG = 10.0
# A <411> reading is Frank evidence only with its parent evidenced: at least two
# variants of one <111> in a connected group, resultant within this angle of it.
# Measured (single frames): all 34 Frank components formed on F01/F02 have 3
# variants and resultants 0.3-17.4 deg; F02_Frank_I_d1.0/nvt_002000 (6:2:1)
# 19.8 deg; non-Frank groups 25.1 deg (6:2) and 35.3 deg (one variant).
# Limit midway between 19.8 and 25.1. Two equal variants sit at 19.47 deg.
FCC_PROMOTE_MIN_VARIANTS = 2
FCC_PROMOTE_MAX_ANGLE_DEG = 22.0


def fcc_table(a):
    """FCC: 1/6<411> Frank-loop dumbbells -> {their <111>}; 1/3<111> parents."""
    var = {k: a / 6.0 * np.asarray(v, float) for k, v in FCC_DUMBBELL_411.items()}
    par = {k: a / 3.0 * np.asarray(v, float) for k, v in FCC_PARENT_111.items()}
    sets = {k: [FCC_411_PARENT[k]] for k in var}
    indices = dict(FCC_DUMBBELL_411)
    indices.update(FCC_PARENT_111)
    family = {k: '111' for k in par}
    btype = {k: FCC_FRANK_BURGERS_TYPE for k in par}
    # About a <111> parent the dumbbells of a Frank loop sit on the {111}
    # layer: neighbouring rows are exactly nn = a/sqrt2 apart (measured
    # median 2.53-2.56 A), the next shell sqrt3 nn. FCC's strict threshold is
    # 1.0 nn, a coin toss for these edges (47 % pass in a 300 K frame), so all
    # table edges, identical readings included, are measured about the parent
    # with a threshold midway between the two shells.
    return ParentTable(var, par, sets, indices, family, btype,
                       promote=(FCC_PROMOTE_MIN_VARIANTS, FCC_PROMOTE_MAX_ANGLE_DEG),
                       shared_edge_scale=FCC_SHARED_EDGE_SCALE, identical_about_parent=True)


_TABLE_BUILDERS = {
    'hcp': lambda cp: hcp_table(cp.a, cp.c),
    'fcc': lambda cp: fcc_table(cp.a),
}
_CACHE = {}


def has_parent_table(structure):
    return structure in _TABLE_BUILDERS


def parent_table(cp):
    """The variant -> parent table for a CrystalPhysics instance, or None."""
    if cp is None:
        return None
    builder = _TABLE_BUILDERS.get(getattr(cp, 'structure', None))
    if builder is None:
        return None
    key = (cp.structure, round(float(cp.a), 8), round(float(cp.c), 8))
    if key not in _CACHE:
        _CACHE[key] = builder(cp)
    return _CACHE[key]


def line_reading(forceAlign, table):
    """Variant/parent name of a snapped line in this table, or None."""
    fa = forceAlign or {}
    eq = fa.get('eq')
    if table is None or eq is None or not fa.get('err', (False,))[0]:
        return None
    md = fa.get('matched_direction')
    if md is not None and (md in table.variants or md in table.parents):
        return md
    return table.name_of(np.asarray(eq.t, float))
