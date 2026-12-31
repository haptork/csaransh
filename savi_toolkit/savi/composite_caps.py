"""Pair the two point-defect caps of one HCP c / c+a loop into one loop.

From the Mura-Willis displacement u = -b*Omega/(4*pi): along a row with two
sites per Burgers translation (HCP c and c+a rows zigzag through A-B bonds), a
site becomes doubly occupied (or vacant) where the displacement along b crosses
b/4, i.e. on the Omega = pi surfaces. These are two caps, one on each side of
the habit plane, apex at R/sqrt(3) on the loop axis and falling to the rim;
each cap holds one defect per row, half the loop's content. Two facing caps are
therefore the point-defect image of ONE perfect loop on the mid-plane, with
the dislocation line on their common rim. (Straight rows - BCC, HCP <a> - put
the crossing at Omega = 2*pi, on the habit plane itself, as one sheet.)

``pair_caps`` takes the loop components of one cluster that carry the same
resolved Burgers translation (c or c+a_k) and the same defect sign, and tests
whether they are such a pair (or a pair of groups, when a cap is broken into
pieces). All numbers of the test are returned for the loop record, accepted or
not. Only lattice quantities enter: the basal site area, the Burgers vector,
and the geometric expectations of the cap picture (half content, apex at
R/sqrt(3)); the remaining ratios are the plain "same order" bounds below.
"""
import numpy as np
from shapely.geometry import MultiPoint

# "same order" bounds of the cap picture (reported, never tuned per case)
MIN_SIZE_RATIO = 0.5          # comparable size of the two sides
MIN_IOU = 0.5                 # b-projected footprints overlap substantially
HALF_CONTENT_MAX = 1.5        # closer to one defect per basal site than to two
APEX_RATIO_RANGE = (0.5, 2.0)  # axis separation / (2R/sqrt3)
MIN_B_DOT_N = 0.2             # b must leave the mid-plane to project along it

_PLANE_FAMILY = (('Basal', '{0001}'), ('Prism', '{10-10}'), ('Pyr_I_', '{10-11}'), ('Pyr_II', '{11-22}'))


def _pca_normal(P):
    P = np.asarray(P, float)
    if len(P) < 3:
        return None
    w, v = np.linalg.eigh(np.cov((P - P.mean(axis=0)).T))
    return v[:, 0]


def _basis(n):
    n = n / np.linalg.norm(n)
    t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, t)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def cap_test(sides, b_unit, site_area, cp=None):
    """Test whether two groups of sites (top/bottom) are the caps of one loop.

    sides  : [(sites_top (m,3), n_defects_top), (sites_bot (k,3), n_defects_bot)]
    b_unit : Burgers direction (unit)
    Returns (accepted, record).
    """
    (Pt, Nt), (Pb, Nb) = sides
    Pt, Pb = np.asarray(Pt, float), np.asarray(Pb, float)
    rec = dict(n_top=int(Nt), n_bottom=int(Nb), reasons=[])
    if len(Pt) < 3 or len(Pb) < 3:
        rec['reasons'].append('too_few_sites')
        return False, rec
    # Habit normal: size-weighted mean of the two caps' PCA normals, oriented
    # from the bottom cap towards the top cap.
    ct, cb = Pt.mean(axis=0), Pb.mean(axis=0)
    sep = ct - cb
    normals = []
    for P, N in ((Pt, Nt), (Pb, Nb)):
        v = _pca_normal(P)
        if v is not None:
            normals.append((v if np.dot(v, sep) >= 0 else -v) * max(N, 1))
    n = np.sum(normals, axis=0)
    n /= np.linalg.norm(n)
    rec['normal_pca'] = n.round(4).tolist()
    if cp is not None:
        try:
            mp = cp.match_plane(n, tolerance_deg=15.0)
            name = mp.get('name') or ''
            fam = next((v for k, v in _PLANE_FAMILY if name.startswith(k)), mp.get('family'))
            rec['habit_match'] = dict(name=mp.get('name'), family=fam,
                                      angle_deg=float(mp.get('angle_error', 90.0)))
            if mp.get('matched'):
                nm = np.asarray(cp._std_planes_cart[mp['name']], float)
                n = nm if np.dot(nm, n) >= 0 else -nm
                rec['normal_source'] = 'pca_snapped'
            else:
                # Blurred caps: PCA of a cap tilts toward the cap separation.
                # Take the crystallographic plane across which both caps are
                # thinnest (pooled within-cap height variance).
                best = None
                for name, v in cp._std_planes_cart.items():
                    v = np.asarray(v, float) / np.linalg.norm(v)
                    th = (((Pt - Pt.mean(axis=0)) @ v).var() * len(Pt) +
                          ((Pb - Pb.mean(axis=0)) @ v).var() * len(Pb)) / (len(Pt) + len(Pb))
                    if best is None or th < best[0]:
                        best = (th, name, v)
                v = best[2] if np.dot(best[2], sep) >= 0 else -best[2]
                n = v
                fam = next((f for k, f in _PLANE_FAMILY if best[1].startswith(k)), best[1])
                rec['habit_match'] = dict(name=best[1], family=fam,
                                          angle_deg=float(np.degrees(np.arccos(min(1.0, abs(float(
                                              np.dot(v, np.asarray(rec['normal_pca'])))))))),
                                          by='thinnest_caps')
                rec['normal_source'] = 'thinnest_family_plane'
        except Exception:
            pass
    rec['normal'] = n.round(4).tolist()
    m = 0.5 * (ct + cb)
    rec['mid_point'] = m.round(3).tolist()
    bn = float(np.dot(b_unit, n))
    rec['b_dot_n'] = bn
    if abs(bn) < MIN_B_DOT_N:
        rec['reasons'].append('b_in_mid_plane')
        return False, rec
    e1, e2 = _basis(n)

    def proj(P):
        h = (P - m) @ n
        Q = P - np.outer(h / bn, b_unit)
        return np.c_[(Q - m) @ e1, (Q - m) @ e2], h

    Qt, ht = proj(Pt)
    Qb, hb = proj(Pb)
    rec['side_fraction'] = [float(np.mean(ht > 0)), float(np.mean(hb < 0))]
    poly_t = MultiPoint([tuple(p) for p in Qt]).convex_hull
    poly_b = MultiPoint([tuple(p) for p in Qb]).convex_hull
    inter = poly_t.intersection(poly_b).area
    union = poly_t.union(poly_b)
    rec['area_top'], rec['area_bottom'], rec['area_union'] = poly_t.area, poly_b.area, union.area
    rec['iou'] = float(inter / union.area) if union.area > 0 else 0.0
    rec['content_top'] = float(Nt / (poly_t.area / site_area)) if poly_t.area > 0 else float('inf')
    rec['content_bottom'] = float(Nb / (poly_b.area / site_area)) if poly_b.area > 0 else float('inf')
    rec['size_ratio'] = float(min(Nt, Nb) / max(Nt, Nb)) if max(Nt, Nb) else 0.0
    R_fp = float(np.sqrt(union.area / np.pi))
    R_content = float(np.sqrt(0.5 * (Nt + Nb) * site_area / np.pi))
    rec['R_footprint'], rec['R_content'] = R_fp, R_content
    expected = 2.0 * R_fp / np.sqrt(3.0)
    c2 = np.asarray(union.centroid.coords[0])
    rt = np.linalg.norm(Qt - c2, axis=1)
    rb = np.linalg.norm(Qb - c2, axis=1)
    inner_t, inner_b = rt < 0.5 * R_fp, rb < 0.5 * R_fp
    if inner_t.any() and inner_b.any():
        axis_sep = float(ht[inner_t].mean() - hb[inner_b].mean())
    else:
        axis_sep = float(ht.mean() - hb.mean())
    rec['axis_separation'] = axis_sep
    rec['expected_axis_separation'] = expected
    rec['apex_ratio'] = axis_sep / expected if expected > 0 else float('nan')
    # height profile, both caps together, by rho/R bins
    rho = np.r_[rt, rb] / R_fp if R_fp > 0 else np.r_[rt, rb]
    habs = np.abs(np.r_[ht, hb])
    bins = [0, 0.3, 0.5, 0.7, 0.85, 1.0, np.inf]
    prof = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (rho >= lo) & (rho < hi)
        prof.append(None if not s.any() else round(float(habs[s].mean()), 2))
    rec['height_profile_bins'] = bins[1:-1] + ['>1']
    rec['height_profile'] = prof
    inner = habs[rho < 0.5]
    outer = habs[(rho >= 0.5) & (rho <= 1.2)]
    rec['height_inner'] = float(inner.mean()) if len(inner) else None
    rec['height_outer'] = float(outer.mean()) if len(outer) else None

    if min(rec['side_fraction']) < 0.5:
        rec['reasons'].append('not_on_opposite_sides')
    if rec['iou'] < MIN_IOU:
        rec['reasons'].append('footprints_do_not_overlap')
    if max(rec['content_top'], rec['content_bottom']) > HALF_CONTENT_MAX:
        rec['reasons'].append('not_half_content')
    if rec['size_ratio'] < MIN_SIZE_RATIO:
        rec['reasons'].append('sizes_not_comparable')
    if not (APEX_RATIO_RANGE[0] <= rec['apex_ratio'] <= APEX_RATIO_RANGE[1]):
        rec['reasons'].append('axis_separation_not_cap_like')
    if rec['height_inner'] is not None and rec['height_outer'] is not None \
            and rec['height_inner'] <= rec['height_outer']:
        rec['reasons'].append('height_does_not_fall_to_rim')
    return not rec['reasons'], rec


def project_along_b(P, rec, b_unit):
    """Project points along b onto the accepted mid-plane (3D)."""
    n = np.asarray(rec['normal'], float)
    m = np.asarray(rec['mid_point'], float)
    bn = float(np.dot(b_unit, n))
    P = np.asarray(P, float)
    h = (P - m) @ n
    return P - np.outer(h / bn, b_unit)


def pair_caps(pieces, b_unit, site_area, cp=None):
    """Resolve same-b pieces into composite loops.

    pieces : list of dicts {sites (m,3), n (defects), key}
    Returns (groups, rejected): groups = [dict(top=[keys], bottom=[keys], test=rec)],
    rejected = {key: rec} for pieces tested but left separate.
    """
    pieces = [p for p in pieces if len(p['sites']) >= 3]
    groups, rejected = [], {}
    if len(pieces) < 2:
        return groups, rejected
    alive = list(range(len(pieces)))

    def sides_of(idx):
        W = np.array([pieces[i]['n'] for i in idx], float)
        C = np.array([pieces[i]['sites'].mean(axis=0) for i in idx])
        allP = np.vstack([pieces[i]['sites'] for i in idx])
        n = _pca_normal(allP)
        # the caps are offset from each other along the normal of the pair;
        # the pieces' own normals are a better estimate than the union's
        normals = []
        for i in idx:
            v = _pca_normal(pieces[i]['sites'])
            if v is not None:
                normals.append(v * pieces[i]['n'])
        if normals:
            ref = normals[0] / np.linalg.norm(normals[0])
            n = np.sum([v if np.dot(v, ref) >= 0 else -v for v in normals], axis=0)
            n /= np.linalg.norm(n)
        m0 = (W[:, None] * C).sum(axis=0) / W.sum()
        s = (C - m0) @ n
        top = [i for i, x in zip(idx, s) if x > 0]
        bot = [i for i, x in zip(idx, s) if x <= 0]
        return top, bot

    def test(top, bot):
        sides = [(np.vstack([pieces[i]['sites'] for i in top]), sum(pieces[i]['n'] for i in top)),
                 (np.vstack([pieces[i]['sites'] for i in bot]), sum(pieces[i]['n'] for i in bot))]
        return cap_test(sides, b_unit, site_area, cp)

    # 1) all same-b pieces as one pair of groups
    top, bot = sides_of(alive)
    if top and bot:
        ok, rec = test(top, bot)
        rec['pieces_top'] = [pieces[i]['key'] for i in top]
        rec['pieces_bottom'] = [pieces[i]['key'] for i in bot]
        if ok:
            groups.append(dict(top=rec['pieces_top'], bottom=rec['pieces_bottom'], test=rec))
            return groups, rejected
        for i in alive:
            rejected[pieces[i]['key']] = rec
    # 2) otherwise pairwise, largest combined content first
    pairs = sorted(((pieces[i]['n'] + pieces[j]['n'], i, j) for a, i in enumerate(alive)
                    for j in alive[a + 1:]), reverse=True)
    used = set()
    for _, i, j in pairs:
        if i in used or j in used:
            continue
        t, b = sides_of([i, j])
        if not t or not b:
            continue
        ok, rec = test(t, b)
        rec['pieces_top'] = [pieces[k]['key'] for k in t]
        rec['pieces_bottom'] = [pieces[k]['key'] for k in b]
        if ok:
            groups.append(dict(top=rec['pieces_top'], bottom=rec['pieces_bottom'], test=rec))
            used.update((i, j))
            for k in (i, j):
                rejected.pop(pieces[k]['key'], None)
        else:
            for k in (i, j):
                if pieces[k]['key'] not in rejected or len(alive) == 2:
                    rejected[pieces[k]['key']] = rec
    return groups, rejected


# ---------------------------------------------------------------------------
# Burgers direction from the displaced atom-site pair field
# ---------------------------------------------------------------------------
PAIR_MIN_N = 100            # pairs needed before the pair field may decide
PAIR_MAX_POLAR_DEG = 75.0   # in-plane registry pairs (polar > 75 deg) excluded


def pair_resultant(D, table, min_n=PAIR_MIN_N):
    """Sign-aligned, |d|-weighted resultant of pair displacements.

    The b*Omega/4pi term of the displacement is parallel to b everywhere, so the
    threshold pairs (the diffuse field around the core) give b where the
    quantised dumbbell axes do not. Displacements with polar angle > 75 deg
    (in-plane registry shifts) are excluded; signs are aligned to the running
    resultant (start +c). Decisive with >= PAIR_MIN_N pairs, nearest parent
    <= DECISIVE_ANGLE_DEG and margin >= DECISIVE_MARGIN_DEG.
    """
    D = np.asarray(D, float).reshape(-1, 3)
    if len(D):
        L = np.linalg.norm(D, axis=1)
        D = D[(L > 0) & (np.abs(D[:, 2]) >= np.cos(np.radians(PAIR_MAX_POLAR_DEG)) * np.maximum(L, 1e-12))]
    rec = dict(n_pairs=int(len(D)))
    if len(D) == 0:
        rec['decisive'] = False
        return rec
    r = np.array([0.0, 0.0, 1.0])
    for _ in range(20):
        S = np.where((D @ r)[:, None] < 0, -D, D)
        r_new = S.sum(axis=0)
        r_new /= np.linalg.norm(r_new)
        if np.allclose(r_new, r):
            break
        r = r_new
    r = r_new
    ang = sorted((float(np.degrees(np.arccos(np.clip(abs(r @ table.unit(p)), 0, 1)))), p) for p in table.parents)
    var = sorted((float(np.degrees(np.arccos(np.clip(abs(r @ table.unit(v)), 0, 1)))), v) for v in table.variants)
    rec.update(resultant=np.round(r, 4).tolist(), nearest_parent=ang[0][1], angle_deg=ang[0][0],
               nearest_parent_angles=[(p, round(a, 2)) for a, p in ang[:3]],
               margin_deg=ang[1][0] - ang[0][0], nearest_variant=var[0][1], variant_angle_deg=var[0][0])
    rec['decisive'] = bool(len(D) >= min_n and ang[0][0] <= DECISIVE_ANGLE_DEG
                           and rec['margin_deg'] >= DECISIVE_MARGIN_DEG)
    return rec


# ---------------------------------------------------------------------------
# Bond-class dumbbell estimate (E3) and the label decision built on it
# ---------------------------------------------------------------------------
# Display string of a c-type object whose in-plane content is not a lattice
# translation (relaxed c / c+a composites). One constant; wording is the owner's.
TRANSFORMED_LABEL = 'c-type, transformed'
UNDETERMINED_LABEL = 'undetermined'
# In-plane levels of a pair of half-steps: 0 (c), a/sqrt3 (c + Shockley-like p),
# a (c+a). Standard labels only outside the midpoints between those levels.
T_C_MAX = 0.5 / np.sqrt(3.0)                 # 0.289: |t|/a below -> c
T_CA_MIN = 0.5 * (1.0 + 1.0 / np.sqrt(3.0))  # 0.789: |t|/a above -> c+a_k
MIN_NONBASAL = 10                            # non-basal member primitives for any reading
MEMBER_MAJORITY = 2.0 / 3.0                  # share of members reading one parent itself for the members to decide


def lattice_a(table):
    """In-plane lattice parameter a from the table (|xy| of a c+a translation)."""
    return float(np.linalg.norm(next(v for k, v in sorted(table.parents.items()) if k != '<c>')[:2]))


def _bond_class(name):
    """Bond class of a half-step reading (0: azimuth 30/150/270, 1: 90/210/330), else None."""
    if not name or not name.startswith('<20-23>_'):
        return None
    return (int(name.rsplit('_', 1)[1]) - 1) % 2


def bond_class_estimate(names, table, a):
    """E3: b = <w>_class0 + <w>_class1 over non-basal member readings.

    Each relaxed non-basal dumbbell is half a row step w: a half-step reads
    w = h_k (its own vector), a straight c or c+a reads w = T/2. Along a row the
    two A-B bond classes alternate, and a half-step's class is fixed by its
    variant parity, so the row translation is <w>_0 + <w>_1 whatever the class
    counts; straight readings count in both classes. b_z = c by construction,
    so t = b_xy is the in-plane content. sigma from the per-class standard
    errors (no bootstrap). Returns None with fewer than 3 readings.
    """
    W = [[], []]
    shares = {}
    for nm in names:
        if not nm or not (nm in table.variants or nm in table.parents):
            continue
        shares[nm] = shares.get(nm, 0) + 1
        k = _bond_class(nm)
        if k is not None:
            W[k].append(np.asarray(table.variants[nm], float))
        elif nm in table.parents:
            w = 0.5 * np.asarray(table.parents[nm], float)
            w = w if w[2] >= 0 else -w
            W[0].append(w)
            W[1].append(w)
    n0, n1 = len(W[0]), len(W[1])
    if sum(shares.values()) < 3:
        return None
    if n0 and n1:
        A0, A1 = np.asarray(W[0]), np.asarray(W[1])
        b = A0.mean(axis=0) + A1.mean(axis=0)
        cov = np.cov(A0.T, ddof=1) / n0 if n0 > 1 else np.zeros((3, 3))
        cov = cov + (np.cov(A1.T, ddof=1) / n1 if n1 > 1 else np.zeros((3, 3)))
    else:
        A = np.asarray(W[0] or W[1])
        b = 2.0 * A.mean(axis=0)
        cov = 4.0 * np.cov(A.T, ddof=1) / len(A) if len(A) > 1 else np.zeros((3, 3))
    t = b[:2]
    tn = float(np.linalg.norm(t))
    th = float(np.degrees(np.arctan2(tn, abs(b[2]))))
    tu = t / tn if tn > 0 else np.array([1.0, 0.0])
    sig_t = float(np.sqrt(max(tu @ cov[:2, :2] @ tu, 0.0)))
    sig_th = float(np.degrees(sig_t * abs(b[2]) / (b[2] ** 2 + tn ** 2)))
    phi = float(np.degrees(np.arctan2(t[1], t[0])) % 360.0)
    bu = b / np.linalg.norm(b)
    ang = sorted((float(np.degrees(np.arccos(np.clip(abs(bu @ table.unit(p)), 0, 1)))), p) for p in table.parents)
    c0 = sum(v for k, v in shares.items() if _bond_class(k) == 0)
    c1 = sum(v for k, v in shares.items() if _bond_class(k) == 1)
    n_h = c0 + c1
    tot = sum(shares.values())
    return dict(b=np.round(b, 4).tolist(), theta_deg=th, sigma_theta_deg=sig_th,
                t_over_a=tn / a, sigma_t_over_a=sig_t / a, azimuth_deg=phi,
                azimuth_from_a_deg=float(min(phi % 60.0, 60.0 - phi % 60.0)),
                nearest_parent=ang[0][1], nearest_parent_angles=[(p, round(x, 2)) for x, p in ang[:3]],
                n=int(tot), n_direct=int(shares.get(ang[0][1], 0)),
                n_half_steps=int(max(n_h, 0)), class_counts=[int(c0), int(c1)],
                class_imbalance=float(abs(c0 - c1) / max(c0 + c1, 1)),
                variant_shares={k: round(v / tot, 3) for k, v in sorted(shares.items())})


def layer_purity(names, sites, c):
    """Share of half-step members that carry their basal layer's dominant variant.

    Layers are basal sheets of height c/2. 1.0 = every layer is one variant
    (the staircase of single-variant sheets of a relaxed object, or a clean cap).
    """
    by = {}
    for nm, s in zip(names, sites):
        if _bond_class(nm) is None:
            continue
        by.setdefault(int(np.rint(s[2] / (0.5 * c))), []).append(nm)
    tot = sum(len(v) for v in by.values())
    if not tot:
        return None
    dom = sum(max(v.count(x) for x in set(v)) for v in by.values())
    return dict(purity=float(dom / tot), n_layers=len(by))


def burgers_reading(pairs, e3, n_nonbasal, n_members, table, triad=None):
    """Label decision of a non-basal object from E1 (pair field), E3 (bond classes) and the member resultant.

    standard     : E1 and E3 name the same nearest parent AND E3's in-plane
                   content is on the standard side of the level midpoints
                   (|t|/a < T_C_MAX -> c; > T_CA_MIN -> c+a_k), with at least
                   MIN_NONBASAL non-basal members; or the members decide (below);
    transformed  : otherwise, with at least MIN_NONBASAL non-basal members;
                   Burgers family c (normal content), with t recorded;
    undetermined : fewer than MIN_NONBASAL non-basal members (and the members
                   do not decide) or fewer than half of the members non-basal.

    The members decide (``members_decide``) when at least MEMBER_MAJORITY of them
    read one parent itself (straight c or c+a_k rows, not half-steps), their
    resultant (``triad``, resultant_margin) is decisive for that parent, and E3
    names it on the standard side. This is the bundle of lines along one
    direction with a few exceptions: the per-parent path already labels the
    bundle whose members all read one parent, whatever its size, so the
    exceptions alone must not make it unreadable. A pair field that is not
    decisive (fewer than PAIR_MIN_N pairs, or no clear direction) then neither
    confirms nor contradicts; a decisive one that names another parent still
    overrides the members.
    Returns dict(kind, label (parent used for orientation/projection), why, e1, e3).
    """
    e1 = pairs.get('nearest_parent') if pairs and pairs.get('n_pairs') else None
    tri = triad if triad and triad.get('rule') == 'nearest_parent' else None
    rec = dict(n_nonbasal=int(n_nonbasal), n_members=int(n_members), e1_parent=e1,
               e1_angles=(pairs or {}).get('nearest_parent_angles'), e1_n_pairs=(pairs or {}).get('n_pairs'),
               e1_decisive=bool((pairs or {}).get('decisive')), e3=e3,
               triad_parent=tri.get('label') if tri else None, triad_decisive=bool(tri and tri.get('decisive')),
               members_decide=False)
    if n_nonbasal < 0.5 * max(n_members, 1) or e3 is None:
        return dict(rec, kind='undetermined', label=None,
                    why=f'{n_nonbasal} non-basal of {n_members} members (need >= {MIN_NONBASAL} and half)')
    p3, t = e3['nearest_parent'], e3['t_over_a']
    side = (p3 == '<c>' and t < T_C_MAX) or (p3 != '<c>' and t > T_CA_MIN)
    n3, n_direct = int(e3.get('n') or 0), int(e3.get('n_direct') or 0)
    members = bool(rec['triad_decisive'] and rec['triad_parent'] == p3 and side and n3
                   and n_direct >= MEMBER_MAJORITY * n3 - 1e-9)
    rec['members_decide'] = members
    few = n_nonbasal < MIN_NONBASAL
    if not few and e1 == p3 and side:
        return dict(rec, kind='standard', label=p3, basis='pair_field+bond_classes',
                    why='E1 and E3 agree; E3 |t|/a on the standard side')
    if members and not (rec['e1_decisive'] and e1 != p3):
        return dict(rec, kind='standard', label=p3, basis='member_readings',
                    why=f'{n_direct} of {n3} members read {p3} itself, resultant decisive, E3 agrees; '
                        + ('pair field agrees' if e1 == p3 else 'pair field not decisive'))
    if few:
        return dict(rec, kind='undetermined', label=None,
                    why=f'{n_nonbasal} non-basal of {n_members} members (need >= {MIN_NONBASAL} and half); '
                        f'{n_direct} of {n3} read {p3} itself (need {MEMBER_MAJORITY:.2f} for the members to decide)')
    why = []
    if e1 != p3:
        why.append(f'E1 nearest {e1}, E3 nearest {p3}')
    if not side:
        why.append(f'E3 |t|/a = {t:.3f} between {T_C_MAX:.3f} and {T_CA_MIN:.3f}' if T_C_MAX <= t <= T_CA_MIN
                   else f'E3 |t|/a = {t:.3f} not on the side of {p3}')
    return dict(rec, kind='transformed', label='<c>', why='; '.join(why))


# Wording for a contour that keeps no Burgers family: what its estimators point to. A statement about the
# evidence only; burgers_type, the counted family and every length stay as they are.
ANNOTATION_FAMILY = {'<c>': 'c'}
HALF_STEP_FAMILY = 'c/2+p'


def _half_step_majority(e3):
    """(variant, count) of the one half-step variant that at least MEMBER_MAJORITY of the members read, else None."""
    n = int(e3.get('n') or 0)
    best = max(((v, k) for k, v in (e3.get('variant_shares') or {}).items() if _bond_class(k) is not None), default=None)
    if not n or best is None or best[0] < MEMBER_MAJORITY - 1e-3:   # shares are stored rounded to 3 places
        return None
    return best[1], int(round(best[0] * n))


def reading_annotation(loop):
    """What the estimators of an undetermined contour or a composite point to, or None.

    Undetermined contours (below MIN_NONBASAL members, members do not decide):
      tentative_half_step : at least MEMBER_MAJORITY of the members read one
          half-step variant, 1/6<20-23> (c/2+p). Below the share and angle of
          a pure variant, so no partial is assigned.
      tentative_c / tentative_ca : the member resultant is decisive for the
          parent that E3 names on the standard side; the members are
          half-steps of both bond classes, so the family rests on their sum.
    Composites (transformed; E1 = pair field, E3 = bond classes of the members):
      c_dominated_composite / ca_dominated_composite : E1 and E3 name the same
          parent; the in-plane content lies between the levels of c and c+a.
      c_ca_composite : one estimator names c, the other a c+a.
      two_ca_composite : the two estimators name different c+a directions.
    """
    rd = loop.get('burgers_reading') or {}
    e3 = rd.get('e3') or {}
    p3 = e3.get('nearest_parent')
    kind = rd.get('kind') or loop.get('burgers_type')
    if kind not in ('undetermined', 'transformed'):
        return None
    if not p3:
        n = rd.get('n_nonbasal')
        reason = ('This record has no saved non-basal bond-class estimate.'
                  if n is None else f'{n} non-basal members. No bond-class estimate is available.')
        return dict(status='insufficient_direction_samples', reason=reason)
    fam = ANNOTATION_FAMILY.get(p3, 'c+a')
    t = float(e3.get('t_over_a') or 0.0)
    side = (p3 == '<c>' and t < T_C_MAX) or (p3 != '<c>' and t > T_CA_MIN)
    e1 = rd.get('e1_parent')
    base = dict(nearest_parent=p3, family=fam, nonbasal_members=int(rd.get('n_nonbasal') or 0),
                members=int(rd.get('n_members') or 0), direct_members=int(e3.get('n_direct') or 0),
                half_step_members=int(e3.get('n_half_steps') or 0), pair_count=int(rd.get('e1_n_pairs') or 0),
                pair_field_decisive=bool(rd.get('e1_decisive')), in_plane_over_a=round(t, 3),
                standard_minimum=MIN_NONBASAL)
    n, d, h = base['nonbasal_members'], base['direct_members'], base['half_step_members']
    if kind == 'undetermined':
        major = _half_step_majority(e3)
        if major:
            return dict(base, status='tentative_half_step', family=HALF_STEP_FAMILY, read_as=major[0],
                        reason=f'{major[1]} of {n} members read one half-step, 1/6<20-23> ({HALF_STEP_FAMILY}), a partial '
                               f'vector. Not assigned: a partial is assigned when at least 85 % of the members read '
                               f'it and their resultant lies within 5 degrees of it.')
        if not (rd.get('triad_decisive') and rd.get('triad_parent') == p3 and side):
            counts = (loop.get('parent_resultant') or {}).get('variant_counts') or {}
            shares = e3.get('variant_shares') or {}
            if counts:
                distribution = ', '.join(f'{k} ×{v}' for k, v in sorted(counts.items()))
            else:
                distribution = ', '.join(f'{k} {v:.0%}' for k, v in sorted(shares.items()))
            angles = e3.get('nearest_parent_angles') or []
            offsets = ', '.join(f'{angle:g}° from {parent}' for parent, angle in angles[:2])
            parts = [f'{n} non-basal members.']
            if distribution:
                parts.append(f'Member directions: {distribution}.')
            parts.append(f'Bond-class mean: {offsets or p3}, in-plane magnitude {t:.2f} a.')
            if e1:
                qualifier = 'decisive' if rd.get('e1_decisive') else 'below the direction-confidence threshold'
                parts.append(f'Pair field: {e1} ({base["pair_count"]} pairs, {qualifier}).')
            else:
                parts.append('No paired direction is available.')
            return dict(base, status='member_direction_distribution', pair_parent=e1,
                        reason=' '.join(parts))
        return dict(base, status='tentative_c' if fam == 'c' else 'tentative_ca',
                    reason=f'The line axes and the bond classes of the {n} non-basal members both point to {fam}. '
                           f'Not assigned: {d} of {n} read {fam} itself and {h} are half-steps; a family is '
                           f'assigned from {MIN_NONBASAL} members, or when two-thirds read it directly.')
    if not e1:
        return dict(base, status='member_field_only',
                    reason=f'Bond classes of {n} members give a mean nearest {p3}, with in-plane magnitude '
                           f'{t:.2f} a. No paired direction is available for this composite.')
    pairs = f"pair field ({base['pair_count']} pairs)"
    if e1 == p3:
        if side:
            return None
        return dict(base, status='c_dominated_composite' if fam == 'c' else 'ca_dominated_composite',
                    reason=f'The {pairs} and the bond classes of the {n} members both point to {fam}; the in-plane '
                           f'content is {t:.2f} a, between the levels of c (0) and c+a (1), so the rim has no single '
                           f'assigned vector.')
    f1 = ANNOTATION_FAMILY.get(e1, 'c+a')
    if f1 != fam:
        return dict(base, status='c_ca_composite', family='c and c+a', pair_parent=e1,
                    reason=f'The {pairs} points to {f1}; the bond classes of the {n} members point to {fam} '
                           f'(in-plane content {t:.2f} a). The two do not agree, so the rim has no single assigned vector.')
    return dict(base, status='two_ca_composite', family='c+a', pair_parent=e1,
                reason=f'The {pairs} and the bond classes of the {n} members point to two different c+a directions '
                       f'(in-plane content {t:.2f} a), so the rim has no single assigned vector.')


def annotate_readings(cascade):
    """Write ``burgers_annotation`` on every contour that has one to say; remove a stale one. Idempotent.

    Left alone: a contour already marked as a partial outside the mode, a child of a composite, and a
    half-step composite (its domains are named one by one, which says more than a reading of the whole).
    """
    for group in (cascade.get('loops') or {}).values():
        for loop in group:
            if (loop.get('burgers_annotation') or {}).get('status') == 'partial_outside_mode':
                continue
            named = loop.get('composite_child') or 'half-step' in str(loop.get('burgers_name') or '')
            ann = None if named else reading_annotation(loop)
            if ann and loop.get('burgers_type') in (UNDETERMINED_LABEL, TRANSFORMED_LABEL):
                loop['burgers_annotation'] = ann
            else:
                loop.pop('burgers_annotation', None)


def resultant_group_coherence(members, components, min_size):
    """Does a 'resultant' family group contain a loop of rows of one translation?

    components : one-parent components of the whole cluster (strict and
                 shared-parent edges, ParentTable.parent_components): rows of
                 one translation joined as neighbours, the relation every
                 SAVI loop rests on.
    A 'resultant' group has no cap geometry behind it, so it is accepted only
    when it contains such a component of at least ``min_size`` members (the
    loop minimum the per-parent path already uses): a nucleus that is a loop
    by itself, to which the rest of the group is joined. A site-contiguous
    scatter of unrelated readings (no two rows of one translation side by
    side) has none and returns to the per-parent resolution.
    """
    mem = set(int(i) for i in members)
    best = max((len(mem & set(int(i) for i in pc['members'])) for pc in components), default=0)
    ok = bool(best >= min_size)
    return ok, dict(largest_one_parent_component=int(best), n_members=len(mem), coherent=ok)


def apply_reading(rd, lab, src, conf):
    """Orientation parent, source and confidence after the label decision.

    standard: the parent E1 and E3 agree on; transformed: c (normal content);
    undetermined: the estimator / geometry b is kept for the contour only.
    """
    if rd is None:
        return lab, src, conf
    if rd['kind'] == 'standard':
        if rd.get('basis') == 'member_readings':
            return rd['label'], 'dumbbell_axes+bond_classes', 'medium' if rd['n_nonbasal'] >= MIN_NONBASAL else 'low'
        # A nearest parent exists even for a single pair. Reserve high
        # confidence for the pair field's own count and angular-margin test.
        confidence = 'high' if rd.get('e1_decisive') else 'medium'
        return rd['label'], 'pair_field+bond_classes', confidence
    if rd['kind'] == 'transformed':
        return '<c>', 'bond_classes', 'transformed'
    return lab, src, 'undetermined'


def burgers_choice(triad, pairs, geometry_b=None):
    """Combine the estimators: pair field first, dumbbell axes as fallback.

    Returns (label, source, confidence, note). A pure dumbbell variant stays a
    1/6<20-23> partial only when the pair field does not contradict it (not
    decisive, or nearer that variant than to any parent).
    """
    note = None
    if triad is not None and triad.get('rule') == 'pure_variant':
        v = triad['label']
        if not pairs.get('decisive') or pairs.get('variant_angle_deg', 99) < pairs.get('angle_deg', 0):
            return v, 'pure_variant', 'high' if pairs.get('decisive') else 'medium', note
        note = 'pure dumbbell variant contradicted by the pair field'
    if pairs.get('decisive'):
        lab = pairs['nearest_parent']
        if triad is not None and triad.get('decisive') and triad['label'] != lab and triad.get('rule') == 'nearest_parent':
            note = (f"pair field {lab} ({pairs['angle_deg']:.1f} deg) and dumbbell axes {triad['label']} "
                    f"({triad['angle_deg']:.1f} deg) disagree beyond the decision margin")
        return lab, 'pair_field', 'high', note
    if triad is not None and triad.get('decisive') and triad.get('rule') == 'nearest_parent':
        return triad['label'], 'dumbbell_axes', 'medium', note
    if geometry_b is not None:
        return geometry_b, 'cap_geometry', 'low', note
    return None, None, None, note


# ---------------------------------------------------------------------------
# Family groups: all non-basal table primitives that are site-contiguous form
# one candidate; its Burgers direction comes from the resultant and from the
# cap geometry (two caps, or one lens split by side of its mid-plane).
# ---------------------------------------------------------------------------
DECISIVE_ANGLE_DEG = 12.0   # resultant within this of its nearest parent ...
DECISIVE_MARGIN_DEG = 8.0   # ... and this much nearer than the runner-up
# (c and c+a are 32 deg apart, so the c / c+a boundary is at 16 deg; the
#  criterion asks for 4 deg of clearance on each side of it)


def resultant_margin(table, names):
    """Resultant record plus angle to nearest parent, runner-up and margin."""
    res = table.resultant(names)
    if res is None:
        return None
    R = np.asarray(res['resultant'], float)
    ang = sorted((float(np.degrees(np.arccos(np.clip(abs(R @ table.unit(p)), 0, 1)))), p)
                 for p in table.parents)
    res = dict(res, nearest_parent_angles=[(p, round(a, 2)) for a, p in ang[:3]],
               margin_deg=ang[1][0] - ang[0][0])
    res['decisive'] = bool(res['rule'] == 'pure_variant' or
                           (ang[0][0] <= DECISIVE_ANGLE_DEG and res['margin_deg'] >= DECISIVE_MARGIN_DEG))
    return res


def _two_means_split(h):
    """Split heights into two groups minimising within-group variance."""
    o = np.argsort(h)
    hs = h[o]
    best, cut = None, None
    for k in range(2, len(hs) - 1):
        v = hs[:k].var() * k + hs[k:].var() * (len(hs) - k)
        if best is None or v < best:
            best, cut = v, k
    side = np.zeros(len(h), bool)
    if cut is not None:
        side[o[cut:]] = True
    return side


def best_b(sides, table, site_area, cp, prefer=None):
    """Cap test for every parent b; the preferred b if it passes, else max IoU.

    ``prefer`` is the resultant's nearest parent when the resultant is
    decisive (the geometry then only confirms it); with an undecided resultant
    the parent whose projection makes the two sides coincide best decides.
    """
    passing, tried = [], {}
    for b in sorted(table.parents):
        ok, rec = cap_test(sides, table.unit(b), site_area, cp)
        tried[b] = dict(ok=ok, iou=rec.get('iou'), reasons=rec['reasons'])
        if ok:
            passing.append((rec['iou'], b, rec))
    if not passing:
        return None, tried
    if prefer is not None and any(b == prefer for _, b, _ in passing):
        iou, b, rec = next(x for x in passing if x[1] == prefer)
        how = 'resultant_parent_confirmed'
    else:
        iou, b, rec = max(passing, key=lambda x: x[0])
        how = 'max_iou'
    rec = dict(rec, b=b, b_choice=how, candidates=tried)
    return rec, tried


def lens_sides(P):
    """Candidate splits of one contiguous group into two sides (normal, side mask)."""
    P = np.asarray(P, float)
    if len(P) < 8:
        return []
    w, v = np.linalg.eigh(np.cov((P - P.mean(axis=0)).T))
    normals = [v[:, k] for k in range(3)] + [np.array([0.0, 0.0, 1.0])]
    out = []
    for n in normals:
        side = _two_means_split((P - P.mean(axis=0)) @ n)
        if side.sum() >= 4 and (~side).sum() >= 4:
            out.append((n, side))
    return out


def _pairs_near(group_sites, pool, radius):
    """Pairs whose site lies within ``radius`` of a member site (indices)."""
    from scipy.spatial import cKDTree
    if pool is None or len(pool[0]) == 0 or len(group_sites) == 0:
        return np.zeros(0, int)
    d, _ = cKDTree(group_sites).query(pool[0], k=1, distance_upper_bound=radius)
    return np.nonzero(np.isfinite(d))[0]


def _pairs_between(sides, rec, pool):
    """Pairs between the two caps: height between the cap mean heights and
    position (projected along the normal) inside the union of the caps' hulls."""
    if pool is None or len(pool[0]) == 0 or 'normal' not in rec:
        return np.zeros(0, int)
    from shapely.geometry import Point as SPoint
    n = np.asarray(rec['normal'], float)
    m = np.asarray(rec['mid_point'], float)
    e1, e2 = _basis(n)
    (Pt, _), (Pb, _) = sides
    ht, hb = (np.asarray(Pt) - m) @ n, (np.asarray(Pb) - m) @ n
    lo, hi = sorted((hb.mean(), ht.mean()))
    hull = MultiPoint([tuple(x) for x in np.c_[(np.vstack([Pt, Pb]) - m) @ e1, (np.vstack([Pt, Pb]) - m) @ e2]]).convex_hull
    S = np.asarray(pool[0]) - m
    h = S @ n
    sel = np.nonzero((h >= lo) & (h <= hi))[0]
    return np.array([k for k in sel if hull.contains(SPoint(S[k] @ e1, S[k] @ e2))], int)


def _estimate(table, names, pair_idx, pool):
    triad = resultant_margin(table, names)
    D = np.asarray(pool[1])[pair_idx] if pool is not None and len(pair_idx) else np.zeros((0, 3))
    return triad, pair_resultant(D, table)


def decide_family_groups(groups, table, site_area, cp=None, pool=None, attach_radius=0.0):
    """Decide each family group's route and Burgers direction.

    groups : list of dict(key, sites (m,3), names [per member], n)
    pool   : (pair sites (k,3), pair displacements (k,3)) of the cluster
    Membership of pairs: a pair belongs to a group when its site is within
    ``attach_radius`` (the contiguity distance) of a member site; for a cap
    pair or lens, also every pair between the two caps (height between the cap
    means, inside the union of their hulls projected along the normal).
    Routes: 'pair' (two groups = two caps), 'lens' (one group = both caps),
    'resultant' (no cap geometry but a decisive estimator). Burgers direction:
    burgers_choice(dumbbell resultant, pair resultant, geometry b).
    Groups not listed fall back to the per-parent resolution.
    """
    out, used = [], set()
    a_lat = lattice_a(table)
    big = [g for g in groups if len(g['sites']) >= 3]
    direct = [_pairs_near(g['sites'], pool, attach_radius) for g in big]

    def decide(sides, names, pidx, route, keys):
        triad, pr = _estimate(table, names, pidx, pool)
        prefer = pr['nearest_parent'] if pr.get('decisive') else (
            triad['label'] if triad and triad['decisive'] and triad['rule'] == 'nearest_parent' else None)
        rec, _ = best_b(sides, table, site_area, cp, prefer)
        if rec is None:
            return None
        extra = _pairs_between(sides, rec, pool)
        pidx = np.union1d(pidx, extra).astype(int)
        triad, pr = _estimate(table, names, pidx, pool)
        lab, src, conf, note = burgers_choice(triad, pr, rec['b'])
        if lab is None or lab in table.variants:
            lab, src = rec['b'], 'cap_geometry'
        rd = burgers_reading(pr, bond_class_estimate(names, table, a_lat), len(names), len(names), table, triad)
        lab, src, conf = apply_reading(rd, lab, src, conf)
        # The label comes from the motifs (E1, E3); the contour from the cap
        # geometry: members are projected along the parent that superposes the
        # two caps (rec['b']), whatever the label.
        rd['projection_b'] = rec['b']
        return dict(keys=keys, route=route, b=lab, projection_b=rec['b'], burgers_source=src, confidence=conf,
                    note=note, geometry_b=rec['b'], test=rec, resultant=triad, pair_field=pr, reading=rd)

    pairs = sorted(((len(gi['names']) + len(gj['names']), i, j)
                    for i, gi in enumerate(big) for j, gj in enumerate(big) if i < j), reverse=True)
    for _, i, j in pairs:
        if i in used or j in used:
            continue
        gi, gj = big[i], big[j]
        d = decide([(gi['sites'], gi['n']), (gj['sites'], gj['n'])], gi['names'] + gj['names'],
                   np.union1d(direct[i], direct[j]), 'pair', [gi['key'], gj['key']])
        if d is not None:
            out.append(d)
            used.update((i, j))
    for i, g in enumerate(big):
        if i in used:
            continue
        best = None
        for n, side in lens_sides(g['sites']):
            P = g['sites']
            d = decide([(P[side], int(side.sum())), (P[~side], int((~side).sum()))], g['names'],
                       direct[i], 'lens', [g['key']])
            if d is None:
                continue
            # the split that best separates two sides (Fisher ratio of the
            # heights along the split normal), not the one with the best IoU:
            # IoU is invariant to the choice of plane for a fixed b
            h = (P - P.mean(axis=0)) @ n
            fisher = abs(h[side].mean() - h[~side].mean()) / np.sqrt(0.5 * (h[side].var() + h[~side].var()) + 1e-12)
            key = fisher
            if best is None or key > best[0]:
                d['test']['split_normal'] = np.round(n, 4).tolist()
                d['test']['split_fisher'] = float(fisher)
                best = (key, d)
        if best is not None:
            out.append(best[1])
            used.add(i)
            continue
        triad, pr = _estimate(table, g['names'], direct[i], pool)
        lab, src, conf, note = burgers_choice(triad, pr)
        if lab is not None:
            rd = None
            if src != 'pure_variant':
                rd = burgers_reading(pr, bond_class_estimate(g['names'], table, a_lat), len(g['names']),
                                     len(g['names']), table, triad)
                lab, src, conf = apply_reading(rd, lab, src, conf)
            out.append(dict(keys=[g['key']], route='resultant', b=lab, burgers_source=src, confidence=conf,
                            note=note, geometry_b=None, test=None, resultant=triad, pair_field=pr, reading=rd))
            used.add(i)
    return out


# ---------------------------------------------------------------------------
# Composite objects: relaxed non-basal HCP loops with no single Burgers vector
# ---------------------------------------------------------------------------
# A relaxed c / c+a object whose reading is 'transformed' is reported as ONE
# composite (owner decision, 13 Nov 2026): display label COMPOSITE_LABEL, name
# COMPOSITE_NAME, drawn on its basal footprint, its OUTER boundary cut into
# segments by the content class of the rim cells. No internal lines.
#
# Reading (diagnostics/khanda, KHANDA.md + PORT.md): every interstitial of the
# object sits on a zigzag row with two sites per translation T and carries T/2
# ('cell' rule). T of a half-step patch is h_k + h_partner, the partner being
# an opposite bond-class patch that overlaps it after projection along that
# sum (the cap picture); an unpaired half-step patch is a single variant
# (T = 2 h_k). Patches are carried along T to the object's mid-height and
# snapped rigidly onto one basal footprint lattice (cell sqrt3 a^2/2 = one site
# per basal layer). Per cell the content is the sum of the stacked T/2; a cell
# with an odd number of half-steps keeps one bond reading h_k. Basal <a>
# dumbbells and dumbbells whose axis is > COMPOSITE_SNAP_DEG from every
# reading are not in the basal content; they are counted.
# Content classes of a cell: 'half' (n_z = 1: 1/6<20-23>-type, also straight
# c/2 and (c+a)/2), 'c' (n_z = 2, no in-plane part), 'c+a' (n_z = 2, |t| = a);
# anything else, and every patch of one class smaller than COMPOSITE_MIN_CELLS
# cells, is 'unresolved' area: it stays in the footprint and in the content,
# nothing is discarded or repainted.
COMPOSITE_LABEL = '||#'
COMPOSITE_NAME = 'composite segment / loop'
TRANSFORMED_LABEL = COMPOSITE_LABEL          # one constant (replaces 'c-type, transformed')
COMPOSITE_MIN_CELLS = 6                      # jackknife plateau of domain persistence (KHANDA §3)
COMPOSITE_SNAP_DEG = 15.0                    # dumbbell axis -> reading tolerance
COMPOSITE_LINK = 1.1                         # in-plane patch linkage, units of a
COMPOSITE_PAIR_OVERLAP = 0.5                 # pairing: share of the smaller patch within 1.5 a
COMPOSITE_PAIR_RADIUS = 1.5                  # (units of a) after projection along the pair's sum
COMPOSITE_JACKKNIFE = 8                      # rebuilds with 10 % of the defects dropped (robustness)
COMPOSITE_DROP = 0.10
COMPOSITE_ROBUST = 0.7                       # rim robustness needed to name a 1/6<20-23> variant
# A rim stretch outside the assigned classes is cut where the content of its rim columns changes family
# (c/2+p, (c+a)/2, c+a, ...), so each unresolved segment carries one kind of column and can be read on its own.
# Lengths and the outline are not changed; one mixed unresolved segment becomes several.
COMPOSITE_SPLIT_UNRESOLVED = True
COMPOSITE_CHILD_MAX = 15                     # small loops inside the footprint become child segments
COMPOSITE_STATEMENT = ('Segment Burgers vectors are core readings of the rim cells (content class of the '
                       'stacked half-row steps); they are not a decomposition of the object\'s total '
                       'Burgers content. Measured on the minimised frames: 0.2-0.4 of the inserted volume '
                       'lies on non-basal orientations, which no basal segment set carries.')
_NB = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))          # azimuth 0, 60, ..., 300
_VX = ((1, 1), (-1, 2), (-2, 1), (-1, -1), (1, -2), (2, -1))        # hexagon vertices (thirds)


class _Hcp:
    """Reference vectors in the frame axes (x || a_0, z || [0001])."""

    def __init__(self, a, c):
        self.a, self.c = float(a), float(c)
        s3 = np.sqrt(3.0)
        az = lambda d: np.array([np.cos(np.radians(d)), np.sin(np.radians(d))])
        self.h = [np.r_[a / s3 * az(30 + 60 * k), c / 2] for k in range(6)]
        self.ca = [np.r_[a * az(60 * k), c] for k in range(6)]
        self.A = np.array([[a, 0.0], [a / 2, a * s3 / 2]])
        self.Ainv = np.linalg.inv(self.A)
        self.P = np.array([self.h[0][:2], self.h[2][:2]]) / 2          # key lattice p_0/2, p_2/2
        self.Pinv = np.linalg.inv(self.P)
        self.cell = s3 / 2 * a * a
        names, vecs = [], []
        for k in range(6):
            names += [f'h{k}', f'ca{k}']
            vecs += [self.h[k], self.ca[k] / 2]
        names.append('c')
        vecs.append(np.array([0.0, 0.0, c / 2]))
        self.names = names
        self.w = np.array(vecs)
        self.u = self.w / np.linalg.norm(self.w, axis=1)[:, None]

    def read(self, axis, max_deg=COMPOSITE_SNAP_DEG):
        u = np.asarray(axis, float)
        n = np.linalg.norm(u)
        if n == 0:
            return None
        u = u / n
        if u[2] < 0:
            u = -u
        if abs(u[2]) < np.sin(np.radians(15.0)):
            return 'a'
        cos = self.u @ u
        j = int(np.argmax(cos))
        return self.names[j] if np.degrees(np.arccos(min(1.0, cos[j]))) <= max_deg else None

    def step(self, name):
        return self.w[self.names.index(name)].copy()

    def key(self, b):
        return (int(np.rint(b[2] / (self.c / 2))),) + tuple(int(x) for x in np.rint(b[:2] @ self.Pinv))

    def vec(self, key):
        return np.r_[key[1] * self.P[0] + key[2] * self.P[1], key[0] * self.c / 2]


def _t2(key):
    """|t|^2 in (p/2)^2 = a^2/12: p -> 4, a -> 12."""
    return key[1] * key[1] + key[2] * key[2] - key[1] * key[2]


def miller_bravais(v, a, c):
    """[uvtw] string of a Cartesian vector (x || a_1 = 1/3[2-1-10]) with the smallest 1/d."""
    u = 2.0 / 3.0 * v[0] / a
    w2 = 2.0 / 3.0 * (-0.5 * v[0] + np.sqrt(3) / 2 * v[1]) / a
    q = np.array([u, w2, -(u + w2), v[2] / c])
    for d in (1, 2, 3, 6, 12):
        x = q * d
        if np.allclose(x, np.rint(x), atol=0.02):
            s = ''.join(str(int(i)) for i in np.rint(x))
            return f'1/{d}[{s}]' if d > 1 else f'[{s}]'
    return None


def cell_class(key):
    """Content class of a footprint cell key (n_z in c/2, in-plane in p/2)."""
    nz, tt = key[0], _t2(key)
    if nz == 1:
        return 'half'
    if nz == 2 and tt == 0:
        return 'c'
    if nz == 2 and tt == 12:
        return 'c+a'
    return 'unresolved'


def _member_groups(ends, members):
    """AnuVikar groups of a cluster in the order of its members (see interface.order_cluster_members), not of the file."""
    g = np.searchsorted(ends, members, side='right')
    g = g[np.sort(np.unique(g, return_index=True)[1])]
    return g[g < len(ends)]


def composite_defects(cascade, cid, seed_rows, a, c, slab=None):
    """AnuVikar groups of the object: interstitial groups and vacancies of cluster ``cid``
    linked (within 2 out-of-plane nn) to the seed rows (the loop's members).
    ``slab`` = dict(centre, normal, half, rows) for a loop of one sheet of a multi-sheet cluster: besides the
    seed rows, an interstitial group is used only when one of its atoms is among ``rows`` (the sheet's surviving
    interstitials) and a vacancy only within ``half`` of the sheet's plane. It keeps the object of one sheet
    from running on into the next sheet."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    coords = cascade['coords']
    ends = np.asarray(cascade['co_defects'], int)
    starts = np.r_[0, ends[:-1]]
    cl = np.asarray(cascade['clusters'][cid], int)
    gi = _member_groups(ends, cl)
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)[:3]
    mi = (lambda d: d - box * np.round(d / box)) if np.all(box > 0) else (lambda d: d)
    seed_rows = set(int(i) for i in seed_rows)
    G = []   # (site xyz, axis, n_interstitials, is_vacancy, seed)
    for g in gi:
        s0, s1 = int(starts[g]), int(ends[g])
        if coords[s0][3] != 0:
            continue
        n = s1 - s0
        site = np.asarray(coords[s0][:3], float)
        seed = any(r in seed_rows for r in range(s0, s1))
        if slab is not None and not seed:
            if n == 1:
                if abs(float(mi(site - np.asarray(slab['centre'], float)) @ np.asarray(slab['normal'], float))) > slab['half']:
                    continue
            elif not any(r in slab['rows'] for r in range(s0, s1)):
                continue
        if n == 1:
            G.append((site, np.zeros(3), -1, True, seed))
        elif n >= 3:
            at = np.array([coords[r][:3] for r in range(s0 + 1, s1)], float)
            rel = mi(at - at[0])
            if n == 3:
                ax = rel[1]
            else:
                w, v = np.linalg.eigh(np.cov((rel - rel.mean(0)).T))
                ax = v[:, -1] * np.ptp(rel @ v[:, -1])
            G.append((site, ax if ax[2] >= 0 else -ax, n - 2, False, seed))
    if not G or not any(x[4] for x in G):
        return None
    S = np.array([x[0] for x in G])
    nn1 = min(a, np.sqrt(a * a / 3 + c * c / 4))
    periodic = bool(np.all(box > 0))
    if periodic:
        W = np.mod(S, box)
        W[W >= box] = 0.0          # mod can round up to exactly box
        tree = cKDTree(W, boxsize=box)
    else:
        tree = cKDTree(S)
    pr = tree.query_pairs(2.0 * nn1 + 0.1, output_type='ndarray')
    adj = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(S), len(S)))
    _, lab = connected_components(adj, directed=False)
    if periodic:
        # unwrap along the links (an object may be longer than half the box)
        nbr = [[] for _ in range(len(S))]
        for i, j in pr:
            nbr[i].append(j)
            nbr[j].append(i)
        U = S.copy()
        done = np.zeros(len(S), bool)
        for start in sorted(set(range(len(S))), key=lambda i: (not G[i][4], i)):
            if done[start]:
                continue
            done[start] = True
            stack = [start]
            while stack:
                i = stack.pop()
                for j in nbr[i]:
                    if not done[j]:
                        U[j] = U[i] + mi(S[j] - S[i])
                        done[j] = True
                        stack.append(j)
        S = U
    keep = np.isin(lab, np.unique(lab[[x[4] for x in G]]))
    idx = np.nonzero(keep)[0]
    return dict(sites=S[idx], axes=np.array([G[i][1] for i in idx]), n_int=np.array([G[i][2] for i in idx]),
                vac=np.array([G[i][3] for i in idx]), box=box, mi=mi)


def jump_cells(obj, a, c, snap_deg=COMPOSITE_SNAP_DEG, link=COMPOSITE_LINK, overlap=COMPOSITE_PAIR_OVERLAP,
               drop=None, rng=None):
    """Footprint cells of an object (pair projection, 'cell' rule). Returns dict or None."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    L = _Hcp(a, c)
    S, AX, NI, VAC = obj['sites'], obj['axes'], obj['n_int'], obj['vac']
    anchor = S[np.nonzero(~VAC)[0][0], :2].copy() if (~VAC).any() else S[0, :2].copy()
    keep = np.ones(len(S), bool)
    if drop:
        keep = rng.random(len(S)) >= drop
    counts = dict(interstitials=0, vacancies=0, a_dumbbells=0, unreadable=0, in_content=0)
    D = []
    for i in np.nonzero(keep & ~VAC)[0]:
        counts['interstitials'] += int(NI[i])
        nm = L.read(AX[i], snap_deg)
        if nm is None:
            counts['unreadable'] += int(NI[i])
            continue
        if nm == 'a':
            counts['a_dumbbells'] += int(NI[i])
            continue
        w = L.step(nm)
        wm = np.linalg.norm(w) * AX[i] / np.linalg.norm(AX[i])
        D.append(dict(s=S[i], n=int(NI[i]), name=nm, wb=w, wmb=wm, vac=False,
                      lay=int(np.rint(S[i, 2] / (c / 2)))))
        counts['in_content'] += int(NI[i])
    vi = np.nonzero(keep & VAC)[0]
    counts['vacancies'] = int(len(vi))
    if len(vi) and D:
        SD = np.array([d['s'] for d in D])
        tr = cKDTree(SD[:, :2])
        for i in vi:
            lv = int(np.rint(S[i, 2] / (c / 2)))
            cand = [j for j in tr.query_ball_point(S[i, :2], 2.0 * a) if D[j]['lay'] == lv]
            j = min(cand, key=lambda j: np.linalg.norm(SD[j, :2] - S[i, :2])) if cand else None
            nm = D[j]['name'] if j is not None else 'c'
            D.append(dict(s=S[i], n=-1, name=nm, wb=L.step(nm), wmb=L.step(nm), vac=True, near=j, lay=lv))
        counts['in_content'] -= int(len(vi))
    if len(D) < 2:
        return None
    Sd = np.array([d['s'] for d in D])
    z0 = float(np.median(Sd[:, 2]))
    # patches: same layer, same reading (vacancies singletons), in-plane linkage
    groups = {}
    for i, d in enumerate(D):
        groups.setdefault((d['lay'], d['name'], i if d['vac'] else -1), []).append(i)
    P, patch_of = [], np.zeros(len(D), int)
    for (lay, nm, v), ii in sorted(groups.items()):
        ii = np.array(ii)
        if len(ii) == 1:
            comp = np.zeros(1, int)
        else:
            pr = cKDTree(Sd[ii, :2]).query_pairs(link * a + 1e-6, output_type='ndarray')
            adj = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(ii), len(ii)))
            _, comp = connected_components(adj, directed=False)
        for g in np.unique(comp):
            m = ii[comp == g]
            patch_of[m] = len(P)
            P.append(dict(m=m, name=nm, vac=v >= 0, n=len(m)))

    def along(u, Q):
        return Q[:, :2] - np.outer((Q[:, 2] - z0) / u[2], u[:2])

    hk = lambda p: int(p['name'][1:]) if p['name'].startswith('h') else None
    H = [i for i, p in enumerate(P) if hk(p) is not None and not p['vac']]
    best = {}
    for x in range(len(H)):
        for y in range(x + 1, len(H)):
            i, j = H[x], H[y]
            ki, kj = hk(P[i]), hk(P[j])
            if ki % 2 == kj % 2:
                continue
            u = L.h[ki] + L.h[kj]
            Qi, Qj = along(u, Sd[P[i]['m']]), along(u, Sd[P[j]['m']])
            small, big = (Qi, Qj) if len(Qi) <= len(Qj) else (Qj, Qi)
            dd, _ = cKDTree(big).query(small)
            o = float(np.mean(dd <= COMPOSITE_PAIR_RADIUS * a))
            if o >= overlap:
                sc = o * min(P[i]['n'], P[j]['n'])
                for p_, q_ in ((i, j), (j, i)):
                    if sc > best.get(p_, (0.0, None))[0]:
                        best[p_] = (sc, q_)
    partner = {i: j for i, (sc, j) in best.items()}
    T, U = [None] * len(P), [None] * len(P)
    for i, p in enumerate(P):
        if p['vac']:
            continue
        nm = p['name']
        if nm == 'c':
            T[i] = np.array([0.0, 0.0, c])
        elif nm.startswith('ca'):
            T[i] = L.ca[int(nm[2:])]
        elif i in partner:
            T[i] = L.h[hk(p)] + L.h[hk(P[partner[i]])]
        else:
            T[i] = 2 * L.h[hk(p)]
        u = T[i] if (nm == 'c' or nm.startswith('ca') or i in partner) else np.array([0.0, 0.0, 1.0])
        U[i] = u / np.linalg.norm(u)
    for i, p in enumerate(P):
        if p['vac']:
            j = D[p['m'][0]]['near']
            U[i], T[i] = (U[patch_of[j]], T[patch_of[j]]) if j is not None else (np.array([0, 0, 1.0]), np.array([0, 0, c]))
    pm = {i: np.mean([D[j]['wmb'] for j in p['m']], axis=0) for i, p in enumerate(P) if not p['vac']}
    for i, p in enumerate(P):
        paired_h = hk(p) is not None and i in partner
        for j in p['m']:
            d = D[j]
            sg = -1 if d['vac'] else d['n']
            d['u'] = U[i]                     # direction along which this defect is carried (its row)
            d['w'] = sg * T[i] / 2
            d['half'] = hk(p) is not None
            if d['vac']:
                d['wm'] = d['w']
            elif paired_h:
                d['wm'] = d['n'] * 0.5 * (d['wmb'] + pm[partner[i]])
            else:
                d['wm'] = d['n'] * d['wmb']
    # rigid snap of each patch onto the footprint lattice
    cell_of = np.zeros((len(D), 2), int)
    for i, p in enumerate(P):
        f = (along(U[i], Sd[p['m']]) - anchor) @ L.Ainv
        off = np.angle(np.exp(2j * np.pi * (f - np.floor(f))).mean(0)) / (2 * np.pi)
        cell_of[p['m']] = np.rint(f - off).astype(int)
    cells = {}
    for i, d in enumerate(D):
        ce = cells.setdefault(tuple(int(x) for x in cell_of[i]), dict(b=np.zeros(3), bm=np.zeros(3), mem=[]))
        ce['b'] += d['w']
        ce['bm'] += d['wm']
        ce['mem'].append(i)
    for ce in cells.values():
        hs = [i for i in ce['mem'] if D[i]['half']]
        if sum(D[i]['n'] for i in hs) % 2 == 1:
            pos = [i for i in hs if not D[i]['vac']]
            if pos:
                j = sorted(pos, key=lambda i: patch_of[i] in partner)[0]
                n = abs(D[j]['n'])
                ce['b'] += np.sign(D[j]['n']) * D[j]['wb'] - D[j]['w'] / n
                ce['bm'] += np.sign(D[j]['n']) * D[j]['wmb'] - D[j]['wm'] / n
                ce['odd'] = D[j]['name']
        ce['key'] = L.key(ce['b'])
        ce['z'] = float(np.mean([D[i]['s'][2] for i in ce['mem']]))
        pos = [D[i]['name'] for i in ce['mem'] if not D[i]['vac']]
        ce['reading'] = ce.get('odd') or (max(set(pos), key=pos.count) if pos else None)
    cells = {k: v for k, v in cells.items() if v['key'] != (0, 0, 0)}
    return dict(cells=cells, anchor=anchor, z0=z0, counts=counts, L=L, n_patches=len(P), D=D,
                paired_half_share=float(sum(P[i]['n'] for i in partner) / max(1, sum(P[i]['n'] for i in H))))


def _variant(ce, L):
    """Variant of a cell within its class: reading of the odd half-step, or the c+a azimuth."""
    cls = cell_class(ce['key'])
    if cls == 'half':
        return ce.get('reading') or '?'
    if cls == 'c+a':
        t = L.vec(ce['key'])[:2]
        return f'ca{int(np.rint(np.degrees(np.arctan2(t[1], t[0])) / 60.0)) % 6}'
    return '-'


def cell_labels(cells, L, min_cells=COMPOSITE_MIN_CELLS, with_variant=False):
    """Conservative filter: connected cells of one class (or class+variant); components below
    ``min_cells`` and unresolved cells are labelled 'unresolved'. No cell changes content."""
    lab = {}
    for k, ce in cells.items():
        cl = cell_class(ce['key'])
        lab[k] = f'{cl}:{_variant(ce, L)}' if (with_variant and cl != 'unresolved') else cl
    out, seen = {}, set()
    for k in sorted(cells):
        if k in seen:
            continue
        comp, stack = [], [k]
        seen.add(k)
        while stack:
            x = stack.pop()
            comp.append(x)
            for e in _NB:
                q = (x[0] + e[0], x[1] + e[1])
                if q in cells and q not in seen and lab[q] == lab[k]:
                    seen.add(q)
                    stack.append(q)
        L_ = lab[k] if (len(comp) >= min_cells and lab[k] != 'unresolved') else 'unresolved'
        for x in comp:
            out[x] = L_
    return out


def _rim_edges(cells):
    """Footprint boundary edges: {(vertexA, vertexB) unordered: inside cell}."""
    out = {}
    for k in cells:
        for m, e in enumerate(_NB):
            if (k[0] + e[0], k[1] + e[1]) in cells:
                continue
            va, vb = _VX[(m - 1) % 6], _VX[m]
            A = (3 * k[0] + va[0], 3 * k[1] + va[1])
            B = (3 * k[0] + vb[0], 3 * k[1] + vb[1])
            out[(A, B)] = k            # oriented: cell on the left walking A -> B
    return out


def _rim_loops(edges):
    """Chain oriented rim edges into closed vertex loops (each edge used once)."""
    nxt = {}
    for (A, B) in edges:
        nxt.setdefault(A, []).append(B)
    used, loops = set(), []
    for start in sorted(edges):
        if start in used:
            continue
        loop, e = [], start
        while e not in used:
            used.add(e)
            loop.append(e)
            cand = [B for B in nxt.get(e[1], []) if (e[1], B) not in used]
            if not cand:
                break
            e = (e[1], cand[0])
        loops.append(loop)
    return loops


def _xy(L, anchor, v3):
    return anchor + (v3[0] * L.A[0] + v3[1] * L.A[1]) / 3.0


def _area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _hcp_plane_normal(idx, a, c):
    """Cartesian unit normal of a Miller-Bravais plane (h k i l), x || a_1."""
    h, k, _, l = (int(x) for x in idx)
    A = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])
    B = np.linalg.inv(A).T
    n = h * B[0] + k * B[1] + l * B[2]
    return n / np.linalg.norm(n)


def plane_diagnostics(obj, habit, a, c):
    """Frame-only orientation measures recorded for every composite (PORT.md section A)."""
    S = obj['sites'][~obj['vac']]
    out = dict(habit_fitted=None if habit is None else [int(x) for x in habit])
    if len(S) >= 4:
        w, v = np.linalg.eigh(np.cov((S - S.mean(0)).T))
        out.update(thinnest_from_c_deg=float(np.degrees(np.arccos(min(1.0, abs(v[2, 0]))))),
                   flatness=float(w[0] / w[1]) if w[1] > 0 else None)
    if habit is not None and len(habit) == 4:
        out['habit_from_c_deg'] = float(np.degrees(np.arccos(min(1.0, abs(_hcp_plane_normal(habit, a, c)[2])))))
    return out


def build_composite(cascade, cid, lp, a, c, min_cells=COMPOSITE_MIN_CELLS, jackknife=COMPOSITE_JACKKNIFE,
                    alpha=None, inflation=None, habit=None, composite_plane="fitted", slab=None):
    """Composite record of one transformed loop (single frame). None if no footprint.
    ``slab``: see composite_defects.
    ``habit``: Miller-Bravais indices of the habit SAVI fitted to the loop (before the composite).
    alpha / inflation default to the loop stage's own contour parameters (contour_geometry.LOOP_*)."""
    from .contour_geometry import LOOP_ALPHA, LOOP_INFLATION
    alpha = LOOP_ALPHA if alpha is None else alpha
    inflation = LOOP_INFLATION if inflation is None else inflation
    obj = composite_defects(cascade, cid, lp.get('coord_indices') or [], a, c, slab=slab)
    if obj is None:
        return None
    diag = plane_diagnostics(obj, habit, a, c)
    family = (lp.get('habit_plane') or {}).get('family') if isinstance(lp.get('habit_plane'), dict) else None
    rec = _build_composite(obj, cascade, cid, lp, a, c, min_cells, jackknife, alpha, inflation, habit=habit,
                           family=family, composite_plane=composite_plane)
    if rec is not None:
        rec['plane_diagnostics'] = diag
    return rec


def _families(obj, L):
    fam = {}
    for ax, k, vac in zip(obj['axes'], obj['n_int'], obj['vac']):
        if vac:
            continue
        nm = L.read(ax)
        key = 'unreadable' if nm is None else ('<a>' if nm == 'a' else ('1/6<20-23>' if nm.startswith('h') else
                                                                         ('<c+a>/2' if nm.startswith('ca') else 'c/2')))
        fam[key] = fam.get(key, 0) + int(k)
    return dict(sorted(fam.items()))


def _build_composite(obj, cascade, cid, lp, a, c, min_cells, jackknife, alpha, inflation, habit=None, family=None, composite_plane="fitted"):
    J = jump_cells(obj, a, c)
    if J is None or not J['cells']:
        return None
    L, cells, anchor, z0 = J['L'], J['cells'], J['anchor'], J['z0']
    lab = cell_labels(cells, L, min_cells)
    labv = cell_labels(cells, L, min_cells, with_variant=True)
    # robustness of rim labels: same edge, same label in rebuilds with 10 % of the defects dropped
    edges = _rim_edges(cells)
    hit_c = {e: [] for e in edges}
    hit_v = {e: [] for e in edges}
    hit_k = {e: [] for e in edges}               # the rim cell keeps its content (key), whatever its label
    rng = np.random.default_rng(0)
    for _ in range(int(jackknife)):
        Jr = jump_cells(obj, a, c, drop=COMPOSITE_DROP, rng=rng)
        if Jr is None or not Jr['cells']:
            for e in edges:
                hit_c[e].append(False)
                hit_v[e].append(False)
                hit_k[e].append(False)
            continue
        er = _rim_edges(Jr['cells'])
        lr = cell_labels(Jr['cells'], L, min_cells)
        lrv = cell_labels(Jr['cells'], L, min_cells, with_variant=True)
        for e, k in edges.items():
            kr = er.get(e)
            hit_c[e].append(kr is not None and lr[kr] == lab[k])
            hit_v[e].append(kr is not None and lrv[kr] == labv[k])
            hit_k[e].append(kr is not None and tuple(Jr['cells'][kr]['key']) == tuple(cells[k]['key']))
    # ONE outline on the habit SAVI fitted to the loop. Basal habit: the footprint cell centres (defects carried
    # along their rows onto the basal plane, where the two caps of a row superpose). Other habits: the defect
    # sites projected orthogonally on the fitted plane. SAVI's loop contour of those points; arcs labelled by the
    # nearest rim cell (rim cell position = mean of its defects' points).
    basal = composite_plane == "basal" or habit is None or len(habit) != 4 or not any(int(x) for x in habit[:3])
    # Reading reliability depends on the fitted habit, not the drawing plane.
    prism = (habit is not None and len(habit) == 4
             and any(int(x) for x in habit[:3]) and int(habit[3]) == 0)
    D = J['D']
    centres = {k: anchor + k[0] * L.A[0] + k[1] * L.A[1] for k in cells}
    rim_cells = sorted({k for k in edges.values()})
    if basal:
        n_pl = np.array([0.0, 0.0, 1.0])
        e1, e2 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        org = np.array([0.0, 0.0, z0])
        pts2 = np.array(list(centres.values()))
        rim2 = {k: centres[k] for k in rim_cells}
    else:
        n_pl = _hcp_plane_normal(habit, a, c)
        e1, e2 = _basis(n_pl)
        Sd = np.array([d['s'] for d in D])
        org = Sd[[not d['vac'] for d in D]].mean(axis=0)
        proj = np.empty((len(D), 2))
        for i, d in enumerate(D):
            # orthogonal projection: the object drawn where it lies on its fitted plane (carrying the
            # single-variant rows along [0001] onto a steep plane stretched 5 nm c+a to 1.6x; PORT.md)
            proj[i] = [(d['s'] - org) @ e1, (d['s'] - org) @ e2]
        keep = np.array([not d['vac'] for d in D])
        pts2 = proj[keep]
        rim2 = {}
        for k in rim_cells:
            m = [i for i in cells[k]['mem'] if not D[i]['vac']] or cells[k]['mem']
            rim2[k] = proj[m].mean(axis=0)
    outline, outline_area, n_pieces = composite_outline(pts2, alpha, inflation)
    rim_xy = np.array([rim2[k] for k in rim_cells])
    rim_hit_c = {k: [] for k in rim_cells}
    rim_hit_v = {k: [] for k in rim_cells}
    rim_hit_k = {k: [] for k in rim_cells}
    for e, k in edges.items():
        rim_hit_c[k] += hit_c[e]
        rim_hit_v[k] += hit_v[e]
        rim_hit_k[k] += hit_k[e]
    lift = lambda Q: org + np.outer(Q[:, 0], e1) + np.outer(Q[:, 1], e2) if not basal else np.c_[Q, np.full(len(Q), z0)]
    segs = []
    length = 0.0
    if outline is not None:
        from scipy.spatial import cKDTree
        P = outline[:, :2]
        arcs = np.linalg.norm(np.diff(P, axis=0), axis=1)          # outline is closed (last = first)
        length = float(arcs.sum())
        mids = 0.5 * (P[:-1] + P[1:])
        near = cKDTree(rim_xy).query(mids)[1]
        alab = ['unresolved' if prism else lab[rim_cells[j]] for j in near]
        n = len(alab)
        cut_lab = alab
        if COMPOSITE_SPLIT_UNRESOLVED and not prism:
            from .hcp_family_evidence import STACKED_COLUMNS, column_family, member_signature, member_steps

            def steps_of(keys):
                return member_steps((D[i]['name'], D[i]['n'], D[i]['vac']) for k in keys for i in cells[k]['mem'])

            def cut_label(k):
                fam = column_family(cells[k]['key'])          # a column that is a sum of steps: cut by its members too
                return 'unresolved:' + fam + (':' + member_signature(steps_of([k])) if fam in STACKED_COLUMNS else '')
            cut_lab = [al if al != 'unresolved' else cut_label(rim_cells[near[i]]) for i, al in enumerate(alab)]
        cuts = [i for i in range(n) if cut_lab[i] != cut_lab[i - 1]]
        runs = [list(range(n))] if not cuts else \
            [[(cuts[j] + t) % n for t in range((cuts[(j + 1) % len(cuts)] - cuts[j]) % n or n)] for j in range(len(cuts))]
        for run in runs:
            cl = alab[run[0]]
            uk = list(dict.fromkeys(rim_cells[near[i]] for i in run))
            closed = not cuts
            pts = np.vstack([P[run[0]]] + [P[i + 1] for i in run])
            rob_c = float(np.mean([np.mean(rim_hit_c[k]) if rim_hit_c[k] else 0.0 for k in uk])) if jackknife else None
            rob_v = float(np.mean([np.mean(rim_hit_v[k]) if rim_hit_v[k] else 0.0 for k in uk])) if jackknife else None
            rob_k = float(np.mean([np.mean(rim_hit_k[k]) if rim_hit_k[k] else 0.0 for k in uk])) if jackknife else None
            bm = np.mean([cells[k]['bm'] for k in uk], axis=0)
            var = {}
            for k in uk:
                v = _variant(cells[k], L)
                var[v] = var.get(v, 0) + 1
            var = {k: round(v / len(uk), 3) for k, v in sorted(var.items(), key=lambda t: -t[1])}
            dom_v, dom_s = next(iter(var.items()))
            std, name = None, 'unresolved'
            if cl == 'c':
                std, name = np.array([0.0, 0.0, c]), '<c> [0001]'
            elif cl == 'c+a':
                if dom_s >= COMPOSITE_ROBUST and rob_v is not None and rob_v >= COMPOSITE_ROBUST:
                    std = L.ca[int(dom_v[2:])]
                    name = f'<c+a> {miller_bravais(std, a, c)}'
                else:
                    name = '<c+a> 1/3<11-23>-type, variants mixed'
            elif cl == 'half':
                if (dom_s >= COMPOSITE_ROBUST and rob_v is not None and rob_v >= COMPOSITE_ROBUST
                        and dom_v.startswith('h')):
                    std = L.h[int(dom_v[1:])]
                    name = f'Frank {miller_bravais(std, a, c)}'
                else:
                    name = '1/6<20-23>-type, variants mixed'
            segs.append(dict(cls=cl, name=name,
                             b_standard=None if std is None else np.round(std, 4).tolist(),
                             b_standard_mb=None if std is None else miller_bravais(std, a, c),
                             b_measured=np.round(bm, 4).tolist(),
                             misfit=None if std is None else float(np.linalg.norm(bm - std)),
                             variant_shares=var, length=float(arcs[run].sum()), closed=bool(closed),
                             n_rim_cells=len(uk), robust_class=None if prism else rob_c,
                             robust_variant=None if prism else rob_v,
                             robust_content=None if prism else rob_k, points=lift(pts).tolist()))
            if cl == 'unresolved':
                if not prism:
                    from .hcp_family_evidence import column_counts
                    segs[-1]['rim_column_counts'] = column_counts(cells[k]['key'] for k in uk)
                    if COMPOSITE_SPLIT_UNRESOLVED:
                        segs[-1]['rim_member_steps'] = steps_of(uk)
                if prism:
                    reason = 'The fitted habit is prismatic. Basal-column sums cannot localise a Burgers vector on this rim.'
                else:
                    off = sum(cell_class(cells[k]['key']) == 'unresolved' for k in uk)
                    reason = (f'Of {len(uk)} rim cells, {off} have content outside the assigned classes and '
                              f'{len(uk) - off} belong to class patches smaller than {min_cells} connected cells.')
                segs[-1]['reading_reason'] = reason
    # holes of the cell footprint (no segments on holes)
    holes = []
    for lo in _rim_loops(edges):
        poly = np.array([_xy(L, anchor, e[0]) for e in lo])
        if _area(poly) < 0:
            holes.append(dict(area=float(-_area(poly)), n_edges=len(lo)))
    n_cells = len(cells)
    cls_n = {}
    for k in cells:
        cls_n[lab[k]] = cls_n.get(lab[k], 0) + 1
    raw_unres = sum(1 for ce in cells.values() if cell_class(ce['key']) == 'unresolved')
    nz_sum = sum(ce['key'][0] for ce in cells.values())
    nz_hist, unres_def = {}, 0
    for k, ce in cells.items():
        if lab[k] == 'unresolved':
            nz_hist[int(ce['key'][0])] = nz_hist.get(int(ce['key'][0]), 0) + 1
            unres_def += len(ce['mem'])
    cnt = J['counts']
    N = cnt['interstitials'] - cnt['vacancies']
    Sx = obj['sites'][~obj['vac']]
    hb = [0, 0, 0, 1] if basal else [int(x) for x in habit]
    plane = dict(indices=hb, family='{0001}' if composite_plane == 'basal' else (family or ('{0001}' if basal else None)),
                 from_c_deg=float(np.degrees(np.arccos(min(1.0, abs(n_pl[2]))))),
                 normal=np.round(n_pl, 5).tolist(), origin=np.round(org, 4).tolist(),
                 half_thickness=float(np.max(np.abs((Sx - org) @ n_pl))) if len(Sx) else 0.0,
                 points='defect sites, orthogonal projection on the fitted plane' if not basal else 'footprint cell centres (rows carried onto the basal plane)')
    rec = dict(label=COMPOSITE_LABEL, name=COMPOSITE_NAME, statement=COMPOSITE_STATEMENT,
               drawn_on='basal footprint (0001) at z0' if basal else 'own plane', plane=plane, z0=z0,
               z_range=[float(obj['sites'][:, 2].min()), float(obj['sites'][:, 2].max())],
               footprint=dict(n_cells=n_cells, cell_area=L.cell, area=n_cells * L.cell,
                              outline=None if outline is None else lift(outline).tolist(),
                              outline_length=length, outline_area=outline_area, n_pieces=n_pieces,
                              contour=dict(method='stable_alpha_shape + inflate_loop_curve on the habit plane',
                                           alpha=alpha, inflation=inflation),
                              holes=holes),
               content=dict(N=int(N), interstitials=int(cnt['interstitials']), vacancies=int(cnt['vacancies']),
                            in_basal_content=int(cnt['in_content']), a_dumbbells=int(cnt['a_dumbbells']),
                            unreadable=int(cnt['unreadable']),
                            layers=float(nz_sum / (2.0 * n_cells)),              # b.n / c from the cells
                            layers_all=float(N / (2.0 * n_cells))),               # all inserted atoms / footprint
               dumbbell_families=_families(obj, L),
               class_shares=None if prism else {k: round(v / n_cells, 4) for k, v in sorted(cls_n.items())},
               unresolved=None if prism else dict(cells=int(cls_n.get('unresolved', 0)), not_quantised=int(raw_unres),
                               below_min=int(cls_n.get('unresolved', 0) - raw_unres),
                               nz_hist=dict(sorted(nz_hist.items())),          # normal content n_z (c/2) per cell
                               defects=int(unres_def)),
               min_cells=int(min_cells), segments=segs, n_segments=len(segs), rim_length=length,
               paired_half_share=J['paired_half_share'], jackknife=int(jackknife),
               children=[])
    return rec


def composite_outline(xy, alpha, inflation):
    """SAVI's ordinary loop contour on basal points: stable_alpha_shape (largest polygon), exterior
    vertices, closed, inflate_loop_curve with the loop inflation. -> (closed xy (n,2), area, n_pieces)."""
    from .contour_geometry import enclosed_area, stable_alpha_shape
    from .utils import inflate_loop_curve
    from shapely.geometry import Polygon, MultiPolygon, MultiPoint
    xy = np.asarray(xy, float)
    if len(xy) < 3:
        return None, 0.0, 0
    # A prism can collapse to a line when projected onto (0001).
    from scipy.spatial import QhullError
    try:
        shape = stable_alpha_shape(xy, alpha) if (alpha is not None and alpha > 0) else MultiPoint(xy).convex_hull
    except QhullError:
        shape = MultiPoint(xy).convex_hull
    if isinstance(shape, MultiPolygon):
        pieces = list(shape.geoms)
        shape = max(pieces, key=lambda g: g.area)
    else:
        pieces = [shape]
    if not isinstance(shape, Polygon) or shape.exterior is None or shape.area <= 0:
        shape = MultiPoint(xy).convex_hull
        if not isinstance(shape, Polygon):
            return None, 0.0, 0
    P = np.array(shape.exterior.coords)
    if not np.allclose(P[0], P[-1]):
        P = np.vstack([P, P[:1]])
    P3 = np.c_[P, np.zeros(len(P))]
    if len(P3) >= 3:
        P3 = inflate_loop_curve(P3.tolist(), np.array([0.0, 0.0, 1.0]), inflation)
    P = np.asarray(P3)[:, :2]
    if not np.allclose(P[0], P[-1]):
        P = np.vstack([P, P[:1]])
    return P, enclosed_area(np.c_[P, np.zeros(len(P))]), len(pieces)


def contains_point(rec, xyz, a, c):
    """Is a point on the composite's drawing (basal footprint or own plane): inside the outline or within a
    of it, and within c of the object's extent normal to that plane?"""
    o = rec['footprint']['outline']
    if o is None:
        return False
    if rec.get('drawn_on') == 'own plane':
        n = np.asarray(rec['plane']['normal'])
        org = np.asarray(rec['plane']['origin'])
        e1, e2 = _basis(n)
        d = np.asarray(xyz, float) - org
        if abs(float(d @ n)) > c + rec['plane']['half_thickness']:
            return False
        O = np.asarray(o, float) - org
        return contains_xy(dict(footprint=dict(outline=np.c_[O @ e1, O @ e2].tolist())), np.array([d @ e1, d @ e2]), a)
    if not (rec['z_range'][0] - c <= xyz[2] <= rec['z_range'][1] + c):
        return False
    return contains_xy(rec, np.asarray(xyz)[:2], a)


def contains_xy(rec, xy, a):
    """Is a basal point inside the composite footprint (within one lattice parameter of a cell)?"""
    o = rec['footprint']['outline']
    pts = [np.asarray(o)[:, :2]] if o is not None else []
    for P in pts:
        n = len(P)
        inside = False
        for i in range(n):
            x1, y1 = P[i]
            x2, y2 = P[(i + 1) % n]
            if (y1 > xy[1]) != (y2 > xy[1]) and xy[0] < x1 + (xy[1] - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
        if inside:
            return True
        d = np.min(np.linalg.norm(P - xy, axis=1))
        if d <= a:
            return True
    return False


# ---------------------------------------------------------------------------
# Vacancy composites: relaxed HCP c / c+a vacancy regions with shifted stacking registry
# ---------------------------------------------------------------------------
# Measured (PORT.md, part V): a relaxed c / c+a vacancy loop leaves, in the AnuVikar records, one
# site-contiguous cluster of vacancies and displaced atom-site pairs whose displacements lie in the basal
# plane with |d| ~ a/sqrt3 (an atom in the other registry of its layer), in azimuth families locked to the
# layer parity. Such a cluster is reported as ONE vacancy composite (label COMPOSITE_LABEL, loop_type
# 'vacancy'): its outline is SAVI's loop contour on the plane nearest to the region's own thinnest direction,
# its content the net vacancies and the layers they remove; no Burgers vector is assigned.
VACANCY_REGISTRY_SHARE = 0.755   # midpoint of the measured gap: controls <= 0.68 (V05 CG50), relaxed regions >= 0.83
VACANCY_REGISTRY_TOL = 0.25      # |d| within 25 % of a/sqrt3
VACANCY_STATEMENT = ('Registry-shifted region left by a relaxed vacancy loop: the atoms of the region sit in '
                     'the other stacking registry of their layer (in-plane displacements of a/sqrt3, azimuth '
                     'family locked to layer parity). No single Burgers vector is assigned; content = net '
                     'vacancies and the layers they remove over the outline area.')
_COS75 = float(np.cos(np.radians(75.0)))


def _plane_candidates(a, c):
    out = [((0, 0, 0, 1), '{0001}')]
    for idx in ((1, 0, -1, 0), (0, 1, -1, 0), (1, -1, 0, 0)):
        out.append((idx, '{10-10}'))
    for idx in ((1, 1, -2, 0), (-1, 2, -1, 0), (2, -1, -1, 0)):
        out.append((idx, '{11-20}'))
    for l, fam in ((1, '{10-11}'), (2, '{10-12}')):
        for idx in ((1, 0, -1, l), (0, 1, -1, l), (-1, 1, 0, l), (-1, 0, 1, l), (0, -1, 1, l), (1, -1, 0, l)):
            out.append((idx, fam))
    return [(idx, fam, _hcp_plane_normal(idx, a, c)) for idx, fam in out]


def _unwrap_connected(S, box, link):
    """Positions of a site set unwrapped along a periodic neighbour graph (link distance)."""
    from scipy.spatial import cKDTree
    if not np.all(box > 0):
        return S.copy()
    W = np.mod(S, box)
    W[W >= box] = 0.0
    pr = cKDTree(W, boxsize=box).query_pairs(link, output_type='ndarray')
    nbr = [[] for _ in range(len(S))]
    for i, j in pr:
        nbr[i].append(j)
        nbr[j].append(i)
    U = W.copy()
    done = np.zeros(len(S), bool)
    for s0 in range(len(S)):
        if done[s0]:
            continue
        done[s0] = True
        stack = [s0]
        while stack:
            i = stack.pop()
            for j in nbr[i]:
                if not done[j]:
                    d = W[j] - W[i]
                    U[j] = U[i] + d - box * np.round(d / box)
                    done[j] = True
                    stack.append(j)
    return U


def vacancy_region(cascade, cid, a, c):
    """Registry statistics of one AnuVikar cluster (vacancies, pairs, interstitials) -> dict or None."""
    coords = cascade['coords']
    ends = np.asarray(cascade['co_defects'], int)
    starts = np.r_[0, ends[:-1]]
    cl = np.asarray(cascade['clusters'][cid], int)
    gi = _member_groups(ends, cl)
    box = np.asarray(cascade.get('box', [0, 0, 0]), float)[:3]
    p = a / np.sqrt(3.0)
    vac, sites, n_int, n_pairs = [], [], 0, 0
    fam_par = {}
    for g in gi:
        s0, s1 = int(starts[g]), int(ends[g])
        if coords[s0][3] != 0:
            continue
        n = s1 - s0
        s = np.asarray(coords[s0][:3], float)
        if n == 1:
            vac.append(s)
        elif n == 2:
            n_pairs += 1
            d = np.asarray(coords[s0 + 1][:3], float) - s
            if np.all(box > 0):
                d -= box * np.round(d / box)
            L = float(np.linalg.norm(d))
            if abs(d[2]) < _COS75 * L and abs(L - p) < VACANCY_REGISTRY_TOL * p:
                sites.append(s)
                az = float(np.degrees(np.arctan2(d[1], d[0])) % 360)
                fam = int(np.rint((az - 30) / 60)) % 2              # 0: {30,150,270}, 1: {90,210,330}
                par = int(np.rint(s[2] / (c / 2))) % 2
                fam_par[(fam, par)] = fam_par.get((fam, par), 0) + 1
        else:
            n_int += n - 2
    n_reg = len(sites)
    coh = (fam_par.get((0, 0), 0) + fam_par.get((1, 1), 0), fam_par.get((0, 1), 0) + fam_par.get((1, 0), 0))
    # the region signature: registry pairs repeated over basal layers of BOTH parities; per parity, the number
    # of layers holding at least COMPOSITE_MIN_CELLS registry pairs
    lay = {}
    for s_ in sites:
        k = int(np.rint(s_[2] / (c / 2)))
        lay[k] = lay.get(k, 0) + 1
    full = [sum(1 for k, v in lay.items() if k % 2 == q and v >= COMPOSITE_MIN_CELLS) for q in (0, 1)]
    return dict(vacancies=len(vac), interstitials=n_int, net_vacancies=len(vac) - n_int, pairs=n_pairs,
                registry_pairs=n_reg, registry_share=n_reg / max(1, n_pairs),
                parity_coherence=max(coh) / max(1, sum(coh)),
                registry_by_family_parity={f'fam{f}_par{q}': v for (f, q), v in sorted(fam_par.items())},
                registry_layers_by_parity=full, registry_layers=len(lay),
                _vac=np.array(vac).reshape(-1, 3), _reg=np.array(sites).reshape(-1, 3), box=box)


def vacancy_composite(cascade, cid, a, c, min_net, alpha=None, inflation=None, composite_plane="fitted"):
    """ONE vacancy composite for a vacancy-dominated cluster whose displaced pairs are registry pairs.
    Gate (frame-only): net vacancies >= min_net and registry share >= VACANCY_REGISTRY_SHARE."""
    from .contour_geometry import LOOP_ALPHA, LOOP_INFLATION
    alpha = LOOP_ALPHA if alpha is None else alpha
    inflation = LOOP_INFLATION if inflation is None else inflation
    st = vacancy_region(cascade, cid, a, c)
    if st is None or st['net_vacancies'] < min_net or st['registry_share'] < VACANCY_REGISTRY_SHARE:
        return None
    if min(st['registry_layers_by_parity']) < 1:      # no layer of one parity carries the registry pattern
        return None
    P = np.vstack([st['_vac'], st['_reg']])
    nn1 = min(a, np.sqrt(a * a / 3 + c * c / 4))
    U = _unwrap_connected(P, st['box'], 2.0 * nn1 + 0.1)
    org = U.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((U - org).T))
    thin = v[:, 0]
    idx, fam, n_pl = max(_plane_candidates(a, c), key=lambda t: abs(float(t[2] @ thin)))
    fitted_idx, fitted_fam, fitted_normal = idx, fam, n_pl.copy()
    if composite_plane == "basal":
        idx, fam, n_pl = (0, 0, 0, 1), "{0001}", np.array([0.0, 0.0, 1.0])
    e1, e2 = _basis(n_pl)
    Q = np.c_[(U - org) @ e1, (U - org) @ e2]
    outline, area, n_pieces = composite_outline(Q, alpha, inflation)
    if outline is None or area <= 0:
        return None
    X = org + np.outer(outline[:, 0], e1) + np.outer(outline[:, 1], e2)
    length = float(np.sum(np.linalg.norm(np.diff(outline, axis=0), axis=1)))
    omega = np.sqrt(3.0) / 4.0 * a * a * c
    N = st['net_vacancies']
    rec = dict(label=COMPOSITE_LABEL, name=COMPOSITE_NAME, kind='vacancy registry region',
               statement=VACANCY_STATEMENT, drawn_on='basal footprint (0001) at z0' if composite_plane == 'basal' else 'own plane',
               plane=dict(indices=list(idx), family=fam,
                          from_c_deg=float(np.degrees(np.arccos(min(1.0, abs(n_pl[2]))))),
                          angle_to_thinnest_deg=float(np.degrees(np.arccos(min(1.0, abs(float(n_pl @ thin)))))),
                          normal=np.round(n_pl, 5).tolist(), origin=np.round(org, 4).tolist(),
                          half_thickness=float(np.max(np.abs((U - org) @ n_pl))),
                          flatness=float(w[0] / w[1]) if w[1] > 0 else None,
                          points='vacancies and registry-pair sites, orthogonal projection'),
               fitted_plane=dict(indices=list(fitted_idx), family=fitted_fam,
                                 normal=np.round(fitted_normal, 5).tolist()),
               z0=float(org[2]), z_range=[float(U[:, 2].min()), float(U[:, 2].max())],
               footprint=dict(outline=X.tolist(), outline_length=length, outline_area=float(area), n_pieces=n_pieces,
                              contour=dict(method='stable_alpha_shape + inflate_loop_curve on the plane',
                                           alpha=alpha, inflation=inflation)),
               content=dict(N=-int(N), net_vacancies=int(N), vacancies=st['vacancies'],
                            interstitials=st['interstitials'],
                            layers_removed=float(N * omega / (area * c))),     # b.n / c over the outline
               registry=dict(pairs=st['pairs'], registry_pairs=st['registry_pairs'],
                             registry_share=float(st['registry_share']),
                             parity_coherence=float(st['parity_coherence']),
                             by_family_parity=st['registry_by_family_parity'],
                             layers=st['registry_layers'],
                             layers_by_parity_with_min_pairs=st['registry_layers_by_parity']),
               gate=dict(min_net_vacancies=int(min_net), registry_share_min=VACANCY_REGISTRY_SHARE,
                         layers_per_parity_min=1, pairs_per_layer_min=COMPOSITE_MIN_CELLS),
               segments=[dict(cls='unresolved', name='unresolved (registry-shifted region)', length=length,
                              closed=True, robust_class=None, points=X.tolist())],
               n_segments=1, rim_length=length, children=[])
    return rec
