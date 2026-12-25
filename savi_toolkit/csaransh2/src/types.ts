/**
 * TypeScript interfaces for Cascade Visualization Data
 */

// HCP Burgers vector families
export type BurgersFamily = '<a>' | '<c>' | '<c+a>' | 'unknown';

// BCC/FCC orientation types
export type CubicOrientation = '100' | '110' | '111' | '112' | '221' | 'mixed' | 'unknown';

// Crystal structure types
export type Structure = 'bcc' | 'fcc' | 'hcp';

// Defect type
export type DefectType = 'sia' | 'vacancy';

// Character type for dislocation segments
export type CharacterType = 'edge' | 'mixed' | 'screw';

// Orientation info for HCP structures
export interface HCPOrientation {
    type4?: [number, number, number, number];  // 4-index Miller notation
    type4_str?: string;                        // e.g., "[2 -1 -1 3]"
    burgers_family?: BurgersFamily;            // <a>, <c>, <c+a>
    family_description?: string;               // e.g., "pyramidal c+a"
}

// Orientation info for cubic structures
export interface CubicOrientationInfo {
    sum?: number;  // 1=100, 2=110, 3=111
    raw?: [number, number, number];
}

// Generic orientation union
export type OrientationInfo = HCPOrientation | CubicOrientationInfo;

// Atom types for alloys (NiFeCr)
export const ATOM_TYPE_COLORS: Record<number, string> = {
    1: '#3B82F6',  // Ni - Blue
    2: '#EF4444',  // Fe - Red
    3: '#10B981',  // Cr - Green
};

export const ATOM_TYPE_NAMES: Record<number, string> = {
    1: 'Ni',
    2: 'Fe',
    3: 'Cr',
};

// Individual defect point
export interface Defect {
    x: number;
    y: number;
    z: number;
    type: 'sia' | 'vacancy';
    isBoundary: boolean;
    isSurviving: boolean;
    
    // Cluster info
    clusterId?: number;
    clusterLabel?: number;
    clusterSize?: number;
    componentSize?: number;
    isSignificant?: boolean;
    loopIndex?: number;         // -1 if not in any loop

    // Alloy info
    atomType?: number;
    atomTypeName?: string;

    // Pre-calculated display fields

    displayOrientation?: string;
    displayFamily?: string;
    displayDescription?: string;
    matchedDirection?: string;
    morphology?: string;
    burgersType?: string;
    burgersCoeff?: number;
    burgersMagnitude?: number;
    burgersConfidence?: number;
}

// Character analysis for loop segments
export interface CharacterAnalysis {
    overall_character: CharacterType;
    overall_edge_fraction: number;
    overall_screw_fraction: number;
    segments?: Array<{
        screw_fraction: number;
        edge_fraction: number;
        character: CharacterType;
        local_habit_plane?: { normal: [number, number, number]; variant?: number[]; angle_deviation_deg: number };
        start_point?: [number, number, number];
        end_point?: [number, number, number];
    }>;
}

// Habit plane information
export interface HabitPlane {
    normal: [number, number, number];
    d: number;
    indices?: [number, number, number, number];  // Miller indices
}

// Dislocation loop
export interface Loop {
    glideSides?: { compact_runs?: Record<string,unknown>[]; compact_field_runs?: Record<string,unknown>[]; sides?: Record<string,unknown>[]; state?: string };
    comparisonMethod?: 'savi';
    loopIndex: number;
    clusterId: string;
    points: Array<[number, number, number]>;
    orient: number;
    length: number;
    diameter?: number;
    maxDiameter?: number;
    isSignificant: boolean;
    orientFull?: OrientationInfo;
    characterAnalysis?: CharacterAnalysis;
    habitPlane?: HabitPlane;
    rimSurface?: { model: string; warp_range_A: number };
    rimBudget?: { decision: 'parent' | 'sheets' | 'unresolved'; population: number };
    displayHabitPlane?: string;
    coordIndices?: number[];  // References to defect array
    // Pre-calculated display fields
    displayOrientation?: string;
    displayFamily?: string;
    displayDescription?: string;
    matchedDirection?: string;
    loopType?: 'interstitial' | 'vacancy' | 'ring' | string;
    burgersType?: string;
    burgersCoeff?: number;
    burgersMagnitude?: number;
    burgersConfidence?: number;
    lineSource?: 'triad' | 'vac_triad' | 'threshold' | string;
    componentSize?: number;
    defectCount?: number;
    compLabel?: number;
    nSia?: number;
    morphology?: string;
    // Evidence for the reporting class when a single Burgers vector cannot be assigned.
    burgersEvidenceClass?: HcpEvidenceClass;
    burgersAnnotation?: {
        status: 'tentative_ca' | 'tentative_c' | 'tentative_half_step' | 'partial_outside_mode'
            | 'c_dominated_composite' | 'ca_dominated_composite' | 'c_ca_composite' | 'two_ca_composite' | string;
        nearestParent?: string;
        family?: string;
        readAs?: string;
        pairParent?: string;
        nonbasalMembers?: number;
        members?: number;
        directMembers?: number;
        halfStepMembers?: number;
        pairCount?: number;
        pairFieldDecisive?: boolean;
        inPlaneOverA?: number;
        standardMinimum?: number;
        reason?: string;
    };
    // Composite objects (SAVI: relaxed HCP c / c+a with no single Burgers vector, label '||#').
    // All optional: JSON without them renders exactly as before.
    compositeId?: string;           // '<cluster>:<loopIndex>' of a composite
    composite?: CompositeRecord;    // its record: rim segments, child ids, content
    collective?: CollectiveRecord;  // HCP: do the saved line axes behind this contour share a direction?
    // HCP: a c or c+a contour with fewer atoms than two basal layers, or nothing measured (savi/hcp_collective.py)
    smallUnread?: { reason?: string; interstitials?: number; read_as?: string };
    // HCP: an <a> outline in the basal plane, read p round a basal fault; beside a c or c+a loop, a partial of it
    basalShear?: { previous?: string; plane_from_basal_deg?: number; area_A2?: number;
                   parent?: { burgers_type: string; length: number; loop_index?: number | null; shown: 'parent' | 'partials'; partial_of?: string } };
    isChild?: boolean;              // a small loop that is a child segment of a composite
    parentComposite?: string;       // compositeId of its parent
    childRole?: string;
    // HCP: this contour is one of the partial loops of a dissociated parent loop (perfect-dissociated and partial mode)
    partialOf?: { parent?: string; burgers_type: string; length: number; population?: number; pieces?: number };
    /** HD-005: the contour is the outline of the atoms of a partial piece; its measured partial lines are drawn and
     *  counted as lines (hcpPartialNetwork), so the outline is drawn faint and counts nothing. */
    networkOutline?: { lines: number; counts: string; parent?: boolean; covered?: number; own_length?: number };
}

/**
 * The first lines of an HCP contour's tooltip and of the loops table: what the contour is, whether the statistics
 * count it (and as which families, or why not), and its Burgers vector. A composite has no vector of its own: its
 * rim segments carry it.
 */
export interface HcpLoopSummary {
    kind: string;
    counted: boolean;
    status: string;                                        // 'Counted' or 'Not counted: <reason>'
    countedBy: Array<{ family: string; length: number }>;  // summed by family, in order of length
    vector: string;
    vectorFamily: string | null;                           // the family that colours `vector`, when it has one
}
export function hcpLoopSummary(loop: Loop): HcpLoopSummary {
    const why = hcpUncounted(loop);
    const parentIndex = (loop.parentComposite ?? '').split(':').pop() || '?';
    const wall = Boolean(loop.isChild && loop.childRole === 'tube_wall');
    const kind = wall ? 'Tube wall' : loop.isChild ? 'Child contour' : hcpNotCollective(loop) ? 'Disordered cluster outline'
        : loop.smallUnread ? 'Small outline' : loop.networkOutline?.parent ? 'Parent loop' : loop.networkOutline ? 'Outline of the atoms'
        : loop.basalShear ? 'Basal fault outline' : loop.partialOf ? 'Partial loop'
        : loop.composite || isMixedComposite(loop) ? 'Composite loop' : 'Loop';
    const reason = wall ? `wall of the fault tube, attached to loop ${parentIndex}`
        : loop.isChild ? `drawn inside composite ${loop.parentComposite ?? 'unknown'}`
        : why === NOT_COLLECTIVE ? 'no collective displacement'
        : why === TOO_FEW_ATOMS ? 'too few atoms for a loop'
        : why === WITH_PARENT ? 'its length is in its parent loop'
        : why === NETWORK_PARENT ? 'counted as its measured partial lines'
        : why === NETWORK_OUTLINE ? 'its partial lines are drawn and counted as measured'
        : hcpUnmeasuredComposite(loop) ? 'no rim measurement' : null;
    const sums = new Map<string, number>();
    if (!reason) for (const r of hcpCountedRecords(loop)) sums.set(r.family, (sums.get(r.family) ?? 0) + r.length);
    const countedBy = [...sums].map(([family, length]) => ({ family, length })).sort((x, y) => y.length - x.length);
    const segmented = Boolean(loop.composite?.segments?.length);
    const family = segmented || isMixedComposite(loop) ? null : hcpBurgersFamily(loop);
    const own = loop.displayOrientation || loop.burgersType || 'unknown';
    const vector = reason && (loop.isChild || why === NOT_COLLECTIVE) ? 'none counted'
        : segmented ? 'by rim segment: ' + (countedBy.map(r => r.family).join(', ') || 'none read')
        : family && family !== HCP_UNASSIGNED && !own.includes(family) ? `${family} · ${own}` : own;
    return { kind, counted: !reason, status: reason ? `Not counted: ${reason}` : 'Counted', countedBy, vector,
             vectorFamily: reason && (loop.isChild || why === NOT_COLLECTIVE) ? null : family };
}

/** `assigned`: the measured evidence fixes the family (the label is then the family itself); `scope`: what that rests on. */
export interface HcpEvidenceClass { label: string; family: string | null; basis: string; assigned?: boolean; scope?: string }

export interface CompositeSegment {
    /** Lattice-scale display trace. The measured polyline supplies the physical length. */
    display_points?: Array<[number, number, number]>;
    burgers_evidence_class?: HcpEvidenceClass;
    rim_column_counts?: Record<string, number>;
    cls: string;   // content class of the rim cells
    name: string;
    length: number;
    closed: boolean;
    robust_class?: number | null;   // share of rebuilds keeping this class (>= 0.7: stable)
    robust_variant?: number | null;
    b_measured?: [number, number, number] | null;   // measured core vector of the rim cells (Å)
    n_rim_cells?: number;
    reading_reason?: string;
    /** Half-step domain composites (layer patches): 'rim' or 'division' (a line between two domains, inside the outline). */
    role?: string;
    /** The piece runs through area no reading covers (assigned to the nearest domain). */
    extended?: boolean;
    /** The piece runs through unread area with the same half-step on both sides. */
    carried?: boolean;
    points: Array<[number, number, number]>;
}

/**
 * A line fitted to the saved SIA axis directions inside a basal composite (savi/hcp_direction_boundary.py).
 * A display annotation: it carries no Burgers vector and is never counted.
 */
export interface DirectionBoundary {
    verdict: string;                                   // 'boundary' | 'direction change, not localized' | 'no boundary' | 'not applicable'
    points?: Array<[number, number, number]>;          // where the fitted line leaves the outline; not located junctions
    length?: number;
    p?: number;
    r2?: number;
    direction_change_deg?: number;
    step_over_linear?: number | null;
    position_spread68?: number;
    end_spread68?: [number, number];
    direction_spread68_deg?: number;
    tilted_axes?: number;
    sides?: Array<{ n: number; azimuth_deg: number; resultant: number }>;
    step?: BoundaryStep;                               // only on a 'boundary'; a step inferred from two readings, not a circuit
}

/** One side's half-step reading: the leading c/2+p variant of its saved line readings, and how often resampling keeps it. */
export interface HalfStepReading { half: string | null; share: number; stability: number }

/**
 * The step across a fitted direction boundary (savi/hcp_direction_boundary.py): the difference of the two sides'
 * half-step readings. 'supported' is where both sides still read the same pair along the line. Never counted.
 */
export interface BoundaryStep {
    family: 'a' | 'p' | null;
    name?: string;                                     // '1/3<11-20>' | '1/3<1-100>'
    vector?: [number, number, number];
    azimuth_deg?: number;
    sides?: HalfStepReading[];
    supported?: {
        points: Array<[number, number, number]>;
        length: number;
        length_68?: [number, number];
        end_spread68?: [number | null, number | null];
        resolved_share?: number;
    } | null;
    reason?: string;
}

/** One contiguous run of contacts between two half-step domains of a basal composite: display evidence, never counted. */
export interface HalfStepInterface {
    family: 'a' | 'p';
    step_name?: string;
    vector?: [number, number, number];
    azimuth_deg?: number;
    halves: [string, string];
    domain_sizes?: [number, number];
    pairs?: number;
    length: number;
    z?: number;
    dz?: number;                                       // median height difference across the contacts (A)
    p?: number;                                        // shuffle test
    points: Array<[number, number, number]>;
    statement?: string;
}

/** Collective displacement behind an HCP contour (savi/hcp_collective.py). 'not collective' = a disordered cluster, not a loop. */
export interface CollectiveRecord {
    verdict: string;                // 'collective' | 'not collective' | 'not judged'
    basis?: string;
    lines?: number;
    share?: number;                 // share of the member lines in sets of mutually parallel lines
    largest?: number;
    sets?: number;
    order?: number;
    min_share?: number;
    statement?: string;
}

export interface CompositeRecord {
    label?: string;
    name?: string;
    drawn_on?: string;
    segments?: CompositeSegment[];
    /** Portion of a two-layer disc boundary where the core is diffuse. */
    diffuse_parent_spans?: Array<Array<[number, number, number]>>;
    children?: string[];
    registry?: { pairs?: number; registry_pairs?: number };
    directionBoundary?: DirectionBoundary;
    halfStepInterfaces?: HalfStepInterface[];
    [key: string]: unknown;
}

// Rim-segment classes of a composite: colour AND dash carry the class / robustness (not hue alone)
export const COMPOSITE_CLASS_COLORS: Record<string, string> = {
    'half': '#1baf7a',        // 1/6<20-23>-type (Frank family)
    'c': '#eb6834',
    'c+a': '#2a78d6',
    'unresolved': '#8a8986',
};
/**
 * An HCP composite parent. The marker is the saved Burgers type '||#'. An archived envelope parent carries the
 * marker and a compositeId but no composite record, so the record must not be required here.
 */
export const isMixedComposite = (loop: Loop): boolean => loop.burgersType === '||#';
/**
 * The class a contour without a single vector is reported under: savi/hcp_family_evidence.py, contour_class
 * (the export attaches it as burgersEvidenceClass; records saved before that are read here the same way).
 * A family fixed by the members is reported as that family; the scope says what it rests on.
 */
export function hcpContourClass(a?: Loop['burgersAnnotation']): HcpEvidenceClass {
    const status = a?.status, family = a?.family;
    if (status === 'partial_outside_mode' && family)
        return { label: family, family, basis: status, scope: 'member reading', assigned: true };
    if ((status === 'tentative_half_step' || status === 'member_direction_distribution') && a?.members && a.members === a.halfStepMembers)
        return { label: 'c/2+p', family: 'c/2+p', basis: status, assigned: true, scope: 'every member reads a half-step; variant not decided' };
    if ((status === 'tentative_half_step' || status === 'tentative_c' || status === 'tentative_ca') && family)
        return { label: family, family, basis: status!, assigned: true,
                 scope: 'members and their resultant; fewer members than a standard assignment asks' };
    if (status === 'member_direction_distribution' && family)
        return { label: family, family, basis: status, assigned: true,
                 scope: 'nearest parent of the bond classes; the members read several directions' };
    return { label: 'Insufficient directional evidence', family: null, basis: 'insufficient_evidence' };
}
// The same words as the statistics module (savi_studio/study_metrics.py, COMPOSITE_READING).
export const HCP_COMPOSITE_READING: Record<string, string> = {
    member_field_only: 'Member field only', c_dominated_composite: 'Mixed (c-dominated)', ca_dominated_composite: 'Mixed (c+a-dominated)',
    c_ca_composite: 'Mixed (c and c+a)', two_ca_composite: 'Mixed (two c+a)',
};
export function hcpReadingLabel(loop: Loop): string | undefined {
    if (loop.burgersType === 'undetermined' && loop.burgersEvidenceClass) return loop.burgersEvidenceClass.label;
    if (loop.burgersType === 'undetermined' && loop.burgersAnnotation) return hcpContourClass(loop.burgersAnnotation).label;
    const status = loop.burgersAnnotation?.status;
    if (status && isMixedComposite(loop)) return HCP_COMPOSITE_READING[status];
    return undefined;
}
/** One sentence on what the estimators say; older records carry the numbers but no sentence. */
export function hcpReadingEvidence(loop: Loop): string | undefined {
    const e = loop.burgersAnnotation;
    if (!e || !hcpReadingLabel(loop)) return undefined;
    // what a family read from the members rests on (contour_class scope), then what the estimators say
    const scope = loop.burgersType === 'undetermined' ? (loop.burgersEvidenceClass ?? hcpContourClass(e)).scope : undefined;
    const sentence = e.reason
        ?? (e.status === 'tentative_ca' ? `Pairs and dumbbells favour one c+a direction (${e.nonbasalMembers} non-basal members; a standard assignment asks ${e.standardMinimum}).` : undefined)
        ?? (e.status === 'c_dominated_composite' && e.inPlaneOverA !== undefined ? `Pairs and dumbbells both favour c. The in-plane displacement is ${e.inPlaneOverA.toFixed(3)} a. The rim has no single assigned vector.` : undefined);
    const parts = [scope ? scope[0].toUpperCase() + scope.slice(1) + '.' : undefined, sentence].filter(Boolean);
    return parts.length ? parts.join(' ') : undefined;
}
export function loopMorphology(loop: Loop): string | undefined {
    if (loop.morphology) return loop.morphology;
    const status = loop.burgersAnnotation?.status;
    if (loop.burgersType === 'undetermined' && status?.startsWith('tentative_')) return '||-!';
    if (isMixedComposite(loop)) return status === 'c_dominated_composite' ? '||#c' : '||#';
    return undefined;
}
/**
 * Canonical HCP Burgers families: one naming and one palette for the comparison statistics
 * (savi_studio.comparisons: comparison_family, rim_family, HCP_FAMILY_COLOURS), SAVI rim segments,
 * SAVI contours and DXA segments in comparison views. What the statistics count is what is drawn.
 */
export const HCP_UNASSIGNED = 'Unassigned';
export const HCP_FAMILY_COLOURS: Record<string, string> = {
    'a': '#8e5eaa', 'c': '#346d9a', 'c+a': '#467566', 'p': '#8c6c9a',
    'c/2': '#448276', 'c/2+p': '#a66c34', 'c+p': '#a3506a', [HCP_UNASSIGNED]: '#817062',
};
/** Qualified families use the same base hue as their measured counterparts. */
export function hcpFamilyColour(label: string): string {
    const base = label === 'Mixed c/2+p member variants' ? 'c/2+p' : label.split('-type (')[0];
    return HCP_FAMILY_COLOURS[base] ?? HCP_FAMILY_COLOURS[HCP_UNASSIGNED];
}
const HCP_FAMILY_NAMES: Record<string, string> = {
    '<0001>': 'c', '1/3<11-20>': 'a', '1/3<11-23>': 'c+a', '1/6<20-23>': 'c/2+p',
    '1/6<20-23> (numeric c/2+p)': 'c/2+p', '1/2<0001> (numeric partial)': 'c/2', '1/3<10-10> (basal partial)': 'p', '1/3<10-10>': 'p',
};
const HCP_UNASSIGNED_NAMES = new Set(['unresolved', 'undetermined', 'unknown', 'other', 'unclassified', 'unclassified hcp vector']);
/** Family of a SAVI contour or a DXA segment, from its saved Burgers type (as comparison_family). */
export function hcpBurgersFamily(o: { burgersAnnotation?: Loop['burgersAnnotation']; burgersEvidenceClass?: HcpEvidenceClass; burgersType?: string; displayFamily?: string; displayOrientation?: string }): string {
    const raw = o.burgersType || o.displayFamily || o.displayOrientation || 'unknown';
    if (raw === 'undetermined' && o.burgersEvidenceClass) return o.burgersEvidenceClass.label;
    if (raw === 'undetermined' && o.burgersAnnotation) {
        const a = o.burgersAnnotation;
        return hcpContourClass(a).label;     // records saved before the export attached the class
    }
    if (HCP_UNASSIGNED_NAMES.has(raw.toLowerCase())) return HCP_UNASSIGNED;
    return HCP_FAMILY_NAMES[raw] ?? raw;
}
/** Family of a saved rim segment (as rim_family, then comparison_family). */
export function compositeSegmentFamily(s: CompositeSegment): string {
    if (s.cls === 'unresolved' && s.burgers_evidence_class) return s.burgers_evidence_class.label;
    const name = s.name ?? '';
    if (s.cls === 'half' && (name.startsWith('Frank 1/6[') || name.includes('1/6<20-23>'))) return 'c/2+p';
    if (s.cls === 'c' || s.cls === 'c+a') return s.cls;
    return s.cls === 'unresolved' ? HCP_UNASSIGNED : s.cls;
}
export function compositeSegmentColor(s: CompositeSegment): string {
    return hcpFamilyColour(compositeSegmentFamily(s));
}
/**
 * What the HCP statistics count for one SAVI contour: an ordinary contour once; a composite as its saved rim
 * segments. Children are not counted. A parent composite without saved segments has no rim measurement, so it
 * adds nothing here and the frame total is incomplete (see hcpUnmeasuredComposite).
 */
export function hcpCountedRecords(loop: Loop): Array<{ family: string; length: number }> {
    if (loop.isChild || hcpUncounted(loop)) return [];
    const segments = loop.composite?.segments;
    if (segments?.length) return segments.map(s => ({ family: compositeSegmentFamily(s), length: s.length }));
    if (isMixedComposite(loop)) return [];
    return [{ family: hcpBurgersFamily(loop), length: loop.length }];
}
/** A parent composite drawn from its outline only: no rim-segment record was saved for it. */
export const hcpUnmeasuredComposite = (loop: Loop): boolean => !loop.isChild && !hcpUncounted(loop) && isMixedComposite(loop) && !loop.composite?.segments?.length;
/**
 * A contour whose saved line axes share no direction outlines a disordered cluster: it is drawn as a neutral
 * outline and is not counted as a loop. Children follow their own record.
 */
export function hcpNotCollective(loop: Loop): boolean { return !loop.isChild && loop.collective?.verdict === 'not collective'; }
export const NOT_COLLECTIVE = 'No collective displacement';
export const TOO_FEW_ATOMS = 'Too few atoms for a loop';
export const WITH_PARENT = 'Basal fault outline, counted with its parent loop';
export const NETWORK_OUTLINE = 'Outline of the atoms, its partial lines counted as measured';
export const NETWORK_PARENT = 'Parent loop, counted as its measured partial lines';
/**
 * Why an HCP contour is drawn but counts no line, or null when it counts: the rules of the statistics
 * (savi_studio/comparisons.py, savi_line_records). A disordered cluster's outline; a contour with fewer atoms than
 * two basal layers (or nothing measured); in perfect mode, the basal fault outline of a dissociated c or c+a loop,
 * which is counted as that loop.
 */
export function hcpUncounted(loop: Loop): string | null {
    if (loop.isChild) return null;
    if (hcpNotCollective(loop)) return NOT_COLLECTIVE;
    if (loop.smallUnread) return TOO_FEW_ATOMS;
    if (loop.networkOutline) return loop.networkOutline.parent ? NETWORK_PARENT : NETWORK_OUTLINE;
    if (loop.basalShear?.parent?.shown === 'parent') return WITH_PARENT;
    return null;
}
export const NO_RIM_MEASUREMENT = 'No saved rim-segment measurement';
/**
 * Drawn as a thin neutral outline, never in a family colour, because nothing of it is counted: a disordered
 * cluster's outline, a contour with too few atoms, and the wall of a fault tube attached to a partial loop
 * (its segments carry no reading; it is always shown, fainter and thinner). Family colours are kept for what the
 * statistics count.
 */
export const hcpContextOutline = (loop: Loop): boolean =>
    hcpNotCollective(loop) || Boolean(loop.smallUnread) || Boolean(loop.isChild && loop.childRole === 'tube_wall')
    || Boolean(loop.networkOutline);

export const DIRECTION_BOUNDARY = 'Fitted direction boundary';
/** The drawn tier of a composite's fitted direction boundary: every threshold met, or the change without constrained ends. */
export function directionBoundaryTier(loop: Loop): 'boundary' | 'unconstrained' | null {
    const record = loop.isChild ? undefined : loop.composite?.directionBoundary;
    if (!record?.points || record.points.length < 2) return null;
    return record.verdict === 'boundary' ? 'boundary' : record.verdict === 'direction change, not localized' ? 'unconstrained' : null;
}
export const directionBoundaryLabel = (tier: 'boundary' | 'unconstrained'): string =>
    tier === 'boundary' ? 'fitted direction boundary' : 'fitted direction boundary · ends not constrained';
export const STEP_FAMILY_LABEL: Record<string, string> = { 'a': '⟨a⟩', 'p': 'p' };
/** The typed step of a supported boundary: drawn only where the step holds along the line (a supported run). */
export function boundaryStep(loop: Loop): BoundaryStep | null {
    if (directionBoundaryTier(loop) !== 'boundary') return null;
    const step = loop.composite?.directionBoundary?.step;
    const pts = step?.supported?.points;
    return step?.family && pts && pts.length >= 2 ? step : null;
}
/** Half-step contact pieces of a composite (evidence layer); none for a child or a disordered outline. */
export function halfStepInterfaces(loop: Loop): HalfStepInterface[] {
    if (loop.isChild || hcpNotCollective(loop)) return [];
    return (loop.composite?.halfStepInterfaces ?? []).filter(q => (q.family === 'a' || q.family === 'p') && q.points?.length >= 2);
}
/** 'c/2+p at 90°' for a saved half-step name '<20-23>_k' (azimuth 30 + 60(k-1)). */
export function halfStepLabel(name: string | null | undefined): string {
    const k = Number(/^<20-23>_(\d)$/.exec(name ?? '')?.[1]);
    return k >= 1 && k <= 6 ? `c/2+p at ${30 + 60 * (k - 1)}°` : (name ?? 'no reading');
}
export const COMPOSITE_ROBUST = 0.7;
/** The class of the segment survives the rebuilds. For an unassigned segment this means it stays unreadable. */
export const isRobustSegment = (s: CompositeSegment): boolean => (s.robust_class ?? 0) >= COMPOSITE_ROBUST;

// SIA defect line segment (merged collinear dumbbell/crowdion configurations)
export interface HcpPartialBranch {
    line_id?: number | string;
    closed?: boolean;
    points?: [number, number, number][];
    family?: string;
    kind?: string;
    burgers_type?: string;
    burgers_vector?: [number, number, number];
    parent?: { cluster: string | number; loop_index: number; contour_distance_A: number } | null;
    composite_segment?: { segment_index: number; segment_name?: string; distance_A: number } | null;
    population?: { tubes?: Array<{ radius_a: number; vacancies: number; interstitials: number }> };
}

export interface DislocationLine {
    comparisonMethod?: 'dxa';
    /** A SAVI defect line (crowdion / dumbbell line) shown in a comparison view; drawn in its usual style. */
    comparisonPrimitive?: boolean;
    spatialBurgersVector?: [number,number,number];
    length?: number;
    closed?: boolean;
    segmentId?: string | number;
    dxaColor?: string;
    partialId?: number | string;
    burgersVector?: [number, number, number];
    partialBranch?: HcpPartialBranch;
    /** An HCP partial placed per rim cell: the loop it belongs to and what the placement rests on. */
    rimModel?: { cluster: string | number; loopIndex: number; stations: number; cells: number; arc: [number, number];
        offset_radial_A: number; offset_normal_A: number; line_ids?: Array<number | string>;
        /** What each end joins: the loop rim, a node with other partials, or another partial. */
        ends?: Array<'rim' | 'node' | 'partial' | null>;
        same_line_field_tracks?: Array<{ line_id: number | string; burgers_type: string }>; };
    /** The measured stations of a placed HCP partial, as measured. */
    measuredPoints?: Array<[number, number, number]>;
    /** A line of the linked network of measured HCP partials (HD-005): drawn where it was measured, counted once.
     *  `ends`: the node each end joins, or null for a free end. `bridge`: a stretch that joins two measured ends
     *  (not measured, not counted). `counted` false: a p link in perfect-dissociated, or detail on a standing parent. */
    network?: { cluster: string | number; line: number; line_ids?: Array<number | string>; also?: Array<number | string>;
        ends?: Array<number | null>; counted?: boolean; measured_length?: number; bond_circuits?: boolean; bridge?: boolean;
        /** What each end joins, in words; why the line is not counted; the dissociated parent it belongs to. */
        ends_join?: string[]; not_counted?: string | null; between_nodes?: number[];
        /** A stretch of the parent loop's rim with no partial line beside it: the loop's own line, counted. */
        rim?: boolean; loop?: number; covered?: number;
        /** The part of the line beyond its last measured station (it is drawn to its node), in Å. */
        inferred_length?: number;
        /** The part of the line followed by Burgers circuits alone, without the phase check, in Å. */
        traced_length?: number;
        parent?: { burgers_type?: string; length?: number; pieces?: number } };
    /** A rim stretch of a loop that stays drawn in the partial view ('hcp_rim': fewer than two partials placed
     *  there): position along the rim and the rim totals. */
    arc?: [number, number];
    rimLength?: number;
    splitLength?: number;
    lineType: 'main' | 'sub' | 'threshold' | 'free';
    clusterId?: string;
    mainPoints: Array<[number, number, number]>;
    subPoints?: Array<[number, number, number]>;
    orient?: [number, number, number];
    forceAlign?: HCPOrientation;
    // Pre-calculated display fields
    displayOrientation?: string;
    displayFamily?: string;
    displayDescription?: string;
    matchedDirection?: string;
    burgersType?: string;
    burgersCoeff?: number;
    burgersMagnitude?: number;
    burgersConfidence?: number;
    lineSource?: 'triad' | 'vac_triad' | 'threshold' | string;
    defectCount?: number;
    componentSize?: number;
    isSignificant?: boolean;
    loopIndex?: number;
}

export function getDislocationLineColor(line: DislocationLine, structure: Structure): string {
    if (line.lineSource === 'dxa' && line.dxaColor && /^#[0-9a-f]{6}$/i.test(line.dxaColor)) {
        return line.dxaColor;
    }
    if (line.lineSource === 'hcp_full_basal') return HCP_FAMILY_COLOURS.a;
    if (line.lineSource === 'hcp_partial') {
        // In a comparison a placed partial takes the colour of its Burgers family, the hue DXA's segments of
        // that family carry.
        if (line.network || (line.comparisonPrimitive && line.rimModel)) return hcpFamilyColour(hcpPartialFamily(line.burgersType));
        return DEFAULT_COLORS.hcpFamilies['<c/2+p>'];
    }
    if (line.lineSource === 'hcp_rim') return hcpRimRunColour(line);
    return getOrientationColor(line.displayOrientation, line.displayFamily, structure);
}

// Cluster information
export interface Cluster {
    id: string;
    size: number;          // Positive = SIA, Negative = Vacancy
    morphology?: string;   // '||', '@', '||@', etc.
    defectIndices: number[];
}

// Cluster hull for 3D visualization
export interface ClusterHull {
    clusterId: string;
    vertices: Array<[number, number, number]>;
    simplices?: Array<[number, number, number]>;
    type: 'ring' | 'vacancy' | 'sia';
}

// Main cascade data structure for visualization
export interface CascadeVizData {
    fccDisplacementField?: {sites?:number[][]; endpoints?:number[][]; jumps:number[][];
        cutoff?:number; frank?:{status?:string; hosts?:Record<string,unknown>[]}};
    rimJunctions?: Record<string,unknown>[];
    fccRimFaultContent?: Record<string,unknown>;   // the core's line summary (junction_length per family)
    faultStructures?: Record<string,unknown>[];
    faultTetrahedra?: Record<string,unknown>[];
    freeFaultStrips?: Record<string,unknown>[];
    fccClosure?: {record?: Record<string,unknown>; resolved?: Record<string,unknown>; separate?: Record<string,unknown>};
    comparison?: {
        version: number; name: string; key: string; pairIndex: number; sourceIndex: number;
        verified: string; saviContours: number; dxaSegments: number; dxaClosed: number | null;
        sources: Array<{dataset: string; job?: string; role: string; title: string; fileName: string; sha256: string}>;
    };
    saviPrimitives?: DislocationLine[];
    confidenceView?: string;
    hcpComplexes?: Array<{
        topology: string;
        raw_contours: number;
        context_significant_contours: number;
        residual_members: number;
        physical_loop_count: number | null;
        partial_branches_extracted: boolean;
    }>;
    benchmark?: {case?: string; state?: string; [key: string]: unknown};
    analysisAvailability?: {savi?: boolean; dxa?: boolean};
    hcpPartialAnalysis?: { branches?: HcpPartialBranch[] };
    /** HD-005: per cluster, the linked network of its measured partial lines; `nodes` are where line ends meet
     *  (`residual_type` '0': Burgers vector conserved; otherwise the family of an arm that was not measured). */
    hcpPartialNetwork?: Array<{ clusterId: string; counts: string; free_ends: number;
        nodes: Array<{ index: number; kind: 'measured' | 'bridged'; lines: number[]; residual_type: string; residual_A: number }> }>;
    latticeAtoms?: {
        positions: Array<[number, number, number]>;
        types: string[];
        properties?: Record<string, number[]>;
        propertyLabels?: Record<string, Record<number, string>>;
        /** Per-property metadata written by Studio analyses: how to label and color each key. */
        propertyInfo?: Record<string, { label: string; kind: 'categorical' | 'scalar'; unit?: string }>;
    };
    // Metadata
    id?: string;
    structure: Structure;
    boxSize: [number, number, number];
    boxOrigin?: [number, number, number];
    cellCorners?: Array<[number, number, number]>;
    latticeConst: number;
    latticeConstC?: number;  // For HCP
    nSia: number;
    nVac: number;

    // Source file info
    xyzFile?: string;
    frameIndex?: number;
    timestep?: number;
    /** Per-analysis summaries computed by Studio (counts for categorical, mean/min/max for scalar results). */
    analyses?: Record<string, Record<string, number>>;

    // Additional metadata
    substrate?: string;
    potential?: string;
    energy?: number;
    author?: string;

    // Alloy info
    atomTypeMap?: Record<number, string>;

    // Cluster statistics
    nClustersI?: number;
    nClustersV?: number;
    maxClusterSizeI?: number;
    maxClusterSizeV?: number;
    inClusterI?: number;
    inClusterV?: number;
    boundaryDefects?: number;

    // Defect data
    defects: Defect[];

    // Dislocation structures
    loops: Loop[];
    lines: DislocationLine[];

    // Cluster data
    clusters: Cluster[];
    hulls?: ClusterHull[];
}

// Color scheme for visualization
export interface ColorScheme {
    // Orientation colors
    hcpFamilies: {
        '<a>': string;
        '<c>': string;
        '<c+a>': string;
        '<c/2+p>': string;
    };
    cubicOrientations: {
        '100': string;
        '110': string;
        '111': string;
        '112': string;
        '221': string;
        'mixed': string;
        'unknown': string;
    };

    // Character gradient
    character: {
        edge: string;
        mixed: string;
        screw: string;
    };

    // Defect type colors
    vacancy: {
        clustered: string;
        isolated: string;
    };

    // Background
    background: string;
}

// HCP direction-specific colors
export const HCP_DIRECTION_COLORS: { [key: string]: string } = {
    // <c+a> Family - |W| = 1 (Greens)
    '[1 0 -1 1]': '#228B22',    // Forest Green
    '[0 1 -1 1]': '#2E8B57',    // Sea Green
    '[1 -1 0 1]': '#32CD32',    // Lime Green
    '[1 1 -2 1]': '#00FF00',    // Lime
    '[2 -1 -1 1]': '#3CB371',   // Medium Sea Green
    '[-1 1 0 1]': '#90EE90',    // Light Green
    '[-1 0 1 1]': '#00FA9A',    // Spring Green
    '[0 -1 1 1]': '#7CFC00',    // Lawn Green

    // <c+a> Family - |W| = 2 (Teals/Cyans)
    '[1 0 -1 2]': '#008B8B',    // Dark Cyan
    '[0 1 -1 2]': '#00CED1',    // Dark Turquoise
    '[1 -1 0 2]': '#20B2AA',    // Light Sea Green
    '[1 1 -2 2]': '#48D1CC',    // Medium Turquoise
    '[-1 0 1 2]': '#40E0D0',    // Turquoise
    '[-1 1 0 2]': '#00FFFF',    // Cyan

    // <c+a> Family - |W| = 3 (Blues - no purple/violet to avoid confusion with <a>)
    '[1 1 -2 3]': '#6495ED',    // Cornflower Blue
    '[1 0 -1 3]': '#4169E1',    // Royal Blue
    '[-1 -1 2 3]': '#4682B4',   // Steel Blue
    '[-1 0 1 3]': '#1E90FF',    // Dodger Blue
    '[0 1 -1 3]': '#00BFFF',    // Deep Sky Blue
    '[0 -1 1 3]': '#87CEEB',    // Sky Blue
    '[-2 1 1 3]': '#5F9EA0',    // Cadet Blue
    '[1 -2 1 3]': '#4682B4',    // Steel Blue
    '[2 -1 -1 3]': '#6495ED',   // Cornflower Blue

    // <a> Family - Basal (Pink/Purple/Violet spectrum)
    '[1 0 -1 0]': '#9370DB',    // Medium Purple
    '[0 1 -1 0]': '#BA55D3',    // Medium Orchid
    '[1 -1 0 0]': '#DA70D6',    // Orchid
    '[1 1 -2 0]': '#DDA0DD',    // Plum
    '[2 -1 -1 0]': '#EE82EE',   // Violet
    '[-1 0 1 0]': '#FF69B4',    // Hot Pink
    '[-1 1 0 0]': '#C71585',    // Medium Violet Red
    '[0 -1 1 0]': '#DB7093',    // Pale Violet Red
    '[-1 -1 2 0]': '#FF1493',   // Deep Pink
    '[-2 1 1 0]': '#8B008B',    // Dark Magenta
    '[1 -2 1 0]': '#9932CC',    // Dark Orchid

    // <c> Family - Pure c-axis (Orange/Red/Coral spectrum)
    '[0 0 0 1]': '#FF4500',     // Orange Red
    '[0 0 0 2]': '#FF6347',     // Tomato
    '[0 0 0 3]': '#FF7F50',     // Coral
};

// Default color scheme matching existing visualization
export const DEFAULT_COLORS: ColorScheme = {
    hcpFamilies: {
        '<a>': '#6f42c1',    // Violet
        '<c>': '#6610f2',    // Indigo
        '<c/2+p>': '#4888bb',   // Pyramidal partial, near the blue w=3 directions
        '<c+a>': '#28a745',  // Green
    },
    cubicOrientations: {
        '100': '#007bff',    // Blue
        '110': '#c94c4c',    // Red/Crimson
        '111': '#28a745',    // Green
        '112': '#f59e0b',    // Amber
        '221': '#14b8a6',    // Teal
        'mixed': '#6f42c1',  // Purple
        'unknown': '#343a40', // Dark grey
    },
    character: {
        edge: '#28a745',     // Green
        mixed: '#007bff',    // Blue
        screw: '#dc3545',    // Red
    },
    vacancy: {
        clustered: '#8e7aa3', // Purple
        isolated: '#9b59b6',  // Magenta
    },
    background: '#f8f9fa',  // Light grey
};

/**
 * Get color for a specific orientation
 * For HCP: uses direction-specific colors, falls back to family colors
 * For Cubic: uses orientation-based colors
 */
export function getOrientationColor(
    displayOrientation?: string,
    displayFamily?: string,
    _structure: Structure = 'hcp'
): string {
    // Archived exports use both sign conventions for the same c-axis colour key.
    if (displayOrientation === '[0 0 0 -1]') displayOrientation = '[0 0 0 1]';
    // Try direction-specific color first (HCP)
    if (displayOrientation && HCP_DIRECTION_COLORS[displayOrientation]) {
        return HCP_DIRECTION_COLORS[displayOrientation];
    }

    // Try family color (HCP)
    if (displayFamily && displayFamily in DEFAULT_COLORS.hcpFamilies) {
        return DEFAULT_COLORS.hcpFamilies[displayFamily as keyof typeof DEFAULT_COLORS.hcpFamilies];
    }

    // Try cubic orientation color
    if (displayOrientation && displayOrientation in DEFAULT_COLORS.cubicOrientations) {
        return DEFAULT_COLORS.cubicOrientations[displayOrientation as keyof typeof DEFAULT_COLORS.cubicOrientations];
    }

    // Default fallback
    return DEFAULT_COLORS.cubicOrientations.unknown;
}

// Visibility state for UI controls
export interface VisibilityState {
    showAtoms?: boolean;
    showDefects: boolean;
    showBulkPoints: boolean;
    showBoundaryPoints: boolean;
    showLoops: boolean;
    showLines: boolean;
    /** Comparison views: show SAVI's own defect lines beside the DXA segments. */
    showSaviLines?: boolean;
    /** HCP composites: the half-step contact pieces behind a boundary step (evidence layer, off by default). */
    showContactEvidence?: boolean;
    /** HCP partial-mode tracks (measured dislocation lines), kept apart from the SIA defect lines. */
    showPartialTracks?: boolean;
    showContextOutlines?: boolean;
    hiddenLineSources?: readonly string[];
    fccPerfectOnly?: boolean; // Output selection; preserve all stored measurements.
    showHulls: boolean;
    showSIAs: boolean;
    showVacancies: boolean;
    orientationFilters: {
        '<a>': boolean;
        '<c>': boolean;
        '<c+a>': boolean;
        '100': boolean;
        '110': boolean;
        '111': boolean;
        '112': boolean;
        '221': boolean;
    };
    alloyFilters?: Record<string, boolean>; // Dynamic map for alloy types
}

// Appearance state for UI controls
export interface AppearanceState {
    atomOpacity?: number;
    atomSize?: number;
    /** A key of latticeAtoms.properties, 'type', 'uniform', or 'auto' (best available structure analysis). */
    atomColorMode?: string;
    atomColormap?: string;
    /** [min, max] for scalar properties; null resets to the automatic range. */
    atomRange?: [number, number] | null;
    scaleDefects: number;   // Multiplier for defect sizes
    scaleLoops: number;     // Multiplier for loop thickness
    scaleLines: number;     // Multiplier for line thickness
    minLoopComponentSize: number; // Hide loops smaller than this component size
    minLoopMaxDiameter: number;   // Hide loops smaller than this max diameter
    opacityBulk: number;    // Opacity for bulk/non-surviving points
    glowStrength: number;   // Strength of glow effects
    enableShadows: boolean; // Toggle shadows
    darkMode: boolean;      // Toggle dark mode (background)
    tooltipFollowMouse: boolean; // Toggle tooltip behavior
    showAxisMarkers: boolean;    // Toggle axis coordinate markers
    showBox: boolean;            // Toggle bounding box wireframe
    loopColorMode: 'orientation' | 'character'; // Loop coloring mode
    siaColorMode: 'orientation' | 'type' | 'cluster';       // SIA coloring mode
    cameraMode: 'perspective' | 'orthographic'; // Camera projection mode
}

// Clipping state for Volume Slicing
export interface ClippingState {
    enabled: boolean;
    minX: number;
    maxX: number;
    minY: number;
    maxY: number;
    minZ: number;
    maxZ: number;
}

// Style presets
export type StylePreset = 'publication' | 'presentation' | 'print';

// Manifest Item for lazy loading
export interface ManifestItem {
    fileName: string;
    index: number;
    id?: string;
    structure?: string;
    energy?: number;
    substrate?: string;
    potential?: string;
    nSia?: number;
    nVac?: number;
    nClustersI?: number;
    nClustersV?: number;
    maxClusterSizeI?: number;
    maxClusterSizeV?: number;
    xyzFile?: string;
}

// Manifest structure
export interface CascadeManifest {
    isManifest: boolean;
    basePath: string;
    items: ManifestItem[];
}

export const LATTICE_COLORS = [0x81909d, 0x63cba1, 0xe7b969, 0x73a7ed, 0xcb8cea, 0xe9868a, 0x6ad3d8, 0xe1ce80, 0xb9c2cf];

/** Name only a reported full FCC Burgers family. An orientation alone has no coefficient. */
export function fccBurgersLabel(family?: string, includeVector = true): string {
    if (!family || family === 'Unknown') return 'Unknown family';
    const notation = family.trim().replace('⟨', '<').replace('⟩', '>');
    const names: Record<string, string> = {
        '1/3<111>': 'Frank', '1/6<112>': 'Shockley', '1/2<110>': 'Perfect',
        '1/6<110>': 'Stair-rod', '1/3<100>': 'Hirth',
    };
    const name = names[notation] ?? 'Other';
    return includeVector || !names[notation] ? name + ' ' + notation.replace('<', '⟨').replace('>', '⟩') : name;
}

/** Count top-level contours per documented host. Fault-patch labels can be shared without a cluster. */
export function contourHosts(data: CascadeVizData) {
    const known = new Set(data.clusters.map(c => String(c.id)).filter(id => id !== '-1' && id !== ''));
    const counts = new Map<string, number>();
    let unassigned = 0;
    for (const loop of data.loops) {
        if (loop.isChild) continue;
        const id = String(loop.clusterId);
        if (known.has(id)) counts.set(id, (counts.get(id) ?? 0) + 1);
        else unassigned++;
    }
    return { counts, unassigned };
}

export function loopFinding(loops: Loop[], hosts: ReturnType<typeof contourHosts>): string {
    const count = loops.length;
    const result = `SAVI traced ${count} loop${count === 1 ? '' : 's'}`;
    if (count < 2) return result;
    if (hosts.unassigned === 0) {
        return result + (hosts.counts.size === 1 ? ' in the same defect cluster' : ` across ${hosts.counts.size} defect clusters`);
    }
    if (count === 2 && loops.some(l => l.lineSource === 'fault_patch') && loops.some(l => l.lineSource === 'fault_patch_inner')) {
        return result + ' (one outer, one inner)';
    }
    return result;
}

/** Family of a measured HCP partial from its Burgers type. */
export function hcpPartialFamily(burgersType?: string): string {
    const t = burgersType ?? '';
    return t.startsWith('1/3<10-10>') ? 'p' : t.startsWith('1/2<0001>') ? 'c/2' : t.startsWith('1/6<20-23>') ? 'c/2+p'
        : t.startsWith('1/3<11-23>') ? 'c+a' : t.startsWith('<0001>') ? 'c' : t.startsWith('1/3<11-20>') ? 'a' : t;
}

/** The loop's network in the partial view (the rim stretches that stay and the placed partials) is drawn at
 *  the weight of a loop contour; measured tracks that were not placed keep the lighter evidence weight. */
export const HCP_NETWORK_TUBE_RADIUS = 0.44;   // slim, as the composite rim pieces and the FCC partials
export const isHcpNetworkLine = (line: DislocationLine): boolean =>
    line.lineSource === 'hcp_rim' || (line.lineSource === 'hcp_partial' && Boolean(line.rimModel || line.network));
/** A line of the linked network of measured partials (HD-005): the reported line, shown with the loops. */
export const isHcpLinkedLine = (line: DislocationLine): boolean => line.lineSource === 'hcp_partial' && Boolean(line.network);
/** What the statistics count of the linked network: each counted line once (as savi_line_records). */
export function hcpLinkedRecords(lines: DislocationLine[]): Array<{ family: string; length: number }> {
    return lines.filter(line => isHcpLinkedLine(line) && line.network?.counted && !line.network.bridge)
        .map(line => ({ family: hcpPartialFamily(line.burgersType), length: line.length ?? 0 }));
}

/** A rim stretch of an HCP loop that stays drawn in the partial view is the loop's own line: it takes the loop's colour
 *  (family colour in a comparison, as LoopRenderer does; orientation colour otherwise). */
export function hcpRimRunColour(line: DislocationLine): string {
    const family = line.comparisonPrimitive ? hcpFamilyColour(hcpBurgersFamily(line)) : '';
    return family || getOrientationColor(line.displayOrientation, line.displayFamily, 'hcp');
}

export function rimCoversOutline(loop: Loop): boolean {
    const segments = loop.composite?.segments ?? [];
    if (loop.points.length < 2 || !segments.length) return false;
    // Match actual 3D edges of this contour, independent of traversal direction.
    // Six decimal places absorb arithmetic roundoff in the exported coordinates.
    const key = (p: number[]) => p.map(x => Math.round(x * 1e6)).join(',');
    const edge = (a: string, b: string) => a < b ? a + '/' + b : b + '/' + a;
    const covered = new Set<string>();
    for (const seg of segments) {
        if (seg.role === 'division') continue;
        const vertices = (seg.points ?? []).map(key);
        for (let i = 1; i < vertices.length; i++) covered.add(edge(vertices[i-1], vertices[i]));
    }
    const outline = loop.points.map(key);
    return covered.size > 0 && outline.every((p,i) => i === 0 || p === outline[i-1] || covered.has(edge(outline[i-1],p)));
}

/** HCP loops whose rim is drawn by placed partials and the rim stretches that stay (lines carrying `rimModel`, or of
 *  source 'hcp_rim'), so the plain contour is not drawn over them. */
export function hcpReplacedLoops(loops: Loop[], lines: DislocationLine[]): Set<Loop> {
    const keys = new Set<string>();
    for (const line of lines) {
        if (line.lineSource === 'hcp_partial' && line.rimModel) keys.add(`${line.rimModel.cluster}:${line.rimModel.loopIndex}`);
        else if (line.lineSource === 'hcp_rim') keys.add(`${line.clusterId}:${line.loopIndex}`);
    }
    return new Set(keys.size ? loops.filter(loop => keys.has(`${loop.clusterId}:${loop.loopIndex}`)) : []);
}
