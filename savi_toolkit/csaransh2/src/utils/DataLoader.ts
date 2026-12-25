import type { CascadeVizData, CascadeManifest, DislocationLine } from '../types';

/**
 * Load and parse cascade visualization data from JSON
 */
export async function loadCascadeData(url: string): Promise<CascadeVizData | CascadeManifest> {
    try {
        const response = await fetch(url);
        if (!response.ok) {
            let detail = `${response.status} ${response.statusText}`;
            try { const body = await response.json(); if (typeof body.error === 'string') detail = body.error; } catch { /* retain HTTP status */ }
            throw new Error(`Failed to load data: ${detail}`);
        }

        const contentType = response.headers.get('content-type');
        if (contentType && contentType.includes('text/html')) {
            const text = await response.text();
            console.error(`Expected JSON but received HTML for ${url}:`, text.substring(0, 100));
            throw new Error(`Failed to load data: Server returned HTML instead of JSON (likely 404 or path error) for ${url}`);
        }

        try {
            const data = await response.json();
            
            // Check if manifest
            if (isManifest(data)) {
                return data as CascadeManifest;
            }

            return validateAndTransform(data);
        } catch (e) {
            if (e instanceof SyntaxError && e.message.includes('<')) {
                throw new Error(`Invalid JSON received for ${url} (likely HTML response)`);
            }
            throw e;
        }
    } catch (error) {
        console.error('Error loading cascade data:', error);
        throw error;
    }
}

/**
 * Load detailed data for a single cascade from a manifest item
 */
export async function loadCascadeDetail(baseUrl: string, filename: string): Promise<CascadeVizData> {
    // Construct URL handling trailing slashes
    const separator = baseUrl.endsWith('/') ? '' : '/';
    const url = `${baseUrl}${separator}${filename}`;
    return loadCascadeData(url) as Promise<CascadeVizData>;
}

function isManifest(data: any): boolean {
    return data && data.isManifest === true && Array.isArray(data.items);
}

/**
 * Validate and transform raw JSON to CascadeVizData
 */
export function validateAndTransform(raw: unknown): CascadeVizData {
    if (!raw) {
        throw new Error('Invalid cascade data: null or undefined');
    }

    // Handle array input (take the first frame - index 0)
    let dataToProcess = raw;
    if (Array.isArray(raw)) {
        if (raw.length === 0) {
            throw new Error('Invalid cascade data: empty array');
        }
        dataToProcess = raw[0];
        console.log(`Loaded cascade data from array (using frame 0 of ${raw.length} frames)`);
    }

    if (typeof dataToProcess !== 'object') {
        throw new Error('Invalid cascade data: expected object');
    }

    const data = dataToProcess as Record<string, unknown>;

    // Validate required fields
    if (!data.structure || typeof data.structure !== 'string') {
        throw new Error('Invalid cascade data: missing structure');
    }
    if (!data.boxSize || !Array.isArray(data.boxSize)) {
        throw new Error('Invalid cascade data: missing boxSize');
    }
    if (!data.defects || !Array.isArray(data.defects)) {
        throw new Error('Invalid cascade data: missing defects array');
    }

    const hcpPartialAnalysis = data.hcpPartialAnalysis as CascadeVizData['hcpPartialAnalysis'];
    const savedLines = (data.lines as DislocationLine[]) || [];
    const loops = (data.loops as CascadeVizData['loops']) || [];
    const context = new Set(loops.filter(l => l.smallUnread || l.collective?.verdict === 'not collective')
        .map(l => `${l.clusterId}:${l.loopIndex}`));
    const lines = data.structure === 'fcc' ? savedLines.map(line => {
        const family = line.lineSource === 'dxa' && orientation(line.burgersType);
        return family ? {...line, displayFamily: family, displayOrientation: family} : line;
    }) : data.structure === 'hcp' ? restoreContextTracks(savedLines, context, hcpPartialAnalysis) : savedLines;
    const rawComparison = data.comparison as Record<string, unknown> | undefined;
    const overlay = rawComparison && (rawComparison.version === 1 || (rawComparison.loops === 'SAVI' && rawComparison.lines === 'DXA'));
    const dxa = lines.filter(line => line.lineSource === 'dxa');
    const comparison: CascadeVizData['comparison'] = overlay ? {
        version: 1, name: String(rawComparison.name || 'Cmp viz'),
        key: String(rawComparison.key || data.id || data.xyzFile || ''),
        pairIndex: Number(rawComparison.pairIndex ?? 0),
        sourceIndex: Number(rawComparison.sourceIndex ?? rawComparison.sourceFrame ?? data.frameIndex ?? 0),
        verified: String(rawComparison.verified || 'saved paired exports'),
        saviContours: loops.filter(loop => !loop.isChild).length,
        dxaSegments: dxa.length,
        dxaClosed: dxa.every(line => typeof line.closed === 'boolean') ? dxa.filter(line => line.closed).length : null,
        sources: Array.isArray(rawComparison.sources) ? rawComparison.sources as NonNullable<CascadeVizData['comparison']>['sources'] : [],
    } : undefined;
    return {
        comparison,
        fccDisplacementField: data.fccDisplacementField as CascadeVizData['fccDisplacementField'],
        rimJunctions: data.rimJunctions as CascadeVizData['rimJunctions'],
        fccRimFaultContent: data.fccRimFaultContent as CascadeVizData['fccRimFaultContent'],
        faultStructures: data.faultStructures as CascadeVizData['faultStructures'],
        faultTetrahedra: data.faultTetrahedra as CascadeVizData['faultTetrahedra'],
        freeFaultStrips: data.freeFaultStrips as CascadeVizData['freeFaultStrips'],
        fccClosure: data.fccClosure as CascadeVizData['fccClosure'],

        saviPrimitives: data.structure === 'hcp' && Array.isArray(data.saviPrimitives)
            ? restoreContextTracks(data.saviPrimitives as DislocationLine[], context, hcpPartialAnalysis)
            : data.saviPrimitives as CascadeVizData['saviPrimitives'],
        benchmark: data.benchmark as CascadeVizData['benchmark'],
        analysisAvailability: data.analysisAvailability as CascadeVizData['analysisAvailability'],
        confidenceView: data.confidenceView as CascadeVizData['confidenceView'],
        hcpComplexes: data.hcpComplexes as CascadeVizData['hcpComplexes'],
        hcpPartialAnalysis,
        id: data.id as string | undefined,
        structure: data.structure as 'bcc' | 'fcc' | 'hcp',
        boxSize: data.boxSize as [number, number, number],
        boxOrigin: data.boxOrigin as CascadeVizData['boxOrigin'],
        cellCorners: data.cellCorners as CascadeVizData['cellCorners'],
        latticeAtoms: data.latticeAtoms as CascadeVizData['latticeAtoms'],
        atomTypeMap: data.atomTypeMap as CascadeVizData['atomTypeMap'],
        xyzFile: data.xyzFile as string | undefined,
        frameIndex: typeof data.frameIndex === 'number' ? data.frameIndex : undefined,
        timestep: typeof data.timestep === 'number' ? data.timestep : undefined,
        analyses: data.analyses as CascadeVizData['analyses'],
        latticeConst: (data.latticeConst as number) || 3.0,
        latticeConstC: data.latticeConstC as number | undefined,
        nSia: (data.nSia as number) || 0,
        nVac: (data.nVac as number) || 0,

        // Additional metadata
        substrate: data.substrate as string | undefined,
        potential: data.potential as string | undefined,
        energy: data.energy as number | undefined,
        author: data.author as string | undefined,

        // Cluster statistics
        nClustersI: data.nClustersI as number | undefined,
        nClustersV: data.nClustersV as number | undefined,
        maxClusterSizeI: data.maxClusterSizeI as number | undefined,
        maxClusterSizeV: data.maxClusterSizeV as number | undefined,
        inClusterI: data.inClusterI as number | undefined,
        inClusterV: data.inClusterV as number | undefined,
        boundaryDefects: data.boundaryDefects as number | undefined,

        defects: data.defects as CascadeVizData['defects'],
        loops: comparison ? loops.map(loop => ({...loop, comparisonMethod: 'savi'})) : loops,
        lines: comparison ? lines.map(line => line.lineSource === 'dxa' ? {...line, comparisonMethod: 'dxa'} : line) : data.structure === 'hcp' ? hcpPartialLines(lines, hcpPartialAnalysis) : lines,
        clusters: (data.clusters as CascadeVizData['clusters']) || [],
        hulls: data.hulls as CascadeVizData['hulls'] | undefined,
    };
}

/** Older records may have projected measured field tracks onto a context outline. */
function restoreContextTracks(lines: DislocationLine[], context: Set<string>, analysis: CascadeVizData['hcpPartialAnalysis']): DislocationLine[] {
    if (!context.size) return lines;
    const restored = new Set<DislocationLine['partialId']>();
    const result: DislocationLine[] = [];
    for (const line of lines) {
        if (line.lineSource === 'hcp_rim' && context.has(`${line.clusterId}:${line.loopIndex}`)) continue;
        const model = line.rimModel;
        if (line.lineSource !== 'hcp_partial' || !model || !context.has(`${model.cluster}:${model.loopIndex}`)) {
            result.push(line);
            continue;
        }
        if (line.measuredPoints?.length) {
            const { rimModel, length, ...raw } = line;
            result.push({ ...raw, mainPoints: line.measuredPoints, closed: false, displayDescription: 'Measured HCP field track' });
        } else {
            restored.add(line.partialId);
        }
        for (const id of model.line_ids ?? []) if (id !== line.partialId) restored.add(id);
    }
    if (restored.size && analysis?.branches) {
        const present = new Set(result.filter(l => l.lineSource === 'hcp_partial').map(l => l.partialId));
        const branches = analysis.branches.filter(b => restored.has(b.line_id) && !present.has(b.line_id));
        result.push(...hcpPartialLines([], { branches }));
    }
    return result;
}

/** Keep exported lines and attach their native diagnostics by span ID. Older exports may only contain branch records. */
function hcpPartialLines(lines: DislocationLine[], analysis: CascadeVizData['hcpPartialAnalysis']): DislocationLine[] {
    if (!Array.isArray(analysis?.branches)) return lines;
    const branches = analysis.branches;
    const byId = new Map(branches.filter(branch => branch.line_id != null).map(branch => [branch.line_id, branch]));
    if (lines.some(line => line.lineSource === 'hcp_partial')) {
        return lines.map(line => {
            const partialBranch = line.lineSource === 'hcp_partial' ? byId.get(line.partialId) : undefined;
            return partialBranch ? { ...line, partialBranch } : line;
        });
    }

    const finiteTriplet = (p: unknown): p is [number, number, number] =>
        Array.isArray(p) && p.length === 3 && p.every(Number.isFinite);
    const spans: DislocationLine[] = [];
    for (const branch of branches) {
        const points = branch.points, vector = branch.burgers_vector;
        if (branch.closed !== false || !Array.isArray(points) || points.length < 2 ||
            !points.every(finiteTriplet) || !finiteTriplet(vector)) continue;
        const family = branch.burgers_type || branch.kind || 'partial';
        spans.push({
            lineType: 'free', lineSource: 'hcp_partial', closed: false, mainPoints: points,
            partialId: branch.line_id, partialBranch: branch, burgersVector: vector,
            burgersType: family, burgersMagnitude: Math.hypot(...vector), displayOrientation: family,
        });
    }
    return [...lines, ...spans];
}

/**
 * Create an embedded data URL from CascadeVizData
 */
export function createDataURL(data: CascadeVizData): string {
    const json = JSON.stringify(data);
    return `data:application/json;base64,${btoa(json)}`;
}

export function orientation(family?: string) {
    return family?.match(/[<⟨](100|110|111|112|221)[>⟩]/)?.[1];
}
