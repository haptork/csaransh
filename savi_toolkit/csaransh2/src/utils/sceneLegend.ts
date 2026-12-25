import { isRobustSegment, compositeSegmentFamily, hcpBurgersFamily, isMixedComposite, hcpNotCollective, NOT_COLLECTIVE, directionBoundaryTier, directionBoundaryLabel, STEP_FAMILY_LABEL, loopMorphology, fccBurgersLabel, type Structure, NO_RIM_MEASUREMENT } from '../types';
import type { Scene, Mesh, InstancedMesh, Color } from 'three';
import type { AtomLegend, LegendEntry } from '../renderers/AtomRenderer';

/** Read the visible render objects, so the key follows the colours actually in use. */
export function sceneLegends(scene: Scene, siaMode: string, loopMode: string, character: Record<string, string>, structure?: Structure): AtomLegend[] {
    const sections = new Map<string, Map<string, LegendEntry>>();
    const details = new Map<LegendEntry, string>();
    scene.traverseVisible(object => {
        const { defects, loopData, lineData, compositeSegment } = object.userData;
        if (!defects?.length && !loopData && !lineData && !object.userData.fccEvidence) return;
        const mesh = object as Mesh, material = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
        if (!material || material.opacity === 0) return;
        const add = (title: string, label: string, color: string, symbol: LegendEntry['symbol'], detail = '') => {
            if (!sections.has(title)) sections.set(title, new Map());
            const entries = sections.get(title)!, key = label + color + symbol;
            if (!entries.has(key)) {
                const entry = { id: entries.size, label, color, count: 1, hidden: false, symbol };
                entries.set(key, entry); details.set(entry, detail);
            }
        };
        if (loopData && loopMode === 'character' && 'vertexColors' in material && material.vertexColors) {
            Object.entries(character).forEach(([label, color]) => add(loopData.isChild ? 'Child segments · character' : 'Loops · character', label[0].toUpperCase() + label.slice(1), color, loopData.isChild ? 'thin' : 'line'));
            return;
        }
        let color = ('color' in material ? material.color : null) as Color | null;
        if (!color) return;
        color = color.clone();
        const instanced = object as InstancedMesh;
        if (instanced.instanceColor) {
            const instance = color.clone(); instanced.getColorAt(0, instance); color.multiply(instance);
        }
        const hex = '#' + color.getHexString();
        const evidence = object.userData.fccEvidence;
        if (evidence) {
            const scale = evidence.candidateScale != null && evidence.candidateScale !== 1
                ? ' · candidate spans '+Math.round(100*evidence.candidateScale)+'%' : '';
            const state = evidence.layer==='Modeled Shockley sides' ? evidence.record.state : undefined;
            const style = state==='compact' ? ' · compact (one merged pipe)' : state==='spread' ? ' · spread (medium)' : state==='ribbon' ? ' · ribbon (thick)' : '';
            if (object.userData.symbol !== 'label') add('SAVI · ' + evidence.layer + (evidence.innerFlanks ? ' · inner flanks' : evidence.localField ? ' · local field' : evidence.bondCenters ? ' · bond centers' : '') + (evidence.innerFlanks ? '' : scale), evidence.layer==='Merged perfect sides' ? fccBurgersLabel(evidence.family)+' · merged ('+evidence.record.state+')' : evidence.family ? fccBurgersLabel(evidence.family)+style : evidence.layer, hex, state==='compact' ? 'thin' : object.userData.symbol);
            return;
        }
        const d = defects?.[0] ?? loopData ?? lineData;
        const orientation = d.displayOrientation || d.displayFamily || 'Unknown';
        if (object.userData.diffuseParentRim) {
            add('Disc boundary', 'diffuse two-layer rim · excluded from line length', hex, 'thin');
        } else if (object.userData.halfStepInterface) {
            add('Evidence · not counted', 'half-step contact · ' + (STEP_FAMILY_LABEL[object.userData.halfStepInterface.family] ?? object.userData.halfStepInterface.family), hex, 'thin');
        } else if (object.userData.boundaryStep) {
            add('Annotation · not counted', (STEP_FAMILY_LABEL[object.userData.boundaryStep.family] ?? object.userData.boundaryStep.family) + ' step · supported part of the fitted boundary', hex, 'line');
        } else if (object.userData.directionBoundary) {
            add('Annotation · not counted', directionBoundaryLabel(directionBoundaryTier(loopData) ?? 'unconstrained'), hex, 'thin');
        } else if (loopData?.smallUnread) {
            add('Context outline', 'too few atoms for a loop', hex, 'thin');
        } else if (loopData && hcpNotCollective(loopData)) {
            add(NOT_COLLECTIVE + ' · not counted', 'disordered cluster outline', hex, 'thin');
        } else if (compositeSegment) {
            const robust = isRobustSegment(compositeSegment);
            const suffix = compositeSegment.robust_class == null ? ' · stability unmeasured' : robust ? '' : ' · class not stable';
            add((loopData.comparisonMethod ? 'SAVI' : 'Rim segments') + ' · Burgers family', compositeSegmentFamily(compositeSegment) + suffix, hex, robust ? 'line' : 'thin');
        } else if (loopData?.isChild) {
            add('Child contours · not counted', isMixedComposite(loopData) ? 'composite outline' : structure === 'hcp' ? hcpBurgersFamily(loopData) : orientation, hex, 'thin');
        } else if (loopData && isMixedComposite(loopData) && loopData.composite?.segments?.length) {
            add('Composite outline · not counted', 'morphology outline', hex, 'thin');
        } else if (loopData && isMixedComposite(loopData)) {
            add(NO_RIM_MEASUREMENT, 'composite outline · not counted', hex, 'line');
        } else if (loopData && loopMorphology(loopData)) {
            add('Loop morphology', loopMorphology(loopData)!, hex, 'line');
        } else if (lineData?.lineSource === 'hcp_full_basal') {
            add('Measured SAVI open spans', 'a', hex, 'line');
        } else if (lineData?.lineSource === 'hcp_rim') {
            add('Loop rim · no pair of partials measured', lineData.burgersType ?? orientation, hex, 'line');
        } else if (lineData?.lineSource === 'hcp_partial') {
            add('Measured HCP partial spans', lineData.burgersType ?? orientation, hex, 'line');
        } else if (lineData?.lineSource === 'dxa') {
            add('DXA · Burgers family', structure === 'fcc' ? fccBurgersLabel(lineData.burgersType) : structure === 'hcp' && lineData.comparisonMethod ? hcpBurgersFamily(lineData) : lineData.burgersType ?? orientation, hex, lineData.comparisonMethod ? 'dashed' : 'thin');
        } else if (defects?.length) {
            const vacancy = d.type !== 'sia';
            const detail = object.userData.surviving === 'non-surviving' ? 'non-surviving' : object.userData.boundary === 'boundary' ? 'boundary' : 'bulk';
            if (siaMode === 'cluster') {
                const id = d.clusterLabel ?? d.clusterId;
                add('Defects · cluster', id == null || id === -1 ? (vacancy ? 'Unclustered vacancies' : 'Unclustered SIAs') : `Cluster ${id}`, hex, vacancy ? 'diamond' : 'circle', vacancy ? 'vacancies' : 'SIAs');
            } else if (vacancy) add('Vacancies', 'Vacancy', hex, 'diamond', detail);
            else if (siaMode === 'type') add('SIAs · atom type', d.atomTypeName || `Type ${d.atomType ?? 'unknown'}`, hex, 'circle', detail);
            else add('SIAs · orientation', orientation, hex, 'circle', detail);
        } else if (loopData && structure === 'fcc' && loopData.burgersType) {
            add('Loops by Burgers vector', fccBurgersLabel(loopData.burgersType), hex, 'line');
        } else add(loopData?.comparisonMethod ? 'SAVI · Burgers family' : loopData ? 'Loops · orientation' : 'Defect lines · orientation', loopData?.comparisonMethod && structure === 'hcp' ? hcpBurgersFamily(loopData) : orientation, hex, 'line');
    });
    return [...sections].map(([title, entries]) => {
        const rows = [...entries.values()];
        const duplicates = new Set(rows.filter(e => rows.some(other => other !== e && other.label === e.label)).map(e => e.label));
        rows.forEach(e => { if (duplicates.has(e.label) && details.get(e)) e.label += ` (${details.get(e)})`; });
        return { key: title, title, kind: 'categorical', entries: rows };
    });
}
