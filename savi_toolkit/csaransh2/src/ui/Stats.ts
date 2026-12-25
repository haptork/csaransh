import type { CascadeVizData, Defect } from '../types';
import { getOrientationColor, ATOM_TYPE_COLORS, isMixedComposite, loopMorphology, hcpReadingLabel, contourHosts, fccBurgersLabel, loopFinding, hcpCountedRecords, hcpLinkedRecords, hcpLoopSummary, hcpBurgersFamily, hcpFamilyColour, HCP_FAMILY_COLOURS, HCP_UNASSIGNED, hcpUnmeasuredComposite, NO_RIM_MEASUREMENT, hcpUncounted } from '../types';
import { comparisonShade, readableOnBar } from '../utils/comparisonStyle';
import { escapeHtml } from '../utils/escapeHtml';
import './styles.css';

/**
 * Statistics panel showing cascade summary at bottom of screen
 */
export class StatsPanel {
    private panel: HTMLElement;

    constructor(container: HTMLElement) {
        this.panel = this.createPanel();
        container.appendChild(this.panel);
        this.setupEventListeners();
    }

    private createPanel(): HTMLElement {
        const panel = document.createElement('div');
        panel.id = 'stats-panel';
        panel.className = 'stats-panel';
        panel.innerHTML = '<div class="stats-content">Loading...</div>';
        return panel;
    }

    private setupEventListeners(): void {
        // Event delegation for expandable sections
        this.panel.addEventListener('click', (e) => {
            const target = e.target as HTMLElement;
            const expandable = target.closest('.stat-expandable') as HTMLElement;

            if (expandable) {
                const detailId = expandable.getAttribute('data-detail-id');

                if (detailId) {
                    const detail = document.getElementById(detailId);

                    if (detail) {
                        const wasVisible = detail.classList.contains('visible');

                        // Close all other details
                        document.querySelectorAll('.stat-detail.visible').forEach(d => {
                            if (d.id !== detailId) {
                                d.classList.remove('visible');
                            }
                        });
                        document.querySelectorAll('.stat-expandable.expanded').forEach(e => {
                            if (e !== expandable) {
                                e.classList.remove('expanded');
                            }
                        });

                        // Toggle current detail
                        detail.classList.toggle('visible');
                        expandable.classList.toggle('expanded');

                        // Position the tooltip right above the trigger
                        if (!wasVisible) {
                            const rect = expandable.getBoundingClientRect();
                            detail.style.left = `${Math.max(4, Math.min(rect.left, window.innerWidth - detail.offsetWidth - 4))}px`;
                            detail.style.bottom = `${window.innerHeight - rect.top + 8}px`;
                        }
                    }
                }
            }
        });
    }

    private normalizeLoopType(loopType?: string): 'vacancy' | 'interstitial' | 'other' {
        if (loopType === 'vacancy') return 'vacancy';
        if (loopType === 'interstitial') return 'interstitial';
        return 'other';
    }

    private formatLineSource(lineSource?: string): string {
        if (lineSource === 'fault_patch') return 'Outer fault rim';
        if (lineSource === 'fault_patch_inner') return 'Inner fault rim';
        if (lineSource === 'frank_jump') return 'Frank displacement jump';
        if (lineSource === 'vac_triad') return 'Vac-Triad';
        if (lineSource === 'collective_density') return 'Collective c contour';
        if (lineSource === 'triad') return 'Triad';
        if (lineSource === 'threshold') return 'Threshold';
        return lineSource || 'N/A';
    }

    private titleCase(value: string): string {
        if (!value) return 'N/A';
        return value.charAt(0).toUpperCase() + value.slice(1);
    }

    private getBurgersType(item: { displayFamily?: string; burgersType?: string; burgers_type?: string }): string {
        return item.burgersType || item.burgers_type || item.displayFamily || 'Unknown';
    }

    private getBurgersMagnitude(item: { burgersMagnitude?: number; burgers_magnitude?: number }): number | null {
        const mag = item.burgersMagnitude ?? item.burgers_magnitude;
        return typeof mag === 'number' && Number.isFinite(mag) ? mag : null;
    }

    update(data: CascadeVizData | null): void {
        if (!data) {
            this.panel.querySelector('.stats-content')!.innerHTML = 'No data loaded';
            return;
        }


        // Calculate statistics from defects array
        const allDefects = data.defects || [];
        const sias = allDefects.filter((d: Defect) => d.type === 'sia');
        
        const survivingSiaObjects = sias.filter((s: Defect) => s.isSurviving);
        const survivingSIAs = survivingSiaObjects.length;
        
        // HCP: contours drawn but counting no line (disordered clusters, too few atoms, a basal fault outline shown
        // with its parent loop) are named apart, as in the statistics (savi_line_records); FCC has none of these.
        const drawnLoops = data.loops.filter(loop => !loop.isChild);
        const countedLoops = drawnLoops.filter(loop => !hcpUncounted(loop));
        const uncounted = new Map<string, { count: number; length: number }>();
        for (const loop of drawnLoops) {
            const why = hcpUncounted(loop);
            if (!why) continue;
            const v = uncounted.get(why) ?? { count: 0, length: 0 };
            v.count += 1; v.length += loop.length || 0; uncounted.set(why, v);
        }
        const uncountedHtml = [...uncounted].map(([why, v]) => `<div class="stat-group small"><span class="stat-label">${escapeHtml(why)}:</span><span class="stat-value">${v.count} outline${v.count === 1 ? '' : 's'} (${v.length.toFixed(1)} Å), not counted as loops</span></div>`).join('');
        const totalLoops = countedLoops.length;
        const populationsAvailable = data.analysisAvailability?.savi !== false;
        const fcc = data.structure === 'fcc' && populationsAvailable;
        const hosts = fcc ? contourHosts(data) : null;
        const expected = data.benchmark?.expected_loops;
        const survivingVacs = allDefects.filter(d => d.type === 'vacancy' && d.isSurviving).length;
        const partialSpans = data.lines.filter(line => line.lineSource === 'hcp_partial').length;
        const dxa = data.lines.filter(line => line.lineSource === 'dxa');
        const closureKnown = dxa.every(line => typeof line.closed === 'boolean');

        const vacLoops = countedLoops.filter(loop => this.normalizeLoopType(loop.loopType) === 'vacancy').length;
        const intLoops = countedLoops.filter(loop => this.normalizeLoopType(loop.loopType) === 'interstitial').length;

        const clusterVacancySize: Record<string, number> = {};
        data.lines.forEach(line => {
            if (!line.clusterId) return;
            if (line.lineSource !== 'vac_triad') return;
            const count = line.defectCount ?? 0;
            clusterVacancySize[line.clusterId] = (clusterVacancySize[line.clusterId] || 0) + count;
        });

        // Alloy composition for surviving SIAs
        const alloyCounts: Record<string, {count: number, color: string}> = {};
        survivingSiaObjects.forEach(sia => {
            if (sia.atomTypeName) {
                if (!alloyCounts[sia.atomTypeName]) {
                     const color = (sia.atomType && ATOM_TYPE_COLORS[sia.atomType]) 
                        ? ATOM_TYPE_COLORS[sia.atomType] 
                        : '#fff';
                    alloyCounts[sia.atomTypeName] = { count: 0, color };
                }
                alloyCounts[sia.atomTypeName].count++;
            }
        });

        // SIA orientation distribution by family and direction
        const siaByFamily: Record<string, number> = {};
        const siaByDirection: Record<string, { count: number; family: string }> = {};
        sias.filter((s: Defect) => s.isSurviving).forEach((sia: Defect) => {
            const family = sia.displayFamily;
            const direction = sia.displayOrientation;

            if (family && family !== 'Unknown') {
                siaByFamily[family] = (siaByFamily[family] || 0) + 1;
            }

            if (direction && direction !== 'Unknown') {
                if (!siaByDirection[direction]) {
                    siaByDirection[direction] = { count: 0, family: family || 'Unknown' };
                }
                siaByDirection[direction].count += 1;
            }
        });

        // Loop orientation distribution by family and total length
        const loopsByFamily: Record<string, { count: number; totalLength: number; totalMagnitude: number; withMagnitude: number }> = {};
        const loopsByDirection: Record<string, { count: number; totalLength: number; family: string }> = {};
        const loopsByBurgers: Record<string, { count: number; totalLength: number; totalMagnitude: number; withMagnitude: number }> = {};
        countedLoops.forEach(loop => {
            const mixed = isMixedComposite(loop);
            const family = mixed ? undefined : loop.displayFamily;
            const direction = mixed ? undefined : loop.displayOrientation;
            const length = loop.length || 0;
            const bType = hcpReadingLabel(loop) ?? (isMixedComposite(loop) ? 'Mixed' : this.getBurgersType(loop));
            const bMag = mixed || hcpReadingLabel(loop) ? null : this.getBurgersMagnitude(loop);

            if (family && family !== 'Unknown') {
                if (!loopsByFamily[family]) {
                    loopsByFamily[family] = { count: 0, totalLength: 0, totalMagnitude: 0, withMagnitude: 0 };
                }
                loopsByFamily[family].count += 1;
                loopsByFamily[family].totalLength += length;
            }

            if (fcc || (bType && bType !== 'Unknown')) {
                if (!loopsByBurgers[bType]) {
                    loopsByBurgers[bType] = { count: 0, totalLength: 0, totalMagnitude: 0, withMagnitude: 0 };
                }
                loopsByBurgers[bType].count += 1;
                loopsByBurgers[bType].totalLength += length;
                if (bMag !== null) {
                    loopsByBurgers[bType].totalMagnitude += bMag;
                    loopsByBurgers[bType].withMagnitude += 1;
                }
            }

            if (direction && direction !== 'Unknown') {
                if (!loopsByDirection[direction]) {
                    loopsByDirection[direction] = { count: 0, totalLength: 0, family: family || 'Unknown' };
                }
                loopsByDirection[direction].count += 1;
                loopsByDirection[direction].totalLength += length;
            }
        });

        // Build stats HTML
        let statsHtml = `
      <div class="stat-group stat-expandable" data-detail-id="structure-detail">
        <span class="stat-label">Structure:</span>
        <span class="stat-value">${data.structure.toUpperCase()}</span>
      </div>
      <div class="stat-group stat-expandable" data-detail-id="sia-stats-detail">
        <span class="stat-label">Surviving SIAs:</span>
        <span class="stat-value highlight-green">${populationsAvailable ? survivingSIAs : '—'}</span>
      </div>
      <div class="stat-group">
        <span class="stat-label">Surviving vacancies:</span>
        <span class="stat-value">${populationsAvailable ? survivingVacs : '—'}</span>
      </div>
      ${!fcc && typeof expected === 'number' && data.structure === 'fcc' ? `<div class="stat-group"><span class="stat-label">Loops in input:</span> <span class="stat-value">${expected}</span></div>` : ''}
      ${!fcc ? `<div class="stat-group stat-expandable" data-detail-id="loops-list-detail">
        <span class="stat-label">${data.comparison ? 'SAVI contours' : 'Loops'}:</span>
        <span class="stat-value">${populationsAvailable ? totalLoops : '—'}</span>
      </div>
      <div class="stat-group">
        <span class="stat-label">Vacancy Loops:</span>
        <span class="stat-value">${populationsAvailable ? vacLoops : '—'}</span>
      </div>
      <div class="stat-group">
        <span class="stat-label">Interstitial Loops:</span>
        <span class="stat-value">${populationsAvailable ? intLoops : '—'}</span>
      </div>` : ''}
    `;

        if (hosts) {
            const input = typeof expected === 'number' ? `${expected} loop${expected === 1 ? '' : 's'} in the input · ` : '';
            statsHtml = `<div class="loop-summary"><button type="button" class="stat-expandable loop-summary-button" data-detail-id="loops-list-detail">
                <span class="stat-label">${input}${loopFinding(countedLoops, hosts)}</span></button></div>` + statsHtml;
        }

        const morphologies = new Map<string, number>();
        for (const loop of countedLoops) {
            const morphology = loopMorphology(loop);
            if (morphology) morphologies.set(morphology, (morphologies.get(morphology) ?? 0) + 1);
        }
        if (morphologies.size) {
            const counts = [...morphologies].map(([label, count]) => escapeHtml(label) + ' × ' + count);
            statsHtml += `<div class="stat-group"><span class="stat-label">Loop morphology:</span><span class="stat-value">${counts.join(' · ')}</span></div>`;
        }
        const fullBasal = (data.comparison ? data.saviPrimitives ?? [] : data.lines)
            .filter(line => line.lineSource === 'hcp_full_basal').length;
        if (fullBasal) {
            statsHtml += `<div class="stat-group"><span class="stat-label">Open basal a spans:</span><span class="stat-value">${fullBasal}</span></div>`;
        }
        if (partialSpans || data.hcpPartialAnalysis?.branches) {
            statsHtml += `<div class="stat-group"><span class="stat-label">Signed partial spans:</span><span class="stat-value">${partialSpans}</span></div>`;
        }
        if (dxa.length || data.analysisAvailability?.dxa) {
            const closed = closureKnown ? dxa.filter(line => line.closed).length : '—';
            statsHtml += `<div class="stat-group"><span class="stat-label">DXA segments:</span><span class="stat-value">${dxa.length} (${closed} closed)</span></div>`;
        }
        if (data.hcpComplexes?.length) {
            const supported = data.hcpComplexes.reduce((n, complex) => n + complex.context_significant_contours, 0);
            statsHtml += `<div class="stat-group"><span class="stat-label">Context-significant contours:</span><span class="stat-value">${supported}</span></div>`;
        }
        if (data.latticeAtoms) {
            statsHtml += `<div class="stat-divider"></div><div class="stat-group"><span class="stat-label">Lattice atoms:</span><span class="stat-value">${data.latticeAtoms.positions.length.toLocaleString()}</span></div>`;
        }

        // SIA distribution by family (expandable)
        if (Object.keys(siaByFamily).length > 0) {
            statsHtml += '<div class="stat-divider"></div>';
            statsHtml += '<div class="stat-group stat-expandable" data-detail-id="sia-detail"><span class="stat-label">SIA directions</span></div>';
            for (const [family, count] of Object.entries(fcc ? {} : siaByFamily)) {
                const escapedFamily = family.replace(/</g, '&lt;').replace(/>/g, '&gt;');
                const color = readableOnBar(getOrientationColor(undefined, family, data.structure));
                statsHtml += `<div class="stat-group small"><span class="stat-label">${escapedFamily}:</span><span class="stat-value" style="color: ${color}; font-weight: 600;">${count}</span></div>`;
            }
        }

        // HCP comparison frames and frames with composites: the lines the statistics count, by Burgers family.
        // An ordinary contour counts once, a composite as its saved rim segments; children are listed apart.
        // The linked network of measured partial lines (HD-005) is counted line by line, each once.
        const linked = data.structure === 'hcp' ? hcpLinkedRecords(data.comparison ? data.saviPrimitives ?? [] : data.lines) : [];
        const hcpFamilies = data.structure === 'hcp' && populationsAvailable && (Boolean(data.comparison) || linked.length > 0 || countedLoops.some(loop => isMixedComposite(loop)));
        if (hcpFamilies) {
            const section = (title: string, records: Array<{ family: string; length: number }>, shade: (hex: string) => string, unit: string, partial = false) => {
                const byFamily = new Map<string, { count: number; length: number }>();
                for (const r of records) {
                    const v = byFamily.get(r.family) ?? { count: 0, length: 0 };
                    v.count += 1; v.length += r.length || 0; byFamily.set(r.family, v);
                }
                const order = [...Object.keys(HCP_FAMILY_COLOURS).filter(k => k !== HCP_UNASSIGNED), ...[...byFamily.keys()].filter(k => !(k in HCP_FAMILY_COLOURS)), HCP_UNASSIGNED];
                let html = `<div class="stat-divider"></div><div class="stat-group"><span class="stat-label">${title}</span></div>`;
                for (const family of order) {
                    const v = byFamily.get(family);
                    if (!v) continue;
                    const color = shade(hcpFamilyColour(family));
                    html += `<div class="stat-group small"><span class="stat-label">${escapeHtml(family)}:</span><span class="stat-value" style="color: ${color}; font-weight: 600;">${v.count} (${v.length.toFixed(1)} Å)</span></div>`;
                }
                const total = records.reduce((n, r) => n + (r.length || 0), 0);
                return html + `<div class="stat-group small"><span class="stat-label">${partial ? 'Measured part:' : 'Total:'}</span><span class="stat-value">${records.length} ${unit} (${total.toFixed(1)} Å)</span></div>`;
            };
            const lighter = (hex: string) => comparisonShade(comparisonShade(hex));   // readable on the dark bar
            // A parent composite without saved rim segments has no measurement: it is named, its outline length is
            // given as geometry only, and the frame total is then not complete.
            const unmeasured = countedLoops.filter(hcpUnmeasuredComposite);
            statsHtml += section('SAVI by Burgers family', [...countedLoops.flatMap(hcpCountedRecords), ...linked], lighter, 'lines', unmeasured.length > 0);
            if (unmeasured.length) {
                statsHtml += `<div class="stat-group small"><span class="stat-label">${NO_RIM_MEASUREMENT}:</span><span class="stat-value">${unmeasured.length} composite${unmeasured.length === 1 ? '' : 's'} (outline ${unmeasured.reduce((n, l) => n + (l.length || 0), 0).toFixed(1)} Å, not counted) · frame total unavailable</span></div>`;
            }
            statsHtml += uncountedHtml;
            const childLoops = data.loops.filter(loop => loop.isChild);
            if (childLoops.length) {
                statsHtml += `<div class="stat-group small"><span class="stat-label">Child contours, not counted:</span><span class="stat-value">${childLoops.length} (${childLoops.reduce((n, l) => n + (l.length || 0), 0).toFixed(1)} Å)</span></div>`;
            }
            if (dxa.length) {
                statsHtml += section('DXA by Burgers family', dxa.map(line => ({ family: hcpBurgersFamily(line), length: Number(line.length) || 0 })), lighter, 'segments');
            }
        }

        // Loop distribution (expandable)
        if (!hcpFamilies && Object.keys(loopsByBurgers).length > 0) {
            statsHtml += '<div class="stat-divider"></div>';
            statsHtml += `<div class="stat-group stat-expandable" data-detail-id="loop-detail"><span class="stat-label">${fcc ? 'Loop lengths' : 'Loops by Burgers'}</span></div>`;
            for (const [family, info] of Object.entries(loopsByBurgers)) {
                if (fcc) {
                    statsHtml += `<div class="stat-group small"><span class="stat-label">${info.count} ${escapeHtml(fccBurgersLabel(family, false))}</span> <span class="stat-value">${info.totalLength.toFixed(2)} Å${info.count > 1 ? ' total' : ''}</span></div>`;
                    continue;
                }
                const escapedFamily = family.replace(/</g, '&lt;').replace(/>/g, '&gt;');
                const color = readableOnBar(getOrientationColor(undefined, family, data.structure));
                const mag = info.withMagnitude > 0 ? (info.totalMagnitude / info.withMagnitude).toFixed(3) : null;
                statsHtml += `<div class="stat-group small"><span class="stat-label">${escapedFamily}:</span><span class="stat-value" style="color: ${mag === null ? 'var(--text-primary)' : color}; font-weight: 600;">${info.count} (${info.totalLength.toFixed(1)} Å${mag !== null ? `, |b|=${mag} Å` : ''})</span></div>`;
            }
            statsHtml += uncountedHtml;
        } else if (!hcpFamilies && uncountedHtml) {
            statsHtml += '<div class="stat-divider"></div>' + uncountedHtml;   // no loop counted: the outlines are still named
        }

        this.panel.querySelector('.stats-content')!.innerHTML = statsHtml;

        // Remove old tooltips if they exist
        ['structure-detail', 'sia-stats-detail', 'loops-list-detail', 'sia-detail', 'loop-detail'].forEach(id => {
            const old = document.getElementById(id);
            if (old) old.remove();
        });

        // Create Structure detail tooltip
        const structureDetail = document.createElement('div');
        structureDetail.id = 'structure-detail';
        structureDetail.className = 'stat-detail';
        let structureHtml = '<div class="stat-detail-header">Cascade Info:<button class="stat-detail-close" onclick="document.getElementById(\'structure-detail\').classList.remove(\'visible\'); document.querySelector(\'[data-detail-id=structure-detail]\').classList.remove(\'expanded\');">&times;</button></div>';
        structureHtml += `<div class="stat-group small"><span class="stat-label">Substrate:</span><span class="stat-value">${data.substrate || 'N/A'}</span></div>`;
        if (data.potential && data.potential.toLowerCase() !== 'unknown') {
            structureHtml += `<div class="stat-group small"><span class="stat-label">Potential:</span><span class="stat-value">${data.potential}</span></div>`;
        }
        structureHtml += `<div class="stat-group small"><span class="stat-label">Box:</span><span class="stat-value">${data.boxSize[0].toFixed(1)} × ${data.boxSize[1].toFixed(1)} × ${data.boxSize[2].toFixed(1)} Å</span></div>`;
        structureHtml += `<div class="stat-group small"><span class="stat-label">Lattice a:</span><span class="stat-value">${data.latticeConst.toFixed(3)} Å</span></div>`;
        if (data.latticeConstC) {
            structureHtml += `<div class="stat-group small"><span class="stat-label">Lattice c:</span><span class="stat-value">${data.latticeConstC.toFixed(3)} Å</span></div>`;
        }
        if (data.energy) {
            structureHtml += `<div class="stat-group small"><span class="stat-label">Energy:</span><span class="stat-value">${data.energy.toFixed(1)} keV</span></div>`;
        }
        if (data.author) {
            structureHtml += `<div class="stat-group small"><span class="stat-label">Author:</span><span class="stat-value">${data.author}</span></div>`;
        }
        structureDetail.innerHTML = structureHtml;
        document.body.appendChild(structureDetail);

        // Create SIA statistics detail tooltip
        const siaStatsDetail = document.createElement('div');
        siaStatsDetail.id = 'sia-stats-detail';
        siaStatsDetail.className = 'stat-detail';
        let siaStatsHtml = '<div class="stat-detail-header">Defect Statistics:<button class="stat-detail-close" onclick="document.getElementById(\'sia-stats-detail\').classList.remove(\'visible\'); document.querySelector(\'[data-detail-id=sia-stats-detail]\').classList.remove(\'expanded\');">&times;</button></div>';
        siaStatsHtml += `<div class="stat-group small"><span class="stat-label">Boundary Defects:</span><span class="stat-value">${data.boundaryDefects || 0}</span></div>`;
        siaStatsHtml += `<div class="stat-group small"><span class="stat-label">SIA Clusters:</span><span class="stat-value">${data.nClustersI || 0}</span></div>`;
        siaStatsHtml += `<div class="stat-group small"><span class="stat-label">Vac Clusters:</span><span class="stat-value">${data.nClustersV || 0}</span></div>`;
        siaStatsHtml += `<div class="stat-group small"><span class="stat-label">Max SIA Cluster:</span><span class="stat-value">${data.maxClusterSizeI || 0}</span></div>`;
        siaStatsHtml += `<div class="stat-group small"><span class="stat-label">Max Vac Cluster:</span><span class="stat-value">${data.maxClusterSizeV || 0}</span></div>`;
        siaStatsHtml += `<div class="stat-group small"><span class="stat-label">In SIA Clusters:</span><span class="stat-value">${data.inClusterI || 0}</span></div>`;
        siaStatsHtml += `<div class="stat-group small"><span class="stat-label">In Vac Clusters:</span><span class="stat-value">${data.inClusterV || 0}</span></div>`;
        
        // Append alloy composition if available
        if (Object.keys(alloyCounts).length > 0) {
            siaStatsHtml += '<div class="stat-divider" style="margin: 8px 0; border-top: 1px solid #444;"></div>';
            siaStatsHtml += '<div class="stat-detail-header" style="font-size: 0.9em; margin-bottom: 4px;">Alloy Composition:</div>';
            for (const [name, info] of Object.entries(alloyCounts)) {
                siaStatsHtml += `<div class="stat-group small"><span class="stat-label">${name}:</span><span class="stat-value" style="color: ${info.color}; font-weight: 600;">${info.count}</span></div>`;
            }
        }
        
        siaStatsDetail.innerHTML = siaStatsHtml;
        document.body.appendChild(siaStatsDetail);

        // Create Loops list detail tooltip
        const loopsListDetail = document.createElement('div');
        loopsListDetail.id = 'loops-list-detail';
        loopsListDetail.className = 'stat-detail stat-detail-wide';
        let loopsListHtml = '<div class="stat-detail-header">All Loops:<button class="stat-detail-close" onclick="document.getElementById(\'loops-list-detail\').classList.remove(\'visible\'); document.querySelector(\'[data-detail-id=loops-list-detail]\').classList.remove(\'expanded\');">&times;</button></div>';
        if (hosts) {
            loopsListHtml = loopsListHtml.replace('All Loops:', 'Loops traced by SAVI');
            for (const [id, count] of hosts.counts) {
                loopsListHtml += `<div class="stat-group small">Defect cluster ${escapeHtml(id)} · ${count} loop${count === 1 ? '' : 's'}</div>`;
            }
            if (hosts.unassigned) loopsListHtml += `<p>Cluster assignment unavailable for ${hosts.unassigned} loop${hosts.unassigned === 1 ? '' : 's'}.</p>`;
            loopsListHtml += `<div class="stat-group small">Interstitial loops: ${intLoops} · Vacancy loops: ${vacLoops}</div>`;
            if ([...hosts.counts.values()].some(count => count > 1)) {
                loopsListHtml += '<p>Several loops can be traced around the same group of defects. Each trace is counted once.</p>';
            }
        }
        const hcpTable = data.structure === 'hcp';     // HCP: one more column says what the statistics count for each contour
        loopsListHtml += `<div class="loops-table${hcpTable ? ' hcp' : ''}">`;
        loopsListHtml += '<div class="loops-table-header"><span>Index</span>' + (hcpTable ? '<span>Counted</span>' : '') + '<span>Cluster</span><span>Type</span><span>Source</span><span>Burgers Type</span><span>Direction</span><span>|b| (Å)</span><span>Length (Å)</span><span>Component size</span><span>Habit Plane</span></div>';
        const children = new Map<string, typeof data.loops>();
        for (const loop of data.loops) {
            if (!loop.isChild || !loop.parentComposite) continue;
            const group = children.get(loop.parentComposite) ?? [];
            group.push(loop);
            children.set(loop.parentComposite, group);
        }
        const parentIds = new Set(drawnLoops.map(loop => loop.compositeId));
        const listedLoops = drawnLoops.flatMap(loop => [loop, ...(children.get(loop.compositeId ?? '') ?? [])]);
        listedLoops.push(...data.loops.filter(loop => loop.isChild && !parentIds.has(loop.parentComposite ?? '')));
        listedLoops.forEach(loop => {
            const direction = loop.displayOrientation || 'Unknown';
            const color = getOrientationColor(loop.displayOrientation, loop.displayFamily, data.structure);
            const habitPlane = loop.displayHabitPlane || 'N/A';
            const type = this.titleCase(loop.loopType || 'N/A');
            const source = this.formatLineSource(loop.lineSource);
            const derivedCompSize = loop.componentSize ?? loop.nSia ?? clusterVacancySize[loop.clusterId] ?? 'N/A';
            const burgersType = hcpReadingLabel(loop) ?? (isMixedComposite(loop) ? 'Mixed' : this.getBurgersType(loop));
            const burgersMagnitude = isMixedComposite(loop) || hcpReadingLabel(loop) ? null : this.getBurgersMagnitude(loop);
            const why = hcpUncounted(loop);
            const role = loop.isChild ? `Child of composite ${loop.parentComposite ?? 'unknown'}` : why ? `${why}; not counted as a loop` : loop.composite || isMixedComposite(loop) ? 'Composite parent' : '';
            loopsListHtml += `<div class="loops-table-row"${loop.isChild || why ? ' style="opacity:0.65"' : ''} title="${escapeHtml(role)}">`;
            loopsListHtml += `<span>${loop.isChild ? '&#8627; ' : ''}${loop.loopIndex}</span>`;
            if (hcpTable) {
                const sum = hcpLoopSummary(loop);
                const text = sum.counted ? sum.countedBy.map(r => `${r.family} ${r.length.toFixed(1)}`).join(' · ') : sum.status.replace('Not counted: ', 'no: ');
                loopsListHtml += `<span title="${escapeHtml(sum.counted ? 'Counted: ' + text + ' (Å)' : sum.status)}">`
                    + (sum.counted ? sum.countedBy.map(r => `<span style="color: ${hcpFamilyColour(r.family)}; font-weight: 600;">${escapeHtml(r.family)} ${r.length.toFixed(1)}</span>`).join(' · ') : escapeHtml(text)) + '</span>';
            }
            loopsListHtml += `<span>${fcc && !hosts?.counts.has(String(loop.clusterId)) ? '—' : escapeHtml(String(loop.clusterId))}</span>`;
            loopsListHtml += `<span>${type}</span>`;
            loopsListHtml += `<span>${source}</span>`;
            loopsListHtml += `<span style="color: ${color}; font-weight: 600;">${escapeHtml(fcc ? fccBurgersLabel(burgersType) : burgersType)}</span>`;
            loopsListHtml += `<span style="color: ${color};">${isMixedComposite(loop) ? '—' : escapeHtml(direction)}</span>`;
            loopsListHtml += `<span>${burgersMagnitude !== null ? burgersMagnitude.toFixed(3) : 'N/A'}</span>`;
            loopsListHtml += `<span>${loop.length.toFixed(1)}</span>`;
            loopsListHtml += `<span>${derivedCompSize}</span>`;
            loopsListHtml += `<span>${habitPlane}</span>`;
            loopsListHtml += `</div>`;
        });
        loopsListHtml += '</div>';
        loopsListDetail.innerHTML = loopsListHtml;
        document.body.appendChild(loopsListDetail);

        // Create SIA detail tooltip (append to body)
        if (Object.keys(siaByDirection).length > 0) {
            const siaDetail = document.createElement('div');
            siaDetail.id = 'sia-detail';
            siaDetail.className = 'stat-detail';
            let siaDetailHtml = '<div class="stat-detail-header">Detailed SIA by Direction:<button class="stat-detail-close" onclick="document.getElementById(\'sia-detail\').classList.remove(\'visible\'); document.querySelector(\'[data-detail-id=sia-detail]\').classList.remove(\'expanded\');">&times;</button></div>';
            for (const [direction, info] of Object.entries(siaByDirection)) {
                const color = getOrientationColor(direction, info.family, data.structure);
                siaDetailHtml += `<div class="stat-group small"><span class="stat-label">${direction}:</span><span class="stat-value" style="color: ${color}; font-weight: 600;">${info.count}</span></div>`;
            }
            siaDetail.innerHTML = siaDetailHtml;
            document.body.appendChild(siaDetail);
        }

        // Create Loop detail tooltip (append to body)
        if (Object.keys(loopsByDirection).length > 0 || (fcc && totalLoops > 0)) {
            const loopDetail = document.createElement('div');
            loopDetail.id = 'loop-detail';
            loopDetail.className = 'stat-detail';
            let loopDetailHtml = '<div class="stat-detail-header">Detailed Loops by Direction:<button class="stat-detail-close" onclick="document.getElementById(\'loop-detail\').classList.remove(\'visible\'); document.querySelector(\'[data-detail-id=loop-detail]\').classList.remove(\'expanded\');">&times;</button></div>';
            if (fcc) {
                loopDetailHtml = loopDetailHtml.replace('Detailed Loops by Direction:', 'Length of each loop');
                loopDetailHtml += '<p>Lengths are measured along each loop. The bottom bar adds the lengths for each Burgers family.</p>';
                for (const contour of countedLoops) {
                    loopDetailHtml += `<div class="stat-group small"><span class="stat-label">Loop ${contour.loopIndex} · ${escapeHtml(fccBurgersLabel(contour.burgersType))}${contour.lineSource === 'fault_patch' ? ' (outer)' : contour.lineSource === 'fault_patch_inner' ? ' (inner)' : ''}</span> <span class="stat-value">${contour.length.toFixed(2)} Å</span></div>`;
                }
            } else for (const [direction, info] of Object.entries(loopsByDirection)) {
                const color = getOrientationColor(direction, info.family, data.structure);
                loopDetailHtml += `<div class="stat-group small"><span class="stat-label">${direction}:</span><span class="stat-value" style="color: ${color}; font-weight: 600;">${info.count} (${info.totalLength.toFixed(1)} Å)</span></div>`;
            }
            loopDetail.innerHTML = loopDetailHtml;
            document.body.appendChild(loopDetail);
        }
    }
}
