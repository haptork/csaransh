import type { Evidence } from '../utils/fccEvidence';
import type { Defect, Loop, DislocationLine, CascadeVizData, Structure, CompositeSegment, DirectionBoundary, BoundaryStep, HalfStepInterface } from '../types';
import { hcpPartialFamily, getOrientationColor, getDislocationLineColor, DEFAULT_COLORS, ATOM_TYPE_COLORS, isRobustSegment, isMixedComposite, loopMorphology, hcpReadingLabel, hcpReadingEvidence, hcpLoopSummary, contourHosts, fccBurgersLabel, compositeSegmentFamily, compositeSegmentColor, hcpCountedRecords, hcpBurgersFamily, hcpFamilyColour, HCP_FAMILY_COLOURS, HCP_UNASSIGNED, COMPOSITE_ROBUST, hcpUnmeasuredComposite, NO_RIM_MEASUREMENT, DIRECTION_BOUNDARY, directionBoundaryTier, hcpNotCollective, NOT_COLLECTIVE, STEP_FAMILY_LABEL, halfStepLabel, hcpUncounted } from '../types';

import { isSiaLine, siaLineLength } from '../utils/siaLine';
import { escapeHtml } from '../utils/escapeHtml';

/**
 * Tooltip manager for hover information display
 */
export class TooltipManager {
  private container: HTMLElement;
  private tooltip: HTMLElement;
  private followMouse: boolean = false; // Default: Fixed position (top-left)

  constructor(container: HTMLElement) {
    this.container = container;
    this.tooltip = this.createTooltip();
    container.appendChild(this.tooltip);
    // An HCP contour shows a short head; holding Shift adds every other row.
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Shift' || this.details === (e.type === 'keydown')) return;
      this.details = e.type === 'keydown';
      if (this.last && this.tooltip.classList.contains('visible')) this.show(...this.last);
    };
    window.addEventListener('keydown', onKey);
    window.addEventListener('keyup', onKey);
    window.addEventListener('blur', () => { this.details = false; });
  }

  private details = false;
  private last?: [number, number, Defect | Loop | DislocationLine | Evidence];

  private structure: Structure = 'hcp';
  private boxSize?: [number, number, number];
  private hosts = new Map<string, number>();

  setFrame(data: CascadeVizData): void {
    this.structure = data.structure;
    this.boxSize = data.boxSize;
    this.hosts = data.structure === 'fcc' ? contourHosts(data).counts : new Map();
    this.hide();
  }

  setFollowMouse(follow: boolean): void {
    this.followMouse = follow;
  }

  private createTooltip(): HTMLElement {
    const tooltip = document.createElement('div');
    tooltip.id = 'cascade-tooltip';
    tooltip.innerHTML = `
      <style>
        #cascade-tooltip {
          position: absolute;
          display: none;
          background: rgba(30, 30, 40, 0.85); /* Slightly transparent */
          color: #fff;
          padding: 10px 14px;
          border-radius: 6px;
          font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
          font-size: 12px;
          line-height: 1.5;
          pointer-events: none;
          z-index: 1000;
          max-width: 280px;
          box-shadow: 0 4px 16px rgba(0,0,0,0.3);
          backdrop-filter: blur(4px);
          border: 1px solid rgba(255,255,255,0.1);
        }
        #cascade-tooltip.visible {
          display: block;
        }
        #cascade-tooltip .tooltip-title {
          font-weight: 600;
          font-size: 13px;
          margin-bottom: 6px;
          color: #90caf9;
        }
        #cascade-tooltip .tooltip-row {
          display: flex;
          justify-content: space-between;
          margin: 2px 0;
        }
        #cascade-tooltip .tooltip-label {
          color: #aaa;
          margin-right: 12px;
        }
        #cascade-tooltip .tooltip-value {
          color: #fff;
          font-weight: 500;
        }
        #cascade-tooltip .tooltip-value.orient-a { color: #b39ddb; }
        #cascade-tooltip .tooltip-value.orient-c { color: #9fa8da; }
        #cascade-tooltip .tooltip-value.orient-ca { color: #81c784; }
        #cascade-tooltip .tooltip-divider {
          border-top: 1px solid #444;
          margin: 6px 0;
        }
        #cascade-tooltip .tooltip-status { font-weight: 600; margin: 2px 0 4px; }
        #cascade-tooltip .tooltip-status.uncounted { color: #b0b6c0; }
        #cascade-tooltip .tooltip-hint { color: #888; font-size: 11px; margin-top: 4px; }
      </style>
      <div class="tooltip-content"></div>
    `;
    return tooltip;
  }

  show(x: number, y: number, data: Defect | Loop | DislocationLine | Evidence): void {
    this.last = [x, y, data];
    const content = this.tooltip.querySelector('.tooltip-content') as HTMLElement;
    content.innerHTML = 'rows' in data
        ? '<div class="tooltip-title">SAVI · ' + escapeHtml(data.title) + '</div>' + data.rows.map(([k,v]) => this.detailRow(k,v)).join('')
        : this.formatData(data);

    if (this.followMouse) {
      // Position tooltip near cursor but not overlapping
      const rect = this.container.getBoundingClientRect();

      let left = x - rect.left + 15;
      let top = y - rect.top + 15;

      // Keep tooltip within bounds
      if (left + 280 > rect.width) {
        left = x - rect.left - 295;
      }
      if (top + 150 > rect.height) {
        top = y - rect.top - 160;
      }

      this.tooltip.style.left = `${Math.max(0, left)}px`;
      this.tooltip.style.top = `${Math.max(0, top)}px`;
    } else {
      // Fixed position (Top-Left, below buttons)
      this.tooltip.style.left = '20px';
      this.tooltip.style.top = '60px';  // Push down to avoid overlapping with buttons
    }

    this.tooltip.classList.add('visible');
  }

  hide(): void {
    this.tooltip.classList.remove('visible');
  }

  private formatData(data: Defect | Loop | DislocationLine): string {
    if ('type' in data && (data.type === 'sia' || data.type === 'vacancy')) {
      return this.formatDefect(data as Defect);
    } else if ('loopIndex' in data) {
      return this.formatLoop(data as Loop);
    } else {
      return this.formatLine(data as DislocationLine);
    }
  }

  private formatSource(source?: string): string {
    if (!source) return 'N/A';
    if (source === 'fault_patch') return 'Outer edge of stacking fault';
    if (source === 'fault_patch_inner') return 'Inner edge of stacking fault';
    if (source === 'frank_jump') return 'Frank displacement jump';
    if (source === 'vac_triad') return 'Vac-Triad';
    if (source === 'hcp_full_basal' || source === 'hcp_partial') return 'Measured HCP field';
    if (source === 'hcp_rim') return 'Loop contour';
    if (source === 'collective_density') return 'Collective c contour';
    if (source === 'triad') return 'Triad';
    if (source === 'threshold') return 'Threshold';
    return source;
  }

  private formatLoopType(loopType?: string): string {
    if (!loopType) return 'N/A';
    if (loopType === 'shockley_fault') return 'Stacking fault';
    return loopType.charAt(0).toUpperCase() + loopType.slice(1);
  }

  private getBurgersType(data: any): string | null {
    return data.burgersType || data.burgers_type || data.displayFamily || null;
  }

  private getBurgersMagnitude(data: any): number | null {
    const value = data.burgersMagnitude ?? data.burgers_magnitude;
    return typeof value === 'number' && Number.isFinite(value) ? value : null;
  }

  private defectComponentSize(defect: Defect): number | null {
    if (defect.componentSize !== undefined && defect.componentSize !== null && defect.componentSize > 0) {
      return defect.componentSize;
    }
    if (defect.clusterSize !== undefined && defect.clusterSize !== null && Math.abs(defect.clusterSize) > 0) {
      return Math.abs(defect.clusterSize);
    }
    return null;
  }

  private formatDefect(defect: Defect): string {
    const typeLabel = defect.type === 'sia' ? 'SIA' : 'Vacancy';
    const compSize = this.defectComponentSize(defect);

    // Use pre-calculated display info
    const orientStr = defect.displayOrientation || 'Unknown';

    // Compute color from centralized source (same as rendering)
    const color = getOrientationColor(defect.displayOrientation, defect.displayFamily, 'hcp');
    const colorStyle = `style="color: ${color}; font-weight: 600;"`;

    // Alloy info
    let alloyInfo = '';
    if (defect.atomTypeName) {
      const atomColor = defect.atomType && ATOM_TYPE_COLORS[defect.atomType]
        ? ATOM_TYPE_COLORS[defect.atomType]
        : '#fff';

      alloyInfo = `
      <div class="tooltip-row">
        <span class="tooltip-label">Alloy Type</span>
        <span class="tooltip-value" style="color: ${atomColor}">${defect.atomTypeName}</span>
      </div>`;
    }

    return `
      <div class="tooltip-title">${typeLabel}</div>
      <div class="tooltip-row">
        <span class="tooltip-label">Position</span>
        <span class="tooltip-value">(${defect.x.toFixed(2)}, ${defect.y.toFixed(2)}, ${defect.z.toFixed(2)})</span>
      </div>
      ${alloyInfo}
      <div class="tooltip-row">
        <span class="tooltip-label">Orientation</span>
        <span class="tooltip-value" ${colorStyle}>${escapeHtml(orientStr)}</span>
      </div>
      <div class="tooltip-row">
        <span class="tooltip-label">Boundary</span>
        <span class="tooltip-value">${defect.isBoundary ? 'Yes' : 'No (bulk)'}</span>
      </div>
      <div class="tooltip-row">
        <span class="tooltip-label">Surviving</span>
        <span class="tooltip-value">${defect.isSurviving ? 'Yes' : 'No'}</span>
      </div>
      ${((defect.clusterLabel ?? defect.clusterId) !== undefined && (defect.clusterLabel ?? defect.clusterId) !== -1) ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Cluster Info</span>
        <span class="tooltip-value">Label: ${defect.clusterLabel ?? defect.clusterId}, Component: ${compSize ?? 'N/A'}</span>
      </div>` : ''}
      ${defect.morphology ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Morphology</span>
        <span class="tooltip-value">${defect.morphology}</span>
      </div>` : ''}
      ${compSize !== null ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Component Size</span>
        <span class="tooltip-value">${compSize}</span>
      </div>` : ''}
      <div class="tooltip-row">
        <span class="tooltip-label">Burgers Type</span>
        <span class="tooltip-value">${(this.getBurgersType(defect) || 'Unknown').replace(/</g, '&lt;').replace(/>/g, '&gt;')}</span>
      </div>
      ${this.getBurgersMagnitude(defect) !== null ? `
      <div class="tooltip-row">
        <span class="tooltip-label">|b|</span>
        <span class="tooltip-value">${this.getBurgersMagnitude(defect)!.toFixed(3)} Å</span>
      </div>` : ''}
      ${defect.displayDescription ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Description</span>
        <span class="tooltip-value">${defect.displayDescription}</span>
      </div>` : ''}
      ${defect.matchedDirection ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Matched Dir</span>
        <span class="tooltip-value">${defect.matchedDirection}</span>
      </div>` : ''}
    `;
  }

  /** ' · rim segment k of n' or ' · division k of n' for a hovered composite segment, counted within its role. */
  private segmentTitle(loop: Loop & { hoveredCompositeSegment?: CompositeSegment }): string {
    const seg = loop.hoveredCompositeSegment;
    if (!seg) return '';
    const division = seg.role === 'division';
    const same = (loop.composite?.segments ?? []).filter(s => (s.role === 'division') === division);
    return ` · ${division ? 'division' : 'rim segment'} ${same.indexOf(seg) + 1} of ${same.length}`;
  }

  /** The hovered rim segment (what the statistics count for it), then the composite's rim by family. */
  private segmentRows(loop: Loop & { hoveredCompositeSegment?: CompositeSegment }): string {
    const all = loop.composite?.segments ?? [];
    if (!all.length || this.structure !== 'hcp') return '';
    const coloured = (family: string, text: string) =>
      `<span style="color: ${hcpFamilyColour(family)}; font-weight: 600;">${escapeHtml(text)}</span>`;
    const row = (label: string, html: string) =>
      `<div class="tooltip-row"><span class="tooltip-label">${label}</span><span class="tooltip-value">${html}</span></div>`;
    let rows = '';
    const seg = loop.hoveredCompositeSegment;
    if (seg) {
      const family = compositeSegmentFamily(seg), stable = isRobustSegment(seg);
      const score = seg.robust_class == null ? 'not measured' : `${seg.robust_class.toFixed(2)} · ${stable ? 'stable' : 'not stable'} (stable from ${COMPOSITE_ROBUST.toFixed(2)})`;
      rows += row('Segment family', `<span style="color: ${compositeSegmentColor(seg)}; font-weight: 600;">${escapeHtml(family)}</span>`);
      rows += this.detailRow('Segment reading', seg.name);
      if (seg.rim_column_counts)
        rows += this.detailRow('Rim columns', Object.entries(seg.rim_column_counts).map(([k, n]) => `${k} × ${n}`).join(', '));
      rows += this.detailRow('Segment length', seg.role === 'division'
        ? `${seg.length.toFixed(2)} Å (a division between two half-step domains, inside the outline)`
        : `${seg.length.toFixed(2)} Å (${(100 * seg.length / (loop.length || 1)).toFixed(0)}% of the rim)`);
      if (seg.carried) rows += this.detailRow('Support', 'Runs through unread area, with the same half-step on both sides');
      else if (seg.extended) rows += this.detailRow('Support', 'Runs through unread area, assigned to the nearest domain');
      rows += this.detailRow('Class stability', score);
      if (family === HCP_UNASSIGNED) {
        const registry = loop.composite?.registry;
        const reason = seg.reading_reason ?? (registry?.registry_pairs != null && registry.pairs != null
          ? `${registry.registry_pairs} of ${registry.pairs} displaced pairs in the region show a registry shift. The local rim vector is undetermined.`
          : 'The stored record has no local class assignment for this span.');
        rows += this.detailRow('Local field', reason);
      }
      if (seg.b_measured) rows += this.detailRow('Measured core vector', `(${seg.b_measured.map(v => v.toFixed(2)).join(', ')}) Å`);
      if (seg.n_rim_cells != null) rows += this.detailRow('Rim cells', String(seg.n_rim_cells));
      rows += '<div class="tooltip-divider"></div>';
    }
    const byFamily = new Map<string, { count: number; length: number }>();
    for (const r of hcpCountedRecords(loop)) {
      const v = byFamily.get(r.family) ?? { count: 0, length: 0 };
      v.count += 1; v.length += r.length; byFamily.set(r.family, v);
    }
    const divided = all.some(s => s.role === 'division');
    rows += row(divided ? 'Rim and divisions by family' : 'Rim by family', [...byFamily].map(([family, v]) => coloured(family, `${family} ${v.count} · ${v.length.toFixed(1)} Å`)).join('<br>'));
    return rows;
  }

  /** Collective displacement: why a contour is not counted as a loop, or the share that supports it. */
  private collectiveRows(loop: Loop): string {
    const record = loop.collective;
    if (!record || loop.isChild || record.verdict === 'not judged') return '';
    const pct = (v?: number) => v == null ? 'not measured' : `${(100 * v).toFixed(0)}%`;
    const share = record.lines == null ? (record.statement ?? '')
      : `${pct(record.share)} of ${record.lines} SIA lines share a direction with their neighbours (a loop needs ${pct(record.min_share)})`;
    if (record.verdict === 'not collective') {
      return this.detailRow('Statistics', `${NOT_COLLECTIVE}: not counted as a loop. The outline length below is geometry only.`)
        + this.detailRow('Collective share', share);
    }
    return this.detailRow('Collective share', share);
  }

  /** The fitted direction boundary of a composite: what it is, how well it is constrained, and what it is not. */
  private formatDirectionBoundary(record: DirectionBoundary, tier: 'boundary' | 'unconstrained'): string {
    const num = (v: number | null | undefined, digits: number, unit = '') => v == null ? 'not measured' : v.toFixed(digits) + unit;
    const sides = (record.sides ?? []).map(s => `${s.n} axes at ${s.azimuth_deg.toFixed(0)}°`).join(' · ');
    return '<div class="tooltip-title">' + DIRECTION_BOUNDARY + ' · not counted</div>'
      + this.detailRow('Status', tier === 'boundary' ? 'Boundary supported' : 'Direction change · line ends not constrained')
      + this.detailRow('Source', 'Saved SIA axis directions inside the composite outline')
      + this.detailRow('Burgers vector', 'None measured on this line')
      + this.detailRow('Direction change', num(record.direction_change_deg, 0, '°') + (sides ? ` (${sides})` : ''))
      + this.detailRow('Share of direction variance', `${num(record.r2, 2)} · shuffle test p = ${num(record.p, 4)}`)
      + this.detailRow('Step against gradual change', `residual ratio ${num(record.step_over_linear, 2)} (lower is sharper)`)
      + this.detailRow('Position spread', num(record.position_spread68, 1, ' Å') + ' across the line (68%)')
      + this.detailRow('End spread', record.end_spread68 ? record.end_spread68.map(v => v.toFixed(1)).join(' and ') + ' Å in the basal plane (68%)' : 'not measured')
      + this.detailRow('Drawn extent', num(record.length, 1, ' Å') + ' · where the fitted line leaves the outline, not located junctions');
  }

  /** The supported step across a fitted direction boundary: inferred from the two side readings, not a circuit. */
  private formatBoundaryStep(record: DirectionBoundary, step: BoundaryStep): string {
    const fam = STEP_FAMILY_LABEL[step.family ?? ''] ?? String(step.family);
    const vec = step.vector ? ' · [' + step.vector.map(v => v.toFixed(3)).join(', ') + '] Å' : '';
    const sides = (step.sides ?? []).map(s => `${halfStepLabel(s.half)} (share ${s.share.toFixed(2)}, kept in ${Math.round(100 * s.stability)}% of resamples)`).join(' · ');
    const sup = step.supported!;
    const range = sup.length_68 ? ` (${sup.length_68[0].toFixed(1)} to ${sup.length_68[1].toFixed(1)} Å, 16 to 84%)` : '';
    const ends = sup.end_spread68 ? sup.end_spread68.map(v => v == null ? 'n/a' : v.toFixed(1)).join(' and ') + ' Å (68%)' : 'not measured';
    return '<div class="tooltip-title">' + fam + ' step across the ' + DIRECTION_BOUNDARY.toLowerCase() + ' · not counted</div>'
      + this.detailRow('Step', `${fam} ${step.name ?? ''} at ${step.azimuth_deg?.toFixed(0) ?? '?'}°${vec}`)
      + this.detailRow('Source', "Difference of the two sides' half-step readings (saved line readings); c/2 cancels")
      + this.detailRow('Burgers vector', 'None measured on this line: a step inferred from two readings, not a circuit')
      + this.detailRow('Side readings', sides || 'not recorded')
      + this.detailRow('Supported part', sup.length.toFixed(1) + ' Å' + range + ' · both sides keep their reading within ±4 Å along and ±8 Å across')
      + this.detailRow('End spread', ends + ' · the extent of the evidence, not located junctions')
      + this.detailRow('Fitted line', (record.length != null ? record.length.toFixed(1) + ' Å' : 'not measured') + ' · drawn faint behind the supported part');
  }

  /** One contact piece between two half-step domains (evidence layer). */
  private formatHalfStepInterface(piece: HalfStepInterface): string {
    const fam = STEP_FAMILY_LABEL[piece.family] ?? piece.family;
    const vec = piece.vector ? ' · [' + piece.vector.map(v => v.toFixed(3)).join(', ') + '] Å' : '';
    const sizes = piece.domain_sizes ?? [];
    const doms = piece.halves.map((h, i) => halfStepLabel(h) + (sizes[i] != null ? ` (${sizes[i]} axes)` : '')).join(' · ');
    return '<div class="tooltip-title">Half-step contact · ' + fam + ' · evidence, not counted</div>'
      + this.detailRow('Step', `${fam} ${piece.step_name ?? ''} at ${piece.azimuth_deg?.toFixed(0) ?? '?'}°${vec}`)
      + this.detailRow('Domains', doms)
      + this.detailRow('Contacts', `${piece.pairs ?? '?'} pairs · median height difference ${piece.dz?.toFixed(2) ?? '?'} Å (at most about one half-layer)`)
      + this.detailRow('Length', piece.length.toFixed(1) + ' Å · one contiguous run; ends are the extent of the contacts, not located junctions')
      + this.detailRow('Shuffle test', piece.p != null ? 'p = ' + piece.p.toFixed(4) : 'not measured')
      + this.detailRow('Burgers vector', 'None measured: the difference of the two half-steps, not a circuit');
  }

  /**
   * The head of an HCP contour's tooltip: counted or not (and as what), the Burgers vector of the contour, the
   * hovered rim segment's own vector, the parent of a partial loop, and the size. Every other row follows only
   * while Shift is held.
   */
  private hcpHead(loop: Loop & { hoveredCompositeSegment?: CompositeSegment }): string {
    const s = hcpLoopSummary(loop);
    const tint = (family: string | null, text: string) => family
      ? `<span style="color: ${hcpFamilyColour(family)}; font-weight: 600;">${escapeHtml(text)}</span>` : escapeHtml(text);
    const row = (label: string, html: string) =>
      `<div class="tooltip-row"><span class="tooltip-label">${label}</span><span class="tooltip-value">${html}</span></div>`;
    const counted = s.countedBy.map(r => tint(r.family, `${r.family} ${r.length.toFixed(1)} Å`)).join(' · ');
    let html = `<div class="tooltip-title">${s.kind} ${loop.loopIndex}${this.segmentTitle(loop)}</div>`
      + `<div class="tooltip-status${s.counted ? '' : ' uncounted'}">${s.counted ? 'Counted' + (counted ? ': ' + counted : '') : escapeHtml(s.status)}</div>`;
    const seg = loop.hoveredCompositeSegment;
    if (seg) {
      const [vector, note] = (seg.name ?? '').split(/:\s*/, 2);
      const family = compositeSegmentFamily(seg);
      html += row('Segment b', `<span style="color: ${compositeSegmentColor(seg)}; font-weight: 600;">${escapeHtml(vector && vector !== family ? `${family} · ${vector}` : family)}</span>`)
        + row('Segment length', `${seg.length.toFixed(1)} Å${seg.role === 'division' ? ' (division inside the outline)' : ''}`)
        + (note ? row('Divides', escapeHtml(note.replace(/^division between /, '').replace(/ deg/g, '°'))) : '');
    }
    html += row(seg ? 'Loop b' : 'Burgers vector', tint(s.vectorFamily, s.vector));
    if (loop.partialOf) {
      const po = loop.partialOf;
      html += row('Partial of', tint(hcpBurgersFamily({ burgersType: po.burgers_type }),
        `${hcpBurgersFamily({ burgersType: po.burgers_type })} loop · ${po.length.toFixed(0)} Å`) + (po.pieces ? ` · ${po.pieces} pieces` : ''));
    }
    html += row(loop.composite?.segments?.length ? 'Outline' : 'Length',
      `${loop.length.toFixed(1)} Å${loop.nSia !== undefined ? ` · ${loop.nSia} interstitials` : ''}`);
    return html;
  }

  private formatLoop(loop: Loop & { hoveredDiffuseRim?: boolean; hoveredCompositeSegment?: CompositeSegment; hoveredDirectionBoundary?: DirectionBoundary; hoveredBoundaryStep?: BoundaryStep; hoveredHalfStepInterface?: HalfStepInterface }): string {
    if (loop.hoveredDiffuseRim) return this.detailRow('Disc boundary', 'Two-layer occupancy persists behind this diffuse core. Its perimeter is excluded from measured dislocation length.');
    if (loop.hoveredHalfStepInterface) return this.formatHalfStepInterface(loop.hoveredHalfStepInterface);
    if (loop.hoveredBoundaryStep && loop.hoveredDirectionBoundary) return this.formatBoundaryStep(loop.hoveredDirectionBoundary, loop.hoveredBoundaryStep);
    if (loop.hoveredDirectionBoundary) return this.formatDirectionBoundary(loop.hoveredDirectionBoundary, directionBoundaryTier(loop) ?? 'unconstrained');
    // Use pre-calculated display info
    const mixed = isMixedComposite(loop);
    const fcc = this.structure === 'fcc';
    const historical = this.structure === 'hcp' && loop.burgersType === 'undetermined' && !loop.burgersAnnotation;
    const readingLabel = hcpReadingLabel(loop) ?? (historical ? 'Direction evidence unavailable in this export' : undefined);
    const evidence = hcpReadingEvidence(loop) ?? (historical ? 'Re-export the registered SAVI record to read its member and pair estimates.' : undefined);
    const neighbors = this.hosts.get(String(loop.clusterId));
    const orientStr = mixed ? '—' : loop.displayOrientation || 'Unknown';

    // Compute color from centralized source (same as rendering)
    const color = getOrientationColor(loop.displayOrientation, loop.displayFamily, this.structure);
    const colorStyle = `style="color: ${color}; font-weight: 600;"`;

    let charInfo = '';
    if (!mixed && loop.characterAnalysis) {
      const ca = loop.characterAnalysis;
      const loopWithSegment = loop as any; // Access hoveredSegmentIndex

      // Show segment-specific character if available
      let segmentInfo = '';
      if (loopWithSegment.hoveredSegmentIndex >= 0 && ca.segments && ca.segments[loopWithSegment.hoveredSegmentIndex]) {
        const seg = ca.segments[loopWithSegment.hoveredSegmentIndex];
        const segChar = seg.character.charAt(0).toUpperCase() + seg.character.slice(1);
        const segColor = seg.character === 'edge' ? DEFAULT_COLORS.character.edge :
                         seg.character === 'screw' ? DEFAULT_COLORS.character.screw :
                         DEFAULT_COLORS.character.mixed;
        const plane = seg.local_habit_plane;
        const localPlane = plane ? `<div class="tooltip-row"><span class="tooltip-label">Local habit</span>
          <span class="tooltip-value">${plane.variant ? '(' + plane.variant.join(' ') + ') · ' : ''}n = (${plane.normal.map(x => x.toFixed(2)).join(', ')})</span></div>` : '';
        segmentInfo = `
        ${localPlane}
        <div class="tooltip-row">
          <span class="tooltip-label">@ This Point</span>
          <span class="tooltip-value" style="color: ${segColor};">${segChar} (${(seg.edge_fraction * 100).toFixed(0)}%E / ${(seg.screw_fraction * 100).toFixed(0)}%S)</span>
        </div>
        `;
      }

      // Overall loop character
      const char = ca.overall_character.charAt(0).toUpperCase() + ca.overall_character.slice(1);
      const overallColor = ca.overall_character === 'edge' ? DEFAULT_COLORS.character.edge :
                           ca.overall_character === 'screw' ? DEFAULT_COLORS.character.screw :
                           DEFAULT_COLORS.character.mixed;
      charInfo = `
        <div class="tooltip-divider"></div>
        <div class="tooltip-row">
          <span class="tooltip-label">Overall Char</span>
          <span class="tooltip-value" style="color: ${overallColor};">${char} (${(ca.overall_edge_fraction * 100).toFixed(0)}%E / ${(ca.overall_screw_fraction * 100).toFixed(0)}%S)</span>
        </div>
        ${segmentInfo}
      `;
    }

    const head = this.structure === 'hcp' ? this.hcpHead(loop) : '';
    if (head && !this.details) return head + '<div class="tooltip-hint">Hold Shift for all details</div>';
    return (head ? head + '<div class="tooltip-divider"></div>' : '') + `
      <div class="tooltip-title"${head ? ' style="display:none"' : ''}>${loop.isChild ? 'Child contour' : hcpNotCollective(loop) ? 'Disordered cluster outline' : loop.smallUnread ? 'Outline' : loop.basalShear ? 'Basal fault outline' : loop.composite || isMixedComposite(loop) ? 'Composite loop' : 'Loop'} ${loop.loopIndex}${this.segmentTitle(loop)}</div>
      ${this.collectiveRows(loop)}
      ${this.structure === 'hcp' && hcpUncounted(loop) && !hcpNotCollective(loop) ? this.detailRow('Statistics', `${hcpUncounted(loop)}; not counted as a loop`) : ''}
      ${this.structure === 'hcp' && loop.basalShear?.parent?.shown === 'partials' ? this.detailRow('Partial of', `${loop.basalShear.parent.burgers_type} loop of its cluster (${loop.basalShear.parent.length.toFixed(0)} Å)`) : ''}
      ${loop.isChild ? this.detailRow('Parent composite', loop.parentComposite ?? 'Unknown') : ''}
      ${loop.isChild && loop.childRole ? this.detailRow('Child role', loop.childRole) : ''}
      ${loop.isChild && this.structure === 'hcp' ? this.detailRow('Statistics', 'Not counted: display geometry inside its parent composite') : ''}
      ${hcpNotCollective(loop) ? '' : this.segmentRows(loop)}
      ${this.structure === 'hcp' && hcpUnmeasuredComposite(loop) ? this.detailRow('Statistics', `${NO_RIM_MEASUREMENT}. The outline length below is geometry only and is not counted.`) : ''}
      ${loopMorphology(loop) ? this.detailRow('Morphology', loopMorphology(loop)!) : ''}
      ${readingLabel ? this.detailRow('Burgers reading', readingLabel) : ''}
      ${readingLabel && evidence ? this.detailRow('Supporting evidence', evidence) : ''}
      ${fcc ? this.detailRow('Burgers family', fccBurgersLabel(loop.burgersType)) : ''}
      ${fcc ? (neighbors ? this.detailRow('Defect cluster', `${loop.clusterId} (${neighbors} loop${neighbors === 1 ? '' : 's'})`) : '') : this.detailRow('Cluster', String(loop.clusterId))}
      <div class="tooltip-row">
        <span class="tooltip-label">${loop.composite?.segments?.length ? 'Rim length (all segments)' : this.structure === 'hcp' && isMixedComposite(loop) ? 'Outline length' : 'Length'}</span>
        <span class="tooltip-value">${loop.length.toFixed(2)} Å</span>
      </div>
      <div class="tooltip-row">
        <span class="tooltip-label">Loop Type</span>
        <span class="tooltip-value">${this.formatLoopType(loop.loopType)}</span>
      </div>
      <div class="tooltip-row">
        <span class="tooltip-label">Detection method</span>
        <span class="tooltip-value">${this.formatSource(loop.lineSource)}</span>
      </div>
      ${loop.componentSize !== undefined ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Component Size</span>
        <span class="tooltip-value">${loop.componentSize}</span>
      </div>` : ''}
      ${loop.nSia !== undefined ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Interstitials</span>
        <span class="tooltip-value">${loop.nSia}</span>
      </div>` : ''}
      ${loop.compLabel !== undefined ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Component ID</span>
        <span class="tooltip-value">${loop.compLabel}</span>
      </div>` : ''}
      ${loop.diameter ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Diameter</span>
        <span class="tooltip-value">${loop.diameter.toFixed(2)} Å</span>
      </div>` : ''}
      ${loop.maxDiameter ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Max Diameter</span>
        <span class="tooltip-value">${loop.maxDiameter.toFixed(2)} Å</span>
      </div>` : ''}
      ${loop.rimBudget ? `<div class="tooltip-row"><span class="tooltip-label">Atom budget</span>
        <span class="tooltip-value">${loop.rimBudget.population} atoms · ${loop.rimBudget.decision}</span></div>` : ''}
      ${loop.displayHabitPlane ? `
      <div class="tooltip-row">
        <span class="tooltip-label">${loop.rimSurface ? 'Reference plane' : 'Habit Plane'}</span>
        <span class="tooltip-value">${loop.displayHabitPlane}</span>
      </div>` : ''}
      <div class="tooltip-row">
        <span class="tooltip-label">Orientation</span>
        <span class="tooltip-value" ${colorStyle}>${escapeHtml(orientStr)}</span>
      </div>
      <div class="tooltip-row">
        <span class="tooltip-label">Vertices</span>
        <span class="tooltip-value">${loop.points.length}</span>
      </div>
      ${!fcc && !readingLabel ? `<div class="tooltip-row">
        <span class="tooltip-label">Burgers Type</span>
        <span class="tooltip-value">${(mixed ? 'Mixed' : this.getBurgersType(loop) || 'Unknown').replace(/</g, '&lt;').replace(/>/g, '&gt;')}</span>
      </div>` : ''}
      ${!mixed && !readingLabel && this.getBurgersMagnitude(loop) !== null ? `
      <div class="tooltip-row">
        <span class="tooltip-label">|b|</span>
        <span class="tooltip-value">${this.getBurgersMagnitude(loop)!.toFixed(3)} Å</span>
      </div>` : ''}
      ${loop.displayDescription ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Description</span>
        <span class="tooltip-value">${loop.displayDescription}</span>
      </div>` : ''}
      ${loop.matchedDirection ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Matched Dir</span>
        <span class="tooltip-value">${loop.matchedDirection}</span>
      </div>` : ''}
      ${charInfo}
    `;
  }

  private detailRow(label: string, value: string): string {
    return `<div class="tooltip-row"><span class="tooltip-label">${label}</span><span class="tooltip-value">${escapeHtml(value)}</span></div>`;
  }

  /** A line of the linked network of measured HCP partials: what it is, its length, whether it counts, its ends. */
  private formatLinkedLine(line: DislocationLine): string {
    const n = line.network!;
    const family = hcpPartialFamily(line.burgersType);
    const colour = getDislocationLineColor(line, this.structure);
    const vector = line.burgersVector;
    const parent = n.parent?.burgers_type ? ` of the dissociated ${hcpPartialFamily(n.parent.burgers_type)} loop` : '';
    const paths = (n.line_ids?.length ?? 0) + (n.also?.length ?? 0);
    return `
      <div class="tooltip-title">${n.rim ? 'SAVI · rim of the loop, no partial line beside it' : n.between_nodes ? 'SAVI · line the two nodes require, not measured' : n.bridge ? 'SAVI · bridge between two measured line ends' : `SAVI · partial line${escapeHtml(parent)}`}</div>
      <div class="tooltip-row"><span class="tooltip-label">Burgers vector</span><span class="tooltip-value" style="color: ${colour}; font-weight: 600;">${escapeHtml(family)}${vector ? ` (${vector.map(v => v.toFixed(2)).join(', ')}) Å` : ''}</span></div>
      ${line.length != null ? this.detailRow('Length', `${Number(line.length).toFixed(1)} Å`) : ''}
      ${this.detailRow('Counted', n.bridge ? 'no: not measured' : n.counted ? 'yes' : `no: ${n.not_counted ?? 'drawn only'}`)}
      ${!n.bridge && !n.between_nodes && (n.inferred_length ?? 0) >= 0.5 ? this.detailRow('Of it across gaps', `${Number(n.inferred_length).toFixed(1)} Å, not measured: the line is drawn on to where it joins`) : ''}
      ${!n.bridge && (n.traced_length ?? 0) >= 0.5 ? this.detailRow('Of it by circuits alone', `${Number(n.traced_length).toFixed(1)} Å, no phase check`) : ''}
      ${!n.bridge && n.ends_join?.length ? this.detailRow('Ends', n.ends_join.join(' · ')) : ''}
      ${!n.bridge && paths ? this.detailRow('Measured', `${paths} path${paths === 1 ? '' : 's'}${n.bond_circuits ? ', Burgers circuits on the atoms' : ', displacement field'}`) : ''}
      ${this.detailRow('Cluster', String(line.clusterId ?? n.cluster))}
    `;
  }

  private formatLine(line: DislocationLine): string {
    if (line.network) return this.formatLinkedLine(line);
    // Use pre-calculated display info
    const isDxa = line.lineSource === 'dxa';
    const orientStr = (isDxa ? line.burgersType : line.displayOrientation) || line.displayOrientation || 'Unknown';

    // Compute color from centralized source (same as rendering)
    const color = getDislocationLineColor(line, this.structure);
    const colorStyle = `style="color: ${color}; font-weight: 600;"`;

    const source = this.formatSource(line.lineSource);
    const hcpFamily = isDxa && this.structure === 'hcp' && line.comparisonMethod ? hcpBurgersFamily(line) : '';
    const isVacLine = line.lineSource === 'vac_triad' || line.lineSource === 'threshold';
    const partial = line.lineSource === 'hcp_partial';
    const branch = line.partialBranch;
    const fullBasal = line.lineSource === 'hcp_full_basal';
    const rim = line.rimModel;
    const rimRun = line.lineSource === 'hcp_rim';
    const title = fullBasal ? 'Field-verified open basal span' : rimRun ? 'Loop rim · no pair of partials measured here' :
      partial && rim ? 'HCP partial placed per rim cell' : partial ? 'Measured open HCP partial span' :
      isDxa ? 'DXA segment' : isVacLine ? 'Vacancy Line Primitive' : 'SIA Defect Line';
    const vector = line.burgersVector ?? branch?.burgers_vector;
    const parent = branch?.parent;
    const segment = branch?.composite_segment;
    const occupancy = branch?.population?.tubes ?? [];

    return `
      <div class="tooltip-title">${title}</div>
      ${isDxa && line.burgersVector ? this.detailRow('Signed b (lattice units)', line.burgersVector.map(v => Number(v).toFixed(4)).join(' ')) : ''}
      ${isDxa && line.spatialBurgersVector ? this.detailRow('Spatial b (Å)', line.spatialBurgersVector.map(v => Number(v).toFixed(3)).join(' ')) : ''}
      ${isDxa && line.closed != null ? this.detailRow('Topology',line.closed?'Closed':'Open') : ''}
      ${isDxa && line.segmentId != null ? this.detailRow('Segment ID', escapeHtml(String(line.segmentId))) : ''}
      ${(partial || fullBasal) && vector ? this.detailRow('Signed vector', `(${vector.map(v => v.toFixed(3)).join(', ')}) Å`) : ''}
      ${rim ? this.detailRow('Placed from', `${rim.stations} measured stations in ${rim.cells} rim cells`) : ''}
      ${rim ? this.detailRow('Offset from the loop rim', `${rim.offset_radial_A.toFixed(1)} Å in plane · ${rim.offset_normal_A.toFixed(1)} Å along the normal`) : ''}
      ${rim?.ends?.some(Boolean) ? this.detailRow('Ends join', rim.ends.map(end => end === 'rim' ? 'the loop rim' : end === 'node' ? 'a node of partials' : end === 'partial' ? 'another partial' : '—').join(' · ')) : ''}
      ${rim && line.length != null ? this.detailRow('Length', `${Number(line.length).toFixed(1)} Å`) : ''}
      ${rim?.same_line_field_tracks?.length ? this.detailRow('Same line in the field scan', rim.same_line_field_tracks.map(t => escapeHtml(String(t.burgers_type))).join(', ')) : ''}
      ${rimRun && line.length != null && line.rimLength ? this.detailRow('Stretch', `${Number(line.length).toFixed(1)} Å of a ${line.rimLength.toFixed(1)} Å rim · loop ${escapeHtml(String(line.clusterId))}:${line.loopIndex}`) : ''}
      ${parent ? this.detailRow('Nearest same-cluster loop', `${parent.cluster}:${parent.loop_index} · ${parent.contour_distance_A.toFixed(3)} Å`) : ''}
      ${segment ? this.detailRow('Matched rim segment', `${segment.segment_index} · ${segment.distance_A.toFixed(3)} Å`) : ''}
      ${occupancy.map(tube => this.detailRow(`Occupancy within ${tube.radius_a}a`, `${tube.interstitials} SIAs, ${tube.vacancies} vacancies`)).join('')}
      <div class="tooltip-row">
        <span class="tooltip-label">Type</span>
        <span class="tooltip-value">${line.lineType}</span>
      </div>
      <div class="tooltip-row">
        <span class="tooltip-label">Source</span>
        <span class="tooltip-value">${source}</span>
      </div>
      <div class="tooltip-row">
        <span class="tooltip-label">Cluster</span>
        <span class="tooltip-value">${line.clusterId || 'Free'}</span>
      </div>
      <div class="tooltip-row">
        <span class="tooltip-label">${isDxa ? (hcpFamily ? 'Saved Burgers type' : 'Burgers family') : 'Orientation'}</span>
        <span class="tooltip-value" ${hcpFamily ? '' : colorStyle}>${escapeHtml(orientStr)}</span>
      </div>
      ${hcpFamily ? `<div class="tooltip-row"><span class="tooltip-label">Burgers family (statistics)</span><span class="tooltip-value" style="color: ${HCP_FAMILY_COLOURS[hcpFamily] ?? HCP_FAMILY_COLOURS[HCP_UNASSIGNED]}; font-weight: 600;">${escapeHtml(hcpFamily)}</span></div>` : ''}
      ${hcpFamily && line.length != null ? this.detailRow('Segment length', `${Number(line.length).toFixed(2)} Å`) : ''}
      <div class="tooltip-row">
        <span class="tooltip-label">Points</span>
        <span class="tooltip-value">${line.mainPoints.length}</span>
      </div>
      ${hcpFamily ? '' : `<div class="tooltip-row">
        <span class="tooltip-label">Length</span>
        <span class="tooltip-value">${(line.length ?? (isSiaLine(line) ? siaLineLength(line.mainPoints, this.boxSize) : this.calculateLength(line.mainPoints))).toFixed(2)} Å</span>
      </div>`}
      ${line.defectCount !== undefined ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Line Size</span>
        <span class="tooltip-value">${line.defectCount} vacancies</span>
      </div>` : ''}
      ${line.componentSize !== undefined ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Component Size</span>
        <span class="tooltip-value">${line.componentSize}</span>
      </div>` : ''}
      ${line.isSignificant !== undefined ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Significant</span>
        <span class="tooltip-value">${line.isSignificant ? 'Yes' : 'No'}</span>
      </div>` : ''}
      ${hcpFamily ? '' : `<div class="tooltip-row">
        <span class="tooltip-label">Burgers Type</span>
        <span class="tooltip-value">${(this.getBurgersType(line) || 'Unknown').replace(/</g, '&lt;').replace(/>/g, '&gt;')}</span>
      </div>`}
      ${this.getBurgersMagnitude(line) !== null ? `
      <div class="tooltip-row">
        <span class="tooltip-label">|b|</span>
        <span class="tooltip-value">${this.getBurgersMagnitude(line)!.toFixed(3)} Å</span>
      </div>` : ''}
      ${line.displayDescription && !hcpFamily ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Description</span>
        <span class="tooltip-value">${line.displayDescription}</span>
      </div>` : ''}
      ${line.matchedDirection ? `
      <div class="tooltip-row">
        <span class="tooltip-label">Matched Dir</span>
        <span class="tooltip-value">${line.matchedDirection}</span>
      </div>` : ''}
    `;
  }

  private calculateLength(points: number[][]): number {
    let len = 0;
    for (let i = 1; i < points.length; i++) {
      const dx = points[i][0] - points[i - 1][0];
      const dy = points[i][1] - points[i - 1][1];
      const dz = points[i][2] - points[i - 1][2];
      len += Math.sqrt(dx * dx + dy * dy + dz * dz);
    }
    return len;
  }
}
