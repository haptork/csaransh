import type { VisibilityState, AppearanceState, ClippingState } from '../types';
import { DEFAULT_COLORS, ATOM_TYPE_COLORS } from '../types';
import './styles.css';

/**
 * Modern UI Controls panel for visibility toggles with Tabs
 */
export class ControlsPanel {
    private panel: HTMLElement;
    readonly fccHost = document.createElement('div');
    private toggleBtn: HTMLElement;
    private isOpen: boolean = false;
    private onChangeCallback: (visibility: Partial<VisibilityState>) => void;
    private onAppearanceChangeCallback: (appearance: Partial<AppearanceState>) => void;
    private onClippingChangeCallback: (clipping: Partial<ClippingState>) => void;
    private onCameraActionCallback: (action: string) => void;
    private currentAppearance: AppearanceState;
    private currentClipping: ClippingState;
    private currentStructure: string = 'hcp';
    private currentAlloyTypes: Record<number, string> | null = null;
    private minBounds: [number, number, number] = [0,0,0];
    private maxBounds: [number, number, number] | null = null;
    private cascadeBounds: ClippingState | null = null;
    private useCascadeBounds: boolean = false;

    constructor(
        container: HTMLElement,
        initialAppearance: AppearanceState,
        initialClipping: ClippingState,
        onChangeCallback: (visibility: Partial<VisibilityState>) => void,
        onAppearanceChangeCallback: (appearance: Partial<AppearanceState>) => void,
        onClippingChangeCallback: (clipping: Partial<ClippingState>) => void,
        onCameraActionCallback: (action: string) => void
    ) {
        this.currentAppearance = initialAppearance;
        this.currentClipping = initialClipping;
        this.onChangeCallback = onChangeCallback;
        this.onAppearanceChangeCallback = onAppearanceChangeCallback;
        this.onClippingChangeCallback = onClippingChangeCallback;
        this.onCameraActionCallback = onCameraActionCallback;

        this.injectStyles();
        this.toggleBtn = this.createToggleBtn();
        this.panel = this.createPanel();
        this.panel.querySelector('#fcc-display-slot')!.append(this.fccHost);

        container.appendChild(this.toggleBtn);
        container.appendChild(this.panel);

        this.attachListeners(this.panel);
    }

    private injectStyles(): void {
        // Styles are already imported via './styles.css' at the top of the file
        // This method is kept for consistency with the original design
    }

    private createToggleBtn(): HTMLElement {
        const btn = document.createElement('button');
        btn.id = 'controls-toggle';
        btn.setAttribute('aria-label','Open display controls');
        btn.title='Display controls';
        btn.innerHTML = `
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <line x1="4" y1="21" x2="4" y2="14"></line>
                <line x1="4" y1="10" x2="4" y2="3"></line>
                <line x1="12" y1="21" x2="12" y2="12"></line>
                <line x1="12" y1="8" x2="12" y2="3"></line>
                <line x1="20" y1="21" x2="20" y2="16"></line>
                <line x1="20" y1="12" x2="20" y2="3"></line>
                <line x1="1" y1="14" x2="7" y2="14"></line>
                <line x1="9" y1="8" x2="15" y2="8"></line>
                <line x1="17" y1="16" x2="23" y2="16"></line>
            </svg>
        `;
        btn.addEventListener('click', () => this.toggle());
        return btn;
    }

    private createPanel(): HTMLElement {
        const panel = document.createElement('div');
        panel.id = 'controls-panel';

        panel.innerHTML = `
            <button class="panel-close-btn" id="panel-close-btn">×</button>
            <div class="tabs-header">
                <button class="tab-btn active" data-tab="display">Display</button>
                <button class="tab-btn" data-tab="appearance">Appearance</button>
                <button class="tab-btn" data-tab="clipping">Clipping</button>
            </div>
            <div class="tab-content active" id="tab-display">
                ${this.renderDisplayContent()}
            </div>
            <div class="tab-content" id="tab-appearance">
                ${this.renderAppearanceContent()}
            </div>
            <div class="tab-content" id="tab-clipping">
                ${this.renderClippingContent()}
            </div>
        `;

        // Close button handler
        const closeBtn = panel.querySelector('#panel-close-btn');
        closeBtn?.addEventListener('click', () => this.toggle());

        return panel;
    }

    private toggle(): void {
        this.isOpen = !this.isOpen;
        if (this.isOpen) {
            this.panel.classList.add('visible');
            this.toggleBtn.style.opacity = '0';
            this.toggleBtn.style.pointerEvents = 'none';
        } else {
            this.panel.classList.remove('visible');
            this.toggleBtn.style.opacity = '1';
            this.toggleBtn.style.pointerEvents = 'auto';
        }
    }

    private atomPropertySignature = '';
    /** Fill the "Color by" menu from the properties present in the current frame. */
    public setAtomProperties(properties: Array<{ key: string; label: string; kind: string }>, active: string, colormap: string, range: [number, number] | null, hasAtoms: boolean): void {
        const select = this.panel.querySelector<HTMLSelectElement>('#atom-color-mode');
        if (!select) return;
        const signature = JSON.stringify(properties.map(p => p.key));
        if (signature !== this.atomPropertySignature) {
            this.atomPropertySignature = signature;
            const group = (title: string, items: typeof properties) => items.length ? `<optgroup label="${title}">${items.map(p => `<option value="${p.key}">${p.label}</option>`).join('')}</optgroup>` : '';
            select.innerHTML = group('Analysis results', properties) + '<optgroup label="Basic"><option value="type">Atom type</option><option value="uniform">Single color</option></optgroup>';
        }
        select.disabled = !hasAtoms;
        select.value = active;
        const scalar = properties.find(p => p.key === active)?.kind === 'scalar';
        const box = this.panel.querySelector<HTMLElement>('#atom-scalar-controls');
        if (box) box.hidden = !scalar;
        const cm = this.panel.querySelector<HTMLSelectElement>('#atom-colormap'); if (cm) cm.value = colormap;
        const lo = this.panel.querySelector<HTMLInputElement>('#atom-range-min'), hi = this.panel.querySelector<HTMLInputElement>('#atom-range-max');
        if (range && lo && hi && document.activeElement !== lo && document.activeElement !== hi) { lo.value = String(+range[0].toPrecision(4)); hi.value = String(+range[1].toPrecision(4)); }
    }

    public setLatticeAtoms(available: boolean, visible: boolean): void {
        const checkbox = this.panel.querySelector<HTMLInputElement>('#show-atoms');
        if (checkbox) { checkbox.disabled = !available; checkbox.checked = visible; }
        const wrapper = this.panel.querySelector<HTMLElement>('#wrapper-show-atoms');
        if (wrapper) wrapper.title = available ? 'Original lattice atoms' : 'No lattice atoms included in this dataset';
    }

    public setStructure(structure: string): void {
        if (this.currentStructure !== structure) {
            this.currentStructure = structure;
            this.panel.classList.toggle('fcc-sidebar',structure.toLowerCase()==='fcc');
            this.refreshDisplayTab();
        }
    }

    public updateAlloyTypes(map: Record<number, string>): void {
        const next = Object.keys(map).length > 0 ? map : null;
        if (JSON.stringify(this.currentAlloyTypes) === JSON.stringify(next)) return;
        this.currentAlloyTypes = next;
        this.refreshDisplayTab();
    }

    private refreshDisplayTab(): void {
        const displayTab = this.panel.querySelector('#tab-display');
        if (displayTab) {
            const checked = new Map(Array.from(displayTab.querySelectorAll<HTMLInputElement>('input[type="checkbox"]'), input => [input.id, input.checked]));
            displayTab.innerHTML = this.renderDisplayContent();
            displayTab.querySelectorAll<HTMLInputElement>('input[type="checkbox"]').forEach(input => {
                if (checked.has(input.id)) input.checked = checked.get(input.id)!;
            });
            displayTab.querySelector('#fcc-display-slot')!.append(this.fccHost);
            this.attachDisplayListeners(displayTab as HTMLElement);
        }
    }

    // ...

    private renderDisplayContent(): string {
        const isHCP = this.currentStructure.toLowerCase() === 'hcp';
        const isFCC = this.currentStructure.toLowerCase() === 'fcc';
        const title = isHCP ? 'Orientation (HCP)' : isFCC ? 'Orientation (FCC)' : 'Orientation (BCC)';
        
        let orientationCheckboxes = '';
        if (isHCP) {
            orientationCheckboxes = `
                ${this.createColorCheckbox('orient-a', '&lt;a&gt;', DEFAULT_COLORS.hcpFamilies['<a>'], true)}
                ${this.createColorCheckbox('orient-c', '&lt;c&gt;', DEFAULT_COLORS.hcpFamilies['<c>'], true)}
                ${this.createColorCheckbox('orient-ca', '&lt;c+a&gt;', DEFAULT_COLORS.hcpFamilies['<c+a>'], true)}
            `;
        } else {
            orientationCheckboxes = `
                ${this.createColorCheckbox('orient-100', '100', DEFAULT_COLORS.cubicOrientations['100'], true)}
                ${this.createColorCheckbox('orient-110', '110', DEFAULT_COLORS.cubicOrientations['110'], true)}
                ${this.createColorCheckbox('orient-111', '111', DEFAULT_COLORS.cubicOrientations['111'], true)}
                ${isFCC ? this.createColorCheckbox('orient-112', '112', DEFAULT_COLORS.cubicOrientations['112'], true) : ''}
                ${isFCC ? this.createColorCheckbox('orient-221', '221', DEFAULT_COLORS.cubicOrientations['221'], true) : ''}
            `;
        }

        let alloySection = '';
        if (this.currentAlloyTypes) {
            let alloyCheckboxes = '';

            Object.entries(this.currentAlloyTypes).forEach(([id, name]) => {
                // Get color from ATOM_TYPE_COLORS using the numeric id
                const color = ATOM_TYPE_COLORS[parseInt(id)] || '#ffffff';
                alloyCheckboxes += this.createColorCheckbox(`alloy-${name}`, name, color, true);
            });

            alloySection = `
            <div class="control-group">
                <label>Alloy Types</label>
                <div class="checkbox-grid">
                    ${alloyCheckboxes}
                </div>
            </div>
            `;
        }

        return `
            <div class="control-group">
                <label>Components</label>
                <div class="checkbox-grid">
                    ${this.createCheckbox('show-atoms', 'Lattice atoms', false)}
                    ${this.createCheckbox('show-defects', 'Defects', true)}
                    ${this.createCheckbox('show-loops', 'Loops', true)}
                    ${this.createCheckbox('show-lines', 'Lines', true)}
                    ${this.createCheckbox('show-savi-lines', 'SAVI defect lines', false).replace('class="checkbox-item"', `class="checkbox-item"${this.comparison ? '' : ' style="display:none"'}`)}
                    ${isHCP ? this.createCheckbox('show-context-outlines', 'Uncounted outlines', true) : ''}
                    ${isHCP ? this.createCheckbox('show-partial-tracks', 'HCP partial tracks', true) : ''}
                    ${isHCP ? this.createCheckbox('show-contact-evidence', 'Half-step contacts · evidence', false) : ''}
                </div>
            </div>

            <div id="fcc-display-slot"></div>

            <div class="control-group">
                <label>Defect Types</label>
                <div class="checkbox-grid">
                    ${this.createCheckbox('show-sias', 'SIAs', true)}
                    ${this.createCheckbox('show-vacancies', 'Vacancies', true)}
                    ${this.createCheckbox('show-bulk', 'Bulk', true)}
                    ${this.createCheckbox('show-boundary', 'Boundary', true)}
                </div>
            </div>

            ${isFCC ? '<div class="control-group"><label>FCC family selection</label>' + this.createCheckbox('fcc-perfect-only', 'Strict FCC perfect family · ½〈110〉 only', false) + '<small>Display selection only. Frank and other partials are hidden; saved totals remain unchanged.</small></div>' : ''}

            ${alloySection}

            <div class="control-group">
                <label>${title}</label>
                <div class="checkbox-grid single-col">
                    ${orientationCheckboxes}
                </div>
            </div>

            <div class="control-group">
                <label>Defect Color Mode</label>
                <div class="multi-btn-group" id="sia-color-mode-group">
                    <button class="multi-btn active" data-value="orientation">Orientation</button>
                    <button class="multi-btn" data-value="type">Alloy Type</button>
                    <button class="multi-btn" data-value="cluster">Cluster Label</button>
                </div>
            </div>

            <div class="button-row" style="margin-top: 16px;">
                <button id="btn-show-all" class="action-btn primary">Show All</button>
                <button id="btn-loops-only" class="action-btn">Loops Only</button>
            </div>
        `;
    }

    private renderAppearanceContent(): string {
        const app = this.currentAppearance;

        return `
            <div class="control-group">
                <label>View Mode</label>
                <div class="multi-btn-group" id="camera-mode-group">
                    <button class="multi-btn active" data-value="perspective">Perspective</button>
                    <button class="multi-btn" data-value="orthographic">Orthographic</button>
                </div>
            </div>

            <div class="control-group">
                <label>Scaling</label>
                ${this.createSlider('scale-defects', 'Defect Size', 0.1, 2.0, app.scaleDefects)}
                ${this.createSlider('scale-loops', 'Loop Thickness', 0.1, 3.0, app.scaleLoops)}
                ${this.createSlider('scale-lines', 'Line Thickness', 0.1, 3.0, app.scaleLines)}
                ${this.createSlider('opacity-bulk', 'Annihilated Vac. Opacity', 0.0, 1.0, app.opacityBulk)}
            </div>

            <div class="control-group">
                <label>Lattice atoms</label>
                ${this.createSlider('atom-opacity', 'Atom opacity', 0.05, 1, app.atomOpacity ?? .4, .05)}
                ${this.createSlider('atom-size', 'Atom diameter (Å)', .3, 3, app.atomSize ?? 1.0, .1)}
                <label class="sub-label" for="atom-color-mode">Color by</label>
                <select id="atom-color-mode" aria-label="Lattice atom colors"><option value="auto">Crystal structure</option></select>
                <div id="atom-scalar-controls" class="scalar-controls" hidden>
                    <select id="atom-colormap" aria-label="Colormap"><option value="viridis">Viridis</option><option value="plasma">Plasma</option><option value="magma">Magma</option><option value="coolwarm">Cool–warm</option></select>
                    <div class="range-row"><input id="atom-range-min" type="number" step="any" aria-label="Minimum value"><span>to</span><input id="atom-range-max" type="number" step="any" aria-label="Maximum value"><button type="button" id="atom-range-reset" class="mini-btn">Auto</button></div>
                </div>
            </div>
            <div class="control-group">
                <label>Loop Filters</label>
                ${this.createSlider('min-loop-component-size', 'Min Component Size', 0, 50, app.minLoopComponentSize, 1)}
                ${this.createSlider('min-loop-max-diameter', 'Min Max Diameter', 0, 30, app.minLoopMaxDiameter, 1)}
            </div>

            <div class="control-group">
                <label>Loop Coloring</label>
                <div class="multi-btn-group" id="loop-color-mode-group">
                    <button class="multi-btn active" data-value="orientation">Orientation</button>
                    <button class="multi-btn" data-value="character">Character</button>
                </div>
            </div>

            <div class="control-group">
                <label>Environment</label>
                <div class="checkbox-grid single-col">
                     ${this.createCheckbox('dark-mode', 'Dark Mode', app.darkMode)}
                     ${this.createCheckbox('tooltip-follow', 'Tooltip Follows Mouse', app.tooltipFollowMouse)}
                     ${this.createCheckbox('show-box', 'Show Box', app.showBox)}
                     ${this.createCheckbox('show-axis-markers', 'Show Axis', app.showAxisMarkers)}
                </div>
            </div>

            <div class="control-group">
                <label>Camera Actions</label>
                <div class="button-row compact">
                    <button class="action-btn camera-action" data-action="reset">Reset</button>
                    <button class="action-btn camera-action" data-action="align-flip" title="Flip View (Opposite)">Flip</button>
                    <button class="action-btn camera-action" data-action="align-x" title="Align X (100)">X</button>
                    <button class="action-btn camera-action" data-action="align-y" title="Align Y (010)">Y</button>
                    <button class="action-btn camera-action" data-action="align-z" title="Align Z (001)">Z</button>
                </div>
                <div class="button-row compact" style="margin-top: 6px;">
                    <button class="action-btn camera-action" data-action="align-xy" title="Align XY (110)">XY</button>
                    <button class="action-btn camera-action" data-action="align-xz" title="Align XZ (101)">XZ</button>
                    <button class="action-btn camera-action" data-action="align-yz" title="Align YZ (011)">YZ</button>
                    <button class="action-btn camera-action" data-action="align-diag" title="Align Diagonal (111)">XYZ</button>
                </div>
                <div class="button-row compact" style="margin-top: 6px;">
                    <button class="action-btn camera-action" data-action="rotate-x" title="Rotate +90° around X">Rot X</button>
                    <button class="action-btn camera-action" data-action="rotate-y" title="Rotate +90° around Y">Rot Y</button>
                    <button class="action-btn camera-action" data-action="rotate-z" title="Rotate +90° around Z">Rot Z</button>
                </div>
                <div class="button-row compact" style="margin-top: 6px;">
                    <button class="action-btn camera-action" data-action="flip-x" title="Flip across X">Flip X</button>
                    <button class="action-btn camera-action" data-action="flip-y" title="Flip across Y">Flip Y</button>
                    <button class="action-btn camera-action" data-action="flip-z" title="Flip across Z">Flip Z</button>
                </div>
            </div>
        `;
    }

    private renderClippingContent(): string {
        const clip = this.currentClipping;
        return `
            ${this.createRangeControl('X', 'clip-x', clip.minX, clip.maxX, 0, 2000)}
            ${this.createRangeControl('Y', 'clip-y', clip.minY, clip.maxY, 0, 2000)}
            ${this.createRangeControl('Z', 'clip-z', clip.minZ, clip.maxZ, 0, 2000)}

            <div class="control-group">
                <label>Slicing Options</label>
                <div class="checkbox-grid single-col">
                    ${this.createCheckbox('use-cascade-bounds', 'Auto-slice to cascade bounds', this.useCascadeBounds)}
                </div>
            </div>

            <div class="button-row">
                <button id="btn-reset-clip" class="action-btn">Reset to Full Box</button>
            </div>
        `;
    }

    private createRangeControl(label: string, id: string, minVal: number, maxVal: number, rangeMin: number, rangeMax: number): string {
        const minRounded = minVal.toFixed(2);
        const maxRounded = maxVal.toFixed(2);
        return `
            <div class="control-group range-group" id="group-${id}">
                <div class="range-header">
                    <label>${label} Axis</label>
                    <div class="range-inputs">
                        <input type="number" id="${id}-min-input" value="${minRounded}" class="tiny-input" step="0.01">
                        <span>to</span>
                        <input type="number" id="${id}-max-input" value="${maxRounded}" class="tiny-input" step="0.01">
                    </div>
                </div>
                <div class="range-slider-container">
                    <!-- Simple dual slider simulation using two ranges -->
                    <input type="range" id="${id}-min" min="${rangeMin}" max="${rangeMax}" value="${minVal}" class="range-min">
                    <input type="range" id="${id}-max" min="${rangeMin}" max="${rangeMax}" value="${maxVal}" class="range-max">
                </div>
            </div>
        `;
    }

    private comparison = false;

    public setComparison(active: boolean, visibility: VisibilityState): void {
        this.comparison = active;
        const labels = {'show-loops': active ? 'SAVI contours · solid' : 'Loops', 'show-lines': active ? 'DXA segments · dashed' : 'Lines'};
        Object.entries(labels).forEach(([id, label]) => {
            const span = this.panel.querySelector(`#wrapper-${id} span`);
            if (span) span.textContent = label;
        });
        // SAVI's crowdion / dumbbell lines have their own switch in a comparison, where 'Lines' means DXA.
        const saviLines = this.panel.querySelector<HTMLElement>('#wrapper-show-savi-lines');
        if (saviLines) saviLines.style.display = active ? '' : 'none';   // .checkbox-item sets display, so [hidden] alone would not hide it
        const states = {'fcc-perfect-only': visibility.fccPerfectOnly, 'show-loops': visibility.showLoops, 'show-lines': visibility.showLines, 'show-savi-lines': visibility.showSaviLines, 'show-contact-evidence': visibility.showContactEvidence, 'show-partial-tracks': visibility.showPartialTracks, 'show-context-outlines': visibility.showContextOutlines, 'show-defects': visibility.showDefects};
        Object.entries(states).forEach(([id, checked]) => {
            const input = this.panel.querySelector<HTMLInputElement>('#' + id);
            if (input) input.checked = Boolean(checked);
        });
    }

    private createCheckbox(id: string, label: string, checked: boolean): string {
        // Use a wrapper ID to attach listeners programmatically
        return `
            <div class="checkbox-item" id="wrapper-${id}">
                <input type="checkbox" id="${id}" ${checked ? 'checked' : ''}>
                <span>${label}</span>
            </div>
        `;
    }

    private createColorCheckbox(id: string, label: string, color: string, checked: boolean): string {
        // Use a wrapper ID to attach listeners programmatically
        return `
            <div class="checkbox-item" id="wrapper-${id}">
                <span class="color-indicator" style="background: ${color};"></span>
                <input type="checkbox" id="${id}" ${checked ? 'checked' : ''}>
                <span>${label}</span>
            </div>
        `;
    }

    private createSlider(id: string, label: string, min: number, max: number, val: number, step: number = 0.1): string {
        return `
            <div class="slider-control">
                <div class="slider-label">
                    <span>${label}</span>
                    <span class="value" id="${id}-val">${val}</span>
                </div>
                <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}">
            </div>
        `;
    }

    public updateClippingBounds(boxSize: [number, number, number], origin: [number, number, number] = [0,0,0]): void {
        this.minBounds = origin;
        this.maxBounds = [boxSize[0]+origin[0],boxSize[1]+origin[1],boxSize[2]+origin[2]];
        const ranges = [
            { id: 'clip-x', min: origin[0], max: this.maxBounds[0] },
            { id: 'clip-y', min: origin[1], max: this.maxBounds[1] },
            { id: 'clip-z', min: origin[2], max: this.maxBounds[2] }
        ];

        ranges.forEach(r => {
            const minInput = this.panel.querySelector(`#${r.id}-min`) as HTMLInputElement;
            const maxInput = this.panel.querySelector(`#${r.id}-max`) as HTMLInputElement;

            if (minInput && maxInput) {
                minInput.min = r.min.toString();
                maxInput.min = r.min.toString();
                minInput.max = r.max.toString();
                maxInput.max = r.max.toString();
            }
        });
    }

    public updateCascadeBounds(bounds: ClippingState, autoApply = true): void {
        this.cascadeBounds = bounds;
        // Auto-apply if checkbox is enabled
        if (this.useCascadeBounds && autoApply) {
            this.applyCascadeBounds();
        }
    }

    private applyCascadeBounds(): void {
        if (!this.cascadeBounds) return;

        // Update UI
        this.setClippingState({ ...this.currentClipping, ...this.cascadeBounds });
        // Update Scene
        this.onClippingChangeCallback(this.cascadeBounds);
    }

    public setClippingState(state: ClippingState): void {
        this.currentClipping = state;

        // Update range inputs
        const updateRange = (axis: 'x' | 'y' | 'z', min: number, max: number) => {
            const rangeMin = this.panel.querySelector(`#clip-${axis}-min`) as HTMLInputElement;
            const rangeMax = this.panel.querySelector(`#clip-${axis}-max`) as HTMLInputElement;
            const numMin = this.panel.querySelector(`#clip-${axis}-min-input`) as HTMLInputElement;
            const numMax = this.panel.querySelector(`#clip-${axis}-max-input`) as HTMLInputElement;

            if (rangeMin) rangeMin.value = min.toString();
            if (rangeMax) rangeMax.value = max.toString();
            if (numMin) numMin.value = min.toFixed(2);
            if (numMax) numMax.value = max.toFixed(2);
        };

        updateRange('x', state.minX, state.maxX);
        updateRange('y', state.minY, state.maxY);
        updateRange('z', state.minZ, state.maxZ);
    }

    private attachDisplayListeners(container: HTMLElement): void {
        // Helper to bind checkbox events robustly
        const bindCheckbox = (id: string, key: string, callback: (val: any) => void) => {
            const checkbox = container.querySelector(`#${id}`) as HTMLInputElement;
            const wrapper = container.querySelector(`#wrapper-${id}`) as HTMLElement;

            if (checkbox) {
                // Prevent bubbling to wrapper when clicking input directly
                checkbox.addEventListener('click', (e) => e.stopPropagation());

                // Handle change event
                checkbox.addEventListener('change', () => {
                    callback({ [key]: checkbox.checked });
                });
            }

            if (wrapper && checkbox) {
                // Wrapper click toggles input
                wrapper.addEventListener('click', () => {
                    if (checkbox.disabled) return;
                    checkbox.checked = !checkbox.checked;
                    checkbox.dispatchEvent(new Event('change'));
                });
            }
        };

        // Visibility Toggles
        const checkboxMap: Record<string, keyof VisibilityState | string> = {
            'fcc-perfect-only': 'fccPerfectOnly',
            'show-atoms': 'showAtoms',
            'show-defects': 'showDefects',
            'show-loops': 'showLoops',
            'show-lines': 'showLines',
            'show-savi-lines': 'showSaviLines',
            'show-contact-evidence': 'showContactEvidence',
            'show-partial-tracks': 'showPartialTracks',
            'show-context-outlines': 'showContextOutlines',
            'show-sias': 'showSIAs',
            'show-vacancies': 'showVacancies',
            'show-bulk': 'showBulkPoints',
            'show-boundary': 'showBoundaryPoints'
        };
        Object.entries(checkboxMap).forEach(([id, key]) => {
            bindCheckbox(id, key, this.onChangeCallback);
        });

        // Orientation filters
        const isHCP = this.currentStructure.toLowerCase() === 'hcp';
        const isFCC = this.currentStructure.toLowerCase() === 'fcc';
        const orientFilters: Record<string, string> = isHCP ? {
            'orient-a': '<a>',
            'orient-c': '<c>',
            'orient-ca': '<c+a>'
        } : {
            'orient-100': '100',
            'orient-110': '110',
            'orient-111': '111',
            ...(isFCC ? { 'orient-112': '112', 'orient-221': '221' } : {})
        };

        Object.entries(orientFilters).forEach(([id, key]) => {
            const checkbox = container.querySelector(`#${id}`) as HTMLInputElement;
            const wrapper = container.querySelector(`#wrapper-${id}`) as HTMLElement;

            if (checkbox) {
                checkbox.addEventListener('click', (e) => e.stopPropagation());
                checkbox.addEventListener('change', () => {
                    this.onChangeCallback({
                        orientationFilters: { [key]: checkbox.checked } as VisibilityState['orientationFilters']
                    });
                });
            }
            if (wrapper && checkbox) {
                wrapper.addEventListener('click', () => {
                    if (checkbox.disabled) return;
                    checkbox.checked = !checkbox.checked;
                    checkbox.dispatchEvent(new Event('change'));
                });
            }
        });

        // Alloy filters
        if (this.currentAlloyTypes) {
            Object.entries(this.currentAlloyTypes).forEach(([_id, name]) => {
                const id = `alloy-${name}`;
                const checkbox = container.querySelector(`#${id}`) as HTMLInputElement;
                const wrapper = container.querySelector(`#wrapper-${id}`) as HTMLElement;

                if (checkbox) {
                    checkbox.addEventListener('click', (e) => e.stopPropagation());
                    checkbox.addEventListener('change', () => {
                        this.onChangeCallback({
                            alloyFilters: { [name]: checkbox.checked }
                        });
                    });
                }
                if (wrapper && checkbox) {
                    wrapper.addEventListener('click', () => {
                        if (checkbox.disabled) return;
                    checkbox.checked = !checkbox.checked;
                        checkbox.dispatchEvent(new Event('change'));
                    });
                }
            });
        }

        // SIA Color Mode Multi-Buttons
        const siaColorModeGroup = container.querySelector('#sia-color-mode-group');
        if (siaColorModeGroup) {
            const btns = siaColorModeGroup.querySelectorAll('.multi-btn');
            const currentMode = this.currentAppearance.siaColorMode || 'orientation';
            btns.forEach(b => {
                if ((b as HTMLElement).dataset.value === currentMode) b.classList.add('active');
                else b.classList.remove('active');
                
                b.addEventListener('click', (e) => {
                    const target = e.currentTarget as HTMLElement;
                    const mode = target.dataset.value;
                    if (mode) {
                        btns.forEach(btn => btn.classList.remove('active'));
                        target.classList.add('active');
                        this.onAppearanceChangeCallback({
                            siaColorMode: mode as 'orientation' | 'type' | 'cluster'
                        });
                    }
                });
            });
        }

        // Buttons
        container.querySelector('#btn-show-all')?.addEventListener('click', () => {
            this.setAllCheckboxes(true);
            this.onChangeCallback({
                showDefects: true, showLoops: true, showLines: true,
                showSIAs: true, showVacancies: true,
                showBulkPoints: true, showBoundaryPoints: true
            });
        });

        container.querySelector('#btn-loops-only')?.addEventListener('click', () => {
            this.onChangeCallback({ showDefects: false, showLoops: true, showLines: false });
            this.updateCheckboxState('show-defects', false);
            this.updateCheckboxState('show-loops', true);
            this.updateCheckboxState('show-lines', false);
        });

    }

    private attachListeners(panel: HTMLElement): void {
        const tabs = panel.querySelectorAll('.tab-btn');
        tabs.forEach(tab => {
            tab.addEventListener('click', (e) => {
                const targetTab = (e.currentTarget as HTMLElement).dataset.tab;
                if (!targetTab) return;
                tabs.forEach(t => t.classList.remove('active'));
                (e.currentTarget as HTMLElement).classList.add('active');
                panel.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
                panel.querySelector(`#tab-${targetTab}`)?.classList.add('active');
            });
        });

        const displayTab = panel.querySelector('#tab-display') as HTMLElement;
        if (displayTab) {
            this.attachDisplayListeners(displayTab);
        }

        panel.querySelector<HTMLSelectElement>('#atom-color-mode')?.addEventListener('change', e => {
            this.onAppearanceChangeCallback({ atomColorMode: (e.target as HTMLSelectElement).value });
        });
        panel.querySelector<HTMLSelectElement>('#atom-colormap')?.addEventListener('change', e => {
            this.onAppearanceChangeCallback({ atomColormap: (e.target as HTMLSelectElement).value });
        });
        const sendRange = () => {
            const lo = parseFloat(panel.querySelector<HTMLInputElement>('#atom-range-min')!.value);
            const hi = parseFloat(panel.querySelector<HTMLInputElement>('#atom-range-max')!.value);
            if (Number.isFinite(lo) && Number.isFinite(hi) && hi > lo) this.onAppearanceChangeCallback({ atomRange: [lo, hi] });
        };
        panel.querySelector('#atom-range-min')?.addEventListener('change', sendRange);
        panel.querySelector('#atom-range-max')?.addEventListener('change', sendRange);
        panel.querySelector('#atom-range-reset')?.addEventListener('click', () => this.onAppearanceChangeCallback({ atomRange: null }));

        // Sliders
        const sliderMap: Record<string, keyof AppearanceState> = {
            'atom-opacity': 'atomOpacity',
            'atom-size': 'atomSize',
            'scale-defects': 'scaleDefects',
            'scale-loops': 'scaleLoops',
            'scale-lines': 'scaleLines',
            'min-loop-component-size': 'minLoopComponentSize',
            'min-loop-max-diameter': 'minLoopMaxDiameter',
            'opacity-bulk': 'opacityBulk'
        };
        Object.entries(sliderMap).forEach(([id, key]) => {
            const slider = panel.querySelector(`#${id}`) as HTMLInputElement;
            if (slider) {
                slider.addEventListener('input', (e) => {
                    const target = e.target as HTMLInputElement;
                    const value = parseFloat(target.value);
                    const display = panel.querySelector(`#${target.id}-val`);
                    if (display) display.textContent = target.value;
                    this.currentAppearance = { ...this.currentAppearance, [key]: value };
                    this.onAppearanceChangeCallback({ [key]: value });
                });
            }
        });

        // Appearance Checkboxes
        const appearanceCheckboxMap: Record<string, keyof AppearanceState> = {
            'dark-mode': 'darkMode',
            'tooltip-follow': 'tooltipFollowMouse',
            'show-box': 'showBox',
            'show-axis-markers': 'showAxisMarkers'
        };
        Object.entries(appearanceCheckboxMap).forEach(([id, key]) => {
            // Helper to bind checkbox events robustly
            const bindCheckbox = (cid: string, ckey: string, callback: (val: any) => void) => {
                const checkbox = panel.querySelector(`#${cid}`) as HTMLInputElement;
                const wrapper = panel.querySelector(`#wrapper-${cid}`) as HTMLElement;

                if (checkbox) {
                    checkbox.addEventListener('click', (e) => e.stopPropagation());
                    checkbox.addEventListener('change', () => {
                        callback({ [ckey]: checkbox.checked });
                    });
                }

                if (wrapper && checkbox) {
                    wrapper.addEventListener('click', () => {
                        if (checkbox.disabled) return;
                    checkbox.checked = !checkbox.checked;
                        checkbox.dispatchEvent(new Event('change'));
                    });
                }
            };
            bindCheckbox(id, key, this.onAppearanceChangeCallback);
        });

        // Loop Color Mode Multi-Buttons
        const loopColorModeGroup = panel.querySelector('#loop-color-mode-group');
        if (loopColorModeGroup) {
            const btns = loopColorModeGroup.querySelectorAll('.multi-btn');
            const currentMode = this.currentAppearance.loopColorMode || 'orientation';
            btns.forEach(b => {
                if ((b as HTMLElement).dataset.value === currentMode) b.classList.add('active');
                else b.classList.remove('active');

                b.addEventListener('click', (e) => {
                    const target = e.currentTarget as HTMLElement;
                    const mode = target.dataset.value;
                    if (mode) {
                        btns.forEach(btn => btn.classList.remove('active'));
                        target.classList.add('active');
                        this.onAppearanceChangeCallback({
                            loopColorMode: mode as 'orientation' | 'character'
                        });
                    }
                });
            });
        }

        // Camera Mode Multi-Buttons (in Appearance tab)
        const cameraModeGroup = panel.querySelector('#camera-mode-group');
        if (cameraModeGroup) {
            const btns = cameraModeGroup.querySelectorAll('.multi-btn');
            const currentMode = this.currentAppearance.cameraMode || 'perspective';
            btns.forEach(b => {
                if ((b as HTMLElement).dataset.value === currentMode) b.classList.add('active');
                else b.classList.remove('active');

                b.addEventListener('click', (e) => {
                    const target = e.currentTarget as HTMLElement;
                    const mode = target.dataset.value;
                    if (mode) {
                        btns.forEach(btn => btn.classList.remove('active'));
                        target.classList.add('active');
                        this.onAppearanceChangeCallback({
                            cameraMode: mode as 'perspective' | 'orthographic'
                        });
                    }
                });
            });
        }

        // Clipping Controls
        const setupRange = (_axis: 'X' | 'Y' | 'Z', id: string, minKey: keyof ClippingState, maxKey: keyof ClippingState) => {
            const rangeMin = panel.querySelector(`#${id}-min`) as HTMLInputElement;
            const rangeMax = panel.querySelector(`#${id}-max`) as HTMLInputElement;
            const numMin = panel.querySelector(`#${id}-min-input`) as HTMLInputElement;
            const numMax = panel.querySelector(`#${id}-max-input`) as HTMLInputElement;

            const update = () => {
                let minVal = parseFloat(rangeMin.value);
                let maxVal = parseFloat(rangeMax.value);

                // Prevent crossover
                if (minVal > maxVal - 1) {
                    minVal = maxVal - 1;
                    rangeMin.value = minVal.toString();
                }

                numMin.value = minVal.toFixed(2);
                numMax.value = maxVal.toFixed(2);

                this.onClippingChangeCallback({ [minKey]: minVal, [maxKey]: maxVal });
            };

            const updateFromNum = () => {
                let minVal = parseFloat(numMin.value);
                let maxVal = parseFloat(numMax.value);

                rangeMin.value = minVal.toString();
                rangeMax.value = maxVal.toString();
                numMin.value = minVal.toFixed(2);
                numMax.value = maxVal.toFixed(2);
                this.onClippingChangeCallback({ [minKey]: minVal, [maxKey]: maxVal });
            }

            rangeMin?.addEventListener('input', update);
            rangeMax?.addEventListener('input', update);
            numMin?.addEventListener('change', updateFromNum);
            numMax?.addEventListener('change', updateFromNum);
        };

        setupRange('X', 'clip-x', 'minX', 'maxX');
        setupRange('Y', 'clip-y', 'minY', 'maxY');
        setupRange('Z', 'clip-z', 'minZ', 'maxZ');

        panel.querySelector('#btn-reset-clip')?.addEventListener('click', () => {
            if (this.maxBounds) {
                const fullBounds = {
                    minX: this.minBounds[0], maxX: this.maxBounds[0],
                    minY: this.minBounds[1], maxY: this.maxBounds[1],
                    minZ: this.minBounds[2], maxZ: this.maxBounds[2]
                };
                // Update UI
                this.setClippingState({ ...this.currentClipping, ...fullBounds });
                // Update Scene
                this.onClippingChangeCallback(fullBounds);
            }
        });

        // Cascade bounds checkbox
        panel.querySelector('#use-cascade-bounds')?.addEventListener('change', (e) => {
            const target = e.target as HTMLInputElement;
            this.useCascadeBounds = target.checked;
            if (this.useCascadeBounds && this.cascadeBounds) {
                this.applyCascadeBounds();
            }
        });

        // Buttons
        panel.querySelector('#btn-show-all')?.addEventListener('click', () => {
            this.setAllCheckboxes(true);
            this.onChangeCallback({
                showDefects: true, showLoops: true, showLines: true,
                showSIAs: true, showVacancies: true,
                showBulkPoints: true, showBoundaryPoints: true
            });
        });

        panel.querySelector('#btn-loops-only')?.addEventListener('click', () => {
            this.onChangeCallback({ showDefects: false, showLoops: true, showLines: false });
            this.updateCheckboxState('show-defects', false);
            this.updateCheckboxState('show-loops', true);
            this.updateCheckboxState('show-lines', false);
        });

        // Camera Actions (now in Appearance tab)
        panel.querySelectorAll('.camera-action').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const action = (e.currentTarget as HTMLElement).dataset.action;
                if (action) {
                    this.onCameraActionCallback(action);
                }
            });
        });
    }

    private updateCheckboxState(id: string, checked: boolean): void {
        const cb = this.panel.querySelector(`#${id}`) as HTMLInputElement;
        if (cb) cb.checked = checked;
    }

    private setAllCheckboxes(checked: boolean): void {
        this.panel.querySelectorAll('#tab-display input[type="checkbox"]').forEach(cb => {
            (cb as HTMLInputElement).checked = checked;
        });
    }
}
