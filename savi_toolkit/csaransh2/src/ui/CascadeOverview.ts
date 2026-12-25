import './styles.css';

/**
 * Summary info for a single cascade
 */
export interface CascadeSummary {
    index: number;
    substrate?: string;
    potential?: string;
    energy?: number;
    nSia?: number;
    nVac?: number;
    nClustersI?: number;
    nClustersV?: number;
    fileName?: string;
    xyzFile?: string;
}

/**
 * Aggregate statistics for the dataset
 */
export interface AggregateStats {
    totalCascades: number;
    energyMin: number;
    energyMax: number;
    substrates: string[];
    potentials: string[];
}

/**
 * Cascade Overview Panel - shows aggregate stats and table of cascade summaries
 */
export class CascadeOverview {
    private panel: HTMLElement;
    private statsBar: HTMLElement;
    private tableContainer: HTMLElement;
    private summaries: CascadeSummary[] = [];
    private currentPage: number = 0;
    private pageSize: number = 5;
    private sortColumn: string = 'index';
    private sortDirection: 'asc' | 'desc' = 'asc';
    private onSelectCascade: (index: number) => void;
    private isPinned: boolean = false;
    private isCollapsed: boolean = false;
    private currentCascadeIndex: number = 0;
    private hasPotentials: boolean = true;
    private hasFileColumns: boolean = false;
    private sourceName: string | null = null;
    
    // Auto-docking
    private isDocked: boolean = false;
    private dockTimer: number | null = null;
    private readonly DOCK_TIMEOUT = 10000; // 10 seconds

    constructor(container: HTMLElement, onSelectCascade: (index: number) => void) {
        this.onSelectCascade = onSelectCascade;

        this.panel = this.createPanel();
        this.statsBar = this.createStatsBar();
        this.tableContainer = this.createTableContainer();

        this.panel.appendChild(this.statsBar);
        this.panel.appendChild(this.tableContainer);
        container.appendChild(this.panel);

        // Prevent clicks inside table from bubbling up
        this.tableContainer.addEventListener('click', (e) => {
            e.stopPropagation();
            this.resetDockTimer();
        });

        // Click outside to collapse (unless pinned)
        document.addEventListener('click', (e) => {
            if (!this.isPinned && !this.isCollapsed && !this.panel.contains(e.target as Node)) {
                this.collapse();
            }
        });
        
        // Setup Auto-docking
        this.panel.addEventListener('mouseenter', () => this.undock());
        this.panel.addEventListener('mouseleave', () => this.resetDockTimer());
        this.resetDockTimer();
    }

    private resetDockTimer(): void {
        if (this.dockTimer) {
            window.clearTimeout(this.dockTimer);
            this.dockTimer = null;
        }
        
        if (this.isDocked) {
            this.undock();
        }
        
        if (!this.isPinned && this.isCollapsed) {
             // If collapsed and not pinned, start timer to dock
             this.dockTimer = window.setTimeout(() => this.dock(), this.DOCK_TIMEOUT);
        }
    }

    private dock(): void {
        this.isDocked = true;
        this.panel.classList.add('docked');
    }

    private undock(): void {
        this.isDocked = false;
        this.panel.classList.remove('docked');
        this.resetDockTimer();
    }

    private createPanel(): HTMLElement {
        const panel = document.createElement('div');
        panel.id = 'cascade-overview';
        panel.className = 'cascade-overview hidden';
        return panel;
    }

    private createStatsBar(): HTMLElement {
        const bar = document.createElement('div');
        bar.className = 'cascade-stats-bar';
        // Buttons on Left, Content on Right
        bar.innerHTML = `
            <div class="stats-bar-controls">
                <button id="pin-overview" class="icon-btn" title="Pin panel">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <line x1="12" y1="17" x2="12" y2="22"></line>
                        <path d="M5 17h14v-1.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V6h1a2 2 0 0 0 0-4H8a2 2 0 0 0 0 4h1v4.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V17z"></path>
                    </svg>
                </button>
                <button id="toggle-overview" class="icon-btn" title="Collapse">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <polyline points="6 9 12 15 18 9"></polyline>
                    </svg>
                </button>
            </div>
            <div class="stats-bar-content">
                <span class="stats-item">Cascades: <strong id="total-cascades">0</strong></span>
                <span class="stats-item">File: <strong id="source-name">-</strong></span>
                <span class="stats-item">Energy: <strong id="energy-range">-</strong></span>
                <span class="stats-item">Substrates: <strong id="substrates">-</strong></span>
                <span class="stats-item">Potentials: <strong id="potentials">-</strong></span>
            </div>
        `;

        // Click stats bar (header) to toggle
        bar.addEventListener('click', (e) => {
            // Check if click originated from a button to avoid double-toggling
            if (!(e.target as HTMLElement).closest('button')) {
                this.toggleCollapse();
            }
        });
        
        // Pin button
        bar.querySelector('#pin-overview')?.addEventListener('click', (e) => {
            e.stopPropagation();
            this.isPinned = !this.isPinned;
            const btn = bar.querySelector('#pin-overview');
            if (btn) {
                if (this.isPinned) {
                    btn.classList.add('pinned');
                    btn.setAttribute('title', 'Unpin panel');
                } else {
                    btn.classList.remove('pinned');
                    btn.setAttribute('title', 'Pin panel');
                }
            }
        });

        // Toggle button
        bar.querySelector('#toggle-overview')?.addEventListener('click', (e) => {
            e.stopPropagation();
            this.toggleCollapse();
        });

        return bar;
    }

    private createTableContainer(): HTMLElement {
        const container = document.createElement('div');
        container.className = 'cascade-table-container';
        return container;
    }

    /**
     * Update the displayed filename (e.g. when navigating frames in manifest mode)
     */
    public updateCurrentFileName(fileName: string, xyzFile?: string): void {
        const sourceEl = this.statsBar.querySelector('#source-name');
        if (sourceEl) {
            sourceEl.textContent = xyzFile ? `${xyzFile} (${fileName})` : fileName;
            sourceEl.setAttribute('title', xyzFile ? `XYZ: ${xyzFile} | JSON: ${fileName}` : fileName);
        }
    }

    /**
     * Load cascade summaries and aggregate stats
     */
    public loadSummaries(summaries: CascadeSummary[], stats: AggregateStats, sourceName?: string): void {
        this.summaries = summaries;
        this.hasPotentials = stats.potentials.length > 0;
        this.hasFileColumns = summaries.some(s => s.fileName || s.xyzFile);
        this.sourceName = sourceName || null;
        this.currentPage = 0;
        this.updateStatsBar(stats);
        this.renderTable();
        this.show();
    }

    private updateStatsBar(stats: AggregateStats): void {
        // Energy range
        const energyRange = stats.energyMax > 0
            ? `${stats.energyMin.toFixed(0)} - ${stats.energyMax.toFixed(0)} keV`
            : 'N/A';

        // Substrates
        const substrateStr = stats.substrates.length <= 3
            ? stats.substrates.join(', ')
            : `${stats.substrates.length} types`;

        // Potentials
        const potentialStr = stats.potentials.length <= 3
            ? stats.potentials.join(', ')
            : `${stats.potentials.length} types`;

        // Update DOM
        const totalEl = this.statsBar.querySelector('#total-cascades');
        const energyEl = this.statsBar.querySelector('#energy-range');
        const sourceEl = this.statsBar.querySelector('#source-name');
        const substratesEl = this.statsBar.querySelector('#substrates');
        const potentialsEl = this.statsBar.querySelector('#potentials');
        const potentialsContainer = potentialsEl?.parentElement;

        if (totalEl) totalEl.textContent = stats.totalCascades.toString();
        if (sourceEl) sourceEl.textContent = this.sourceName || '-';
        if (energyEl) energyEl.textContent = energyRange;
        if (substratesEl) substratesEl.textContent = substrateStr;
        
        if (potentialsEl) {
            potentialsEl.textContent = potentialStr;
            if (potentialsContainer) {
                (potentialsContainer as HTMLElement).style.display = this.hasPotentials ? 'inline' : 'none';
            }
        }
    }

    private renderTable(): void {
        const startIdx = this.currentPage * this.pageSize;
        const endIdx = Math.min(startIdx + this.pageSize, this.summaries.length);
        const pageData = this.summaries.slice(startIdx, endIdx);

        const totalPages = Math.ceil(this.summaries.length / this.pageSize);

        this.tableContainer.innerHTML = `
            <table class="cascade-table">
                <thead>
                    <tr>
                        <th class="action-col"></th>
                        ${this.createHeader('index', '#')}
                        ${this.createHeader('substrate', 'Substrate')}
                        ${this.hasPotentials ? this.createHeader('potential', 'Potential') : ''}
                        ${this.createHeader('energy', 'Energy (keV)')}
                        ${this.createHeader('nSia', 'SIAs')}
                        ${this.createHeader('nClustersI', 'SIA Cl.')}
                        ${this.createHeader('nClustersV', 'Vac Cl.')}
                        ${this.hasFileColumns ? this.createHeader('xyzFile', 'XYZ File') : ''}
                        ${this.hasFileColumns ? this.createHeader('fileName', 'JSON File') : ''}
                    </tr>
                </thead>
                <tbody>
                    ${pageData.map((summary) => this.createRow(summary)).join('')}
                </tbody>
            </table>
            <div class="table-pagination">
                <div class="pagination-left">
                    <span class="page-size-label">Show</span>
                    <select id="page-size" class="page-size-select">
                        <option value="5" ${this.pageSize === 5 ? 'selected' : ''}>5</option>
                        <option value="10" ${this.pageSize === 10 ? 'selected' : ''}>10</option>
                        <option value="20" ${this.pageSize === 20 ? 'selected' : ''}>20</option>
                        <option value="50" ${this.pageSize === 50 ? 'selected' : ''}>50</option>
                    </select>
                    <span class="page-size-label">entries</span>
                </div>
                <div class="pagination-center">
                    <button id="prev-page" ${this.currentPage === 0 ? 'disabled' : ''}>‹</button>
                    <span>${this.currentPage + 1} / ${totalPages}</span>
                    <button id="next-page" ${this.currentPage >= totalPages - 1 ? 'disabled' : ''}>›</button>
                </div>
                <div class="pagination-right">
                    <span class="total-entries">${this.summaries.length} total</span>
                </div>
            </div>
        `;

        // Attach event listeners
        this.attachTableListeners();
    }

    private createHeader(column: string, label: string): string {
        const isSorted = this.sortColumn === column;
        const arrow = isSorted ? (this.sortDirection === 'asc' ? '▲' : '▼') : '';
        return `<th class="sortable" data-column="${column}">${label} ${arrow}</th>`;
    }

    private createRow(summary: CascadeSummary): string {
        const isCurrent = summary.index === this.currentCascadeIndex;
        return `
            <tr class="${isCurrent ? 'current-cascade' : ''}" data-index="${summary.index}">
                <td class="action-col"><button class="view-icon-btn" data-index="${summary.index}" title="View cascade">👁</button></td>
                <td>${summary.index}</td>
                <td>${summary.substrate || 'N/A'}</td>
                ${this.hasPotentials ? `<td>${summary.potential || 'N/A'}</td>` : ''}
                <td>${summary.energy?.toFixed(1) || 'N/A'}</td>
                <td>${summary.nSia ?? '—'}</td>
                <td>${summary.nClustersI ?? '—'}</td>
                <td>${summary.nClustersV ?? '—'}</td>
                ${this.hasFileColumns ? `<td class="file-col" title="${summary.xyzFile || ''}">${summary.xyzFile || '-'}</td>` : ''}
                ${this.hasFileColumns ? `<td class="file-col" title="${summary.fileName || ''}">${summary.fileName || '-'}</td>` : ''}
            </tr>
        `;
    }

    private attachTableListeners(): void {
        // Sort headers
        this.tableContainer.querySelectorAll('.sortable').forEach(th => {
            th.addEventListener('click', (e) => {
                const column = (e.target as HTMLElement).dataset.column;
                if (column) {
                    this.sortBy(column);
                }
            });
        });

        // View icon buttons
        this.tableContainer.querySelectorAll('.view-icon-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const index = parseInt((e.target as HTMLElement).dataset.index || '0');
                this.selectCascade(index);
            });
        });

        // Pagination
        this.tableContainer.querySelector('#prev-page')?.addEventListener('click', () => {
            if (this.currentPage > 0) {
                this.currentPage--;
                this.renderTable();
            }
        });

        this.tableContainer.querySelector('#next-page')?.addEventListener('click', () => {
            const totalPages = Math.ceil(this.summaries.length / this.pageSize);
            if (this.currentPage < totalPages - 1) {
                this.currentPage++;
                this.renderTable();
            }
        });

        // Page size change
        this.tableContainer.querySelector('#page-size')?.addEventListener('change', (e) => {
            const newSize = parseInt((e.target as HTMLSelectElement).value);
            this.pageSize = newSize;
            this.currentPage = 0; // Reset to first page
            this.renderTable();
        });
    }

    private sortBy(column: string): void {
        if (this.sortColumn === column) {
            this.sortDirection = this.sortDirection === 'asc' ? 'desc' : 'asc';
        } else {
            this.sortColumn = column;
            this.sortDirection = 'asc';
        }

        this.summaries.sort((a: any, b: any) => {
            let valA = a[column];
            let valB = b[column];

            // Handle undefined/null
            if (valA === undefined || valA === null) valA = '';
            if (valB === undefined || valB === null) valB = '';

            // Compare
            if (typeof valA === 'number' && typeof valB === 'number') {
                return this.sortDirection === 'asc' ? valA - valB : valB - valA;
            } else {
                const strA = String(valA).toLowerCase();
                const strB = String(valB).toLowerCase();
                if (strA < strB) return this.sortDirection === 'asc' ? -1 : 1;
                if (strA > strB) return this.sortDirection === 'asc' ? 1 : -1;
                return 0;
            }
        });

        this.renderTable();
    }

    private selectCascade(index: number): void {
        this.currentCascadeIndex = index;
        this.onSelectCascade(index);
        // Re-render to update highlighting
        this.renderTable();
        // Auto-collapse unless pinned
        if (!this.isPinned) {
            this.collapse();
        }
    }

    public setCurrentCascade(index: number): void {
        this.currentCascadeIndex = index;
        this.renderTable();
    }

    public show(): void {
        this.panel.classList.remove('hidden');
        this.isCollapsed = false;
        this.updateToggleButton();
    }

    public hide(): void {
        this.panel.classList.add('hidden');
    }

    public toggle(): void {
        this.panel.classList.toggle('hidden');
    }

    private toggleCollapse(): void {
        if (this.isCollapsed) {
            this.expand();
        } else {
            this.collapse();
        }
        this.resetDockTimer();
    }

    collapse(): void {
        if (this.isPinned) return;
        this.isCollapsed = true;
        this.panel.classList.add('collapsed');
        this.updateToggleButton();
        this.resetDockTimer();
    }

    private expand(): void {
        this.isCollapsed = false;
        this.panel.classList.remove('collapsed');
        if (this.isDocked) this.undock();
        this.updateToggleButton();
        this.resetDockTimer();
    }

    private updateToggleButton(): void {
        const btn = this.statsBar.querySelector('#toggle-overview');
        if (btn) {
            if (this.isCollapsed) {
                btn.classList.add('collapsed-icon');
                btn.setAttribute('title', 'Expand');
            } else {
                btn.classList.remove('collapsed-icon');
                btn.setAttribute('title', 'Collapse');
            }
        }
    }
}
