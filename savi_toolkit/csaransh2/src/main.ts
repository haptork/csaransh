import { FccEvidenceRenderer } from './renderers/FccEvidenceRenderer';
import { figureCamera } from './utils/figureCamera';
import { sceneLegends } from './utils/sceneLegend';
import { ExportPanel, type RenderRequest, type RenderResult } from './ui/ExportPanel';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { CascadeVizData, Loop, VisibilityState, AppearanceState, ClippingState, CascadeManifest } from './types';
import { DEFAULT_COLORS, hcpReplacedLoops, hcpUncounted } from './types';
import { SceneManager } from './scene/SceneManager';
import { AtomRenderer } from './renderers/AtomRenderer';
import { DefectRenderer } from './renderers/DefectRenderer';
import { LoopRenderer } from './renderers/LoopRenderer';
import { LineRenderer } from './renderers/LineRenderer';
import { ControlsPanel } from './ui/Controls';
import { TooltipManager } from './ui/Tooltip';
import { LegendPanel } from './ui/Legend';
import { StatsPanel } from './ui/Stats';
import { FileLoader } from './ui/FileLoader';
import { FrameNavigator } from './ui/FrameNavigator';
import { CascadeOverview, type CascadeSummary, type AggregateStats } from './ui/CascadeOverview';
import { shouldPreserveFrameView } from './utils/frameView';
import { loadCascadeData, loadCascadeDetail, validateAndTransform } from './utils/DataLoader';

// Global app state
class CascadeVisualizer {
  private container: HTMLElement;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera | THREE.OrthographicCamera; // Active camera interface
  private perspectiveCamera: THREE.PerspectiveCamera;
  private orthographicCamera: THREE.OrthographicCamera;
  private renderer: THREE.WebGLRenderer;
  private controls: OrbitControls;
  private sceneManager: SceneManager;
  private defectRenderer: DefectRenderer;
  private atomRenderer: AtomRenderer;
  private fccRenderer: FccEvidenceRenderer;
  private loopRenderer: LoopRenderer;
  private lineRenderer: LineRenderer;
  private tooltip: TooltipManager;
  private controlsPanel: ControlsPanel;
  private legendPanel: LegendPanel;
  private statsPanel: StatsPanel;
  private comparisonKey: HTMLElement | null = null;
  private comparisonActive = false;
  private exportPanel: ExportPanel;
  private frameNavigator: FrameNavigator;
  private cascadeOverview: CascadeOverview;
  
  // Data state
  private cascadeData: CascadeVizData | null = null;
  private allCascadeData: CascadeVizData[] | null = null; // For legacy array mode
  private currentManifest: CascadeManifest | null = null; // For lazy loading mode
  private localFileMap: Map<string, File> | null = null; // For local directory loading
  private currentSourceName: string | null = null;
  
  private visibility: VisibilityState;
  private appearance: AppearanceState;
  private clipping: ClippingState;
  private raycaster: THREE.Raycaster;
  private mouse: THREE.Vector2;
  
  // Camera transition state
  private transitionState: {
      active: boolean;
      startTime: number;
      duration: number;
      startPos: THREE.Vector3;
      endPos: THREE.Vector3;
      startTarget: THREE.Vector3;
      endTarget: THREE.Vector3;
      startZoom: number;
      endZoom: number;
  } | null = null;

  constructor(containerId: string) {
    const container = document.getElementById(containerId);
    if (!container) throw new Error(`Container ${containerId} not found`);
    this.container = container;

    // Initialize Three.js
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(DEFAULT_COLORS.background);

    // Camera Setup
    const aspect = container.clientWidth / container.clientHeight;
    
    // 1. Perspective Camera
    this.perspectiveCamera = new THREE.PerspectiveCamera(60, aspect, 0.1, 5000);
    this.perspectiveCamera.position.set(400, 400, 400);

    // 2. Orthographic Camera
    // Initial frustum size (will be updated on load/resize)
    const frustumSize = 1000; 
    this.orthographicCamera = new THREE.OrthographicCamera(
        frustumSize * aspect / -2, 
        frustumSize * aspect / 2, 
        frustumSize / 2, 
        frustumSize / -2, 
        0.1, 
        5000
    );
    this.orthographicCamera.position.set(400, 400, 400);

    // Set default active camera
    this.camera = this.perspectiveCamera;

    // Renderer
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true
    });
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.setPixelRatio(window.devicePixelRatio);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    // Enable local clipping planes
    this.renderer.localClippingEnabled = true;

    container.appendChild(this.renderer.domElement);

    // Controls
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.05;
    this.controls.minDistance = 50;
    this.controls.maxDistance = 2000;

    // Raycaster for hover detection
    this.raycaster = new THREE.Raycaster();
    this.mouse = new THREE.Vector2();

    // Initialize managers/renderers
    this.sceneManager = new SceneManager(this.scene);
    this.defectRenderer = new DefectRenderer(this.scene);
    this.atomRenderer = new AtomRenderer(this.scene);
    this.loopRenderer = new LoopRenderer(this.scene);
    this.lineRenderer = new LineRenderer(this.scene);
    this.tooltip = new TooltipManager(container);

    // Default appearance
    this.appearance = {
      scaleDefects: 1.0,
      scaleLoops: 1.0,
      scaleLines: 1.0,
      minLoopComponentSize: 0,
      minLoopMaxDiameter: 0,
      opacityBulk: 0.5,
      glowStrength: 1.0,
      enableShadows: true,
      darkMode: false,
      tooltipFollowMouse: false,
      showAxisMarkers: true,
      showBox: true,
      loopColorMode: 'orientation', // Default: color by orientation/burgers vector
      siaColorMode: 'orientation',
      atomOpacity: .4, atomSize: 1.0, atomColorMode: 'auto', atomColormap: 'viridis',
      cameraMode: 'perspective'
    };

    // Default clipping state
    this.clipping = {
      enabled: true,
      minX: 0, maxX: 100,
      minY: 0, maxY: 100,
      minZ: 0, maxZ: 100
    };

    // Initialize UI with callbacks
    this.controlsPanel = new ControlsPanel(
      container,
      this.appearance,
      this.clipping,
      this.onVisibilityChange.bind(this),
      this.onAppearanceChange.bind(this),
      this.onClippingChange.bind(this),
      this.onCameraAction.bind(this)
    );

    this.fccRenderer = new FccEvidenceRenderer(this.scene, this.controlsPanel.fccHost, point => {
      const center = new THREE.Vector3(...point);
      this.camera.position.add(center.clone().sub(this.controls.target));
      this.controls.target.copy(center);
      this.controls.update();
    }, () => this.applyVisibility());

    // Initialize Legend panel
    this.legendPanel = new LegendPanel(container);

    // Initialize Stats panel
    this.statsPanel = new StatsPanel(container);

    // Image export (publication figures) and the small API Studio uses for library thumbnails
    this.exportPanel = new ExportPanel(container, {
      render: request => this.renderOffscreen(request),
      legend: () => this.figureLegends(),
      title: () => {
        const base = new URLSearchParams(location.search).get('title') || this.cascadeData?.xyzFile || 'savi';
        const frame = this.cascadeData?.frameIndex;
        return frame !== undefined ? `${base}_frame${frame}` : base;
      },
      viewportSize: () => ({ width: this.container.clientWidth, height: this.container.clientHeight }),
    });
    (window as any).saviViewer = {
      thumbnail: (width = 640): Promise<Blob> => this.thumbnail(width),
      frame: () => this.cascadeData?.frameIndex ?? null,
    };

    // Initialize Cascade Overview with callback
    this.cascadeOverview = new CascadeOverview(container, (index: number) => {
      this.frameNavigator.goToFrame(index);
    });

    // Initialize Frame Navigator with index callback
    this.frameNavigator = new FrameNavigator(container, (index: number) => {
      return this.loadFrameByIndex(index);
    });

    // Initialize File Loader with callback
    new FileLoader(container, (data: any, sourceName?: string, fileMap?: Map<string, File>) => {
      this.handleLoadedData(data, undefined, fileMap, sourceName);
    });

    // Default visibility
    this.visibility = {
      showDefects: true,
      showBulkPoints: true,
      showBoundaryPoints: true,
      showLoops: true,
      showLines: true,
      showPartialTracks: true,
      showContextOutlines: true,
      showHulls: true,
      showSIAs: true,
      showVacancies: true,
      orientationFilters: {
        '<a>': true,
        '<c>': true,
        '<c+a>': true,
        '100': true,
        '110': true,
        '111': true,
        '112': true,
        '221': true,
      },
    };

    // Event listeners
    window.addEventListener('resize', this.onWindowResize.bind(this));
    document.addEventListener('savi-focus-bounds', e => this.frameRegion((e as CustomEvent).detail));
    document.addEventListener('savi-line-layers', e => {
      const layers = (e as CustomEvent).detail;
      if (typeof layers?.dxa !== 'boolean' || typeof layers?.hcp_partial !== 'boolean') return;
      this.visibility.hiddenLineSources = ['dxa', 'hcp_partial'].filter(source => !layers[source]);
      this.lineRenderer.setVisibility(this.visibility);
      this.fccRenderer.setVisibility(this.visibility);
      this.updateComparisonKey();
      this.refreshAtomUi();
    });
    this.renderer.domElement.addEventListener('mousemove', this.onMouseMove.bind(this));
    this.renderer.domElement.addEventListener('click', this.onMouseClick.bind(this));

    // Start render loop
    this.animate();
  }

  async loadFromURL(url: string): Promise<void> {
    console.log(`Loading cascade data from ${url}`);
    try {
      const data = await loadCascadeData(url);
      
      // If manifest, we need to resolve relative paths against the manifest URL
      if (this.isManifest(data)) {
          // If basePath is relative (starts with ./), resolve it against the manifest URL
          if (data.basePath.startsWith('./')) {
              const urlPath = url.substring(0, url.lastIndexOf('/') + 1);
              data.basePath = urlPath + data.basePath.substring(2);
          } else if (!data.basePath.startsWith('http') && !data.basePath.startsWith('/')) {
               const urlPath = url.substring(0, url.lastIndexOf('/') + 1);
               data.basePath = urlPath + data.basePath;
          }
      }
      
      this.handleLoadedData(data, url, undefined, this.getSourceName(url));
      this.hideLoading();
    } catch (error) {
      this.showError(`Failed to load data from ${url}: ${error}`);
    }
  }

  // Type guard for Manifest
  private isManifest(data: any): data is CascadeManifest {
      return data && data.isManifest === true;
  }

  private handleLoadedData(data: CascadeVizData | CascadeVizData[] | CascadeManifest, sourceUrl?: string, fileMap?: Map<string, File>, sourceName?: string): void {
      this.frameLoadGeneration++;
      this.hasRenderedFrame = false;
      this.cascadeOverview.hide();
      this.allCascadeData = null;
      this.currentManifest = null;
      this.localFileMap = fileMap || null;
      this.currentSourceName = sourceName || (sourceUrl ? this.getSourceName(sourceUrl) : null);

      if (this.isManifest(data)) {
          this.handleManifestLoad(data, sourceUrl);
      } else if (Array.isArray(data)) {
          if (data.length > 1) {
              this.handleMultiFrameLoad(data);
          } else {
              this.handleSingleFrameLoad(data[0]);
          }
      } else {
          this.handleSingleFrameLoad(data);
      }
  }

  private handleManifestLoad(manifest: CascadeManifest, sourceUrl?: string): void {
      // Security/Logic Check: Cannot lazy-load from local file without a server context OR a local file map
      if (!sourceUrl && !this.localFileMap && (manifest.basePath.startsWith('./') || manifest.basePath === '.')) {
          this.showError(
              `Cannot load local Manifest file "${manifest.items[0]?.fileName || '...'}". ` +
              `Browsers blocks accessing sibling files from disk. ` +
              `Please use the "Load Folder" button to upload the entire split output directory.`
          );
          return;
      }

      console.log(`Loaded Manifest with ${manifest.items.length} frames`);
      this.currentManifest = manifest;
      
      // Update Navigator
      this.frameNavigator.setFrameCount(manifest.items.length);
      
      // Update Overview
      const summaries = manifest.items.map(item => ({
          index: item.index,
          substrate: item.substrate,
          potential: item.potential,
          energy: item.energy,
          nSia: item.nSia,
          nVac: item.nVac,
          nClustersI: item.nClustersI,
          nClustersV: item.nClustersV,
          fileName: item.fileName,
          xyzFile: item.xyzFile,
      }));
      
      // Calculate stats from summaries
      const energies = summaries.map(s => s.energy || 0).filter(e => e > 0);
      const substrates = [...new Set(summaries.map(s => s.substrate || 'unknown'))];
      const potentials = [...new Set(summaries.map(s => s.potential || 'unknown'))].filter(p => p !== 'unknown');
      
      const stats = {
          totalCascades: summaries.length,
          energyMin: energies.length > 0 ? Math.min(...energies) : 0,
          energyMax: energies.length > 0 ? Math.max(...energies) : 0,
          substrates,
          potentials
      };

      this.cascadeOverview.loadSummaries(summaries, stats, this.currentSourceName || undefined);
      
      // Load first frame
      this.loadFrameByIndex(0);
  }

  private handleMultiFrameLoad(data: CascadeVizData[]): void {
      console.log(`Loaded ${data.length} frames (Legacy Array)`);
      data = data.map(validateAndTransform);
      this.allCascadeData = data;
      this.frameNavigator.setFrameCount(data.length);
      
      const summaries = this.extractSummaries(data);
      const stats = this.calculateAggregateStats(data);
      this.cascadeOverview.loadSummaries(summaries, stats, this.currentSourceName || undefined);
      
      this.loadFrameByIndex(0);
  }

  private handleSingleFrameLoad(data: CascadeVizData): void {
      console.log('Loaded single frame');
      data = validateAndTransform(data);
      this.cascadeData = data;
      this.frameNavigator.setFrameCount(1); // Will hide navigator
      this.updateViewWithData(data);
  }

  private frameLoadGeneration = 0;
  private hasRenderedFrame = false;

  private async loadFrameByIndex(index: number): Promise<void> {
      const generation = ++this.frameLoadGeneration;
      // Case 1: Manifest Lazy Load
      if (this.currentManifest) {
          const item = this.currentManifest.items[index];
          if (!item) return;
          
          try {
              // Show loading indicator if desired, or just wait
              console.log(`Fetching frame ${index}: ${item.fileName}`);
              
              let data: CascadeVizData;

              // Check if we have a local file map (Folder Upload)
              if (this.localFileMap) {
                  const file = this.localFileMap.get(item.fileName);
                  if (!file) {
                      throw new Error(`File ${item.fileName} not found in loaded folder.`);
                  }
                  const text = await file.text();
                  data = validateAndTransform(JSON.parse(text));
              } else {
                  // Standard fetch
                  data = await loadCascadeDetail(this.currentManifest.basePath, item.fileName);
              }

              if (generation !== this.frameLoadGeneration) return;
              const preserve = this.hasRenderedFrame && shouldPreserveFrameView(this.cascadeData, data);
              this.cascadeData = data;
              this.updateViewWithData(data, preserve);
              this.hasRenderedFrame = true;
              this.cascadeOverview.setCurrentCascade(index);
              this.cascadeOverview.updateCurrentFileName(item.fileName, item.xyzFile);
          } catch (e) {
              if (generation !== this.frameLoadGeneration) return;
              console.error(`Failed to load frame ${index}`, e);
              
              // Check for common local file loading issue
              if (!this.localFileMap && (this.currentManifest.basePath.trim().startsWith('./') || this.currentManifest.basePath.trim() === '.')) {
                  this.showError(`Failed to load cascade data. You appear to be using a local Manifest file without uploading the directory. Please use the "Load Folder" button to upload the entire split output directory.`);
              } else {
                  this.showError(`Failed to load frame ${index}: ${e instanceof Error ? e.message : String(e)}`);
              }
          }
          return;
      }

      // Case 2: Pre-loaded Array
      if (this.allCascadeData) {
          const data = this.allCascadeData[index];
          if (data) {
              const preserve = this.hasRenderedFrame && shouldPreserveFrameView(this.cascadeData, data);
              this.cascadeData = data;
              this.updateViewWithData(data, preserve);
              this.hasRenderedFrame = true;
              this.cascadeOverview.setCurrentCascade(index);
          }
      }
  }

  private updateViewWithData(data: CascadeVizData, preserveView = false): void {
      if (!preserveView && !data.comparison) this.visibility.showAtoms = Boolean(data.latticeAtoms);
      if (data.comparison && !this.comparisonActive) {
          this.cascadeOverview.collapse();
          this.visibility.showAtoms = false;
          this.visibility.showDefects = false;
          this.visibility.showLoops = true;
          this.visibility.showLines = true;
          this.visibility.showPartialTracks = false;   // as before: a comparison opens without SAVI's partial tracks
          this.appearance.loopColorMode = 'orientation';
      }
      if (Boolean(data.comparison) !== this.comparisonActive)
          this.visibility.showContextOutlines = !data.comparison;
      this.comparisonActive = Boolean(data.comparison);
      this.controlsPanel.setStructure(data.structure);
      if (!this.comparisonKey) {
          this.comparisonKey = document.createElement('div');
          this.comparisonKey.className = 'cmp-frame-key';
          this.comparisonKey.setAttribute('role', 'status');
          this.container.appendChild(this.comparisonKey);
      }
      this.comparisonKey.hidden = !data.comparison;
      if (data.comparison) {
          const c = data.comparison;
          this.comparisonKey.title = `${c.key} · Verified by ${c.verified}`;
      }
      
      // Initialize alloy filters if alloy data exists
      if (data.atomTypeMap) {
          const alloyFilters: Record<string, boolean> = {};
          Object.values(data.atomTypeMap).forEach(name => {
              alloyFilters[name] = this.visibility.alloyFilters?.[name] ?? true;
          });
          this.visibility.alloyFilters = alloyFilters;
          
          // Update controls panel with alloy types
          this.controlsPanel.updateAlloyTypes(data.atomTypeMap);
      } else {
          this.visibility.alloyFilters = undefined;
          this.controlsPanel.updateAlloyTypes({});
      }
      
      this.controlsPanel.setComparison(this.comparisonActive, this.visibility);
      this.controlsPanel.setLatticeAtoms(Boolean(data.latticeAtoms), Boolean(this.visibility.showAtoms));
      this.tooltip.setFrame(data);
      this.statsPanel.update(data);
      this.renderCascade(preserveView);
  }

  async loadFromData(data: CascadeVizData): Promise<void> {
    this.handleLoadedData(data);
    this.hideLoading();
  }

  private getSourceName(source: string): string {
    const normalized = source.split(/[?#]/, 1)[0];
    const parts = normalized.split('/').filter(Boolean);
    return parts.length > 0 ? parts[parts.length - 1] : source;
  }

  private calculateCascadeBounds(): ClippingState | null {
    if (!this.cascadeData) return null;

    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    let minZ = Infinity, maxZ = -Infinity;

    // Check Defects
    this.cascadeData.defects.forEach(d => {
        minX = Math.min(minX, d.x); maxX = Math.max(maxX, d.x);
        minY = Math.min(minY, d.y); maxY = Math.max(maxY, d.y);
        minZ = Math.min(minZ, d.z); maxZ = Math.max(maxZ, d.z);
    });

    // Check Loops
    this.cascadeData.loops.forEach(loop => {
        loop.points.forEach(p => {
            minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]);
            minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]);
            minZ = Math.min(minZ, p[2]); maxZ = Math.max(maxZ, p[2]);
        });
    });

    // Check Lines
    this.cascadeData.lines.forEach(line => {
        line.mainPoints.forEach(p => {
            minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]);
            minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]);
            minZ = Math.min(minZ, p[2]); maxZ = Math.max(maxZ, p[2]);
        });
        if (line.subPoints) {
            line.subPoints.forEach(p => {
                minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]);
                minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]);
                minZ = Math.min(minZ, p[2]); maxZ = Math.max(maxZ, p[2]);
            });
        }
    });

    // Handle case with no data
    if (minX === Infinity) return null;

    // Add a small padding (e.g. 5%)
    const padding = 0.05;
    const dx = maxX - minX;
    const dy = maxY - minY;
    const dz = maxZ - minZ;

    return {
        enabled: true,
        minX: Math.max(0, minX - dx * padding),
        maxX: maxX + dx * padding,
        minY: Math.max(0, minY - dy * padding),
        maxY: maxY + dy * padding,
        minZ: Math.max(0, minZ - dz * padding),
        maxZ: maxZ + dz * padding
    };
  }

  private extractSummaries(data: CascadeVizData[]): CascadeSummary[] {
    return data.map((cascade, index) => ({
      index,
      substrate: cascade.substrate,
      potential: cascade.potential,
      energy: cascade.energy,
      nSia: cascade.nSia,
      nVac: cascade.nVac,
      nClustersI: cascade.nClustersI,
      nClustersV: cascade.nClustersV,
      xyzFile: cascade.xyzFile,
    }));
  }

  private calculateAggregateStats(data: CascadeVizData[]): AggregateStats {
    const energies = data.map(c => c.energy || 0).filter(e => e > 0);
    const substrates = [...new Set(data.map(c => c.substrate || 'unknown'))];
    const potentials = [...new Set(data.map(c => c.potential || 'unknown'))].filter(p => p !== 'unknown');

    return {
      totalCascades: data.length,
      energyMin: energies.length > 0 ? Math.min(...energies) : 0,
      energyMax: energies.length > 0 ? Math.max(...energies) : 0,
      substrates,
      potentials
    };
  }

  private renderCascade(preserveView: boolean): void {
    if (!this.cascadeData) return;

    // Clear existing objects
    this.sceneManager.clear();
    this.defectRenderer.clear();
    this.atomRenderer.clear();
    this.loopRenderer.clear();
    this.lineRenderer.clear();

    // Setup scene bounds and clipping defaults
    const boxSize = this.cascadeData.boxSize;
    const origin = this.cascadeData.boxOrigin ?? [0, 0, 0];
    if (!preserveView) {
      this.clipping = {
        enabled: true,
        minX: origin[0], maxX: origin[0] + boxSize[0],
        minY: origin[1], maxY: origin[1] + boxSize[1],
        minZ: origin[2], maxZ: origin[2] + boxSize[2]
      };
    }

    // Update controls UI range max values and state
    this.controlsPanel.updateClippingBounds(boxSize, this.cascadeData.boxOrigin);
    this.controlsPanel.setClippingState(this.clipping);
    
    this.sceneManager.setupBoundingBox(boxSize, this.cascadeData.boxOrigin, this.cascadeData.cellCorners);
    this.sceneManager.setupLighting(boxSize);

    // Center camera on box (will be updated later if cascade bounds are applied)
    if (!preserveView) {
      const center = new THREE.Vector3(origin[0] + boxSize[0] / 2, origin[1] + boxSize[1] / 2, origin[2] + boxSize[2] / 2);
      this.controls.target.copy(center);
      this.camera.position.set(
        center.x + boxSize[0] * 0.8,
        center.y + boxSize[1] * 0.8,
        center.z + boxSize[2] * 0.6
      );
      this.controls.update();
    }

    // Calculate and set cascade bounds for the "Slice to cascade bounds" feature
    // This must happen AFTER camera setup, so that if auto-apply is enabled,
    // it will correctly update the camera to the cascade bounds center
    const cascadeBounds = this.calculateCascadeBounds();
    if (cascadeBounds) {
        this.controlsPanel.updateCascadeBounds(cascadeBounds, !preserveView);
    }

    // Render components
    this.fccRenderer.render(this.cascadeData, this.sceneManager.clippingPlanes);
    this.atomRenderer.render(this.cascadeData.latticeAtoms);
    this.defectRenderer.render(this.cascadeData.defects, this.cascadeData.structure, this.appearance.siaColorMode);
    this.loopRenderer.render(this.cascadeData.loops, this.cascadeData.structure, boxSize);
    // A comparison frame carries DXA segments in `lines`; SAVI's own defect lines arrive as saviPrimitives.
    // They are drawn (hidden until asked for) and stay out of `lines`, so the statistics are unchanged.
    const saviLines = this.cascadeData.comparison
        ? (this.cascadeData.saviPrimitives ?? []).filter(line => line.lineSource !== 'dxa' && line.mainPoints?.length)
            .map(line => ({...line, comparisonMethod: undefined, comparisonPrimitive: true}))
        : [];
    this.lineRenderer.render([...this.cascadeData.lines, ...saviLines], this.cascadeData.structure, boxSize);

    // Apply initial appearance settings and clipping
    this.applyAppearance();
    this.applyClipping();
    this.applyVisibility();
    if (!preserveView && this.cascadeData.structure === 'fcc' && (this.comparisonActive || this.cascadeData.rimJunctions?.length)) {
      this.frameRegion(this.fccRenderer.selectedRecoveryBounds ?? 'all');
    }

    console.log(`Rendered cascade: ${this.cascadeData.defects.length} defects, ${this.cascadeData.loops.length} loops, ${this.cascadeData.lines.length} lines`);
  }

  private onVisibilityChange(newVisibility: Partial<VisibilityState>): void {
    // Deep merge for nested objects like orientationFilters and alloyFilters
    this.visibility = {
        ...this.visibility,
        ...newVisibility,
        orientationFilters: {
            ...this.visibility.orientationFilters,
            ...(newVisibility.orientationFilters || {})
        },
        alloyFilters: this.visibility.alloyFilters ? {
            ...this.visibility.alloyFilters,
            ...(newVisibility.alloyFilters || {})
        } : newVisibility.alloyFilters
    };
    this.applyVisibility();
  }

  private onAppearanceChange(newAppearance: Partial<AppearanceState>): void {
    const prevCameraMode = this.appearance.cameraMode;
    const prevSiaColorMode = this.appearance.siaColorMode;
    this.appearance = { ...this.appearance, ...newAppearance };
    
    if (newAppearance.cameraMode && newAppearance.cameraMode !== prevCameraMode) {
        this.switchCamera(newAppearance.cameraMode);
    }

    if (newAppearance.siaColorMode && newAppearance.siaColorMode !== prevSiaColorMode) {
        // Re-render defects if color mode changed
        if (this.cascadeData) {
            this.defectRenderer.render(this.cascadeData.defects, this.cascadeData.structure, this.appearance.siaColorMode);
            this.defectRenderer.setVisibility(this.visibility);
            this.defectRenderer.setAppearance(this.appearance);
            this.defectRenderer.setClippingPlanes(this.sceneManager.clippingPlanes);
        }
    }
    
    this.applyAppearance();
  }

  /** Aim and fit both review panes to the same region; clipping remains a separate control. */
  private frameRegion(region: unknown): void {
      if (!this.cascadeData) return;
      if (region === 'all') {
          const b = this.calculateCascadeBounds();
          if (!b) return;
          region = [[b.minX, b.maxX], [b.minY, b.maxY], [b.minZ, b.maxZ]];
      }
      if (!Array.isArray(region) || region.length !== 3 ||
          !region.every(r => Array.isArray(r) && r.length === 2 && r.every(Number.isFinite) && r[0] < r[1])) return;
      const [x, y, z] = region;
      const bounds = new THREE.Box3(new THREE.Vector3(x[0], y[0], z[0]), new THREE.Vector3(x[1], y[1], z[1]));
      const fitted = figureCamera(this.camera, this.perspectiveCamera.aspect, bounds);
      this.controls.target.copy(bounds.getCenter(new THREE.Vector3()));
      this.camera.position.copy(fitted.position);
      this.camera.zoom = fitted.zoom;
      this.camera.near = fitted.near;
      this.camera.far = fitted.far;
      this.camera.updateProjectionMatrix();
      const distance = this.camera.position.distanceTo(this.controls.target);
      this.controls.minDistance = Math.min(this.controls.minDistance, distance * 0.1);
      this.controls.maxDistance = Math.max(this.controls.maxDistance, distance * 2);
      this.controls.update();
  }

  private onCameraAction(action: string): void {
      if (!this.cascadeData) return;

      const box = this.cascadeData.boxSize;
      const origin = this.cascadeData.boxOrigin ?? [0,0,0];
      const center = new THREE.Vector3(origin[0] + box[0] / 2, origin[1] + box[1] / 2, origin[2] + box[2] / 2);
      
      // For 'reset', we go back to center. For alignments, we keep current target.
      const currentTarget = this.controls.target.clone();
      const targetPos = action === 'reset' ? center.clone() : currentTarget;

      // Default distance or current distance
      const currentDist = this.camera.position.distanceTo(currentTarget);
      // If resetting, use default diagonal distance. Otherwise use current distance for alignment
      const dist = action === 'reset' ? center.length() * 2 : currentDist; 

      // Use default Y-up for explicit align/reset actions; preserve current up for rotate/flip actions.
      if (action === 'reset' || action.startsWith('align-')) {
          this.camera.up.set(0, 1, 0);
      }

      switch (action) {
          case 'reset':
              // Default isometric view
              this.camera.position.set(
                  center.x + box[0] * 0.8,
                  center.y + box[1] * 0.8,
                  center.z + box[2] * 0.6
              );
              // Reset zoom for orthographic (and perspective if changed)
              this.camera.zoom = 1;
              this.camera.updateProjectionMatrix();
              break;
          case 'align-flip':
              // Invert view direction relative to target
              const currentPos = this.camera.position.clone();
              const relPos = currentPos.sub(targetPos); // Vector from target to camera
              this.camera.position.copy(targetPos).sub(relPos); // Target - Vector
              break;
          case 'align-x':
              this.camera.position.set(targetPos.x + dist, targetPos.y, targetPos.z);
              break;
          case 'align-y':
              this.camera.position.set(targetPos.x, targetPos.y + dist, targetPos.z);
              // When looking down Y axis, Y-up is degenerate. Use Z-up.
              this.camera.up.set(0, 0, 1);
              break;
          case 'align-z':
              this.camera.position.set(targetPos.x, targetPos.y, targetPos.z + dist);
              break;
          case 'align-xy':
              // 110 direction
              const distXY = dist / Math.sqrt(2);
              this.camera.position.set(targetPos.x + distXY, targetPos.y + distXY, targetPos.z);
              break;
          case 'align-xz':
              // 101 direction
              const distXZ = dist / Math.sqrt(2);
              this.camera.position.set(targetPos.x + distXZ, targetPos.y, targetPos.z + distXZ);
              break;
          case 'align-yz':
              // 011 direction
              const distYZ = dist / Math.sqrt(2);
              this.camera.position.set(targetPos.x, targetPos.y + distYZ, targetPos.z + distYZ);
              break;
          case 'align-diag':
              // 111 direction
              const distDiag = dist / Math.sqrt(3);
              this.camera.position.set(targetPos.x + distDiag, targetPos.y + distDiag, targetPos.z + distDiag);
              break;
          case 'rotate-x': {
              const rel = this.camera.position.clone().sub(targetPos);
              rel.applyAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2);
              this.camera.position.copy(targetPos).add(rel);
              this.camera.up.applyAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2).normalize();
              break;
          }
          case 'rotate-y': {
              const rel = this.camera.position.clone().sub(targetPos);
              rel.applyAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 2);
              this.camera.position.copy(targetPos).add(rel);
              this.camera.up.applyAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 2).normalize();
              break;
          }
          case 'rotate-z': {
              const rel = this.camera.position.clone().sub(targetPos);
              rel.applyAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 2);
              this.camera.position.copy(targetPos).add(rel);
              this.camera.up.applyAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 2).normalize();
              break;
          }
          case 'flip-x': {
              const rel = this.camera.position.clone().sub(targetPos);
              rel.applyAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);
              this.camera.position.copy(targetPos).add(rel);
              break;
          }
          case 'flip-y': {
              const rel = this.camera.position.clone().sub(targetPos);
              rel.applyAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI);
              this.camera.position.copy(targetPos).add(rel);
              break;
          }
          case 'flip-z': {
              const rel = this.camera.position.clone().sub(targetPos);
              rel.applyAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI);
              this.camera.position.copy(targetPos).add(rel);
              break;
          }
      }

      this.controls.target.copy(targetPos);
      this.camera.lookAt(targetPos);
      this.controls.update();
  }

  private switchCamera(mode: 'perspective' | 'orthographic'): void {
      const prevCamera = this.camera;
      const target = this.controls.target.clone();
      const position = prevCamera.position.clone();
      
      // Calculate view state from perspective
      const dist = position.distanceTo(target);
      // Visible height at target distance: 2 * dist * tan(fov/2)
      const fovRad = THREE.MathUtils.degToRad(this.perspectiveCamera.fov);
      const visibleHeight = 2 * dist * Math.tan(fovRad / 2);

      if (mode === 'orthographic') {
          this.camera = this.orthographicCamera;
          // Ortho frustum height is fixed at frustumSize (1000 in constructor/resize)
          const frustumHeight = 1000; 
          // Set zoom to match visible height
          this.camera.zoom = frustumHeight / visibleHeight;
      } else {
          this.camera = this.perspectiveCamera;
          this.camera.zoom = 1;
      }

      this.camera.position.copy(position);
      this.camera.lookAt(target);
      this.camera.updateProjectionMatrix();
      
      // Update controls
      this.controls.object = this.camera;
      this.controls.update();
      
      this.onWindowResize(); // Force frustum update logic to run once
      this.exportPanel?.setOrthographic(mode === 'orthographic');
  }

  private onClippingChange(newClipping: Partial<ClippingState>): void {
    this.clipping = { ...this.clipping, ...newClipping };
    this.applyClipping();
    this.updateCameraForClipping();
  }

  private updateCameraForClipping(): void {
    if (!this.clipping.enabled) {
      if (this.cascadeData) {
        const box = this.cascadeData.boxSize;
        // Smoothly transition back to full center if desired, but direct set is snappier
        const origin = this.cascadeData.boxOrigin ?? [0,0,0];
        this.controls.target.set(origin[0] + box[0] / 2, origin[1] + box[1] / 2, origin[2] + box[2] / 2);
      }
      return;
    }

    // Center controls on the clipped volume
    const cx = (this.clipping.minX + this.clipping.maxX) / 2;
    const cy = (this.clipping.minY + this.clipping.maxY) / 2;
    const cz = (this.clipping.minZ + this.clipping.maxZ) / 2;

    this.controls.target.set(cx, cy, cz);

    // Update orbit limits to allow closer inspection of small slices
    const dx = this.clipping.maxX - this.clipping.minX;
    const dy = this.clipping.maxY - this.clipping.minY;
    const dz = this.clipping.maxZ - this.clipping.minZ;
    const size = Math.max(dx, dy, dz);

    if (size > 0) {
      this.controls.minDistance = size * 0.1;
      this.controls.maxDistance = size * 10;
    }

    this.controls.update();
  }

  private updateComparisonKey(): void {
    const c = this.cascadeData?.comparison;
    if (c && this.comparisonKey) {
      const outlines = this.cascadeData?.structure === 'hcp'
          ? this.cascadeData.loops.filter(loop => hcpUncounted(loop)).length : 0;
      const counted = c.saviContours - outlines;
      const contourLabel = outlines
          ? `${counted} counted · ${outlines} context ${outlines === 1 ? 'outline' : 'outlines'}`
          : `${counted} ${counted === 1 ? 'contour' : 'contours'}`;
      const savi = (!this.visibility.fccPerfectOnly && this.fccRenderer.displayedModel) ||
          contourLabel;
      this.comparisonKey.textContent = `Cmp viz · SAVI ${this.visibility.showLoops ? 'solid' : 'hidden'} (${savi}) · DXA ${this.visibility.showLines && !this.visibility.hiddenLineSources?.includes('dxa') ? 'dashed' : 'hidden'} (${c.dxaSegments} ${c.dxaSegments === 1 ? 'segment' : 'segments'}) · source frame ${c.sourceIndex}`;
    }
  }

  /** Loop contours not drawn because their rim is drawn another way: FCC split parents, and HCP loops whose
   *  placed partials and compact rim stretches are on screen (partial view). */
  private replacedContours(): ReadonlySet<Loop> {
    const fcc = this.fccRenderer.splitParents;
    const data = this.cascadeData;
    const partialsShown = Boolean(this.visibility.showPartialTracks) && !this.visibility.hiddenLineSources?.includes('hcp_partial');
    if (!data || data.structure !== 'hcp' || !partialsShown) return fcc;
    const hcp = hcpReplacedLoops(data.loops, [...data.lines, ...(data.comparison ? data.saviPrimitives ?? [] : [])]);
    return hcp.size ? new Set([...fcc, ...hcp]) : fcc;
  }

  private applyVisibility(): void {
    this.updateComparisonKey();
    this.atomRenderer.setVisible(Boolean(this.visibility.showAtoms));
    this.defectRenderer.setVisibility(this.visibility);
    this.loopRenderer.setVisibility(this.visibility, this.replacedContours());
    this.lineRenderer.setVisibility(this.visibility);
    this.fccRenderer.setVisibility(this.visibility);
    this.refreshAtomUi();
  }

  private applyAppearance(): void {
    this.atomRenderer.setAppearance(this.appearance);
    this.appearance.atomRange = undefined;   // a range request is a one-shot command; the renderer keeps it
    this.refreshAtomUi();
    this.defectRenderer.setAppearance(this.appearance);
    this.loopRenderer.setAppearance(this.appearance);
    this.lineRenderer.setAppearance(this.appearance);
    this.sceneManager.setBoundingBoxVisible(this.appearance.showBox);
    this.sceneManager.setAxisMarkers(this.appearance.showAxisMarkers);

    if (this.appearance.darkMode) {
      this.scene.background = new THREE.Color(0x111111);
    } else {
      this.scene.background = new THREE.Color(DEFAULT_COLORS.background);
    }

    this.tooltip.setFollowMouse(this.appearance.tooltipFollowMouse);
    this.refreshAtomUi();
  }

  private applyClipping(): void {
    this.sceneManager.updateClipping(this.clipping);
    const planes = this.sceneManager.clippingPlanes;

    this.defectRenderer.setClippingPlanes(planes);
    this.atomRenderer.setClippingPlanes(planes);
    this.loopRenderer.setClippingPlanes(planes);
    this.lineRenderer.setClippingPlanes(planes);
  }

  private onWindowResize(): void {
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    
    // Update Perspective
    this.perspectiveCamera.aspect = width / height;
    this.perspectiveCamera.updateProjectionMatrix();

    // Update Orthographic
    // Use a frustum scale based on scene bounds or current view distance if possible
    // Here we use a fixed frustum size base, scaled by aspect
    const frustumSize = 1000; // Base size, ideally dynamic based on box size
    
    this.orthographicCamera.left = -frustumSize * this.perspectiveCamera.aspect / 2;
    this.orthographicCamera.right = frustumSize * this.perspectiveCamera.aspect / 2;
    this.orthographicCamera.top = frustumSize / 2;
    this.orthographicCamera.bottom = -frustumSize / 2;
    this.orthographicCamera.updateProjectionMatrix();

    this.renderer.setSize(width, height);
  }

  private pick(event: MouseEvent, includeEvidence: boolean): THREE.Intersection | undefined {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    const targets: THREE.Object3D[] = [];
    // Three.js raycasting does not inherit a group's visibility from the renderer.
    this.scene.traverseVisible(object => {
      const { defects, loopData, lineData, fccEvidence } = object.userData;
      if (defects || loopData || lineData || (includeEvidence && fccEvidence)) targets.push(object);
    });
    this.raycaster.setFromCamera(this.mouse, this.camera);
    return this.raycaster.intersectObjects(targets, false).find(hit => {
      const { object, instanceId } = hit;
      if (object instanceof THREE.InstancedMesh &&
          (instanceId === undefined || !object.userData.defects?.[instanceId])) return false;
      if (!(object instanceof THREE.Mesh)) return true;
      const material = Array.isArray(object.material)
        ? object.material[hit.face?.materialIndex ?? 0] : object.material;
      if (!material?.visible || material.opacity <= 0) return false;
      const planes = material.clippingPlanes;
      if (!planes?.length) return true;
      const clipped = (plane: THREE.Plane) => plane.distanceToPoint(hit.point) < 0;
      return !(material.clipIntersection ? planes.every(clipped) : planes.some(clipped));
    });
  }

  private onMouseMove(event: MouseEvent): void {
    const hit = this.pick(event, true);
    if (hit) {
      const object = hit.object;

      if (object.userData.fccEvidence) {
        this.tooltip.show(event.clientX, event.clientY, object.userData.fccEvidence);
        return;
      }
      // Case 1: InstancedMesh (Defects)
      if (object instanceof THREE.InstancedMesh && hit.instanceId !== undefined) {
        const defects = object.userData.defects;
        if (defects && defects[hit.instanceId]) {
          this.tooltip.show(event.clientX, event.clientY, defects[hit.instanceId]);
          return;
        }
      }

      // Case 2: Regular Mesh (Loops)
      if (object.userData && object.userData.loopData) {
        const loopData = object.userData.loopData;

        // Calculate which segment is being hovered by finding closest segment to hit point
        let hoveredSegmentIndex = object.userData.measuredSegmentIndex ?? -1;
        if (hoveredSegmentIndex < 0 && loopData.characterAnalysis && loopData.characterAnalysis.segments && hit.point) {
          const hitPoint = hit.point;
          let minDist = Infinity;

          for (let i = 0; i < loopData.characterAnalysis.segments.length; i++) {
            const seg = loopData.characterAnalysis.segments[i];
            if (!seg.start_point || !seg.end_point) continue;
            const a = new THREE.Vector3(...seg.start_point as [number, number, number]);
            const b = new THREE.Vector3(...seg.end_point as [number, number, number]);
            const box = this.cascadeData?.boxSize;
            if (box) {
              for (let d = 0; d < 3; d++) {
                if (box[d] <= 0) continue;
                const step = b.getComponent(d) - a.getComponent(d);
                b.setComponent(d, b.getComponent(d) - box[d] * Math.round(step / box[d]));
                const mid = .5 * (a.getComponent(d) + b.getComponent(d));
                const shift = box[d] * Math.round((hitPoint.getComponent(d) - mid) / box[d]);
                a.setComponent(d, a.getComponent(d) + shift);
                b.setComponent(d, b.getComponent(d) + shift);
              }
            }
            const closest = new THREE.Line3(a, b).closestPointToPoint(hitPoint, true, new THREE.Vector3());
            const dist = hitPoint.distanceToSquared(closest);

            if (dist < minDist) {
              minDist = dist;
              hoveredSegmentIndex = i;
            }
          }
        }

        // Pass segment index to tooltip via temporary property
        const loopDataWithSegment = { ...loopData, hoveredSegmentIndex, hoveredCompositeSegment: object.userData.compositeSegment, hoveredDiffuseRim: object.userData.diffuseParentRim, hoveredDirectionBoundary: object.userData.directionBoundary, hoveredBoundaryStep: object.userData.boundaryStep, hoveredHalfStepInterface: object.userData.halfStepInterface };
        this.tooltip.show(event.clientX, event.clientY, loopDataWithSegment);
        return;
      }

      // Case 3: Regular Mesh (Lines)
      if (object.userData && object.userData.lineData) {
        this.tooltip.show(event.clientX, event.clientY, object.userData.lineData);
        return;
      }
    }

    // If no valid hit found
    this.tooltip.hide();
  }

  private onMouseClick(event: MouseEvent): void {
    if (event.button !== 0) return;
    const hit = this.pick(event, false);
    if (!hit) return;

    if (hit.object instanceof THREE.InstancedMesh && hit.instanceId !== undefined) {
      const d = hit.object.userData.defects[hit.instanceId];
      this.focusTarget(new THREE.Vector3(d.x, d.y, d.z));
    } else {
      this.focusTarget(hit.point);
    }
  }

  private focusTarget(target: THREE.Vector3): void {
      const currentPos = this.camera.position.clone();
      const currentTarget = this.controls.target.clone();
      const currentZoom = this.camera.zoom;
      
      const direction = currentPos.clone().sub(currentTarget).normalize();
      const targetDist = 50; // Desired visual distance (inspection zoom)

      let endPos: THREE.Vector3;
      let endZoom: number;

      if ((this.camera as any).isOrthographicCamera) {
          // For Orthographic, we don't change distance (to avoid clipping), we change zoom.
          endPos = currentPos.clone().add(target.clone().sub(currentTarget)); // Shift position to align with new target
          
          // Calculate absolute target zoom based on desired visual distance (targetDist)
          // This ensures we don't zoom in recursively on repeated clicks
          const fovRad = THREE.MathUtils.degToRad(this.perspectiveCamera.fov);
          const targetVisibleHeight = 2 * targetDist * Math.tan(fovRad / 2);
          const frustumHeight = 1000; // Fixed ref from resize/constructor
          
          endZoom = frustumHeight / targetVisibleHeight;
      } else {
          // For Perspective, we move physically closer
          endPos = target.clone().add(direction.multiplyScalar(targetDist));
          endZoom = currentZoom;
      }

      this.transitionState = {
          active: true,
          startTime: performance.now(),
          duration: 1000, // 1 second smooth transition
          startPos: currentPos,
          endPos: endPos,
          startTarget: currentTarget,
          endTarget: target,
          startZoom: currentZoom,
          endZoom: endZoom
      };
  }

  private hideLoading(): void {
    const loadingEl = document.getElementById('loading');
    if (loadingEl) {
      loadingEl.classList.add('hidden');
    }
  }

  private showError(message: string): void {
    const loadingEl = document.getElementById('loading');
    if (loadingEl) {
      loadingEl.innerHTML = `
        <div style="color: #dc3545; font-weight: bold;">Error</div>
        <div style="margin-top: 8px; max-width: 400px;">${message}</div>
      `;
    }
    console.error(message);
  }

  private figureLegends() {
    const atom = this.visibility.showAtoms && (this.appearance.atomOpacity ?? .4) > 0 ? this.atomRenderer.legend() : null;
    return [...(atom && atom.kind !== 'uniform' ? [atom] : []), ...sceneLegends(this.scene, this.appearance.siaColorMode, this.appearance.loopColorMode, DEFAULT_COLORS.character, this.cascadeData?.structure)];
  }

  private refreshAtomUi(): void {
    const legend = this.visibility.showAtoms && (this.appearance.atomOpacity ?? .4) > 0 ? this.atomRenderer.legend() : null;
    this.legendPanel.setSceneLegend(sceneLegends(this.scene, this.appearance.siaColorMode, this.appearance.loopColorMode, DEFAULT_COLORS.character, this.cascadeData?.structure));
    this.legendPanel.setAtomLegend(legend,
      id => { this.atomRenderer.toggleCategory(id); this.refreshAtomUi(); },
      id => { this.atomRenderer.showOnly(id); this.refreshAtomUi(); });
    const active = this.atomRenderer.activeKey();
    this.controlsPanel.setAtomProperties(this.atomRenderer.properties(), active, this.appearance.atomColormap ?? 'viridis', this.atomRenderer.range(active), Boolean(this.cascadeData?.latticeAtoms));
  }

  /**
   * Render the current view at an arbitrary size, independent of the window.
   * The drawing buffer is resized, drawn once, copied to a 2D canvas, then everything is restored.
   */
  private renderOffscreen(request: RenderRequest): RenderResult {
    const r = this.renderer, gl = r.getContext();
    const notes: string[] = [];
    const maxSide = Math.min(r.capabilities.maxTextureSize, gl.getParameter(gl.MAX_RENDERBUFFER_SIZE), (gl.getParameter(gl.MAX_VIEWPORT_DIMS) as Int32Array)[0], 12000);
    let scale = Math.min(1, maxSide / Math.max(request.width, request.height), Math.sqrt(64e6 / (request.width * request.height)));
    const bounds = new THREE.Box3();
    if (request.fitVisible) {
      this.scene.updateMatrixWorld(true);
      this.scene.traverseVisible(o => {
        if (o.userData.fccEvidence || o.userData.defects || o.userData.loopData || o.userData.lineData || o.name === 'latticeAtoms' || (!request.hideHelpers && o.name === 'boundingBox')) bounds.union(new THREE.Box3().setFromObject(o, true));
      });
      if (this.clipping.enabled) bounds.intersect(new THREE.Box3(new THREE.Vector3(this.clipping.minX, this.clipping.minY, this.clipping.minZ), new THREE.Vector3(this.clipping.maxX, this.clipping.maxY, this.clipping.maxZ)));
    }
    const exportCamera = figureCamera(this.camera, request.width / request.height, request.fitVisible && !bounds.isEmpty() ? bounds : undefined);
    // Points cannot be drawn larger than the GPU allows; keep atoms below that limit rather than clipping them to squares.
    const maxPoint = (gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE) as Float32Array)[1];
    const height0 = Math.round(request.height * scale);
    const focal = request.fitVisible && !bounds.isEmpty() ? bounds.getCenter(new THREE.Vector3()) : this.controls.target;
    const unitPx = exportCamera instanceof THREE.PerspectiveCamera
      ? this.atomRenderer.pixelsPerUnitAtUnitDistance(exportCamera, height0) / Math.max(1e-6, exportCamera.position.distanceTo(focal) - (bounds.isEmpty() ? 0 : bounds.getSize(new THREE.Vector3()).length() / 2))
      : this.atomRenderer.pixelsPerUnitOrthographic(exportCamera, height0);
    const atomPx = this.atomRenderer.atomSize * unitPx;
    if (this.visibility.showAtoms && atomPx > maxPoint * 0.98) { scale *= (maxPoint * 0.98) / atomPx; notes.push(`Reduced to fit your graphics card's atom-size limit.`); }
    const width = Math.max(64, Math.round(request.width * scale)), height = Math.max(64, Math.round(request.height * scale));
    if (scale < 1 && !notes.length) notes.push('Reduced to the largest size your graphics card supports.');

    const previousSize = r.getSize(new THREE.Vector2()), previousRatio = r.getPixelRatio();
    const previousBackground = this.scene.background, previousClear = r.getClearAlpha();
    const angstromPerPixel = exportCamera instanceof THREE.OrthographicCamera ? (exportCamera.top - exportCamera.bottom) / exportCamera.zoom / height : null;
    const hidden: Array<[THREE.Object3D, boolean]> = [];
    const canvas = document.createElement('canvas');
    try {
      r.setPixelRatio(1); r.setSize(width, height, false);
      if (request.background === 'transparent') { this.scene.background = null; r.setClearColor(0x000000, 0); }
      else if (request.background !== 'current') { this.scene.background = new THREE.Color(request.background === 'white' ? 0xffffff : 0x000000); }
      if (request.hideHelpers) {
        this.scene.traverse(o => { if ((o.name === 'axisMarkers' || o.name === 'boundingBox' || o.name === 'bounds' || o.type === 'AxesHelper' || o.type === 'Box3Helper') && o.visible) { hidden.push([o, true]); o.visible = false; } });
        this.sceneManager.setBoundingBoxVisible(false); this.sceneManager.setAxisMarkers(false);
      }
      r.render(this.scene, exportCamera);
      canvas.width = width; canvas.height = height;
      canvas.getContext('2d')!.drawImage(r.domElement, 0, 0);
    } finally {
      hidden.forEach(([o, v]) => { o.visible = v; });
      this.sceneManager.setBoundingBoxVisible(this.appearance.showBox); this.sceneManager.setAxisMarkers(this.appearance.showAxisMarkers);
      this.scene.background = previousBackground; r.setClearColor(0x000000, previousClear);
      r.setPixelRatio(previousRatio); r.setSize(previousSize.x, previousSize.y, false);
      r.render(this.scene, this.camera);
    }
    const backgroundColor = request.background === 'current' && previousBackground instanceof THREE.Color ? '#' + previousBackground.getHexString() : request.background;
    return { canvas, angstromPerPixel, notes, backgroundColor };
  }

  /** A small clean picture of the current view, for the library card. */
  private async thumbnail(width: number): Promise<Blob> {
    const height = Math.round(width * 0.66);
    const { canvas } = this.renderOffscreen({ width, height, background: 'current', hideHelpers: true });
    return new Promise((resolve, reject) => canvas.toBlob(b => b ? resolve(b) : reject(new Error('Could not capture the view.')), 'image/png'));
  }

  private animate(): void {
    requestAnimationFrame(this.animate.bind(this));

    if (this.transitionState && this.transitionState.active) {
        const now = performance.now();
        const elapsed = now - this.transitionState.startTime;
        const progress = Math.min(elapsed / this.transitionState.duration, 1.0);
        
        // Cubic ease out
        const ease = 1 - Math.pow(1 - progress, 3);

        const newPos = new THREE.Vector3().lerpVectors(this.transitionState.startPos, this.transitionState.endPos, ease);
        const newTarget = new THREE.Vector3().lerpVectors(this.transitionState.startTarget, this.transitionState.endTarget, ease);
        const newZoom = this.transitionState.startZoom + (this.transitionState.endZoom - this.transitionState.startZoom) * ease;

        this.camera.position.copy(newPos);
        this.controls.target.copy(newTarget);
        this.camera.zoom = newZoom;
        this.camera.updateProjectionMatrix();
        
        if (progress >= 1.0) {
            this.transitionState.active = false;
            this.transitionState = null;
        }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

// Initialize on DOM load
document.addEventListener('DOMContentLoaded', async () => {
  const app = new CascadeVisualizer('app');

  // Check for data URL in query params
  const urlParams = new URLSearchParams(window.location.search);
  const dataUrl = urlParams.get('data');
  if (dataUrl) {
    await app.loadFromURL(dataUrl);
  } else {
    // Standalone installations use local JSON or a split export directory.
    const loading = document.getElementById('loading');
    if (loading) {
      const open = document.createElement('button');
      open.type = 'button';
      open.textContent = 'Open a cascade JSON file';
      open.addEventListener('click', () => document.getElementById('json-file-input')?.click());
      loading.replaceChildren(open);
    }
  }
});

export { CascadeVisualizer };
