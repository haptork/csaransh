import * as THREE from 'three';
import { LATTICE_COLORS } from '../types';
import type { AppearanceState, CascadeVizData } from '../types';
import { sampleColormap } from '../utils/colormaps';

type Lattice = NonNullable<CascadeVizData['latticeAtoms']>;
export interface AtomProperty { key: string; label: string; kind: 'categorical' | 'scalar'; unit?: string }
export interface LegendEntry { id: number; label: string; color: string; count: number; hidden: boolean; symbol?: 'circle' | 'diamond' | 'line' | 'dashed' | 'thin' }
export interface AtomLegend {
    key: string; title: string; kind: 'categorical' | 'scalar' | 'type' | 'uniform';
    entries: LegendEntry[];
    scalar?: { min: number; max: number; colormap: string; unit: string };
}

const FALLBACK_LABELS: Record<number, string> = { 0: 'Other', 1: 'FCC', 2: 'HCP', 3: 'BCC', 4: 'Icosahedral', 5: 'Simple cubic', 6: 'Cubic diamond', 7: 'Hexagonal diamond', 8: 'Graphene' };
const STRUCTURE_ORDER = ['ptm', 'cna', 'baa'];
const hex = (n: number) => '#' + n.toString(16).padStart(6, '0');

/**
 * One GPU point buffer for the original lattice. Atoms are deliberately NOT pickable:
 * hovering or clicking must always reach defects, loops and lines behind or inside the crystal.
 */
export class AtomRenderer {
    private points: THREE.Points | null = null;
    private data?: Lattice;
    private scene: THREE.Scene;
    private colorKey = 'auto';
    private colormap = 'viridis';
    private ranges = new Map<string, [number, number]>();       // locked per property so playback colors stay comparable
    private hidden = new Map<string, Set<number>>();
    private size = 1.0;
    private opacity = .4;
    private planes: THREE.Plane[] = [];
    private clipTolerance = 1e-5;
    private visible = true;
    private uniforms = { uPersp: { value: 1 }, uOrtho: { value: 1 }, uWorldSize: { value: 1.0 } };
    constructor(scene: THREE.Scene) { this.scene = scene; }

    // ---- data ------------------------------------------------------------------------------------
    properties(): AtomProperty[] {
        const d = this.data;
        if (!d) return [];
        return Object.keys(d.properties ?? {}).map(key => {
            const info = d.propertyInfo?.[key];
            const kind = info?.kind ?? (d.propertyLabels?.[key] || ['ptm', 'cna', 'dxa', 'baa'].includes(key) ? 'categorical' : 'scalar');
            return { key, label: info?.label ?? key.toUpperCase(), kind, unit: info?.unit } as AtomProperty;
        }).sort((a, b) => (STRUCTURE_ORDER.indexOf(a.key) + 1 || 99) - (STRUCTURE_ORDER.indexOf(b.key) + 1 || 99));
    }

    /** The property actually used: the user's choice if this frame has it, else a sensible default. */
    activeKey(): string {
        const props = this.properties().map(p => p.key);
        if (this.colorKey === 'type' || this.colorKey === 'uniform') return this.colorKey;
        if (props.includes(this.colorKey)) return this.colorKey;
        return props.find(k => STRUCTURE_ORDER.includes(k)) ?? 'type';
    }

    private values(key: string): number[] { return this.data!.properties![key]; }

    private autoRange(values: number[]): [number, number] {
        const finite = values.filter(Number.isFinite).sort((a, b) => a - b);
        if (!finite.length) return [0, 1];
        const at = (q: number) => finite[Math.min(finite.length - 1, Math.floor(q * (finite.length - 1)))];
        let lo = at(.005), hi = at(.995);
        if (!(hi > lo)) { lo = finite[0]; hi = finite[finite.length - 1]; }
        if (!(hi > lo)) hi = lo + 1;
        return [lo, hi];
    }

    range(key = this.activeKey()): [number, number] | null {
        if (!this.data?.properties?.[key]) return null;
        let r = this.ranges.get(key);
        if (!r) { r = this.autoRange(this.values(key)); this.ranges.set(key, r); }
        return r;
    }

    private kindOf(key: string): AtomLegend['kind'] {
        if (key === 'type' || key === 'uniform') return key;
        return this.properties().find(p => p.key === key)?.kind ?? 'categorical';
    }

    private categoryColor(id: number, ordinal: number, key: string): number {
        return LATTICE_COLORS[(key === 'type' ? ordinal : id) % LATTICE_COLORS.length];
    }

    // ---- rendering -------------------------------------------------------------------------------
    render(data: CascadeVizData['latticeAtoms']): void {
        this.clear();
        this.data = data;
        if (!data?.positions.length) return;
        // Atom centres on a cell/slice face must not switch sides as view-space
        // floating-point rounding changes during rotation. Only the point-layer
        // planes get this microscopic margin; scientific coordinates stay intact.
        let extent = 1;
        for (const p of data.positions) for (const v of p) extent = Math.max(extent, Math.abs(v));
        this.clipTolerance = Math.max(1e-5, extent * 2e-6);
        const sprite = document.createElement('canvas');
        sprite.width = sprite.height = 64;
        const context = sprite.getContext('2d')!;
        context.fillStyle = '#fff';
        context.beginPath(); context.arc(32, 32, 31, 0, Math.PI * 2); context.fill();
        const material = new THREE.PointsMaterial({ size: this.size, map: new THREE.CanvasTexture(sprite), alphaTest: .1, vertexColors: true, transparent: true, opacity: this.opacity, depthWrite: false });
        // Light sphere shading so atoms read as spheres rather than flat discs (matters for publication images).
        const uniforms = { uPersp: { value: 1 }, uOrtho: { value: 1 }, uWorldSize: { value: this.size } };
        this.uniforms = uniforms;
        material.onBeforeCompile = shader => {
            Object.assign(shader.uniforms, uniforms);
            // Size atoms in world units for both camera types, from the real drawing-buffer height (also correct when exporting large images).
            shader.vertexShader = 'uniform float uPersp; uniform float uOrtho; uniform float uWorldSize;\n' + shader.vertexShader.replace('#include <logdepthbuf_vertex>', `
                gl_PointSize = uWorldSize * (projectionMatrix[2][3] == -1.0 ? uPersp / -mvPosition.z : uOrtho);
                #include <logdepthbuf_vertex>`);
            shader.fragmentShader = shader.fragmentShader.replace('#include <color_fragment>', `#include <color_fragment>
                vec2 pc = gl_PointCoord * 2.0 - 1.0;
                vec3 sphereNormal = vec3(pc.x, -pc.y, sqrt(max(0.0, 1.0 - dot(pc, pc))));
                diffuseColor.rgb *= 0.55 + 0.45 * max(dot(sphereNormal, normalize(vec3(-0.35, 0.45, 0.82))), 0.0) + 0.1 * sphereNormal.z;`);
        };
        material.clippingPlanes = this.atomClipPlanes();
        this.points = new THREE.Points(new THREE.BufferGeometry(), material);
        this.points.name = 'latticeAtoms';
        this.points.raycast = () => { /* never pickable */ };
        this.points.frustumCulled = false;
        this.points.onBeforeRender = (renderer, _scene, camera) => {
            const height = renderer.getDrawingBufferSize(new THREE.Vector2()).y;
            this.uniforms.uWorldSize.value = this.size;
            this.uniforms.uPersp.value = this.pixelsPerUnitAtUnitDistance(camera, height);
            this.uniforms.uOrtho.value = this.pixelsPerUnitOrthographic(camera, height);
        };
        this.points.visible = this.visible;
        this.scene.add(this.points);
        this.rebuild();
    }

    private rebuild(): void {
        if (!this.points || !this.data) return;
        const data = this.data, key = this.activeKey(), kind = this.kindOf(key);
        const hidden = this.hidden.get(key) ?? new Set<number>();
        const values = kind === 'type' || kind === 'uniform' ? null : this.values(key);
        const types = [...new Set(data.types)].sort();
        const typeIndex = new Map(types.map((t, i) => [t, i + 1] as const));
        const range = kind === 'scalar' ? this.range(key)! : null;
        const n = data.positions.length;
        const positions = new Float32Array(n * 3), colors = new Float32Array(n * 3);
        const color = new THREE.Color();
        let shown = 0;
        for (let i = 0; i < n; i++) {
            let id = 0;
            if (kind === 'type') id = typeIndex.get(data.types[i]) ?? 0;
            else if (values && kind === 'categorical') id = values[i];
            if (hidden.size && (kind === 'categorical' || kind === 'type') && hidden.has(id)) continue;
            const p = data.positions[i];
            positions[shown * 3] = p[0]; positions[shown * 3 + 1] = p[1]; positions[shown * 3 + 2] = p[2];
            if (kind === 'scalar') { const [r, g, b] = sampleColormap(this.colormap, (values![i] - range![0]) / (range![1] - range![0])); colors[shown * 3] = r; colors[shown * 3 + 1] = g; colors[shown * 3 + 2] = b; }
            else { color.setHex(kind === 'uniform' ? LATTICE_COLORS[0] : this.categoryColor(id, id, key)); colors[shown * 3] = color.r; colors[shown * 3 + 1] = color.g; colors[shown * 3 + 2] = color.b; }
            shown++;
        }
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.BufferAttribute(positions.subarray(0, shown * 3), 3));
        geometry.setAttribute('color', new THREE.BufferAttribute(colors.subarray(0, shown * 3), 3));
        this.points.geometry.dispose();
        this.points.geometry = geometry;
    }

    // ---- UI model --------------------------------------------------------------------------------
    legend(): AtomLegend | null {
        const data = this.data;
        if (!data?.positions.length) return null;
        const key = this.activeKey(), kind = this.kindOf(key);
        const hidden = this.hidden.get(key) ?? new Set<number>();
        if (kind === 'uniform') return { key, title: 'Lattice atoms', kind, entries: [] };
        if (kind === 'scalar') {
            const info = this.properties().find(p => p.key === key)!;
            const [min, max] = this.range(key)!;
            return { key, title: info.label, kind, entries: [], scalar: { min, max, colormap: this.colormap, unit: info.unit ?? '' } };
        }
        const counts = new Map<number, number>();
        if (kind === 'type') {
            const types = [...new Set(data.types)].sort();
            data.types.forEach(t => { const id = types.indexOf(t) + 1; counts.set(id, (counts.get(id) ?? 0) + 1); });
            return { key, title: 'Lattice atoms · Type', kind, entries: types.map((t, i) => ({ id: i + 1, label: t, color: hex(this.categoryColor(i + 1, i + 1, 'type')), count: counts.get(i + 1) ?? 0, hidden: hidden.has(i + 1) })) };
        }
        this.values(key).forEach(v => counts.set(v, (counts.get(v) ?? 0) + 1));
        const labels = data.propertyLabels?.[key] ?? FALLBACK_LABELS;
        const title = this.properties().find(p => p.key === key)?.label ?? key.toUpperCase();
        return { key, title: 'Lattice atoms · ' + title, kind, entries: [...counts.keys()].sort((a, b) => a - b).map(id => ({ id, label: String(labels[id] ?? `Class ${id}`), color: hex(this.categoryColor(id, id, key)), count: counts.get(id)!, hidden: hidden.has(id) })) };
    }

    // ---- user actions ----------------------------------------------------------------------------
    setAppearance(appearance: AppearanceState): void {
        const mode = appearance.atomColorMode ?? 'auto';
        const map = appearance.atomColormap ?? this.colormap;
        const requested = appearance.atomRange;
        let dirty = mode !== this.colorKey || map !== this.colormap;
        this.colorKey = mode; this.colormap = map;
        const key = this.activeKey();
        if (requested !== undefined && this.kindOf(key) === 'scalar') {
            const current = this.ranges.get(key);
            if (requested === null) { this.ranges.delete(key); dirty = true; }
            else if (!current || current[0] !== requested[0] || current[1] !== requested[1]) { this.ranges.set(key, requested); dirty = true; }
        }
        this.size = appearance.atomSize ?? this.size; this.opacity = appearance.atomOpacity ?? this.opacity;
        if (this.points) { (this.points.material as THREE.PointsMaterial).opacity = this.opacity; }
        if (dirty) this.rebuild();
    }
    toggleCategory(id: number): void {
        const key = this.activeKey(), set = this.hidden.get(key) ?? new Set<number>();
        set.has(id) ? set.delete(id) : set.add(id);
        this.hidden.set(key, set); this.rebuild();
    }
    showOnly(id: number | null): void {
        const key = this.activeKey(), legend = this.legend();
        if (!legend) return;
        this.hidden.set(key, new Set(id === null ? [] : legend.entries.filter(e => e.id !== id).map(e => e.id)));
        this.rebuild();
    }
    setVisible(visible: boolean): void { this.visible = visible; if (this.points) this.points.visible = visible; }
    setClippingPlanes(planes: THREE.Plane[]): void {
        this.planes = planes;
        if (this.points) { const m = this.points.material as THREE.PointsMaterial; m.clippingPlanes = this.atomClipPlanes(); m.needsUpdate = true; }
    }
    private atomClipPlanes(): THREE.Plane[] { return this.planes.map(p => { const copy = p.clone(); copy.constant += this.clipTolerance; return copy; }); }
    pixelsPerUnitAtUnitDistance(camera: THREE.Camera, height: number): number {
        return (camera as THREE.PerspectiveCamera).isPerspectiveCamera ? height / (2 * Math.tan(THREE.MathUtils.degToRad((camera as THREE.PerspectiveCamera).fov) / 2)) : 1;
    }
    pixelsPerUnitOrthographic(camera: THREE.Camera, height: number): number {
        const o = camera as THREE.OrthographicCamera;
        return o.isOrthographicCamera ? height * o.zoom / (o.top - o.bottom) : 1;
    }
    /** Size in world units; used by image export to avoid exceeding the GPU's point-size limit. */
    get atomSize(): number { return this.size; }
    clear(): void {
        if (this.points) { this.scene.remove(this.points); this.points.geometry.dispose(); const m = this.points.material as THREE.PointsMaterial; m.map?.dispose(); m.dispose(); this.points = null; }
    }
}
