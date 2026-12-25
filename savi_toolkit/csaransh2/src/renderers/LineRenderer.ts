import * as THREE from 'three';
import { isFccPerfectFamily } from '../utils/fccFamilySelection';
import type { DislocationLine, Structure, VisibilityState, AppearanceState } from '../types';
import { getDislocationLineColor, getOrientationColor, hcpBurgersFamily, HCP_FAMILY_COLOURS, HCP_NETWORK_TUBE_RADIUS, isHcpLinkedLine, isHcpNetworkLine } from '../types';
import { comparisonDashes, comparisonShade } from '../utils/comparisonStyle';
import { isSiaLine, siaAxis } from '../utils/siaLine';

class CurveInterval extends THREE.Curve<THREE.Vector3> {
    private source: THREE.Curve<THREE.Vector3>;
    private start: number;
    private end: number;
    constructor(source: THREE.Curve<THREE.Vector3>, start: number, end: number) {
        super(); this.source = source; this.start = start; this.end = end;
    }
    getPoint(t: number, target = new THREE.Vector3()): THREE.Vector3 {
        return this.source.getPointAt(this.start + t * (this.end - this.start), target);
    }
}

/**
 * Renders SIA defect lines (dumbbell/crowdion line primitives: main, sub, threshold, free)
 */
export class LineRenderer {
    private scene: THREE.Scene;
    private lineGroup: THREE.Group;
    private lineMeshes: THREE.Object3D[] = [];
    
    // Store for re-rendering
    private currentLines: DislocationLine[] = [];
    private currentStructure: Structure = 'hcp';
    private currentBoxSize: [number, number, number] = [0, 0, 0];
    private currentScale: number = 1.0;
    private currentVisibility?: VisibilityState;

    constructor(scene: THREE.Scene) {
        this.scene = scene;
        this.lineGroup = new THREE.Group();
        this.lineGroup.name = 'lines';
        this.scene.add(this.lineGroup);
    }

    /**
     * Render all SIA defect lines
     */
    render(lines: DislocationLine[], structure: Structure, boxSize: [number, number, number]): void {
        this.currentLines = lines;
        this.currentStructure = structure;
        this.currentBoxSize = boxSize;
        
        this.renderInternal();
    }

    /**
     * Update appearance based on controls
     */
    setAppearance(appearance: AppearanceState): void {
        if (Math.abs(appearance.scaleLines - this.currentScale) > 0.01) {
            this.currentScale = appearance.scaleLines;
            this.renderInternal();
        }
    }

    /**
     * Update clipping planes for all line materials
     */
    setClippingPlanes(planes: THREE.Plane[]): void {
        for (const mesh of this.lineMeshes) {
            if (mesh instanceof THREE.Mesh && mesh.material) {
                if (Array.isArray(mesh.material)) {
                    mesh.material.forEach(m => {
                        m.clippingPlanes = planes;
                        m.clipShadows = true;
                        m.needsUpdate = true;
                    });
                } else {
                    mesh.material.clippingPlanes = planes;
                    mesh.material.clipShadows = true;
                    mesh.material.needsUpdate = true;
                }
            }
        }
    }

    private renderInternal(): void {
        this.clear();
        for (const line of this.currentLines) {
            this.renderLine(line, this.currentStructure, this.currentBoxSize);
        }
        if (this.currentVisibility) this.setVisibility(this.currentVisibility);
    }

    /**
     * Split line coordinates where PBC boundary is crossed
     * Returns array of point segments that don't cross boundaries
     */
    private splitLineAtPBC(points: [number, number, number][], boxSize: [number, number, number]): [number, number, number][][] {
        if (points.length < 2) {
            return [points];
        }

        const halfBox = [boxSize[0] / 2, boxSize[1] / 2, boxSize[2] / 2];
        const segments: [number, number, number][][] = [];
        let currentSegment: [number, number, number][] = [points[0]];

        for (let i = 1; i < points.length; i++) {
            const prevPoint = points[i - 1];
            const currPoint = points[i];

            // Check if any dimension crosses PBC boundary
            let crossesBoundary = false;
            for (let dim = 0; dim < 3; dim++) {
                if (Math.abs(currPoint[dim] - prevPoint[dim]) > halfBox[dim]) {
                    crossesBoundary = true;
                    break;
                }
            }

            if (crossesBoundary) {
                // End current segment and start a new one
                if (currentSegment.length >= 2) {
                    segments.push(currentSegment);
                }
                currentSegment = [currPoint];
            } else {
                currentSegment.push(currPoint);
            }
        }

        // Add final segment if it has at least 2 points
        if (currentSegment.length >= 2) {
            segments.push(currentSegment);
        }

        return segments;
    }

    private renderLine(
        line: DislocationLine,
        structure: Structure,
        boxSize: [number, number, number]
    ): void {
        if (line.mainPoints.length < 2) return;

        // Get color based on orientation
        const color = this.getLineColor(line, structure);

        // Get line style
        const style = this.getLineStyle(line);
        const tubeRadius = style.tubeRadius * this.currentScale;
        const opacity = style.opacity;

        // SIA defect lines (dumbbell / crowdion rows) are straight: drawn end site to end site along their axis.
        if (isSiaLine(line)) {
            this.renderSiaLine(line, line.mainPoints, boxSize, color, tubeRadius, opacity, 'line', 0);
            if (line.subPoints && line.subPoints.length >= 2)
                this.renderSiaLine(line, line.subPoints, boxSize, color, tubeRadius * 0.7, 1, 'subline', 1);
            return;
        }

        // Split main line at PBC crossings
        const mainSegments = this.splitLineAtPBC(line.mainPoints, boxSize);

        // Render each segment separately
        for (let segIdx = 0; segIdx < mainSegments.length; segIdx++) {
            const segmentPoints = mainSegments[segIdx];
            if (segmentPoints.length < 2) continue;

            // Convert points to Vector3
            const points = segmentPoints.map(p => new THREE.Vector3(p[0], p[1], p[2]));

            // Create smooth curve through segment points
            const continuous = mainSegments.length === 1 && segmentPoints.length === line.mainPoints.length;
            const closurePoints = [segmentPoints[segmentPoints.length - 1], segmentPoints[0]];
            const closed = line.closed === true && continuous && points.length >= 3
                && this.splitLineAtPBC(closurePoints, boxSize).length === 1;
            if (closed && points[0].equals(points[points.length - 1])) points.pop();
            const curve = new THREE.CatmullRomCurve3(points, closed, 'catmullrom', 0.5);

            // DXA exports can contain thousands of short traces. Keep their
            // rendering cost proportional to the saved polyline resolution.
            const tubularSegments = line.lineSource === 'dxa'
                ? Math.max(8, (points.length - 1) * 8)
                : Math.max(256, points.length * 32);
            const radialSegments = 12;

            if (line.comparisonMethod === 'dxa') {
                for (const [start, end] of comparisonDashes(curve.getLength())) {
                    const geometry = new THREE.TubeGeometry(new CurveInterval(curve, start, end), 12, tubeRadius, 8, false);
                    const material = new THREE.MeshPhongMaterial({color, transparent: true, opacity, depthTest: false, depthWrite: false, shininess: 60, specular: 0x444444, side: THREE.DoubleSide});
                    const mesh = new THREE.Mesh(geometry, material);
                    mesh.renderOrder = 20;
                    mesh.userData = {lineData: line, type: 'line', segment: segIdx};
                    this.lineGroup.add(mesh); this.lineMeshes.push(mesh);
                }
                continue;
            }

            const geometry = new THREE.TubeGeometry(
                curve,
                tubularSegments,
                tubeRadius,
                radialSegments,
                closed
            );

            // Create smooth material with transparency
            const material = new THREE.MeshPhongMaterial({
                color: color,
                transparent: true,
                opacity: opacity,
                shininess: 60,
                specular: 0x444444,
                side: THREE.DoubleSide,
            });

            const mesh = new THREE.Mesh(geometry, material);
            mesh.name = `line-${line.lineType}-${line.lineSource || 'generic'}-${line.clusterId || 'free'}-seg${segIdx}`;
            mesh.castShadow = true;
            mesh.receiveShadow = true;
            mesh.userData = {
                lineData: line,
                type: 'line',
                segment: segIdx,
            };

            this.lineGroup.add(mesh);
            this.lineMeshes.push(mesh);
        }

        // Render sub-line if exists
        if (line.subPoints && line.subPoints.length >= 2) {
            const subSegments = this.splitLineAtPBC(line.subPoints, boxSize);

            for (let segIdx = 0; segIdx < subSegments.length; segIdx++) {
                const segmentPoints = subSegments[segIdx];
                if (segmentPoints.length < 2) continue;

                const subPoints = segmentPoints.map(p => new THREE.Vector3(p[0], p[1], p[2]));
                const subCurve = new THREE.CatmullRomCurve3(subPoints, false, 'catmullrom', 0.5);

                const subTubularSegments = Math.max(192, subPoints.length * 24);
                const subGeometry = new THREE.TubeGeometry(subCurve, subTubularSegments, tubeRadius * 0.7, 10, false);

                const subMaterial = new THREE.MeshPhongMaterial({
                    color: color,
                    transparent: false,
                    shininess: 50,
                    specular: 0x333333,
                    side: THREE.DoubleSide,
                });

                const subMesh = new THREE.Mesh(subGeometry, subMaterial);
                subMesh.name = `subline-${line.clusterId || 'free'}-seg${segIdx}`;
                subMesh.castShadow = true;
                subMesh.receiveShadow = true;
                subMesh.userData = { lineData: line, type: 'subline', segment: segIdx };

                this.lineGroup.add(subMesh);
                this.lineMeshes.push(subMesh);
            }
        }
    }

    /**
     * One SIA line: sites ordered along the fitted axis (periodic images unwrapped for the ordering only), then
     * split where the ordered sites cross the periodic box; each piece is a straight tube between its end sites.
     * A row that bends more than SIA_COLLINEAR_TOL is drawn as straight segments through its ordered sites, never as a spline.
     */
    private renderSiaLine(line: DislocationLine, raw: [number, number, number][], boxSize: [number, number, number],
                          color: THREE.Color, radius: number, opacity: number, type: 'line' | 'subline', kind: number): void {
        const axis = siaAxis(raw, boxSize);
        const ordered = axis.order.map(i => raw[i]);
        this.splitLineAtPBC(ordered, boxSize).forEach((piece, segIdx) => {
            if (piece.length < 2) return;
            const pts = (axis.collinear ? [piece[0], piece[piece.length - 1]] : piece).map(p => new THREE.Vector3(p[0], p[1], p[2]));
            const path = new THREE.CurvePath<THREE.Vector3>();
            for (let i = 1; i < pts.length; i++) if (!pts[i].equals(pts[i - 1])) path.add(new THREE.LineCurve3(pts[i - 1], pts[i]));
            if (!path.curves.length) return;
            const geometry = new THREE.TubeGeometry(path, Math.max(2, path.curves.length * 2), radius, kind ? 10 : 12, false);
            const material = new THREE.MeshPhongMaterial({ color, transparent: opacity < 1, opacity, shininess: 60, specular: 0x444444, side: THREE.DoubleSide });
            const mesh = new THREE.Mesh(geometry, material);
            mesh.name = `${type === 'line' ? `line-${line.lineType}-${line.lineSource || 'generic'}` : 'subline'}-${line.clusterId || 'free'}-seg${segIdx}`;
            mesh.castShadow = true;
            mesh.receiveShadow = true;
            mesh.userData = { lineData: line, type, segment: segIdx };
            this.lineGroup.add(mesh);
            this.lineMeshes.push(mesh);
        });
    }

    private getLineColor(line: DislocationLine, structure: Structure): THREE.Color {
        if (line.comparisonMethod === 'dxa') {
            // HCP: the family named by the saved Burgers type, in the colour of the statistics and the SAVI rims.
            const family = structure === 'hcp' ? HCP_FAMILY_COLOURS[hcpBurgersFamily(line)] : undefined;
            return new THREE.Color(comparisonShade(family ?? getOrientationColor(line.displayOrientation, line.displayFamily, structure)));
        }
        return new THREE.Color(getDislocationLineColor(line, structure));
    }

    private getLineStyle(line: DislocationLine): { tubeRadius: number; dashPattern: number[]; opacity: number } {
        // Vacancy triad lines are primary line primitives for vacancy loops.
        // Keep threshold-only lines visibly lighter to distinguish auxiliary geometry.
        if (line.lineSource === 'vac_triad') {
            return { tubeRadius: 0.28, dashPattern: [10, 4], opacity: 0.95 };
        }
        if (line.lineSource === 'threshold') {
            return { tubeRadius: 0.14, dashPattern: [3, 4], opacity: 0.35 };
        }
        if (line.network?.bridge) {      // joins two measured ends: not measured, not counted
            return { tubeRadius: HCP_NETWORK_TUBE_RADIUS * 0.45, dashPattern: [2, 2], opacity: 0.7 };
        }
        if (line.network && line.network.counted === false) {      // drawn, not counted: slimmer and lighter
            return { tubeRadius: HCP_NETWORK_TUBE_RADIUS * 0.6, dashPattern: [], opacity: 0.55 };
        }
        if (isHcpNetworkLine(line)) {
            return { tubeRadius: HCP_NETWORK_TUBE_RADIUS, dashPattern: [], opacity: 1 };
        }

        const lineType = line.lineType;
        switch (lineType) {
            case 'main':
                return { tubeRadius: 0.25, dashPattern: [10, 5, 3, 5], opacity: 0.9 };
            case 'sub':
                return { tubeRadius: 0.18, dashPattern: [2, 2], opacity: 0.7 };
            case 'threshold':
                return { tubeRadius: 0.2, dashPattern: [5, 5], opacity: 0.65 };
            case 'free':
            default:
                return { tubeRadius: 0.25, dashPattern: [8, 4], opacity: 0.85 };
        }
    }

    /**
     * Update visibility based on UI controls
     */
    setVisibility(visibility: VisibilityState): void {
        this.currentVisibility = visibility;
        this.lineGroup.visible = visibility.showLoops || visibility.showLines || Boolean(visibility.showSaviLines) || Boolean(visibility.showPartialTracks);

        // Update individual line visibility based on orientation filters
        for (const mesh of this.lineMeshes) {
            const line = mesh.userData.lineData as DislocationLine;
            const family = line.displayFamily;
            const orient = line.displayOrientation;

            let orientVisible = true;
            if (family && family in visibility.orientationFilters) {
                orientVisible = visibility.orientationFilters[family as keyof typeof visibility.orientationFilters];
            } else if (orient && orient in visibility.orientationFilters) {
                orientVisible = visibility.orientationFilters[orient as keyof typeof visibility.orientationFilters];
            }

            const familyVisible = !visibility.fccPerfectOnly || this.currentStructure !== 'fcc' || (line.lineSource === 'dxa' && isFccPerfectFamily(line.burgersType));
            // HCP partial tracks are dislocation lines with their own switch; 'Lines' / 'SAVI defect lines' are SIA rows.
            mesh.visible = line.lineSource === 'hcp_partial'
                ? orientVisible && Boolean(visibility.showPartialTracks) && !visibility.hiddenLineSources?.includes('hcp_partial')
                : line.lineSource === 'hcp_full_basal'
                ? visibility.showLoops && orientVisible
                : line.comparisonPrimitive
                ? orientVisible && Boolean(visibility.showSaviLines)
                : visibility.showLines && orientVisible && familyVisible && !visibility.hiddenLineSources?.includes(line.lineSource ?? '');
            // A loop's rim stretch that stays drawn in the partial view ('hcp_rim') is shown with the partials,
            // which leave and rejoin it: together they stand for the loop's contour.
            if (line.lineSource === 'hcp_rim') {
                mesh.visible = visibility.showLoops && Boolean(visibility.showPartialTracks) && !visibility.hiddenLineSources?.includes('hcp_partial');
            }
            // A line of the linked network of measured partials is the reported line: shown with the loops.
            if (isHcpLinkedLine(line)) mesh.visible = visibility.showLoops && orientVisible;
        }
    }

    /**
     * Clear all rendered lines
     */
    clear(): void {
        while (this.lineGroup.children.length > 0) {
            const child = this.lineGroup.children[0];
            this.lineGroup.remove(child);
            if (child instanceof THREE.Mesh) {
                child.geometry.dispose();
                if (Array.isArray(child.material)) {
                    child.material.forEach(m => m.dispose());
                } else {
                    child.material.dispose();
                }
            }
        }
        this.lineMeshes = [];
    }
}
