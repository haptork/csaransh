import * as THREE from 'three';
import { isFccPerfectFamily } from '../utils/fccFamilySelection';
import type { Loop, Structure, VisibilityState, AppearanceState, CompositeSegment } from '../types';
import { DEFAULT_COLORS, getOrientationColor, compositeSegmentColor, isRobustSegment, isMixedComposite, hcpNotCollective, hcpUncounted, hcpContextOutline, rimCoversOutline, directionBoundaryTier, boundaryStep, halfStepInterfaces, hcpBurgersFamily, hcpFamilyColour, HCP_FAMILY_COLOURS, HCP_UNASSIGNED } from '../types';

/**
 * Renders dislocation loops using Catmull-Rom spline curves with
 * optional character gradient coloring (edge/mixed/screw)
 */
export class LoopRenderer {
    private scene: THREE.Scene;
    private loopGroup: THREE.Group;
    private loopMeshes: THREE.Object3D[] = [];

    // Store data for re-rendering on appearance change
    private currentLoops: Loop[] = [];
    private currentStructure: Structure = 'hcp';
    private currentBoxSize: [number, number, number] = [0, 0, 0];
    private currentScale: number = 1.0;
    private currentColorMode: 'orientation' | 'character' = 'orientation';
    private ghostOutline = false;   // draw the next outline as a hollow neutral shell (composite shown as rim segments)
    private static readonly OUTLINE_SHELL_RADIUS = 1.5;
    /**
     * The morphology outline around a composite's rim segments: a hollow, colourless shell. Only its far wall is
     * drawn (BackSide), unlit and nearly transparent, so it carries no hue and never tints the segments inside it.
     */
    /** The outline of a disordered cluster (no collective displacement): thin, neutral and translucent; not a loop. */
    private disorderedOutlineMaterial(): THREE.MeshBasicMaterial {
        return new THREE.MeshBasicMaterial({ color: 0x8a8f98, transparent: true, opacity: 0.4, depthWrite: false });
    }
    /** A tube wall attached to a partial loop: always drawn, fainter and thinner than any counted line. */
    private static readonly WALL_RADIUS = 0.3;
    // The outline of the atoms of a partial piece whose measured lines are drawn (HD-005) is drawn the same way.
    private isWall(loop: Loop): boolean { return Boolean((loop.isChild && loop.childRole === 'tube_wall') || loop.networkOutline); }
    private contextMaterial(loop: Loop): THREE.MeshBasicMaterial {
        return this.isWall(loop) ? new THREE.MeshBasicMaterial({ color: 0x8a8f98, transparent: true, opacity: 0.28, depthWrite: false })
            : this.disorderedOutlineMaterial();
    }
    private outlineShellMaterial(): THREE.MeshBasicMaterial {
        return new THREE.MeshBasicMaterial({ color: 0x8a8f98, transparent: true, opacity: 0.1, depthWrite: false, side: THREE.BackSide });
    }
    private minComponentSize: number = 0;
    private minMaxDiameter: number = 0;
    private currentVisibility: VisibilityState = {
        showDefects: true,
        showBulkPoints: true,
        showBoundaryPoints: true,
        showLoops: true,
        showLines: true,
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

    // Base thickness
    private readonly BASE_TUBE_RADIUS = 0.8;

    // Character gradient colormap  
    private characterColors = {
        edge: new THREE.Color(DEFAULT_COLORS.character.edge),
        mixed: new THREE.Color(DEFAULT_COLORS.character.mixed),
        screw: new THREE.Color(DEFAULT_COLORS.character.screw),
    };

    constructor(scene: THREE.Scene) {
        this.scene = scene;
        this.loopGroup = new THREE.Group();
        this.loopGroup.name = 'loops';
        this.scene.add(this.loopGroup);
    }

    /**
     * Render all dislocation loops
     */
    render(loops: Loop[], structure: Structure, boxSize: [number, number, number]): void {
        this.currentLoops = loops;
        this.currentStructure = structure;
        this.currentBoxSize = boxSize;

        this.renderInternal();
    }

    /**
     * Update appearance based on controls
     */
    setAppearance(appearance: AppearanceState): void {
        let needsRerender = false;

        // Check if scale changed significantly
        if (Math.abs(appearance.scaleLoops - this.currentScale) > 0.01) {
            this.currentScale = appearance.scaleLoops;
            needsRerender = true;
        }

        // Check if color mode changed
        if (appearance.loopColorMode !== this.currentColorMode) {
            this.currentColorMode = appearance.loopColorMode;
            needsRerender = true;
        }

        this.minComponentSize = appearance.minLoopComponentSize || 0;
        this.minMaxDiameter = appearance.minLoopMaxDiameter || 0;

        if (needsRerender) {
            this.renderInternal();
        } else {
            this.updateMeshVisibility();
        }
    }

    /**
     * Update clipping planes for all loop materials
     */
    setClippingPlanes(planes: THREE.Plane[]): void {
        for (const mesh of this.loopMeshes) {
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

        const axialClusters = new Set(this.currentLoops.filter(loop =>
            loop.composite?.source === 'basal_axial_rim').map(loop => loop.clusterId));
        for (const loop of this.currentLoops) {
            if (loop.childRole === 'component of basal disc' || loop.childRole === 'one-layer component of basal disc') continue;
            if (axialClusters.has(loop.clusterId) && hcpNotCollective(loop)) continue;
            this.renderLoop(loop, this.currentStructure, this.currentBoxSize);
        }

        this.updateMeshVisibility();
    }

    private renderLoop(loop: Loop, structure: Structure, boxSize: [number, number, number]): void {
        const segments = loop.composite?.segments;
        // A composite is drawn as what the statistics count: its saved rim segments, each in its
        // Burgers-family colour. Its single outline stays as a faint halo and is not counted.
        // A contour without collective displacement is a disordered cluster: only its neutral outline is drawn.
        const disordered = hcpContextOutline(loop);
        const detailed = !disordered && Boolean(segments?.some(s => s.points?.length >= 2));
        if (detailed) this.renderCompositeSegments(loop, segments!, boxSize);
        if (loop.composite?.source === 'basal_axial_rim') return;
        if (!disordered) this.renderDirectionBoundary(loop);
        if (!disordered) this.renderHalfStepInterfaces(loop);
        if (loop.points.length < 3 || (structure === 'hcp' && detailed && rimCoversOutline(loop))) return;
        this.ghostOutline = detailed;

        // Convert points to THREE.Vector3
        const points = loop.points.map(p => new THREE.Vector3(p[0], p[1], p[2]));

        if (loop.rimSurface && !disordered && !detailed && loop.characterAnalysis?.segments?.length === points.length - 1) {
            this.renderMeasuredRim(loop, points, structure, boxSize);
            return;
        }

        // Check if loop is closed
        const isClosed = points[0].distanceTo(points[points.length - 1]) < 1.0;

        // Check for PBC crossing
        if (this.crossesPBC(loop.points, boxSize)) {
            // Split and render segments separately
            this.renderSplitLoop(loop, points, structure, boxSize);
            return;
        }

        // Create Catmull-Rom spline
        const curve = new THREE.CatmullRomCurve3(
            isClosed ? points.slice(0, -1) : points,
            isClosed,  // closed
            'catmullrom',
            0.5  // tension
        );

        // Get color based on orientation
        const color = this.getLoopColor(loop, structure);

        // Choose rendering mode based on setting
        if (this.currentColorMode === 'character' && !disordered && !isMixedComposite(loop) && loop.characterAnalysis && loop.characterAnalysis.segments) {
            this.renderCharacterGradientLoop(curve, loop, color);
        } else {
            this.renderSolidLoop(curve, loop, color);
        }
    }

    private renderMeasuredRim(loop: Loop, points: THREE.Vector3[], structure: Structure, box: [number, number, number]): void {
        // Retain the measured chords and the shared vertex at a crease. Lift successive
        // steps together so one periodic rim is drawn in the same local image.
        const radius = this.BASE_TUBE_RADIUS * this.currentScale;
        const family = this.getLoopColor(loop, structure);
        const start = points[0].clone();
        const up = new THREE.Vector3(0, 1, 0);
        loop.characterAnalysis?.segments?.forEach((segment, index) => {
            const step = points[index + 1].clone().sub(points[index]);
            for (let dim = 0; dim < 3; dim++) {
                if (box[dim] > 0) step.setComponent(dim, step.getComponent(dim) - box[dim] * Math.round(step.getComponent(dim) / box[dim]));
            }
            if (!step.lengthSq()) return;
            const color = this.currentColorMode === 'character' ? this.getCharacterColor(segment.screw_fraction) : family;
            const mesh = new THREE.Mesh(new THREE.CapsuleGeometry(radius, step.length(), 4, 12),
                new THREE.MeshPhongMaterial({ color, transparent: true, opacity: loop.isSignificant ? 0.9 : 0.5 }));
            mesh.position.copy(start).addScaledVector(step, 0.5);
            mesh.quaternion.setFromUnitVectors(up, step.clone().normalize());
            mesh.userData = { loopData: loop, type: 'loop', measuredSegmentIndex: index };
            mesh.name = `measured-rim-${loop.clusterId}-${loop.loopIndex}-${index}`;
            this.loopGroup.add(mesh);
            this.loopMeshes.push(mesh);
            start.add(step);
        });
    }

    private renderSolidLoop(
        curve: THREE.CatmullRomCurve3,
        loop: Loop,
        color: THREE.Color
    ): void {
        const ghost = this.ghostOutline;
        const disordered = hcpContextOutline(loop);
        const tubeRadius = this.BASE_TUBE_RADIUS * this.currentScale * (ghost ? LoopRenderer.OUTLINE_SHELL_RADIUS : this.isWall(loop) ? LoopRenderer.WALL_RADIUS : disordered || loop.isChild ? 0.5 : 1);
        const tubularSegments = Math.max(128, loop.points.length * 20);
        const radialSegments = 16;

        const geometry = new THREE.TubeGeometry(
            curve,
            tubularSegments,
            tubeRadius,
            radialSegments,
            curve.closed
        );

        const material = ghost ? this.outlineShellMaterial() : disordered ? this.contextMaterial(loop) : new THREE.MeshPhongMaterial({
            color: color,
            transparent: true,
            opacity: loop.isChild ? 0.45 : loop.isSignificant ? 0.95 : 0.5,
            shininess: 100,
            specular: 0x666666,
        });

        const mesh = new THREE.Mesh(geometry, material);
        mesh.name = `loop-${loop.clusterId}-${loop.loopIndex}`;
        mesh.castShadow = !ghost;
        mesh.receiveShadow = !ghost;
        if (ghost) { mesh.raycast = () => {}; mesh.renderOrder = -1; }   // hovering reaches the rim segments; drawn first, so the segments keep their colours
        mesh.userData = {
            loopData: loop,
            type: 'loop',
        };

        this.loopGroup.add(mesh);
        this.loopMeshes.push(mesh);
    }

    /**
     * The fitted direction boundary of a composite: a translucent neutral line, for viewing only. Where the step
     * across it holds along the line, that supported part is drawn in front in its family colour (solid, as SAVI);
     * the full fitted line then stays faint behind it. Neither is part of any count.
     */
    private renderDirectionBoundary(loop: Loop): void {
        const tier = directionBoundaryTier(loop);
        if (!tier) return;
        const record = loop.composite!.directionBoundary!;
        const [a, b] = [record.points![0], record.points![record.points!.length - 1]].map(p => new THREE.Vector3(...p));
        if (a.equals(b)) return;
        const firm = tier === 'boundary';
        const step = boundaryStep(loop);
        const opacity = step ? 0.25 : firm ? 0.60 : 0.35;
        const radius = this.BASE_TUBE_RADIUS * this.currentScale * (firm ? 0.9 : 0.6);
        const geometry = new THREE.TubeGeometry(new THREE.LineCurve3(a, b), 8, radius, 10, false);
        const material = new THREE.MeshBasicMaterial({ color: 0x8a8f98, transparent: true, opacity, depthWrite: false });
        const mesh = new THREE.Mesh(geometry, material);
        mesh.name = `direction-boundary-${loop.compositeId ?? loop.loopIndex}`;
        mesh.userData = { loopData: loop, type: 'loop', directionBoundary: record };
        this.loopGroup.add(mesh);
        this.loopMeshes.push(mesh);
        if (!step) return;
        const [s0, s1] = [step.supported!.points[0], step.supported!.points[step.supported!.points.length - 1]].map(p => new THREE.Vector3(...p));
        if (s0.equals(s1)) return;
        const typed = new THREE.Mesh(
            new THREE.TubeGeometry(new THREE.LineCurve3(s0, s1), 8, this.BASE_TUBE_RADIUS * this.currentScale, 12, false),
            new THREE.MeshPhongMaterial({ color: new THREE.Color(HCP_FAMILY_COLOURS[step.family!] ?? HCP_FAMILY_COLOURS[HCP_UNASSIGNED]) }));
        typed.name = `boundary-step-${loop.compositeId ?? loop.loopIndex}`;
        typed.userData = { loopData: loop, type: 'loop', directionBoundary: record, boundaryStep: step };
        this.loopGroup.add(typed);
        this.loopMeshes.push(typed);
    }

    /**
     * Half-step contact pieces between the domains of a composite: thin and translucent in their family colour,
     * shown only with the evidence layer. They are the same feature as a supported step seen from the domains,
     * so they stay off by default and are never counted.
     */
    private renderHalfStepInterfaces(loop: Loop): void {
        for (const piece of halfStepInterfaces(loop)) {
            const [a, b] = [piece.points[0], piece.points[piece.points.length - 1]].map(p => new THREE.Vector3(...p));
            if (a.equals(b)) continue;
            const mesh = new THREE.Mesh(
                new THREE.TubeGeometry(new THREE.LineCurve3(a, b), 8, this.BASE_TUBE_RADIUS * this.currentScale * 0.45, 8, false),
                new THREE.MeshBasicMaterial({ color: new THREE.Color(HCP_FAMILY_COLOURS[piece.family]), transparent: true, opacity: 0.7, depthWrite: false }));
            mesh.name = `half-step-contact-${loop.compositeId ?? loop.loopIndex}`;
            mesh.userData = { loopData: loop, type: 'loop', halfStepInterface: piece };
            this.loopGroup.add(mesh);
            this.loopMeshes.push(mesh);
        }
    }

    /**
     * Composite rim segments: one continuous tube per saved segment, in its Burgers-family colour.
     * A segment whose class is not stable is thinner and lighter (dashes are reserved for DXA).
     */
    private renderCompositeSegments(loop: Loop, segments: CompositeSegment[], boxSize: [number, number, number]): void {
        const base = this.BASE_TUBE_RADIUS * this.currentScale;
        const branches: { seg?: CompositeSegment; points: Array<[number, number, number]> }[] =
            segments.map(seg => ({ seg, points: seg.display_points ?? seg.points }));
        for (const points of loop.composite?.diffuse_parent_spans ?? []) branches.push({ points });
        for (const { seg, points } of branches) {
            if (!points || points.length < 2) continue;
            const pts = points.map(p => new THREE.Vector3(...p))
                .filter((p, i, points) => i === 0 || !p.equals(points[i - 1]));
            if (pts.length < 2) continue;
            if (seg?.closed && !pts[0].equals(pts[pts.length - 1])) pts.push(pts[0]);
            const runs = this.splitAtPBC(pts, boxSize);
            const color = new THREE.Color(seg ? compositeSegmentColor(seg) : 0x858b92);
            // Slim tubes, as the FCC partials: a rim piece is a dislocation line, a division an internal one.
            const division = seg?.role === 'division';
            const radius = base * (seg ? (isRobustSegment(seg) ? (division ? 0.42 : 0.55) : 0.36) : 0.3);
            for (const piece of runs) {
                if (piece.length < 2 || piece.every(p => p.equals(piece[0]))) continue;
                const path = new THREE.CurvePath<THREE.Vector3>();
                for (let i = 1; i < piece.length; i++) path.add(new THREE.LineCurve3(piece[i - 1], piece[i]));
                // A display path (lattice-scale, shared junctions) is drawn as a smooth curve through its stations.
                const curve = (seg?.display_points || loop.composite?.source === 'basal_axial_rim') && piece.length > 2
                    ? new THREE.CatmullRomCurve3(piece, false, 'centripetal') : path;
                const geometry = new THREE.TubeGeometry(curve, Math.max(8, piece.length * 4), radius, 12, false);
                const material = new THREE.MeshPhongMaterial({ color });
                const mesh = new THREE.Mesh(geometry, material);
                mesh.name = `composite-segment-${loop.compositeId ?? loop.loopIndex}`;
                mesh.userData = { loopData: loop, type: 'loop', compositeSegment: seg, diffuseParentRim: !seg };
                this.loopGroup.add(mesh);
                this.loopMeshes.push(mesh);
            }
        }
    }


    private renderCharacterGradientLoop(
        curve: THREE.CatmullRomCurve3,
        loop: Loop,
        _baseColor: THREE.Color
    ): void {
        const tubeRadius = this.BASE_TUBE_RADIUS * this.currentScale * (loop.isChild ? 0.5 : 1);
        const tubularSegments = Math.max(128, loop.points.length * 20);
        const radialSegments = 16;

        const geometry = new THREE.TubeGeometry(
            curve,
            tubularSegments,
            tubeRadius,
            radialSegments,
            curve.closed
        );

        // Get screw fractions for each segment
        const segments = loop.characterAnalysis!.segments || [];
        const screwFractions = segments.length > 0
            ? segments.map(s => s.screw_fraction)
            : [loop.characterAnalysis!.overall_screw_fraction];

        // Apply vertex colors based on character
        const colors: number[] = [];
        const positionAttribute = geometry.getAttribute('position');
        const vertexCount = positionAttribute.count;

        for (let i = 0; i < vertexCount; i++) {
            // Calculate which segment this vertex belongs to
            const segmentIndex = Math.floor((i / vertexCount) * tubularSegments);
            const t = segmentIndex / tubularSegments;

            // Get interpolated screw fraction
            const screwIndex = Math.floor(t * screwFractions.length);
            const localT = (t * screwFractions.length) - screwIndex;

            const sf1 = screwFractions[Math.min(screwIndex, screwFractions.length - 1)];
            const sf2 = screwFractions[Math.min(screwIndex + 1, screwFractions.length - 1)];
            const screwFraction = sf1 + (sf2 - sf1) * localT;

            // Convert screw fraction to color
            const color = this.getCharacterColor(screwFraction);
            colors.push(color.r, color.g, color.b);
        }

        geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));

        const material = new THREE.MeshPhongMaterial({
            vertexColors: true,
            transparent: true,
            opacity: loop.isChild ? 0.45 : loop.isSignificant ? 0.95 : 0.6,
            shininess: 100,
            specular: 0x666666,
        });

        const mesh = new THREE.Mesh(geometry, material);
        mesh.name = `loop-${loop.clusterId}-${loop.loopIndex}-gradient`;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.userData = {
            loopData: loop,
            type: 'loop',
        };

        this.loopGroup.add(mesh);
        this.loopMeshes.push(mesh);
    }


    private renderSplitLoop(
        loop: Loop,
        points: THREE.Vector3[],
        structure: Structure,
        boxSize: [number, number, number]
    ): void {
        const segments = this.splitAtPBC(points, boxSize);

        // Render each segment
        const color = this.getLoopColor(loop, structure);
        const ghost = this.ghostOutline;
        const disordered = hcpContextOutline(loop);
        const tubeRadius = this.BASE_TUBE_RADIUS * this.currentScale * (ghost ? LoopRenderer.OUTLINE_SHELL_RADIUS : this.isWall(loop) ? LoopRenderer.WALL_RADIUS : disordered || loop.isChild ? 0.5 : 1);

        for (let i = 0; i < segments.length; i++) {
            const segPoints = segments[i];
            if (segPoints.length < 2) continue;

            const curve = new THREE.CatmullRomCurve3(segPoints, false);

            const tubularSegments = Math.max(64, segPoints.length * 10);
            const geometry = new THREE.TubeGeometry(curve, tubularSegments, tubeRadius, 16, false);
            const material = ghost ? this.outlineShellMaterial() : disordered ? this.contextMaterial(loop) : new THREE.MeshPhongMaterial({
                color: color,
                transparent: true,
                opacity: loop.isChild ? 0.45 : loop.isSignificant ? 0.9 : 0.5,
                shininess: 100,
                specular: 0x666666,
            });

            const mesh = new THREE.Mesh(geometry, material);
            if (ghost) { mesh.raycast = () => {}; mesh.renderOrder = -1; }
            mesh.name = `loop-${loop.clusterId}-${loop.loopIndex}-seg${i}`;
            mesh.userData = { loopData: loop, type: 'loop' };

            this.loopGroup.add(mesh);
            this.loopMeshes.push(mesh);
        }
    }

    private splitAtPBC(points: THREE.Vector3[], boxSize: [number, number, number]): THREE.Vector3[][] {
        const halfBox = boxSize.map(b => b / 2);
        const segments: THREE.Vector3[][] = [];
        let currentSegment: THREE.Vector3[] = [points[0]];

        for (let i = 1; i < points.length; i++) {
            const prev = points[i - 1];
            const curr = points[i];

            // Check if this segment crosses PBC
            const crosses = Math.abs(curr.x - prev.x) > halfBox[0] ||
                Math.abs(curr.y - prev.y) > halfBox[1] ||
                Math.abs(curr.z - prev.z) > halfBox[2];

            if (crosses) {
                if (currentSegment.length >= 2) {
                    segments.push(currentSegment);
                }
                currentSegment = [curr];
            } else {
                currentSegment.push(curr);
            }
        }

        if (currentSegment.length >= 2) {
            segments.push(currentSegment);
        }
        return segments;
    }

    private crossesPBC(points: Array<[number, number, number]>, boxSize: [number, number, number]): boolean {
        const halfBox = boxSize.map(b => b / 2);

        for (let i = 1; i < points.length; i++) {
            for (let dim = 0; dim < 3; dim++) {
                if (Math.abs(points[i][dim] - points[i - 1][dim]) > halfBox[dim]) {
                    return true;
                }
            }
        }
        return false;
    }

    private getLoopColor(loop: Loop, structure: Structure): THREE.Color {
        // HCP: a composite without segment measurements is counted as its outline, unassigned; in a
        // comparison every SAVI contour takes the family colour the statistics and the DXA segments use.
        if (structure === 'hcp' && !this.ghostOutline) {
            if (isMixedComposite(loop)) return new THREE.Color(HCP_FAMILY_COLOURS[HCP_UNASSIGNED]);
            const family = loop.comparisonMethod && hcpFamilyColour(hcpBurgersFamily(loop));
            if (family) return new THREE.Color(family);
        }
        // Compute color from orientation data (no pre-computed colors)
        const colorString = getOrientationColor(
            loop.displayOrientation,
            loop.displayFamily,
            structure
        );
        return new THREE.Color(colorString);
    }

    private getCharacterColor(screwFraction: number): THREE.Color {
        // Clamp to 0-1
        const sf = Math.max(0, Math.min(1, screwFraction));

        // Interpolate: edge (0) -> mixed (0.5) -> screw (1)
        if (sf < 0.5) {
            const t = sf * 2;
            return new THREE.Color().lerpColors(
                this.characterColors.edge,
                this.characterColors.mixed,
                t
            );
        } else {
            const t = (sf - 0.5) * 2;
            return new THREE.Color().lerpColors(
                this.characterColors.mixed,
                this.characterColors.screw,
                t
            );
        }
    }

    /**
     * Update visibility based on UI controls
     */
    private splitParents?: ReadonlySet<Loop>;
    setVisibility(visibility: VisibilityState, splitParents?: ReadonlySet<Loop>): void {
        this.splitParents = splitParents;
        this.currentVisibility = visibility;
        this.loopGroup.visible = visibility.showLoops;
        this.updateMeshVisibility();
    }

    private updateMeshVisibility(): void {
        for (const mesh of this.loopMeshes) {
            const loop = mesh.userData.loopData as Loop;
            const family = loop.displayFamily;
            const orient = loop.displayOrientation;

            let orientVisible = true;
            if (family && family in this.currentVisibility.orientationFilters) {
                orientVisible = this.currentVisibility.orientationFilters[family as keyof typeof this.currentVisibility.orientationFilters];
            } else if (orient && orient in this.currentVisibility.orientationFilters) {
                orientVisible = this.currentVisibility.orientationFilters[orient as keyof typeof this.currentVisibility.orientationFilters];
            }

            const componentSize = loop.componentSize ?? 0;
            const maxDiameter = loop.maxDiameter ?? 0;
            const sizeVisible = componentSize >= this.minComponentSize;
            const diameterVisible = maxDiameter >= this.minMaxDiameter;

            const familyVisible = !this.currentVisibility.fccPerfectOnly || this.currentStructure !== 'fcc' || isFccPerfectFamily(loop.burgersType);
            const contextVisible = this.currentVisibility.showContextOutlines !== false || !hcpUncounted(loop);
            const evidenceVisible = !mesh.userData.halfStepInterface || Boolean(this.currentVisibility.showContactEvidence);
            // Placed partials replace the outer rim. Internal fault divisions still belong to it.
            const division = this.currentStructure === 'hcp' && mesh.userData.compositeSegment?.role === 'division';
            mesh.visible = this.currentVisibility.showLoops && orientVisible && sizeVisible && diameterVisible && familyVisible && contextVisible && evidenceVisible && (this.currentVisibility.fccPerfectOnly || division || !this.splitParents?.has(loop));
        }
    }

    /**
     * Clear all rendered loops
     */
    clear(): void {
        while (this.loopGroup.children.length > 0) {
            const child = this.loopGroup.children[0];
            this.loopGroup.remove(child);
            if (child instanceof THREE.Mesh || child instanceof THREE.Line) {
                child.geometry.dispose();
                if (Array.isArray(child.material)) {
                    child.material.forEach(m => m.dispose());
                } else {
                    child.material.dispose();
                }
            }
        }
        this.loopMeshes = [];
    }
}
