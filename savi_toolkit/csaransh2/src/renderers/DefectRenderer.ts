import * as THREE from 'three';
import type { Defect, Structure, VisibilityState, AppearanceState } from '../types';
import { DEFAULT_COLORS, getOrientationColor, ATOM_TYPE_COLORS } from '../types';

/**
 * Renders individual defects (SIAs and Vacancies) using instanced meshes
 * for efficient GPU rendering
 */
export class DefectRenderer {
    private scene: THREE.Scene;
    private siaGroup: THREE.Group;
    private vacGroup: THREE.Group;
    private instancedMeshes: Map<string, THREE.InstancedMesh> = new Map();
    private currentSiaColorMode: 'orientation' | 'type' | 'cluster' = 'orientation';

    // Geometry for defects
    private siaGeometry: THREE.SphereGeometry;
    private vacGeometry: THREE.IcosahedronGeometry;

    // Base sizes
    private readonly BASE_SIA_RADIUS = 0.8;
    private readonly BASE_VAC_RADIUS = 0.8;

    constructor(scene: THREE.Scene) {
        this.scene = scene;
        this.siaGroup = new THREE.Group();
        this.siaGroup.name = 'siaDefects';
        this.vacGroup = new THREE.Group();
        this.vacGroup.name = 'vacDefects';

        // Pre-create geometries with base sizes
        this.siaGeometry = new THREE.SphereGeometry(this.BASE_SIA_RADIUS, 16, 12);
        this.vacGeometry = new THREE.IcosahedronGeometry(this.BASE_VAC_RADIUS, 1);

        this.scene.add(this.siaGroup);
        this.scene.add(this.vacGroup);
    }

    /**
     * Render all defects grouped by type and orientation
     */
    render(defects: Defect[], structure: Structure, siaColorMode: 'orientation' | 'type' | 'cluster' = 'orientation'): void {
        this.currentSiaColorMode = siaColorMode;
        this.clear();

        // Group defects by rendering properties
        const groups = this.groupDefects(defects, structure);

        // Create instanced meshes for each group
        for (const [key, groupDefects] of groups) {
            this.createInstancedMesh(key, groupDefects, structure);
        }
    }

    /**
     * Update appearance based on controls
     */
    setAppearance(appearance: AppearanceState): void {
        // Update scales and opacity
        const siaScale = appearance.scaleDefects;
        const vacScale = appearance.scaleDefects;

        for (const [key, mesh] of this.instancedMeshes) {
            const [type, _orient, boundary, surviving] = key.split('|');
            const isSIA = type === 'sia';
            const isBoundary = boundary === 'boundary';
            const isSurviving = surviving === 'surviving';

            // Re-apply matrices with new scale
            const matrix = new THREE.Matrix4();
            const baseScale = isSIA
                ? (isSurviving ? (isBoundary ? 1.0 : 0.85) : (isBoundary ? 0.55 : 0.45))
                : (isSurviving ? 1.0 : 0.7);
            const finalScale = baseScale * (isSIA ? siaScale : vacScale);

            const defects = mesh.userData.defects as Defect[];
            for (let i = 0; i < defects.length; i++) {
                const defect = defects[i];
                matrix.makeScale(finalScale, finalScale, finalScale);
                matrix.setPosition(defect.x, defect.y, defect.z);
                mesh.setMatrixAt(i, matrix);
            }
            mesh.instanceMatrix.needsUpdate = true;

            // Update non-surviving opacity (both SIA and vacancy)
            if (!isSurviving && mesh.material instanceof THREE.Material) {
                mesh.material.opacity = appearance.opacityBulk;
                mesh.material.needsUpdate = true;
            }
        }
    }

    private groupDefects(defects: Defect[], _structure: Structure): Map<string, Defect[]> {
        const groups = new Map<string, Defect[]>();

        for (const defect of defects) {
            const typeKey = defect.type;
            const isSIA = typeKey === 'sia';

            // Determine grouping key for orientation, atom type, or cluster
            let orientKey: string;
            if (this.currentSiaColorMode === 'cluster') {
                orientKey = `cluster-${defect.clusterLabel ?? defect.clusterId ?? 'none'}`;
            } else if (isSIA && this.currentSiaColorMode === 'type') {
                orientKey = `type-${defect.atomType || 'unknown'}`;
            } else {
                orientKey = defect.displayOrientation || 'unknown';
            }

            const boundaryKey = defect.isBoundary ? 'boundary' : 'bulk';
            const survivingKey = defect.isSurviving ? 'surviving' : 'non-surviving';
            // Use '|' as separator instead of '-' because orientations contain '-'
            const key = `${typeKey}|${orientKey}|${boundaryKey}|${survivingKey}`;

            if (!groups.has(key)) {
                groups.set(key, []);
            }
            groups.get(key)!.push(defect);
        }

        return groups;
    }

    /**
     * Update clipping planes for all materials
     */
    setClippingPlanes(planes: THREE.Plane[]): void {
        for (const mesh of this.instancedMeshes.values()) {
            if (mesh.material instanceof THREE.Material) {
                mesh.material.clippingPlanes = planes;
                mesh.material.clipShadows = true;
                mesh.material.needsUpdate = true;
            }
        }
    }

    private createInstancedMesh(key: string, defects: Defect[], structure: Structure): void {
        if (defects.length === 0) return;

        // Split by '|' since orientations contain '-'
        const [type, orientKey, boundary, surviving] = key.split('|');
        const isSIA = type === 'sia';
        const isBoundary = boundary === 'boundary';
        const isSurviving = surviving === 'surviving';

        // Select geometry
        const geometry = isSIA ? this.siaGeometry : this.vacGeometry;

        // Determine base color
        let baseColorString: string;
        const firstDefect = defects[0];
        
        if (this.currentSiaColorMode === 'cluster') {
            const clusterId = firstDefect.clusterLabel ?? firstDefect.clusterId;
            if (clusterId === undefined || clusterId === -1) {
                baseColorString = isSIA ? '#888888' : '#666666'; // Neutral grey for unclustered
            } else {
                // Generate a distinct color based on clusterId
                const hue = (clusterId * 137.508) % 360; // Golden angle approximation
                baseColorString = `hsl(${Math.floor(hue)}, 80%, 50%)`;
            }
        } else if (isSIA) {
            // Get first defect to determine color (all in group have same orientation/type)
            if (this.currentSiaColorMode === 'type' && firstDefect.atomType) {
                baseColorString = ATOM_TYPE_COLORS[firstDefect.atomType] || '#888888';
            } else {
                baseColorString = getOrientationColor(
                    firstDefect.displayOrientation,
                    firstDefect.displayFamily,
                    structure
                );
            }
        } else {
            baseColorString = DEFAULT_COLORS.vacancy.clustered;
        }

        const color = new THREE.Color(baseColorString);
        if (isSIA && !isBoundary && this.currentSiaColorMode !== 'cluster') {
            color.lerp(new THREE.Color(0xb4b4b4), 0.07); // Bulk: very slightly muted, close to boundary
        }
        if (isSIA && !isSurviving && this.currentSiaColorMode !== 'cluster') {
            color.lerp(new THREE.Color(0x888888), 0.55); // Non-surviving: clearly greyed out
        }

        let material: THREE.Material;

        if (isSIA) {
            const siaOpacity = isSurviving
                ? (isBoundary ? 1.0 : 0.9)   // bulk surviving very close to boundary
                : (isBoundary ? 0.4 : 0.25);  // non-surviving: clearly faded
            material = new THREE.MeshPhysicalMaterial({
                color: 0xffffff,
                metalness: 0.6,
                roughness: 0.2,
                clearcoat: 1.0,
                clearcoatRoughness: 0.1,
                transparent: true,
                opacity: siaOpacity,
            });
        } else {
            if (this.currentSiaColorMode === 'cluster') {
                // For cluster mode, use similar clear base color so instance colors pop
                material = new THREE.MeshPhysicalMaterial({
                    color: 0xffffff,
                    metalness: 0.2,
                    roughness: 0.3,
                    transmission: 0.8,
                    thickness: 1.0,
                    ior: 1.45,
                    opacity: isSurviving ? 0.9 : 0.6,
                    transparent: true,
                    side: THREE.DoubleSide,
                    flatShading: true,
                });
            } else {
                // "Amber Glassy" look
                if (isSurviving) {
                    // SURVIVING VACANCIES: Vibrant Amber Glassy Shell
                    const amberColor = new THREE.Color(0xffbf00);
                    color.lerp(amberColor, 0.9);

                    material = new THREE.MeshPhysicalMaterial({
                        color: color,
                        metalness: 0.2,
                        roughness: 0.3,
                        transmission: 0.8,
                        thickness: 1.0,
                        ior: 1.45,
                        opacity: 0.8,
                        transparent: true,
                        side: THREE.DoubleSide,
                        flatShading: true,
                        clearcoat: 1.0,
                        clearcoatRoughness: 0.3,
                        emissive: color,
                        emissiveIntensity: 0.15,
                        specularIntensity: 0.8,
                    });
                } else {
                    // NON-SURVIVING (BULK) VACANCIES: Saturated Yellow Crystal
                    const brightYellow = new THREE.Color(0xffff00);
                    color.lerp(brightYellow, 0.7);

                    material = new THREE.MeshPhysicalMaterial({
                        color: color,
                        metalness: 0.25,
                        roughness: 0.25,
                        transmission: 0.9,
                        thickness: 2.0,
                        ior: 1.6,
                        opacity: 0.5,
                        transparent: true,
                        side: THREE.DoubleSide,
                        flatShading: true,
                        clearcoat: 1.0,
                        clearcoatRoughness: 0.25,
                        emissive: color,
                        emissiveIntensity: 0.05,
                        specularIntensity: 0.8,
                    });
                }
            }
        }

        // Create instanced mesh
        const instancedMesh = new THREE.InstancedMesh(geometry, material, defects.length);
        instancedMesh.name = key;
        instancedMesh.castShadow = true;
        instancedMesh.receiveShadow = true;

        // Set instance matrices and colors
        const matrix = new THREE.Matrix4();
        const scale = isSIA
            ? (isSurviving ? (isBoundary ? 1.0 : 0.85) : (isBoundary ? 0.55 : 0.45))
            : (isSurviving ? 1.0 : 0.7);
        const tempColor = new THREE.Color();

        for (let i = 0; i < defects.length; i++) {
            const defect = defects[i];
            matrix.makeScale(scale, scale, scale);
            matrix.setPosition(defect.x, defect.y, defect.z);
            instancedMesh.setMatrixAt(i, matrix);

            // Compute color from orientation data (always, no pre-computed colors)
            tempColor.set(color);
            instancedMesh.setColorAt(i, tempColor);
        }
        instancedMesh.instanceMatrix.needsUpdate = true;
        if (instancedMesh.instanceColor) {
            instancedMesh.instanceColor.needsUpdate = true;
        }

        instancedMesh.userData = {
            defects: defects,
            type: type,
            orient: orientKey,
            boundary: boundary,
            surviving: surviving,
        };

        if (isSIA) {
            this.siaGroup.add(instancedMesh);
        } else {
            this.vacGroup.add(instancedMesh);
        }
        this.instancedMeshes.set(key, instancedMesh);
    }

    /**
     * Update visibility based on UI controls
     */
    setVisibility(visibility: VisibilityState): void {
        this.siaGroup.visible = visibility.showDefects && visibility.showSIAs;
        this.vacGroup.visible = visibility.showDefects && visibility.showVacancies;

        // Helper to check visibility based on filters
        const isVisible = (mesh: THREE.InstancedMesh): boolean => {
            const userData = mesh.userData;
            const boundary = userData.boundary;
            const isBoundary = boundary === 'boundary';

            if (isBoundary && !visibility.showBoundaryPoints) return false;
            if (!isBoundary && !visibility.showBulkPoints) return false;

            const defects = userData.defects as Defect[];
            if (defects.length > 0) {
                const first = defects[0];
                
                // Check alloy filters (only for SIAs usually, but conceptually for any atom with type)
                if (visibility.alloyFilters && first.atomTypeName) {
                    if (visibility.alloyFilters[first.atomTypeName] === false) {
                        return false;
                    }
                }

                // Check orientation filters
                const family = first.displayFamily;
                const orient = first.displayOrientation;

                if (family && family in visibility.orientationFilters) {
                    if (!visibility.orientationFilters[family as keyof typeof visibility.orientationFilters]) return false;
                }
                if (orient && orient in visibility.orientationFilters) {
                    if (!visibility.orientationFilters[orient as keyof typeof visibility.orientationFilters]) return false;
                }
            }

            return true;
        };

        // Update InstancedMeshes
        for (const mesh of this.instancedMeshes.values()) {
            mesh.visible = isVisible(mesh);
        }
    }

    /**
     * Clear all rendered defects
     */
    clear(): void {
        const disposeObject = (obj: THREE.Object3D) => {
            if (obj instanceof THREE.InstancedMesh) {
                obj.geometry.dispose();
                if (Array.isArray(obj.material)) {
                    obj.material.forEach(m => m.dispose());
                } else {
                    (obj.material as THREE.Material).dispose();
                }
            }
        };

        while (this.siaGroup.children.length > 0) {
            const child = this.siaGroup.children[0];
            this.siaGroup.remove(child);
            disposeObject(child);
        }
        while (this.vacGroup.children.length > 0) {
            const child = this.vacGroup.children[0];
            this.vacGroup.remove(child);
            disposeObject(child);
        }

        this.instancedMeshes.clear();
    }
}
