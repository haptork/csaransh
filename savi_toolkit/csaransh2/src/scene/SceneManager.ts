import * as THREE from 'three';
import type { ClippingState } from '../types';

/**
 * Manages the Three.js scene setup including lighting, grid, and bounding box
 */
export class SceneManager {
    private scene: THREE.Scene;
    private boundingBox: THREE.Group | null = null;
    private lights: THREE.Group | null = null;
    private grid: THREE.GridHelper | null = null;
    private fullBoxOrigin: [number, number, number] = [0,0,0];
    private cellCorners?: Array<[number, number, number]>;
    private fullBoxSize: [number, number, number] | null = null;
    private axisMarkers: THREE.Group | null = null;
    private showMarkers: boolean = true;
    private currentClippingState: ClippingState | null = null;

    // Clipping planes: 6 planes (MinX, MaxX, MinY, MaxY, MinZ, MaxZ)
    public clippingPlanes: THREE.Plane[] = [];

    constructor(scene: THREE.Scene) {
        this.scene = scene;
        this.initClippingPlanes();
    }

    private initClippingPlanes(): void {
        this.clippingPlanes = [
            new THREE.Plane(new THREE.Vector3(1, 0, 0), 0),  // MinX (Normal points right)
            new THREE.Plane(new THREE.Vector3(-1, 0, 0), 0), // MaxX (Normal points left)
            new THREE.Plane(new THREE.Vector3(0, 1, 0), 0),  // MinY
            new THREE.Plane(new THREE.Vector3(0, -1, 0), 0), // MaxY
            new THREE.Plane(new THREE.Vector3(0, 0, 1), 0),  // MinZ
            new THREE.Plane(new THREE.Vector3(0, 0, -1), 0)  // MaxZ
        ];
    }

    /**
     * Update clipping planes based on state
     */
    updateClipping(state: ClippingState): void {
        this.currentClippingState = state;
        if (!state.enabled) {
            // Move planes infinitely far away so they clip nothing
            // Points are visible if (normal . point + constant) >= 0
            // We want this to be always true.
            // Since normals are unit vectors, we just need a large positive constant.
            const inf = 1e9;
            for (const plane of this.clippingPlanes) {
                plane.constant = inf;
            }
        } else {
            // Set planes to clip outside the volume
            // Plane constant d in Ax+By+Cz+d=0
            // For x > minX -> x - minX > 0 -> normal(1,0,0), d = -minX
            this.clippingPlanes[0].constant = -state.minX;

            // For x < maxX -> -x + maxX > 0 -> normal(-1,0,0), d = maxX
            this.clippingPlanes[1].constant = state.maxX;

            this.clippingPlanes[2].constant = -state.minY;
            this.clippingPlanes[3].constant = state.maxY;
            this.clippingPlanes[4].constant = -state.minZ;
            this.clippingPlanes[5].constant = state.maxZ;
        }

        this.updateBoundingBox(state);
    }

    /**
     * Setup bounding box wireframe for the simulation cell
     */
    setupBoundingBox(boxSize: [number, number, number], origin: [number, number, number] = [0,0,0], corners?: Array<[number, number, number]>): void {
        this.fullBoxOrigin = origin;
        this.cellCorners = corners;
        this.fullBoxSize = boxSize;
        const initialState = {
            enabled: true,
            minX: origin[0], maxX: origin[0] + boxSize[0],
            minY: origin[1], maxY: origin[1] + boxSize[1],
            minZ: origin[2], maxZ: origin[2] + boxSize[2]
        };
        this.currentClippingState = initialState;

        if (this.boundingBox) {
            this.scene.remove(this.boundingBox);
        }

        this.boundingBox = new THREE.Group();
        this.boundingBox.name = 'boundingBox';

        // Initial setup uses full box
        this.updateBoundingBox(initialState);

        this.scene.add(this.boundingBox);
    }

    private updateBoundingBox(state: ClippingState): void {
        if (!this.boundingBox) return;

        // Remove old wireframe
        const oldWireframe = this.boundingBox.getObjectByName('wireframe');
        if (oldWireframe) {
            this.boundingBox.remove(oldWireframe);
            const old = oldWireframe as THREE.LineSegments;
            old.geometry.dispose();
            (old.material as THREE.Material).dispose();
        }

        // Create new wireframe representing the CURRENT visible volume
        const dx = state.maxX - state.minX;
        const dy = state.maxY - state.minY;
        const dz = state.maxZ - state.minZ;

        // Check if we are at full bounds
        let isClipped = false;
        if (this.fullBoxSize) {
            const eps = 0.1;
            const isFullX = Math.abs(state.minX - this.fullBoxOrigin[0]) < eps && Math.abs(state.maxX - this.fullBoxOrigin[0] - this.fullBoxSize[0]) < eps;
            const isFullY = Math.abs(state.minY - this.fullBoxOrigin[1]) < eps && Math.abs(state.maxY - this.fullBoxOrigin[1] - this.fullBoxSize[1]) < eps;
            const isFullZ = Math.abs(state.minZ - this.fullBoxOrigin[2]) < eps && Math.abs(state.maxZ - this.fullBoxOrigin[2] - this.fullBoxSize[2]) < eps;
            isClipped = !(isFullX && isFullY && isFullZ);
        }

        const geometry = new THREE.BoxGeometry(dx, dy, dz);
        const edges = new THREE.EdgesGeometry(geometry);
        const material = new THREE.LineBasicMaterial({
            color: isClipped ? 0xff0000 : 0x000000, // Red when clipped, black when full
            linewidth: 1,
            transparent: true,
            opacity: 0.8
        });
        const wireframe: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial> = new THREE.LineSegments(edges, material);
        wireframe.name = 'wireframe';

        // Position center based on bounds
        wireframe.position.set(
            state.minX + dx / 2,
            state.minY + dy / 2,
            state.minZ + dz / 2
        );

        if (!isClipped && this.cellCorners?.length === 8) {
            const points: THREE.Vector3[] = [];
            for (let i=0; i<8; i++) for (const bit of [1,2,4]) {
                if ((i & bit) === 0) points.push(new THREE.Vector3(...this.cellCorners[i]), new THREE.Vector3(...this.cellCorners[i | bit]));
            }
            edges.dispose();
            wireframe.geometry = new THREE.BufferGeometry().setFromPoints(points);
            wireframe.position.set(0,0,0);
        }
        geometry.dispose();
        this.boundingBox.add(wireframe);

        // Update markers if enabled
        this.updateAxisMarkers(state);
    }

    public setBoundingBoxVisible(show: boolean): void {
        if (this.boundingBox) {
            this.boundingBox.visible = show;
        }
    }

    public setAxisMarkers(show: boolean): void {
        this.showMarkers = show;
        if (this.currentClippingState) {
            this.updateAxisMarkers(this.currentClippingState);
        }
    }

    private updateAxisMarkers(state: ClippingState): void {
        if (this.axisMarkers) {
            this.scene.remove(this.axisMarkers);
            this.axisMarkers = null;
        }

        if (!this.showMarkers || !this.fullBoxSize) return;

        this.axisMarkers = new THREE.Group();
        this.axisMarkers.name = 'axisMarkers';

        const maxDim = Math.max(...this.fullBoxSize);
        const tickStep = this.getAdaptiveTickStep(maxDim);
        const labelScale = tickStep * 0.25; // Slightly smaller tick labels
        const axisLabelScale = tickStep * 0.7; // Larger axis labels
        const offset = labelScale * 1.0;

        // Colors for each axis
        const xColor = '#dc3545'; // Red for X
        const yColor = '#28a745'; // Green for Y
        const zColor = '#007bff'; // Blue for Z
        const tickColor = '#555555'; // Gray for tick numbers

        // X-axis markers (along X at min Y, min Z)
        for (let x = Math.ceil(state.minX / tickStep) * tickStep; x <= state.maxX; x += tickStep) {
            const label = this.createLabel(x.toFixed(0), tickColor, labelScale);
            label.position.set(x, state.minY - offset, state.minZ);
            this.axisMarkers.add(label);
        }
        // X-axis arrow
        const arrowLength = tickStep * 0.8;
        const arrowHeadLength = arrowLength * 0.22;
        const arrowHeadWidth = arrowHeadLength * 0.45;
        const xArrow = this.createAxisArrow(
            new THREE.Vector3(state.maxX + offset, state.minY - offset, state.minZ),
            new THREE.Vector3(1, 0, 0),
            arrowLength,
            xColor,
            arrowHeadLength,
            arrowHeadWidth
        );
        this.axisMarkers.add(xArrow);
        // X-axis label
        const xLabel = this.createLabel('X', xColor, axisLabelScale);
        xLabel.position.set(state.maxX + offset + arrowLength + labelScale, state.minY - offset, state.minZ);
        this.axisMarkers.add(xLabel);

        // Y-axis markers (along Y at min X, min Z)
        for (let y = Math.ceil(state.minY / tickStep) * tickStep; y <= state.maxY; y += tickStep) {
            const label = this.createLabel(y.toFixed(0), tickColor, labelScale);
            label.position.set(state.minX - offset, y, state.minZ);
            this.axisMarkers.add(label);
        }
        // Y-axis arrow
        const yArrow = this.createAxisArrow(
            new THREE.Vector3(state.minX - offset, state.maxY + offset, state.minZ),
            new THREE.Vector3(0, 1, 0),
            arrowLength,
            yColor,
            arrowHeadLength,
            arrowHeadWidth
        );
        this.axisMarkers.add(yArrow);
        // Y-axis label
        const yLabel = this.createLabel('Y', yColor, axisLabelScale);
        yLabel.position.set(state.minX - offset, state.maxY + offset + arrowLength + labelScale, state.minZ);
        this.axisMarkers.add(yLabel);

        // Z-axis markers (along Z at min X, min Y)
        for (let z = Math.ceil(state.minZ / tickStep) * tickStep; z <= state.maxZ; z += tickStep) {
            const label = this.createLabel(z.toFixed(0), tickColor, labelScale);
            label.position.set(state.minX - offset, state.minY, z);
            this.axisMarkers.add(label);
        }
        // Z-axis arrow
        const zArrow = this.createAxisArrow(
            new THREE.Vector3(state.minX - offset, state.minY, state.maxZ + offset),
            new THREE.Vector3(0, 0, 1),
            arrowLength,
            zColor,
            arrowHeadLength,
            arrowHeadWidth
        );
        this.axisMarkers.add(zArrow);
        // Z-axis label
        const zLabel = this.createLabel('Z', zColor, axisLabelScale);
        zLabel.position.set(state.minX - offset, state.minY, state.maxZ + offset + arrowLength + labelScale);
        this.axisMarkers.add(zLabel);

        this.scene.add(this.axisMarkers);
    }

    private getAdaptiveTickStep(maxDim: number): number {
        // Aim for ~10 ticks
        const rawStep = maxDim / 10;
        // Find the nearest power of 10
        const magnitude = Math.pow(10, Math.floor(Math.log10(rawStep)));
        const res = rawStep / magnitude;

        let step;
        if (res < 1.5) step = 1;
        else if (res < 3.5) step = 2;
        else if (res < 7.5) step = 5;
        else step = 10;

        return step * magnitude;
    }

    private createLabel(text: string, color: string, scale: number): THREE.Sprite {
        const canvas = document.createElement('canvas');
        const context = canvas.getContext('2d');
        if (!context) return new THREE.Sprite();

        // Higher resolution canvas for clearer, crisper text
        canvas.width = 512;
        canvas.height = 256;

        context.fillStyle = 'rgba(255, 255, 255, 0)';
        context.fillRect(0, 0, canvas.width, canvas.height);

        // Modern, clean font with better weight
        context.font = '600 96px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif';
        context.fillStyle = color;
        context.textAlign = 'center';
        context.textBaseline = 'middle';

        // Add subtle shadow for better readability
        context.shadowColor = 'rgba(0, 0, 0, 0.3)';
        context.shadowBlur = 4;
        context.shadowOffsetX = 2;
        context.shadowOffsetY = 2;

        context.fillText(text, canvas.width / 2, canvas.height / 2);

        const texture = new THREE.CanvasTexture(canvas);
        texture.minFilter = THREE.LinearFilter;
        texture.magFilter = THREE.LinearFilter;
        const material = new THREE.SpriteMaterial({
            map: texture,
            transparent: true,
            depthTest: false,  // Always visible on top
            depthWrite: false
        });
        const sprite = new THREE.Sprite(material);
        sprite.scale.set(scale, scale / 2, 1);
        return sprite;
    }

    private createAxisArrow(
        origin: THREE.Vector3,
        direction: THREE.Vector3,
        length: number,
        color: string,
        headLength: number,
        headWidth: number
    ): THREE.Group {
        const group = new THREE.Group();

        // Create shaft as a cylinder for better thickness
        const shaftLength = length - headLength;
        const shaftRadius = headWidth * 0.15; // Thicker shaft
        const shaftGeometry = new THREE.CylinderGeometry(shaftRadius, shaftRadius, shaftLength, 16);

        // Fancy material with metallic look and emissive glow
        const colorObj = new THREE.Color(color);
        const shaftMaterial = new THREE.MeshStandardMaterial({
            color: color,
            emissive: colorObj,
            emissiveIntensity: 0.3,
            metalness: 0.6,
            roughness: 0.3
        });
        const shaft = new THREE.Mesh(shaftGeometry, shaftMaterial);

        // Create arrowhead cone with more segments for smoother look
        const coneGeometry = new THREE.ConeGeometry(headWidth, headLength, 16);
        const coneMaterial = new THREE.MeshStandardMaterial({
            color: color,
            emissive: colorObj,
            emissiveIntensity: 0.4,
            metalness: 0.7,
            roughness: 0.2
        });
        const cone = new THREE.Mesh(coneGeometry, coneMaterial);

        // Position shaft and cone
        // Cylinder's center is at origin, so shift it
        shaft.position.copy(direction).multiplyScalar(shaftLength / 2);
        cone.position.copy(direction).multiplyScalar(length - headLength / 2);

        // Rotate to align with direction
        const axis = new THREE.Vector3(0, 1, 0);
        const quaternion = new THREE.Quaternion().setFromUnitVectors(axis, direction);
        shaft.quaternion.copy(quaternion);
        cone.quaternion.copy(quaternion);

        group.add(shaft);
        group.add(cone);
        group.position.copy(origin);

        return group;
    }

    /**
     * Setup lighting for the scene
     */
    setupLighting(boxSize: [number, number, number]): void {
        if (this.lights) {
            this.scene.remove(this.lights);
        }

        this.lights = new THREE.Group();
        this.lights.name = 'lights';

        const center = new THREE.Vector3(boxSize[0] / 2, boxSize[1] / 2, boxSize[2] / 2);
        const maxDim = Math.max(...boxSize);

        // Ambient light for base illumination
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.5);
        this.lights.add(ambientLight);

        // Main directional light (key light)
        const mainLight = new THREE.DirectionalLight(0xffffff, 0.8);
        mainLight.name = 'mainLight';
        mainLight.position.set(
            center.x + maxDim,
            center.y + maxDim * 1.5,
            center.z + maxDim
        );
        mainLight.castShadow = true;
        mainLight.shadow.mapSize.width = 2048;
        mainLight.shadow.mapSize.height = 2048;
        mainLight.shadow.camera.near = 0.5;
        mainLight.shadow.camera.far = maxDim * 4;
        this.lights.add(mainLight);

        // Fill light (softer, from opposite side)
        const fillLight = new THREE.DirectionalLight(0xaaccff, 0.3);
        fillLight.position.set(
            center.x - maxDim * 0.5,
            center.y + maxDim * 0.5,
            center.z - maxDim * 0.5
        );
        this.lights.add(fillLight);

        // Rim light (back lighting for depth)
        const rimLight = new THREE.DirectionalLight(0xffeedd, 0.2);
        rimLight.position.set(
            center.x,
            center.y - maxDim,
            center.z + maxDim * 0.5
        );
        this.lights.add(rimLight);

        // Hemisphere light for natural sky/ground coloring
        const hemiLight = new THREE.HemisphereLight(0xffffff, 0xbbbbff, 0.15);
        this.lights.add(hemiLight);

        this.scene.add(this.lights);
    }

    /**
     * Toggle shadows
     */
    setShadows(enabled: boolean): void {
        if (!this.lights) return;
        const mainLight = this.lights.getObjectByName('mainLight') as THREE.DirectionalLight;
        if (mainLight) {
            mainLight.castShadow = enabled;
        }
    }

    /**
     * Setup floor grid (optional)
     */
    setupGrid(boxSize: [number, number, number], show: boolean = false): void {
        if (this.grid) {
            this.scene.remove(this.grid);
            this.grid = null;
        }

        if (show) {
            const maxDim = Math.max(boxSize[0], boxSize[1]);
            const divisions = 10;
            this.grid = new THREE.GridHelper(maxDim * 1.2, divisions, 0xcccccc, 0xdddddd);
            this.grid.position.set(boxSize[0] / 2, 0, boxSize[1] / 2);
            this.scene.add(this.grid);
        }
    }

    /**
     * Clear all scene elements managed by this class
     */
    clear(): void {
        if (this.boundingBox) {
            this.scene.remove(this.boundingBox);
            this.boundingBox = null;
        }
        if (this.lights) {
            this.scene.remove(this.lights);
            this.lights = null;
        }
        if (this.grid) {
            this.scene.remove(this.grid);
            this.grid = null;
        }
        if (this.axisMarkers) {
            this.scene.remove(this.axisMarkers);
            this.axisMarkers = null;
        }
        this.fullBoxSize = null;
        this.currentClippingState = null;
        this.initClippingPlanes();
    }
}
