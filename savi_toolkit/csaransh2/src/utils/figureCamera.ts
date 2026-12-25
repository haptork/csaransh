import * as THREE from 'three';

/** Work on a clone: figure layout and framing must never change the interactive camera. */
export function figureCamera(source: THREE.PerspectiveCamera | THREE.OrthographicCamera, aspect: number, bounds?: THREE.Box3): THREE.PerspectiveCamera | THREE.OrthographicCamera {
    const camera = source.clone();
    if (camera instanceof THREE.PerspectiveCamera) {
        camera.aspect = aspect;
        if (!bounds && source instanceof THREE.PerspectiveCamera) camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(source.fov) / 2) * Math.max(1, source.aspect / aspect)));
    } else {
        const half = Math.max((camera.top - camera.bottom) / 2, (camera.right - camera.left) / 2 / aspect);
        camera.left = -half * aspect; camera.right = half * aspect; camera.top = half; camera.bottom = -half;
    }
    if (bounds && !bounds.isEmpty()) {
        const center = bounds.getCenter(new THREE.Vector3()), inverse = camera.quaternion.clone().invert();
        const local = new THREE.Box3();
        for (const x of [bounds.min.x, bounds.max.x]) for (const y of [bounds.min.y, bounds.max.y]) for (const z of [bounds.min.z, bounds.max.z]) local.expandByPoint(new THREE.Vector3(x, y, z).sub(center).applyQuaternion(inverse));
        const size = bounds.getSize(new THREE.Vector3()).length();
        let distance = Math.max(source.position.distanceTo(center), size * 2, 1);
        if (camera instanceof THREE.PerspectiveCamera) {
            const tan = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) / camera.zoom;
            distance = Math.max(Math.max(Math.abs(local.min.x), Math.abs(local.max.x)) * 1.18 / (tan * aspect), Math.max(Math.abs(local.min.y), Math.abs(local.max.y)) * 1.18 / tan) + local.max.z;
            distance = Math.max(distance, size * .1, 1);
        } else {
            camera.zoom = Math.min((camera.right - camera.left) / Math.max(1e-6, (local.max.x - local.min.x) * 1.18), (camera.top - camera.bottom) / Math.max(1e-6, (local.max.y - local.min.y) * 1.18));
        }
        camera.position.copy(center).add(new THREE.Vector3(0, 0, distance).applyQuaternion(camera.quaternion));
        camera.near = Math.min(camera.near, Math.max(.001, distance - local.max.z) * .5);
        camera.far = Math.max(camera.far, distance + size * 2);
    }
    camera.updateProjectionMatrix(); camera.updateMatrixWorld(true);
    return camera;
}
