/** Three.js 3D twisted NACA turbine blade mesh + thermal field colorizer. */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const STOPS = [
  [0.05, 0.03, 0.53],
  [0.49, 0.01, 0.66],
  [0.80, 0.28, 0.47],
  [0.97, 0.58, 0.25],
  [0.94, 0.98, 0.13],
];

export function normalizeTemperature(value, min, max) {
  return max > min ? Math.max(0, Math.min(1, (value - min) / (max - min))) : 0.5;
}

export function plasmaColor(tNorm) {
  const c = Math.max(0, Math.min(1, tNorm)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(c));
  const f = c - i;
  return [
    STOPS[i][0] + (STOPS[i + 1][0] - STOPS[i][0]) * f,
    STOPS[i][1] + (STOPS[i + 1][1] - STOPS[i][1]) * f,
    STOPS[i][2] + (STOPS[i + 1][2] - STOPS[i][2]) * f,
  ];
}

export function buildTurbineBladeGeometry(spanSegs = 24, profilePts = 36) {
  const verts = [];
  const indices = [];
  for (let s = 0; s < spanSegs; s += 1) {
    const sNorm = (s / (spanSegs - 1)) * 2 - 1;
    const taper = 1 - 0.38 * ((sNorm + 1) * 0.5);
    const twist = 0.55 * ((sNorm + 1) * 0.5);
    const cosT = Math.cos(twist);
    const sinT = Math.sin(twist);
    for (let p = 0; p < profilePts; p += 1) {
      const theta = (p / profilePts) * Math.PI * 2;
      const xc = 0.5 * (1 - Math.cos(theta));
      const thick = 0.16 * (0.2969 * Math.sqrt(xc) - 0.126 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1015 * xc ** 4);
      const camber = 0.06 * Math.sin(Math.PI * xc);
      const sign = theta <= Math.PI ? 1 : -1;
      const lx = xc - 0.5;
      const ly = camber + sign * thick;
      verts.push(taper * (lx * cosT - ly * sinT), taper * (lx * sinT + ly * cosT), sNorm * 1.15);
    }
  }
  for (let s = 0; s < spanSegs - 1; s += 1) {
    for (let p = 0; p < profilePts; p += 1) {
      const pn = (p + 1) % profilePts;
      const a = s * profilePts + p;
      const b = s * profilePts + pn;
      const c = (s + 1) * profilePts + p;
      const d = (s + 1) * profilePts + pn;
      indices.push(a, b, d, a, d, c);
    }
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
  geom.setAttribute("color", new THREE.Float32BufferAttribute(new Float32Array(verts.length), 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

export class TurbineBladeScene {
  constructor(mountEl) {
    this.mountEl = mountEl;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x070c16);
    this.scene.fog = new THREE.Fog(0x070c16, 7, 16);
    this.camera = new THREE.PerspectiveCamera(38, 1, 0.1, 60);
    this.camera.position.set(2.35, 1.65, 1.9);
    this.camera.lookAt(0, 0, 0);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.12;
    mountEl.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.target.set(0, 0, 0);
    this.controls.minDistance = 2.2;
    this.controls.maxDistance = 9;

    const hemi = new THREE.HemisphereLight(0xc9ddff, 0x202a38, 1.45);
    const key = new THREE.DirectionalLight(0xfff2dc, 3.2);
    key.position.set(3.5, 4.5, 2.5);
    const fill = new THREE.DirectionalLight(0x87bfff, 1.35);
    fill.position.set(-4, 1.5, 2);
    const rim = new THREE.DirectionalLight(0x8e83ff, 2.0);
    rim.position.set(0.5, 3.5, -4);
    this.scene.add(hemi, key, fill, rim);

    this.grid = new THREE.GridHelper(4.6, 20, 0x52708d, 0x26384e);
    this.grid.position.y = -0.62;
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.42;
    this.scene.add(this.grid);

    this.geometry = buildTurbineBladeGeometry();
    this.material = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.42,
      metalness: 0.12,
      side: THREE.DoubleSide,
      emissive: 0x111827,
      emissiveIntensity: 0.12,
    });
    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.bladeGroup = new THREE.Group();
    this.bladeGroup.add(this.mesh);

    // Keep the engineering surface mesh visible as a quiet overlay when requested.
    this.wireGeometry = new THREE.WireframeGeometry(this.geometry);
    this.wireMaterial = new THREE.LineBasicMaterial({
      color: 0x102b40,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
    });
    this.wireframe = new THREE.LineSegments(this.wireGeometry, this.wireMaterial);
    this.wireframe.visible = false;
    this.bladeGroup.add(this.wireframe);

    this.probeMarker = new THREE.Mesh(
      new THREE.SphereGeometry(0.022, 18, 12),
      new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: true, toneMapped: false }),
    );
    this.probeMarker.visible = false;
    this.bladeGroup.add(this.probeMarker);
    this.onProbe = null;
    this.raycaster = new THREE.Raycaster();
    this.pointerNdc = new THREE.Vector2();
    this._onCanvasClick = (event) => {
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.pointerNdc.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
      this.raycaster.setFromCamera(this.pointerNdc, this.camera);
      const hit = this.raycaster.intersectObject(this.mesh, false)[0];
      if (!hit) return;
      const localPoint = this.mesh.worldToLocal(hit.point.clone());
      const normal = hit.face?.normal?.clone().normalize() || new THREE.Vector3(0, 1, 0);
      this.probeMarker.position.copy(localPoint).addScaledVector(normal, 0.018);
      this.probeMarker.visible = true;
      const point = {
        x: normalizeTemperature(localPoint.x, -1, 1),
        y: normalizeTemperature(localPoint.y, -1, 1),
        z: normalizeTemperature(localPoint.z, -1.15, 1.15),
      };
      this.onProbe?.(point);
    };
    this.renderer.domElement.addEventListener("click", this._onCanvasClick);

    const bounds = new THREE.Box3().setFromObject(this.mesh);
    const center = bounds.getCenter(new THREE.Vector3());
    this.bladeGroup.scale.setScalar(1.22);
    this.bladeGroup.position.copy(center).multiplyScalar(-1.22);
    this.scene.add(this.bladeGroup);

    this._onResize = () => this.resize();
    window.addEventListener("resize", this._onResize);
    this._resizeObserver = typeof ResizeObserver !== "undefined" ? new ResizeObserver(this._onResize) : null;
    this._resizeObserver?.observe(mountEl);
    this.resize();
    this._loop();
  }

  resize() {
    const w = this.mountEl.clientWidth || 640;
    const h = this.mountEl.clientHeight || 480;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  getModelCoordinates() {
    const pos = this.geometry.getAttribute("position");
    const points = [];
    for (let i = 0; i < pos.count; i += 1) {
      points.push([(pos.getX(i) + 1) * 0.5, (pos.getY(i) + 1) * 0.5, (pos.getZ(i) + 1.15) / 2.3]);
    }
    return points;
  }

  updateThermalField(temperatures, scaleMinK = 300, scaleMaxK = 800) {
    const pos = this.geometry.getAttribute("position");
    const col = this.geometry.getAttribute("color");
    if (!Array.isArray(temperatures) || temperatures.length !== pos.count || temperatures.some((v) => !Number.isFinite(v))) {
      throw new Error("Prediction count or values do not match blade vertices.");
    }
    for (let i = 0; i < pos.count; i += 1) {
      const [r, g, b] = plasmaColor(normalizeTemperature(temperatures[i], scaleMinK, scaleMaxK));
      col.setXYZ(i, r, g, b);
    }
    col.needsUpdate = true;
  }

  setHeatmapEnabled(enabled) {
    this.material.vertexColors = Boolean(enabled);
    this.material.needsUpdate = true;
  }

  setWireframeEnabled(enabled) {
    this.wireframe.visible = Boolean(enabled);
  }

  setProbeHandler(handler) {
    this.onProbe = handler;
  }

  clearProbe() {
    this.probeMarker.visible = false;
  }

  _loop() {
    this._raf = requestAnimationFrame(() => this._loop());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    cancelAnimationFrame(this._raf);
    window.removeEventListener("resize", this._onResize);
    this._resizeObserver?.disconnect();
    this.renderer.domElement.removeEventListener("click", this._onCanvasClick);
    this.controls.dispose();
    this.geometry.dispose();
    this.wireGeometry.dispose();
    this.wireMaterial.dispose();
    this.probeMarker.geometry.dispose();
    this.probeMarker.material.dispose();
    this.material.dispose();
    this.renderer.dispose();
  }
}
