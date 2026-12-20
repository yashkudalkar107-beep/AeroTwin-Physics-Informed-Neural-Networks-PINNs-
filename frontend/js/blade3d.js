/** Three.js 3D twisted NACA turbine blade mesh + live PINN thermal field colorizer. */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const STOPS = [
  [0.05, 0.03, 0.53],
  [0.49, 0.01, 0.66],
  [0.80, 0.28, 0.47],
  [0.97, 0.58, 0.25],
  [0.94, 0.98, 0.13],
];

function plasmaColor(tNorm) {
  const c = Math.max(0, Math.min(1, tNorm)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(c));
  const f = c - i;
  return [
    STOPS[i][0] + (STOPS[i + 1][0] - STOPS[i][0]) * f,
    STOPS[i][1] + (STOPS[i + 1][1] - STOPS[i][1]) * f,
    STOPS[i][2] + (STOPS[i + 1][2] - STOPS[i][2]) * f,
  ];
}

function clamp01(value) {
  return Math.max(0, Math.min(1, value));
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
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.1, 50);
    this.camera.position.set(2.2, 1.4, 2.5);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    mountEl.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;

    const light = new THREE.DirectionalLight(0xffffff, 1.2);
    light.position.set(3, 5, 4);
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.7), light, new THREE.GridHelper(4, 14, 0x233252, 0x131d33));

    this.geometry = buildTurbineBladeGeometry();
    this.normalizedCoords = this._extractNormalizedCoords();
    this.material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.35, side: THREE.DoubleSide });
    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.scene.add(this.mesh);

    this._activeController = null;
    this._requestSeq = 0;

    this._onResize = () => this.resize();
    window.addEventListener("resize", this._onResize);
    this.resize();
    this._loop();
  }

  _extractNormalizedCoords() {
    const pos = this.geometry.getAttribute("position");
    const coords = new Array(pos.count);
    for (let i = 0; i < pos.count; i += 1) {
      coords[i] = [
        clamp01((pos.getX(i) + 1) * 0.5),
        clamp01((pos.getY(i) + 1) * 0.5),
        clamp01((pos.getZ(i) + 1.15) / 2.3),
      ];
    }
    return coords;
  }

  resize() {
    const w = this.mountEl.clientWidth || 640;
    const h = this.mountEl.clientHeight || 480;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  async updateThermalField(timeSec, { model = "pytorch_pinn", apiBase = "" } = {}) {
    if (this._activeController) {
      this._activeController.abort();
    }
    const controller = new AbortController();
    this._activeController = controller;
    const seq = ++this._requestSeq;

    const response = await fetch(`${apiBase}/api/predict-field`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        coords: this.normalizedCoords,
        time: timeSec,
        model,
      }),
      signal: controller.signal,
    });

    if (!response.ok) {
      const detail = await response.text();
      throw new Error(`PINN inference failed (${response.status}): ${detail}`);
    }

    const payload = await response.json();
    if (seq !== this._requestSeq) {
      return null;
    }

    const col = this.geometry.getAttribute("color");
    const temps = payload.temperatures;
    for (let i = 0; i < col.count; i += 1) {
      const [r, g, b] = plasmaColor((temps[i] - 300) / 500);
      col.setXYZ(i, r, g, b);
    }
    col.needsUpdate = true;
    return payload;
  }

  _loop() {
    this._raf = requestAnimationFrame(() => this._loop());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    if (this._activeController) {
      this._activeController.abort();
      this._activeController = null;
    }
    cancelAnimationFrame(this._raf);
    window.removeEventListener("resize", this._onResize);
    this.controls.dispose();
    this.geometry.dispose();
    this.material.dispose();
    this.renderer.dispose();
  }
}
