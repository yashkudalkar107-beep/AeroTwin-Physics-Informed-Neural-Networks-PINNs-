/** Three.js 3D Turbine Blade Geometries + Live PINN Thermal Field Colorizer. */
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const STOPS = [
  [0.05, 0.03, 0.53],
  [0.49, 0.01, 0.66],
  [0.80, 0.28, 0.47],
  [0.97, 0.58, 0.25],
  [0.94, 0.98, 0.13],
];

export const BLADE_CATALOG = [
  {
    id: "hp_turbine",
    name: "HP Single-Crystal Blade (Fir-Tree Root)",
    subtitle: "High-pressure stage blade with dovetail root platform & tip shroud",
  },
  {
    id: "turbofan_wide",
    name: "Swept Wide-Chord Fan Blade",
    subtitle: "High-bypass turbofan blade with S-sweep & aggressive twist",
  },
  {
    id: "rotor_stage",
    name: "18-Blade Turbine Rotor Stage",
    subtitle: "Full axial rotor disc assembly with 18 twisted radial blades",
  },
  {
    id: "wind_slender",
    name: "Slender Tapered Axial / Wind Blade",
    subtitle: "High-aspect-ratio blade with cylindrical root & steep taper",
  },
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

function mergeParts(parts) {
  const positions = [];
  const indices = [];
  let offset = 0;

  for (const part of parts) {
    for (let i = 0; i < part.positions.length; i += 1) {
      positions.push(part.positions[i]);
    }
    for (let i = 0; i < part.indices.length; i += 1) {
      indices.push(part.indices[i] + offset);
    }
    offset += part.positions.length / 3;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute("color", new THREE.Float32BufferAttribute(new Float32Array(positions.length), 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  geom.computeBoundingBox();
  return geom;
}

function createBoxPart(cx, cy, cz, sx, sy, sz) {
  const box = new THREE.BoxGeometry(sx, sy, sz, 4, 2, 4);
  box.translate(cx, cy, cz);
  const pos = box.getAttribute("position");
  const idx = box.getIndex();
  const result = {
    positions: Array.from(pos.array),
    indices: Array.from(idx.array),
  };
  box.dispose();
  return result;
}

function createCylinderPart(radiusTop, radiusBottom, height, radialSegs, heightSegs, rotX = 0, cz = 0) {
  const cyl = new THREE.CylinderGeometry(radiusTop, radiusBottom, height, radialSegs, heightSegs);
  if (rotX !== 0) {
    cyl.rotateX(rotX);
  }
  if (cz !== 0) {
    cyl.translate(0, 0, cz);
  }
  const pos = cyl.getAttribute("position");
  const idx = cyl.getIndex();
  const result = {
    positions: Array.from(pos.array),
    indices: Array.from(idx.array),
  };
  cyl.dispose();
  return result;
}

function createAirfoilSpanPart({
  spanSegs = 26,
  profilePts = 36,
  zStart = -1.0,
  zEnd = 1.1,
  chordStart = 1.0,
  chordEnd = 0.62,
  twistStart = 0.0,
  twistEnd = 0.55,
  sweepFn = () => 0.0,
  leanFn = () => 0.0,
  thicknessRatio = 0.16,
  camberRatio = 0.06,
  capEnds = true,
} = {}) {
  const positions = [];
  const indices = [];

  for (let s = 0; s < spanSegs; s += 1) {
    const u = s / (spanSegs - 1);
    const z = zStart + (zEnd - zStart) * u;
    const chord = chordStart + (chordEnd - chordStart) * u;
    const twist = twistStart + (twistEnd - twistStart) * u;
    const sweepX = sweepFn(u);
    const leanY = leanFn(u);
    const cosT = Math.cos(twist);
    const sinT = Math.sin(twist);

    for (let p = 0; p < profilePts; p += 1) {
      const theta = (p / profilePts) * Math.PI * 2;
      const xc = clamp01(0.5 * (1 - Math.cos(theta)));
      const thick =
        thicknessRatio *
        (0.2969 * Math.sqrt(xc) - 0.126 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1015 * xc ** 4);
      const camber = camberRatio * Math.sin(Math.PI * xc);
      const sign = theta <= Math.PI ? 1 : -1;
      const lx = (xc - 0.5) * chord;
      const ly = (camber + sign * thick) * chord;
      positions.push(lx * cosT - ly * sinT + sweepX, lx * sinT + ly * cosT + leanY, z);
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

  if (capEnds) {
    // Cap root & tip rings with center vertices for clean watertight shading
    const rootCenterIdx = positions.length / 3;
    let rx = 0;
    let ry = 0;
    let rz = 0;
    for (let p = 0; p < profilePts; p += 1) {
      rx += positions[p * 3];
      ry += positions[p * 3 + 1];
      rz += positions[p * 3 + 2];
    }
    positions.push(rx / profilePts, ry / profilePts, rz / profilePts);
    for (let p = 0; p < profilePts; p += 1) {
      const pn = (p + 1) % profilePts;
      indices.push(rootCenterIdx, pn, p);
    }

    const tipOffset = (spanSegs - 1) * profilePts;
    const tipCenterIdx = positions.length / 3;
    let tx = 0;
    let ty = 0;
    let tz = 0;
    for (let p = 0; p < profilePts; p += 1) {
      tx += positions[(tipOffset + p) * 3];
      ty += positions[(tipOffset + p) * 3 + 1];
      tz += positions[(tipOffset + p) * 3 + 2];
    }
    positions.push(tx / profilePts, ty / profilePts, tz / profilePts);
    for (let p = 0; p < profilePts; p += 1) {
      const pn = (p + 1) % profilePts;
      indices.push(tipCenterIdx, tipOffset + p, tipOffset + pn);
    }
  }

  return { positions, indices };
}

function transformPart(part, fn) {
  const out = [...part.positions];
  for (let i = 0; i < out.length; i += 3) {
    const [nx, ny, nz] = fn(out[i], out[i + 1], out[i + 2]);
    out[i] = nx;
    out[i + 1] = ny;
    out[i + 2] = nz;
  }
  return { positions: out, indices: part.indices };
}

export function buildTurbineBladeGeometry(bladeType = "hp_turbine") {
  if (bladeType === "turbofan_wide") {
    const airfoil = createAirfoilSpanPart({
      spanSegs: 30,
      profilePts: 40,
      zStart: -0.95,
      zEnd: 1.25,
      chordStart: 1.15,
      chordEnd: 1.45,
      twistStart: -0.15,
      twistEnd: 0.92,
      sweepFn: (u) => 0.34 * Math.sin(Math.PI * (u - 0.15)) - 0.12 * u,
      leanFn: (u) => 0.14 * (u ** 2),
      thicknessRatio: 0.11,
      camberRatio: 0.085,
    });
    const neck = createBoxPart(0.0, 0.0, -1.08, 0.55, 0.16, 0.26);
    return mergeParts([airfoil, neck]);
  }

  if (bladeType === "rotor_stage") {
    const parts = [];
    // Central rotor drum hub aligned along Z axis
    parts.push(createCylinderPart(0.52, 0.52, 0.56, 36, 4, Math.PI / 2, 0.0));
    parts.push(createCylinderPart(0.24, 0.52, 0.26, 36, 2, Math.PI / 2, 0.41));

    const numBlades = 18;
    const baseBlade = createAirfoilSpanPart({
      spanSegs: 12,
      profilePts: 18,
      zStart: 0.48,
      zEnd: 1.38,
      chordStart: 0.34,
      chordEnd: 0.26,
      twistStart: 0.35,
      twistEnd: 0.85,
      sweepFn: (u) => 0.05 * Math.sin(Math.PI * u),
      thicknessRatio: 0.12,
      camberRatio: 0.06,
    });

    for (let k = 0; k < numBlades; k += 1) {
      const angle = (k / numBlades) * Math.PI * 2;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);
      // Map blade span Z into radial XY plane so blades radiate outward around the Z-axis hub
      const rotated = transformPart(baseBlade, (bx, by, bz) => {
        const radial = bz;
        const tangential = bx;
        const axial = by;
        return [
          radial * cosA - tangential * sinA,
          radial * sinA + tangential * cosA,
          axial,
        ];
      });
      parts.push(rotated);
    }
    return mergeParts(parts);
  }

  if (bladeType === "wind_slender") {
    const airfoil = createAirfoilSpanPart({
      spanSegs: 34,
      profilePts: 36,
      zStart: -1.35,
      zEnd: 1.55,
      chordStart: 0.82,
      chordEnd: 0.20,
      twistStart: 0.65,
      twistEnd: 0.05,
      sweepFn: (u) => -0.18 * (u ** 1.6),
      leanFn: (u) => 0.08 * u,
      thicknessRatio: 0.19,
      camberRatio: 0.055,
    });
    const rootCyl = createCylinderPart(0.14, 0.16, 0.35, 24, 2, Math.PI / 2, -1.5);
    return mergeParts([airfoil, rootCyl]);
  }

  // Default: "hp_turbine" — HP Single-Crystal Turbine Blade with fir-tree root & shroud
  const airfoil = createAirfoilSpanPart({
    spanSegs: 28,
    profilePts: 38,
    zStart: -0.78,
    zEnd: 1.12,
    chordStart: 1.05,
    chordEnd: 0.68,
    twistStart: 0.05,
    twistEnd: 0.58,
    sweepFn: (u) => 0.06 * Math.sin(Math.PI * u),
    thicknessRatio: 0.17,
    camberRatio: 0.075,
  });
  const platform = createBoxPart(0.0, 0.03, -0.84, 1.24, 0.36, 0.12);
  const firTreeUpper = createBoxPart(0.0, 0.02, -0.99, 0.72, 0.24, 0.18);
  const firTreeLower = createBoxPart(0.0, 0.02, -1.16, 0.54, 0.20, 0.16);
  const tipShroud = createBoxPart(-0.02, 0.04, 1.15, 0.78, 0.22, 0.06);
  return mergeParts([airfoil, platform, firTreeUpper, firTreeLower, tipShroud]);
}

export class TurbineBladeScene {
  constructor(mountEl, initialBladeType = "hp_turbine", { onHover = null } = {}) {
    this.mountEl = mountEl;
    this.bladeType = initialBladeType;
    this._onHover = onHover;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.1, 50);
    this.camera.position.set(2.3, 1.5, 2.7);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    mountEl.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.25);
    keyLight.position.set(3, 5, 4);
    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.45);
    rimLight.position.set(-4, -2, -3);
    this.scene.add(
      new THREE.AmbientLight(0xffffff, 0.72),
      keyLight,
      rimLight,
      new THREE.GridHelper(4.4, 14, 0x233252, 0x131d33)
    );

    this.geometry = buildTurbineBladeGeometry(this.bladeType);
    this.bounds = this.geometry.boundingBox;
    this.normalizedCoords = this._extractNormalizedCoords();
    this.material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.35, side: THREE.DoubleSide });
    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.scene.add(this.mesh);

    this.sensorGroup = new THREE.Group();
    this.sensorGroup.visible = false;
    this.scene.add(this.sensorGroup);

    this._hoverMarker = new THREE.Mesh(
      new THREE.SphereGeometry(0.032, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0xffffff })
    );
    this._hoverMarker.visible = false;
    this.scene.add(this._hoverMarker);

    this._raycaster = new THREE.Raycaster();
    this._pointerNdc = new THREE.Vector2();
    this._lastPointerClient = null;
    this._lastTemperatures = null;
    this._vA = new THREE.Vector3();
    this._vB = new THREE.Vector3();
    this._vC = new THREE.Vector3();
    this._bary = new THREE.Vector3();

    this._activeController = null;
    this._requestSeq = 0;
    this._frameCache = new Map();
    this._maxCacheEntries = 256;

    this._onPointerMove = (e) => {
      this._lastPointerClient = { clientX: e.clientX, clientY: e.clientY };
      this._updateHoverFromClient(e.clientX, e.clientY);
    };
    this._onPointerLeave = () => {
      this._lastPointerClient = null;
      this._clearHover();
    };
    this.renderer.domElement.addEventListener("pointermove", this._onPointerMove);
    this.renderer.domElement.addEventListener("pointerleave", this._onPointerLeave);

    this._onResize = () => this.resize();
    window.addEventListener("resize", this._onResize);
    this.resize();
    this._loop();
  }

  _extractNormalizedCoords() {
    this.geometry.computeBoundingBox();
    this.bounds = this.geometry.boundingBox;
    const { min, max } = this.bounds;
    const spanX = Math.max(max.x - min.x, 1e-6);
    const spanY = Math.max(max.y - min.y, 1e-6);
    const spanZ = Math.max(max.z - min.z, 1e-6);

    const pos = this.geometry.getAttribute("position");
    const coords = new Array(pos.count);
    for (let i = 0; i < pos.count; i += 1) {
      coords[i] = [
        clamp01((pos.getX(i) - min.x) / spanX),
        clamp01((pos.getY(i) - min.y) / spanY),
        clamp01((pos.getZ(i) - min.z) / spanZ),
      ];
    }
    return coords;
  }

  setBladeType(bladeType) {
    if (bladeType === this.bladeType) {
      return;
    }
    if (this._activeController) {
      this._activeController.abort();
      this._activeController = null;
    }
    this.bladeType = bladeType;
    const nextGeometry = buildTurbineBladeGeometry(bladeType);
    const oldGeometry = this.geometry;
    this.geometry = nextGeometry;
    this.mesh.geometry = nextGeometry;
    oldGeometry.dispose();
    this.normalizedCoords = this._extractNormalizedCoords();
  }

  setSensorMarkers(sensorLocations, visible) {
    while (this.sensorGroup.children.length > 0) {
      const child = this.sensorGroup.children[0];
      child.geometry.dispose();
      child.material.dispose();
      this.sensorGroup.remove(child);
    }
    if (Array.isArray(sensorLocations) && sensorLocations.length > 0) {
      const { min, max } = this.bounds;
      const spanX = max.x - min.x;
      const spanY = max.y - min.y;
      const spanZ = max.z - min.z;
      const positions = [];
      for (const [nx, ny, nz] of sensorLocations) {
        positions.push(min.x + nx * spanX, min.y + ny * spanY, min.z + nz * spanZ);
      }
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
      const mat = new THREE.PointsMaterial({ color: 0x38bdf8, size: 0.055 });
      this.sensorGroup.add(new THREE.Points(geom, mat));
    }
    this.sensorGroup.visible = Boolean(visible);
  }

  resize() {
    const w = this.mountEl.clientWidth || 640;
    const h = this.mountEl.clientHeight || 480;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  setOnHover(callback) {
    this._onHover = callback;
  }

  _clearHover() {
    this._hoverMarker.visible = false;
    if (this._onHover) {
      this._onHover(null);
    }
  }

  _updateHoverFromClient(clientX, clientY) {
    if (!this._lastTemperatures) {
      this._clearHover();
      return;
    }
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      this._clearHover();
      return;
    }
    const localX = clientX - rect.left;
    const localY = clientY - rect.top;
    this._pointerNdc.set((localX / rect.width) * 2 - 1, -(localY / rect.height) * 2 + 1);
    this._raycaster.setFromCamera(this._pointerNdc, this.camera);

    const hits = this._raycaster.intersectObject(this.mesh, false);
    if (hits.length === 0 || !hits[0].face) {
      this._clearHover();
      return;
    }

    const hit = hits[0];
    const { a, b, c } = hit.face;
    const pos = this.geometry.getAttribute("position");
    this._vA.fromBufferAttribute(pos, a);
    this._vB.fromBufferAttribute(pos, b);
    this._vC.fromBufferAttribute(pos, c);
    THREE.Triangle.getBarycoord(hit.point, this._vA, this._vB, this._vC, this._bary);

    const temps = this._lastTemperatures;
    const tempK =
      this._bary.x * temps[a] +
      this._bary.y * temps[b] +
      this._bary.z * temps[c];

    const cA = this.normalizedCoords[a];
    const cB = this.normalizedCoords[b];
    const cC = this.normalizedCoords[c];
    const nx = clamp01(this._bary.x * cA[0] + this._bary.y * cB[0] + this._bary.z * cC[0]);
    const ny = clamp01(this._bary.x * cA[1] + this._bary.y * cB[1] + this._bary.z * cC[1]);
    const nz = clamp01(this._bary.x * cA[2] + this._bary.y * cB[2] + this._bary.z * cC[2]);

    this._hoverMarker.position.copy(hit.point);
    this._hoverMarker.visible = true;

    if (this._onHover && Number.isFinite(tempK)) {
      this._onHover({
        tempK,
        tempC: tempK - 273.15,
        coords: [nx, ny, nz],
        screenX: localX,
        screenY: localY,
        viewportW: rect.width,
        viewportH: rect.height,
      });
    }
  }

  _applyThermalColors(temperatures) {
    this._lastTemperatures = temperatures;
    const col = this.geometry.getAttribute("color");
    for (let i = 0; i < col.count; i += 1) {
      const [r, g, b] = plasmaColor((temperatures[i] - 300) / 500);
      col.setXYZ(i, r, g, b);
    }
    col.needsUpdate = true;
    if (this._lastPointerClient) {
      this._updateHoverFromClient(this._lastPointerClient.clientX, this._lastPointerClient.clientY);
    }
  }

  async updateThermalField(timeSec, { model = "pytorch_pinn", apiBase = "", windowSec = 10.0 } = {}) {
    const timeNorm = clamp01(timeSec / windowSec);
    const cacheKey = `${this.bladeType}:${model}:${timeNorm.toFixed(4)}`;
    const cached = this._frameCache.get(cacheKey);
    if (cached) {
      if (this._activeController) {
        this._activeController.abort();
        this._activeController = null;
      }
      this._requestSeq += 1;
      this._applyThermalColors(cached.temperatures);
      return { ...cached, client_cached: true };
    }

    if (this._activeController) {
      this._activeController.abort();
    }
    const controller = new AbortController();
    this._activeController = controller;
    const seq = ++this._requestSeq;
    const requestedBlade = this.bladeType;

    const response = await fetch(`${apiBase}/api/predict-field`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        coords: this.normalizedCoords,
        time: timeNorm,
        time_sec: timeSec,
        model,
      }),
      signal: controller.signal,
    });

    if (!response.ok) {
      const detail = await response.text();
      throw new Error(`PINN inference failed (${response.status}): ${detail}`);
    }

    const payload = await response.json();
    if (this._frameCache.size >= this._maxCacheEntries) {
      const oldestKey = this._frameCache.keys().next().value;
      this._frameCache.delete(oldestKey);
    }
    this._frameCache.set(cacheKey, payload);

    if (seq !== this._requestSeq || requestedBlade !== this.bladeType) {
      return null;
    }

    this._applyThermalColors(payload.temperatures);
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
    this._frameCache.clear();
    this.setSensorMarkers([], false);
    this.renderer.domElement.removeEventListener("pointermove", this._onPointerMove);
    this.renderer.domElement.removeEventListener("pointerleave", this._onPointerLeave);
    this._hoverMarker.geometry.dispose();
    this._hoverMarker.material.dispose();
    cancelAnimationFrame(this._raf);
    window.removeEventListener("resize", this._onResize);
    this.controls.dispose();
    this.geometry.dispose();
    this.material.dispose();
    this.renderer.dispose();
  }
}
