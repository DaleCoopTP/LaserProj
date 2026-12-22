import * as T from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";

// One repeat is one drilled mounting hole, with a bright chamfer and dark bore.
function plateSurface() {
  const tile = document.createElement("canvas");
  tile.width = tile.height = 128;
  const ctx = tile.getContext("2d");
  ctx.fillStyle = "#bfc6ca";
  ctx.fillRect(0, 0, 128, 128);
  for (let i = 0; i < 128; i++) {
    ctx.fillStyle = "rgba(255,255,255," + (0.04 + 0.035 * Math.sin(i * 12.23)) + ")";
    ctx.fillRect(0, i, 128, 1);
  }
  for (const [radius, color, y] of [
    [14, "#e8ebec", 65],
    [12, "#777f86", 64],
    [9, "#333940", 63],
  ]) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(64, y, radius, 0, Math.PI * 2);
    ctx.fill();
  }
  const map = new T.CanvasTexture(tile);
  map.wrapS = map.wrapT = T.RepeatWrapping;
  map.repeat.set(23, 7);
  map.anisotropy = 4;
  map.colorSpace = T.SRGBColorSpace;
  return map;
}

export function makeBench(unit) {
  const dot = document.createElement("canvas");
  dot.width = dot.height = 128;
  const ctx = dot.getContext("2d"),
    grad = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  for (const [x, a] of [
    [0, 1],
    [0.09, 0.92],
    [0.21, 0.36],
    [0.48, 0.075],
    [1, 0],
  ])
    grad.addColorStop(x, "rgba(255,255,255," + a + ")");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  const texture = new T.CanvasTexture(dot);

  function mesh(parent, g, m, x = 0, y = 0, z = 0) {
    const obj = new T.Mesh(g, m);
    obj.position.set(x, y, z);
    parent.add(obj);
    return obj;
  }
  function box(parent, w, h, d, m, x, y, z) {
    return mesh(parent, new RoundedBoxGeometry(w, h, d, 2, Math.min(0.038, h / 4, w / 4, d / 4)), m, x, y, z);
  }
  function cylinder(parent, r, len, m, x, y, z, axis = "x", sides = 48) {
    const obj = mesh(parent, new T.CylinderGeometry(r, r, len, sides), m, x, y, z);
    if (axis === "x") obj.rotation.z = Math.PI / 2;
    if (axis === "z") obj.rotation.x = Math.PI / 2;
    return obj;
  }
  function annulus(parent, x, r, inner, thickness, m) {
    const shape = new T.Shape();
    shape.absarc(0, 0, r, 0, Math.PI * 2, false);
    const hole = new T.Path();
    hole.absarc(0, 0, inner, 0, Math.PI * 2, true);
    shape.holes.push(hole);
    const obj = mesh(
      parent,
      new T.ExtrudeGeometry(shape, {
        depth: thickness,
        bevelThickness: 0.007,
        bevelSize: 0.007,
        bevelSegments: 2,
        curveSegments: 44,
      }),
      m,
      x - thickness / 2,
    );
    obj.rotation.y = Math.PI / 2;
  }
  const metal = (color, roughness = 0.36) =>
    new T.MeshStandardMaterial({ color, metalness: 0.32, roughness });
  const plain = (color, opacity = 1) =>
    new T.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
  const steel = metal(0xb9c2c7, 0.27),
    charcoal = metal(0x293138),
    black = metal(0x151b20),
    aluminium = metal(0x8e999f),
    brass = metal(0xb28243);
  const surface = plateSurface();
  box(unit, 9.24, 0.22, 2.84, aluminium, 0, -1.62, 0);
  box(unit, 9.22, 0.045, 2.82, charcoal, 0, -1.72, 0);
  mesh(
    unit,
    new T.PlaneGeometry(9.2, 2.8),
    new T.MeshStandardMaterial({ map: surface, roughness: 0.55 }),
    0,
    -1.508,
  ).rotation.x = -Math.PI / 2;
  function shadow(parent, x, y, w, d, opacity) {
    const m = plain(0x29353d, opacity);
    m.map = texture;
    m.transparent = true;
    mesh(parent, new T.PlaneGeometry(w, d), m, x, y).rotation.x = -Math.PI / 2;
  }
  // Diffuse contact shadows anchor the hardware without a virtual room or floor grid.
  for (let i = -4; i <= 4; i++) shadow(unit, i, -1.76, 6, 6, 0.12);
  for (const x of [-4.18, 4.18])
    for (const z of [-1.04, 1.04]) cylinder(unit, 0.17, 0.1, black, x, -1.78, z, "y");
  const mirrors = new T.Group();
  unit.add(mirrors);
  function post(parent, x, top) {
    shadow(parent, x, -1.502, 2.5, 2.7, 0.7);
    box(parent, 0.65, 0.12, 1.26, charcoal, x, -1.445, 0);
    for (const z of [-0.4, 0.4]) {
      cylinder(parent, 0.087, 0.046, steel, x, -1.37, z, "y");
      cylinder(parent, 0.04, 0.005, black, x, -1.345, z, "y", 6);
    }
    cylinder(parent, 0.235, 0.1, black, x, -1.34, 0, "y");
    cylinder(parent, 0.184, 0.37, charcoal, x, -1.12, 0, "y");
    cylinder(parent, 0.19, 0.04, aluminium, x, -0.945, 0, "y");
    cylinder(parent, 0.11, top + 0.94, steel, x, (top - 0.94) / 2, 0, "y");
    cylinder(parent, 0.071, 0.14, steel, x, -1.08, 0.22, "z");
    cylinder(parent, 0.091, 0.094, black, x, -1.08, 0.31, "z", 16);
  }
  for (const side of [-1, 1]) {
    const x = 3.6 * side;
    post(mirrors, x, -0.67);
    annulus(mirrors, x, 0.77, 0.58, 0.23, charcoal);
    annulus(mirrors, x + 0.16 * side, 0.71, 0.57, 0.05, black);
    annulus(mirrors, x - 0.122 * side, 0.61, 0.55, 0.032, steel);
    const mirror = new T.MeshPhongMaterial({
      color: side < 0 ? 0x88afc8 : 0x9ac4d2,
      specular: 0xffffff,
      shininess: 80,
      transparent: true,
      opacity: side < 0 ? 0.92 : 0.48,
      depthWrite: false,
    });
    cylinder(mirrors, 0.577, 0.085, mirror, x, 0, 0);
    for (let i = 0; i < 3; i++) {
      const a = (i * 2 * Math.PI) / 3,
        y = 0.7 * Math.cos(a),
        z = 0.7 * Math.sin(a);
      cylinder(mirrors, 0.102, 0.27, charcoal, x, y, z);
      cylinder(mirrors, 0.064, 0.24, brass, x + side * 0.205, y, z);
      cylinder(mirrors, 0.089, 0.16, steel, x + side * 0.38, y, z, "x", 24);
      cylinder(mirrors, 0.039, 0.008, black, x + side * 0.46, y, z, "x", 6);
    }
    const a = 1.6 * side;
    post(unit, a, -0.44);
    annulus(unit, a, 0.531, 0.423, 0.174, charcoal);
    annulus(unit, a + side * 0.098, 0.49, 0.428, 0.023, aluminium);
    annulus(unit, 1.84 * side, 0.43, 0.403, 0.026, steel);
    // Brackets behind the active medium hold the diode array.
    box(unit, 0.125, 1.64, 0.12, aluminium, a * 0.82, 0.31, -0.57);
    box(unit, 0.125, 0.11, 0.64, aluminium, a * 0.82, 1.05, -0.31);
    box(unit, 0.57, 0.105, 0.67, charcoal, a * 0.9, -0.43, -0.31);
  }
  const glass = new T.MeshPhongMaterial({
    color: 0x5ca7a1,
    specular: 0xffffff,
    shininess: 75,
    transparent: true,
    opacity: 0.29,
    depthWrite: false,
    side: T.DoubleSide,
  });
  cylinder(unit, 0.426, 3.69, glass, 0, 0, 0);
  cylinder(unit, 0.32, 3.55, plain(0x368f85, 0.18), 0, 0, 0);
  box(unit, 2.95, 0.156, 0.59, charcoal, 0, 1.061, 0);
  box(unit, 2.89, 0.058, 0.55, aluminium, 0, 1.158, 0);
  for (let i = -9; i <= 9; i++) box(unit, 0.06, 0.16, 0.52, aluminium, i * 0.15, 1.24, 0);
  const pumps = [];
  for (let i = -5; i <= 5; i++) {
    const x = i * 0.24;
    box(unit, 0.204, 0.073, 0.33, brass, x, 0.96, 0);
    const streak = cylinder(unit, 0.019, 0.57, plain(0xcb7206), x, 0.64, 0, "y");
    const tip = mesh(unit, new T.ConeGeometry(0.05, 0.115, 16), plain(0xd17a08), x, 0.65);
    tip.rotation.x = Math.PI;
    pumps.push({ streak, tip });
  }
  const atoms = new T.InstancedMesh(new T.SphereGeometry(0.026, 10, 8), plain(0x12665c), 105);
  const placement = new T.Matrix4();
  for (let i = 0; i < atoms.count; i++) {
    const a = i * 2.39996,
      r = 0.36 * Math.sqrt(((i * 37) % 101) / 101);
    atoms.setMatrixAt(
      i,
      placement.makeTranslation(3.43 * (((i * 61) % 107) / 107 - 0.5), r * Math.sin(a), r * Math.cos(a)),
    );
  }
  unit.add(atoms);
  function beam(x, len) {
    const group = new T.Group();
    unit.add(group);
    for (const [r, c, o] of [
      [0.021, 0xcd1223, 1],
      [0.043, 0xfa1129, 0.65],
      [0.085, 0xff2640, 0.15],
    ]) {
      const ray = cylinder(group, r, len, plain(c, o), x, 0, 0);
      ray.material.userData.base = o;
      ray.renderOrder = 2;
    }
    return group;
  }
  const inside = beam(0, 7.2),
    outside = beam(18.6, 30);
  const packets = Array.from({ length: 7 }, () =>
    mesh(unit, new T.SphereGeometry(0.056, 16, 12), plain(0xdc1028)),
  );
  // A nonlinear scale keeps signals visible across the simulator's dynamic range.
  const amp = (v) => (v > 0 ? Math.min(1, Math.pow(v, 0.35)) : 0);
  function draw(f) {
    mirrors.visible = f.cavity;
    const light = amp(f.s / 1.5e14),
      out = amp(f.power / 0.055),
      pump = amp(f.pump / 1e21);
    for (const [g, intensity] of [
      [inside, light],
      [outside, out],
    ]) {
      g.visible = intensity > 0 && f.cavity;
      g.children.forEach((o) => (o.material.opacity = o.material.userData.base * intensity));
    }
    packets.forEach((o, i) => {
      o.position.x = 3.56 * (1 - 2 * Math.abs(((f.clock * 1.3 + i * 0.29) % 2) - 1));
      o.material.opacity = light;
      o.visible = f.cavity && light > 0;
    });
    pumps.forEach(({ streak, tip }, i) => {
      streak.material.opacity = pump * 0.72;
      tip.position.y = 0.87 - ((f.clock * 1.25 + i * 0.03) % 1) * 0.43;
      tip.material.opacity = pump;
    });
    atoms.material.opacity = 0.05 + 0.9 * Math.min(1, f.n[2] * 2.1);
  }
  return {
    draw,
    dispose: () => {
      surface.dispose();
      texture.dispose();
    },
  };
}
