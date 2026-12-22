import { makeBench } from "./bench.js";
import { atomicCamera, makeAtom } from "./atom.js";
import { isAtomic } from "./story.mjs";
import * as T from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";

const cyan = 0x216c80,
  gold = 0xb16c16,
  red = 0xbf2533;
const vec = (x, y, z) => new T.Vector3(x, y, z);

export function optics(host) {
  const renderer = new T.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(1.7, devicePixelRatio));
  const canvas = renderer.domElement;
  host.prepend(canvas);
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(37, 1, 0.04, 110);
  const orbit = new OrbitControls(camera, canvas);
  orbit.enablePan = false;
  orbit.minDistance = 2;
  orbit.maxDistance = 28;
  orbit.enableDamping = true;
  orbit.maxPolarAngle = Math.PI * 0.81;
  const unit = new T.Group(),
    micro = new T.Group();
  scene.add(unit, micro, new T.HemisphereLight(0xfffefa, 0xc3cdd5, 1.65));
  for (const [x, y, z, c] of [
    [-4, 7, 5, 0xfffcf6],
    [4, 3, -4, 0xe7f1ff],
  ]) {
    const l = new T.DirectionalLight(c, 1.95);
    l.position.set(x, y, z);
    scene.add(l);
  }
  const lit = (color, opacity = 1) =>
    new T.MeshBasicMaterial({
      color,
      transparent: true,
      opacity,
      depthWrite: false,
    });
  function mesh(parent, g, m, x = 0, y = 0, z = 0) {
    const obj = new T.Mesh(g, m);
    obj.position.set(x, y, z);
    parent.add(obj);
    return obj;
  }
  const box = (parent, w, h, d, m, x, y, z) =>
    mesh(parent, new RoundedBoxGeometry(w, h, d, 2, Math.min(0.045, h / 4)), m, x, y, z);
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const atom = makeAtom(host);
  scene.add(atom.group);
  const bench = makeBench(unit);
  const heights = [-1.42, -0.8, 0.74, 1.44],
    colors = [0x668294, 0x23688d, 0xcb4231, 0xb26123];
  const balls = [];
  const marker = new T.SphereGeometry(0.055, 20, 12);
  for (let i = 0; i < 4; i++) {
    const y = heights[i];
    box(micro, 4.1, 0.018, 1.04, lit(colors[i], 0.18), 0, y, 0);
    box(micro, 4.1, 0.022, 0.02, lit(colors[i]), 0, y, 0.52);
    for (let j = 0; j < 12; j++)
      balls.push(mesh(micro, marker, lit(colors[i]), -1.55 + 0.28 * j, y + 0.08, 0.06));
  }
  const transition = mesh(micro, new T.SphereGeometry(0.067, 24, 16), lit(0x263647));
  const transitions = [
    [-1.85, 0, 3, gold],
    [-0.9, 3, 2, cyan],
    [0.48, 2, 1, red],
    [1.68, 1, 0, cyan],
  ];
  for (const [x, a, b, c] of transitions) {
    const sign = Math.sign(b - a),
      distance = Math.abs(heights[b] - heights[a]);
    mesh(
      micro,
      new T.CylinderGeometry(0.012, 0.012, distance - 0.12, 10),
      lit(c, 0.8),
      x,
      (heights[b] + heights[a]) / 2,
      0.56,
    );
    const cone = mesh(micro, new T.ConeGeometry(0.066, 0.16, 16), lit(c), x, heights[b] - 0.1 * sign, 0.56);
    if (sign < 0) cone.rotation.z = Math.PI;
  }
  const labels = [];
  function label(name, x, y, z, small = false) {
    const el = document.createElement("span");
    el.textContent = name;
    el.className = "tag";
    host.append(el);
    labels.push({ el, pos: vec(x, y, z), small });
    if (!small) el.classList.add("callout");
  }
  label("Зеркало", -3.6, 0.8, 0);
  label("Накачка", 0, 1.32, 0);
  label("Выходное зеркало", 3.6, 0.8, 0);
  label("Активная среда", 0, -0.39, 0.22);
  heights.forEach((y, i) => label("E" + ["₁", "₂", "₃", "₄"][i], -2.27, y, 0.54, true));
  // Keep the GPU idle during pauses, except when the camera or the selected frame changes.
  let dirty = true;
  orbit.addEventListener("change", () => {
    dirty = true;
  });
  let motion,
    manual = false,
    small = false,
    width,
    height,
    current,
    previousDistance;
  function resize() {
    dirty = true;
    width = host.clientWidth;
    height = host.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  const observer = new ResizeObserver(() => {
    resize();
    if (!manual && current && !isAtomic(current)) view(current, false);
  });
  observer.observe(host);
  resize();
  function view(level, animate = true) {
    resize();
    manual = false;
    const dest = level === "levels";
    const atomic = isAtomic(level);
    const change = !atomic && current && !isAtomic(current) && small !== dest;
    if (!current || isAtomic(current) || atomic) animate = false;
    current = level;
    previousDistance = undefined;
    canvas.style.opacity = 1;
    orbit.maxPolarAngle = atomic || dest ? Math.PI * 0.81 : Math.PI * 0.56;
    if (!animate) small = dest;
    atom.group.visible = atomic;
    if (!atomic) atom.hide();
    if (atomic) {
      motion = null;
      return;
    }
    const distance = Math.max(dest ? 6.7 : 9.5, (dest ? 9 : 17.6) / camera.aspect);
    const target = vec(dest ? 0 : 0.42, dest ? 0 : level === "resonator" ? -0.32 : -0.57, 0);
    const end = vec(dest ? 0.13 : level === "resonator" ? -0.18 : 0.74, dest ? 0.14 : 0.265, 1)
      .normalize()
      .multiplyScalar(distance)
      .add(target);
    orbit.maxDistance = Math.max(26, end.distanceTo(target) * 2);
    motion = animate
      ? { from: camera.position.clone(), to: end, start: orbit.target.clone(), target, dest, change, t: 0 }
      : null;
    if (!animate) {
      camera.position.copy(end);
      orbit.target.copy(target);
      orbit.update();
    }
  }
  orbit.addEventListener("start", () => {
    if (motion) small = motion.dest;
    motion = null;
    manual = true;
    canvas.style.opacity = 1;
  });
  view("setup", false);
  function draw(f) {
    if (f.atom && (dirty || f.playing || f.changed)) {
      const { target, end } = atomicCamera(f.atom, camera.aspect, reducedMotion.matches);
      const distance = end.distanceTo(target);
      orbit.maxDistance = Math.max(26, distance * 2);
      // Preserve a manual angle and relative zoom as the camera tracks the electron.
      if (manual && previousDistance) {
        camera.position
          .sub(orbit.target)
          .multiplyScalar(distance / previousDistance)
          .add(target);
      } else camera.position.copy(end);
      orbit.target.copy(target);
      previousDistance = distance;
    }
    if (motion) {
      dirty = true;
      motion.t = Math.min(1, motion.t + f.dt * 0.75);
      const u = T.MathUtils.smootherstep(motion.t, 0, 1);
      camera.position.lerpVectors(motion.from, motion.to, u);
      if (motion.change) {
        const focus = Math.sin(Math.PI * u);
        camera.position.multiplyScalar(1 - 0.65 * focus);
        canvas.style.opacity = 1 - focus ** 8;
        small = u >= 0.5 ? motion.dest : !motion.dest;
      } else canvas.style.opacity = 1;
      orbit.target.lerpVectors(motion.start, motion.target, u);
      if (u === 1) motion = null;
    }
    orbit.autoRotate = f.key === "setup" && f.playing && !manual && !motion;
    orbit.autoRotateSpeed = -0.13;
    orbit.update(f.dt);
    if (!dirty && !f.playing && !f.changed) return;
    dirty = false;
    if (f.atom) {
      micro.visible = unit.visible = false;
      labels.forEach(({ el }) => (el.hidden = true));
      camera.updateMatrixWorld();
      atom.draw(f.atom, camera, width, height);
      renderer.render(scene, camera);
      return;
    }
    micro.visible = small;
    unit.visible = !small;
    const t = f.clock;
    if (small) {
      balls.forEach(
        (b, j) =>
          (b.material.opacity =
            0.035 + 0.965 * T.MathUtils.clamp(f.n[Math.floor(j / 12)] * 12 - (j % 12), 0, 1)),
      );
      const phase = (t / 3) % transitions.length;
      const [x, a, b] = transitions[Math.floor(phase)];
      const u = T.MathUtils.smoothstep(phase % 1, 0.25, 0.72);
      transition.visible = f.key === "levels";
      transition.position.set(x, heights[a] + u * (heights[b] - heights[a]), 0.6);
    } else {
      bench.draw(f);
    }
    renderer.render(scene, camera);
    labels.forEach(({ el, pos, small: isMicro }, i) => {
      const p = pos.clone().project(camera);
      el.classList.toggle("focus", f.key === "setup" && [1, 3, 0, 2][Math.floor(f.clock / 2) % 4] === i);
      el.hidden =
        small !== isMicro ||
        Math.abs(p.z) > 1 ||
        (!f.cavity && (i === 0 || i === 2)) ||
        (!small && width < 530 && i !== 1 && i !== 3);
      if (!el.hidden) {
        const offset = small ? 0 : i === 3 ? 52 : -36;
        el.classList.toggle("below", i === 3);
        el.style.transform =
          "translate(" +
          ((p.x + 1) * width) / 2 +
          "px," +
          (((1 - p.y) * height) / 2 + offset) +
          "px) translate(-50%,-50%)";
      }
    });
  }
  return {
    draw,
    view,
    dispose() {
      observer.disconnect();
      orbit.dispose();
      bench.dispose();

      scene.traverse((o) => {
        o.geometry?.dispose();
        o.material?.dispose();
      });
      renderer.dispose();
    },
  };
}
