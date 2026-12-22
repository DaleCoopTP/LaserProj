import * as T from "three";
import {
  interactionCamera,
  wavePose,
  heights,
  electronHeight,
  chartCenter,
  chartDistance,
} from "./direction.js";
import { levels, cycle } from "./story.mjs";

const low = new T.Vector3(),
  high = new T.Vector3(0, heights[2], 0);
const ink = 0x25445c,
  blue = 0x1b639a,
  vermilion = 0xc13e23;
const smooth = T.MathUtils.smoothstep;

function levelVisibility(f) {
  return f.key === "atom" ? 0 : f.key === "electron" ? smooth(f.progress, 0, 0.125) : 1;
}

// Move from the whole atom to the electron.
// The second shot introduces the vertical energy scale in that frame.
export function atomicCamera(f, aspect, reducedMotion = false) {
  if (f.interaction && !reducedMotion) return interactionCamera(f, aspect);
  const overview = Math.max(12, 12 / aspect);
  const close = T.MathUtils.lerp(4.5, chartDistance, levelVisibility(f)) * Math.max(1, 6.25 / (4.5 * aspect));
  const u = f.closeUp;
  const scale = levelVisibility(f);
  const target = new T.Vector3(2.88 * (1 - u), -1.02 * (1 - u) + chartCenter * scale, 0);
  const distance = overview * (close / overview) ** u;
  const end = new T.Vector3(0.23 * (1 - u), 0.16 * (1 - u), 1).setLength(distance).add(target);
  return { target, end };
}

function line(parent, points, color, dashed = false) {
  const opts = { color, transparent: true, depthWrite: false };
  const mat = dashed
    ? new T.LineDashedMaterial({ ...opts, dashSize: 0.065, gapSize: 0.044 })
    : new T.LineBasicMaterial(opts);
  const obj = new T.Line(new T.BufferGeometry().setFromPoints(points), mat);
  if (dashed) obj.computeLineDistances();
  parent.add(obj);
  return obj;
}

// A finite wave packet is clipped at the interaction without rescaling its wavelength.
function packet(parent, pump = false) {
  const group = new T.Group();
  parent.add(group);
  const path = Array.from({ length: 129 }, (_, i) => {
    const u = i / 128;
    return new T.Vector3(
      (u - 0.5) * 1.44,
      0.15 * Math.sin(Math.PI * u) ** 0.8 * Math.sin((pump ? 12 : 8) * Math.PI * u),
      0,
    );
  });
  const curve = new T.CatmullRomCurve3(path);
  const material = new T.MeshStandardMaterial({
    color: pump ? 0xbd7308 : vermilion,
    roughness: 0.31,
    emissive: pump ? 0x642e02 : 0x691400,
  });
  const tube = new T.Mesh(new T.TubeGeometry(curve, 128, 0.018, 10), material);
  // A translucent fill under each lobe makes the oscillation legible end-on.
  const vertices = [];
  for (let i = 1; i < path.length; i++) {
    const a = path[i - 1],
      b = path[i];
    vertices.push(a.x, 0, 0, a.x, a.y, 0, b.x, b.y, 0, a.x, 0, 0, b.x, b.y, 0, b.x, 0, 0);
  }
  const fill = new T.BufferGeometry();
  fill.setAttribute("position", new T.Float32BufferAttribute(vertices, 3));
  const ribbon = new T.Mesh(
    fill,
    new T.MeshBasicMaterial({
      color: pump ? 0xe59a17 : 0xe75a17,
      opacity: 0.2,
      transparent: true,
      side: T.DoubleSide,
      depthWrite: false,
    }),
  );
  const arrow = new T.Mesh(new T.ConeGeometry(0.051, 0.134, 16), material);
  arrow.rotation.z = -Math.PI / 2;
  arrow.position.x = 0.77;
  group.add(tube, ribbon, arrow);
  const along = curve.getSpacedPoints(128).map((p) => p.x);
  return {
    group,
    clip(d, entering, intact) {
      if (intact) {
        tube.geometry.setDrawRange(0, Infinity);
        fill.setDrawRange(0, Infinity);
        arrow.visible = true;
        return;
      }
      const first = along.findIndex((x) => x >= -d);
      const cut = first < 0 ? 128 : first;
      const stride = 10 * 6;
      tube.geometry.setDrawRange(entering ? 0 : cut * stride, (entering ? cut : 128 - cut) * stride);
      const index = T.MathUtils.clamp(Math.round(((0.72 - d) / 1.44) * 128), 0, 128);
      fill.setDrawRange(entering ? 0 : index * 6, (entering ? index : 128 - index) * 6);
      arrow.visible = !entering || d < -0.75;
    },
  };
}

function chargeField() {
  const field = new T.Group();
  const geometry = new T.ConeGeometry(0.023, 0.076, 12);
  const material = new T.MeshBasicMaterial({ color: blue, transparent: true });
  const up = new T.Vector3(0, 1, 0);
  for (let i = 0; i < 16; i++) {
    const a = (2 * Math.PI * i) / 16;
    const dir = new T.Vector3(Math.cos(a), Math.sin(a), 0.26 * Math.sin(3 * a)).normalize();
    line(field, [dir.clone().multiplyScalar(0.42), dir.clone().multiplyScalar(1.05)], blue);
    const tip = new T.Mesh(geometry, material);
    tip.position.copy(dir).multiplyScalar(0.63);
    tip.quaternion.setFromUnitVectors(up, dir.clone().negate());
    field.add(tip);
  }
  return field;
}

function nucleus() {
  const core = new T.Group();
  const shape = new T.SphereGeometry(0.29, 32, 20);
  const materials = [0xb84836, 0x8495a4].map(
    (color) => new T.MeshStandardMaterial({ color, roughness: 0.54, transparent: true }),
  );
  for (let i = 0; i < 13; i++) {
    const y = 1 - (2 * (i + 0.5)) / 13,
      a = i * 2.39996,
      r = Math.sqrt(1 - y * y);
    const ball = new T.Mesh(shape, materials[i % 2]);
    ball.position.set(r * Math.cos(a), y, r * Math.sin(a)).multiplyScalar(0.51);
    core.add(ball);
  }
  core.position.set(2.88, -1.02, 0);
  return core;
}

// A shallow band at each level gives the moving camera a depth reference.
// The centre line remains the precise marker for the energy.
function levelBand(parent, y) {
  const geom = new T.PlaneGeometry(2, 1.52, 32, 12);
  geom.translate(0, 0.76, 0);
  const position = geom.attributes.position;
  const rgba = [];
  const tint = new T.Color(0x508bb0);
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i),
      z = position.getY(i);
    const alpha = (1 - smooth(Math.abs(x), 0.38, 1)) * (1 - smooth(z, 0, 1.52));
    rgba.push(tint.r, tint.g, tint.b, alpha);
  }
  geom.setAttribute("color", new T.Float32BufferAttribute(rgba, 4));
  const plane = new T.Mesh(
    geom,
    new T.MeshBasicMaterial({ vertexColors: true, transparent: true, side: T.DoubleSide, depthWrite: false }),
  );
  plane.position.y = y;
  plane.rotation.x = -Math.PI / 2;
  parent.add(plane);
  return plane;
}

export function makeAtom(host) {
  const group = new T.Group(),
    core = nucleus(),
    field = chargeField();
  // This ring marks the schematic extent of the atom only in the opening view.
  const extent = line(
    group,
    Array.from({ length: 193 }, (_, i) => {
      const a = (i * Math.PI) / 96;
      return new T.Vector3(Math.cos(a), Math.sin(a), 0)
        .multiplyScalar(core.position.length())
        .add(core.position);
    }),
    ink,
    true,
  );
  const electron = new T.Mesh(
    new T.SphereGeometry(0.335, 80, 56),
    new T.MeshStandardMaterial({ color: blue, roughness: 0.44, metalness: 0.07 }),
  );
  const minus = new T.Mesh(
    new T.BoxGeometry(0.298, 0.042, 0.008),
    new T.MeshBasicMaterial({ color: 0xffffff }),
  );
  electron.add(minus);
  const pulse = new T.Mesh(
    new T.RingGeometry(0.975, 1, 96),
    new T.MeshBasicMaterial({ color: vermilion, transparent: true, depthWrite: false }),
  );
  // Grazing light on the side facing the photon, strongest at the transition.
  const bounce = new T.PointLight(0xff9a4a, 0, 1.75, 2);
  const rim = new T.DirectionalLight(0xb4e3ff, 1.9);
  rim.position.set(1, 2, -3);
  group.add(core, field, electron, pulse, bounce, rim);
  const bands = heights.map((y) => levelBand(group, y));
  const rails = heights.map((y) => line(group, [new T.Vector3(-1, y, 0), new T.Vector3(1, y, 0)], ink));
  const arrows = cycle.slice(0, -1).map((level, i) => {
    const y = heights[level - 1],
      dest = heights[cycle[i + 1] - 1];
    const dir = Math.sign(dest - y);
    const color = [0xb5680a, 0x327887, vermilion, 0x327887][i];
    const stem = new T.Mesh(
      new T.CylinderGeometry(0.012, 0.012, Math.abs(dest - y) - 0.16, 12),
      new T.MeshBasicMaterial({ color, transparent: true }),
    );
    stem.position.y = (dest + y) / 2 - dir * 0.04;
    group.add(stem);
    const tip = new T.Mesh(
      new T.ConeGeometry(0.071, 0.16, 18),
      new T.MeshBasicMaterial({ color, transparent: true }),
    );
    if (dir < 0) tip.rotation.z = Math.PI;
    tip.position.y = dest - dir * 0.1;
    group.add(tip);
    return { stem, tip };
  });
  const packets = [packet(group, true), packet(group), packet(group)];
  const labels = [];
  function label(name, style = "", margin = 48) {
    const el = document.createElement("span");
    el.textContent = name;
    el.className = "tag " + style;
    el.hidden = true;
    host.append(el);
    labels.push(el);
    return { el, margin, alignLeft: style === "level-name" };
  }
  const electronLabel = label("Электрон e⁻"),
    coreLabel = label("Ядро");
  const photonLabel = label("Фотон hν", "photon"),
    pairLabel = label("Два фотона", "photon");
  const pumpLabel = label("Фотон накачки", "pump", 65);
  const numbers = levels.map((l) => label(l.symbol, "notation", 18));
  const names = levels.map((l) => label(l.name, "level-name"));
  const actions = ["Накачка", "Быстрый переход", "Излучение", "Возврат"].map((name) =>
    label(name, "process"),
  );
  function hide() {
    labels.forEach((el) => (el.hidden = true));
  }
  function draw(f, camera, width, height) {
    hide();
    function tag({ el, margin, alignLeft }, point, offset = 0, opacity = 1) {
      const p = point.clone().project(camera);
      el.style.opacity = opacity;
      if (Math.abs(p.z) > 1 || Math.abs(p.x) > 1 || Math.abs(p.y) > 1) return;
      el.hidden = false;
      const x = T.MathUtils.clamp(((1 + p.x) * width) / 2, margin, width - margin);
      const y = T.MathUtils.clamp(((1 - p.y) * height) / 2 + offset, 17, height - 17);
      el.style.transform =
        "translate(" + x + "px," + y + "px) translate(" + (alignLeft ? "0" : "-50%") + ",-50%)";
    }
    const overview = f.key === "atom";
    const opacity = 1 - smooth(f.closeUp, 0.16, 0.72);
    core.visible = extent.visible = overview && opacity > 0;
    if (core.visible) {
      extent.material.opacity = opacity * 0.55;
      core.children.forEach((o) => (o.material.opacity = opacity));
      core.rotation.y = f.progress * 1.25;
      if (f.closeUp < 0.24) {
        tag(electronLabel, low, -height * 0.047 - 18);
        tag(coreLabel, core.position, height * 0.1 + 14);
      }
    }
    const scale = levelVisibility(f);
    const fieldOpacity = smooth(f.closeUp, 0.6, 1) * (1 - scale);
    field.visible = fieldOpacity > 0;
    if (field.visible)
      field.children.forEach((o) => (o.material.opacity = fieldOpacity * (o.isLine ? 0.57 : 1)));
    electron.position.y = electronHeight(f.position);
    minus.quaternion.copy(camera.quaternion);
    minus.position.set(0, 0, 0.34).applyQuaternion(camera.quaternion);
    const flash = f.flash;
    rim.intensity = f.interaction ? 2.45 : 0;
    bounce.intensity = flash * 0.67;
    bounce.position.copy(electron.position);
    bounce.position.x += f.key === "absorb" ? -0.51 : 0.51;
    bounce.position.z += 0.24;
    electron.material.emissive.set(0x135a97);
    electron.material.emissiveIntensity = f.interaction ? (f.position - 1) * 0.22 + flash * 0.66 : 0;
    // A single expanding contour marks the exchange. It stays at the
    // interaction point as the electron changes level.
    const ringProgress = smooth(f.phase, -0.032, 0.16);
    pulse.material.color.set(f.key === "absorb" ? 0xb5680a : vermilion);
    pulse.visible = f.interaction && ringProgress > 0 && ringProgress < 1;
    pulse.position.copy(f.key === "absorb" ? low : high);
    pulse.quaternion.copy(camera.quaternion);
    pulse.scale.setScalar(0.336 + 0.69 * ringProgress);
    pulse.material.opacity = 0.76 * (1 - ringProgress) * smooth(ringProgress, 0, 0.09);
    const overviewLevels = f.key === "electron";
    const span = overviewLevels
      ? T.MathUtils.clamp((1.95 * width) / height, 2.04, 5.25)
      : T.MathUtils.clamp((1.5 * width) / height, 2.095, 4.35);
    rails.forEach((rail, i) => {
      rail.visible = scale > 0;
      rail.scale.x = span * 0.84;
      const band = bands[i];
      band.visible = f.interaction;
      band.scale.x = rail.scale.x;
      const selected = overviewLevels ? cycle[f.focus] === i + 1 : f.position === i + 1;
      band.material.opacity = selected ? 0.175 : 0.025;
      rail.material.opacity = scale * (selected ? 0.82 : 0.28);
      rail.material.color.set(selected ? blue : ink);
      if (overviewLevels) {
        if (scale > 0.15) {
          names[i].el.classList.toggle("current", selected);
          tag(numbers[i], new T.Vector3(-span * 0.91, heights[i], 0), 0, scale);
          if (width >= 680 && scale > 0.88)
            tag(names[i], new T.Vector3(-span * 0.81, heights[i], 0), 0, scale);
        }
        return;
      }
      if (scale <= 0.45) return;
      // Anchor labels to the visible part of each level, away from the wave.
      const side = f.travelling ? 1 : -1;
      const anchor = new T.Vector3(side * span * 0.92, heights[i], 0);
      const projected = anchor.clone().project(camera);
      if (f.interaction && (Math.abs(projected.x) > 0.88 || projected.z > 1)) {
        const start = new T.Vector3(0, anchor.y, 0).project(camera);
        const dir = new T.Vector3(side * 0.2, anchor.y, 0).project(camera).sub(start);
        if (Math.abs(dir.x) < 0.001) return;
        anchor
          .copy(start)
          .addScaledVector(dir, (Math.sign(dir.x) * 0.88 - start.x) / dir.x)
          .unproject(camera);
      }
      const visibility = f.interaction
        ? smooth(Math.abs(f.phase), 0.015, 0.105) *
          (1 - smooth(Math.abs(anchor.clone().project(camera).y), 0.77, 0.94))
        : 1;
      tag(numbers[i], anchor, 0, visibility);
    });
    arrows.forEach(({ stem, tip }, i) => {
      stem.visible = tip.visible = overviewLevels && scale > 0;
      stem.position.x = tip.position.x = span * [-0.22, 0.55, 0.32, 0.55][i];
      const active = f.focus === i;
      stem.material.opacity = tip.material.opacity = scale * (active ? 1 : 0.36);
      stem.scale.x = stem.scale.z = active ? 1.26 : 0.72;
      if (active && width >= 680 && scale > 0.87) {
        const anchor = stem.position.clone();
        anchor.x += i === 0 ? -0.17 * span : 0.17 * span;
        actions[i].el.style.color = "#" + stem.material.color.getHexString();
        tag(actions[i], anchor, 0, scale);
      }
    });
    const pumping = f.key === "absorb";

    for (const [i, packet] of packets.entries()) {
      const waveIndex = i === 0 ? 0 : i - 1;
      const wave = packet.group;
      wave.visible = (i === 0) === pumping && waveIndex < f.count;
      if (!wave.visible) continue;
      const { d, angle, position } = wavePose(f, width / height, waveIndex);
      wave.rotation.z = angle;
      // The stimulating photon traverses the interaction intact.
      packet.clip(d, f.travelling, f.stimulated && waveIndex === 0);
      wave.position.copy(position);
      if (waveIndex === 0 && Math.abs(d) > 0.8 && (f.travelling || f.outgoingProgress > 0.38)) {
        const sign = f.key === "absorb" || (f.stimulated && !f.travelling) ? -1 : 1;
        const edge = position.clone();
        edge.y -= sign * 0.18;
        tag(
          pumping ? pumpLabel : f.count === 2 ? pairLabel : photonLabel,
          edge,
          sign * 20,
          smooth(Math.abs(d), 0.8, 1.07),
        );
      }
    }
  }
  return { group, draw, hide };
}
