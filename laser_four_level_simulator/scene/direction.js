import * as T from "three";

const { smoothstep: ease, lerp: mix, clamp } = T.MathUtils;
// Heights are illustrative. The two middle lines form the laser transition.
export const heights = [0, 0.76, 1.92, 2.68];
export const chartCenter = heights[3] / 2;
export const chartDistance = 6.2;
export function electronHeight(position) {
  const i = clamp(Math.floor(position) - 1, 0, 2);
  return mix(heights[i], heights[i + 1], position - 1 - i);
}
const separation = heights[2] - heights[1];

// A shared composition lets the end of absorption cut directly into the
// spontaneous-emission shot without moving the excited electron.
const excited = { x: 0, y: 0.76, yaw: 0.32, pitch: -0.07, distance: 3.92 };

function absorption(f) {
  const t = f.progress;
  const follow = ease(t, 0, 0.16) * (1 - ease(t, 0.15, 0.38));
  const push = ease(t, 0, 0.36);
  const reveal = ease(t, 0.41, 0.7);
  const settle = ease(t, 0.68, 1);
  const peak = heights[3];
  return {
    x: -0.92 * follow,
    y:
      chartCenter * (1 - push) +
      peak * f.jump -
      0.18 * Math.sin(Math.PI * f.jump) -
      0.26 * reveal +
      (heights[1] + excited.y - peak + 0.26) * settle,
    yaw: -0.69 * follow + 0.58 * ease(t, 0.26, 0.63) + (excited.yaw - 0.58) * ease(t, 0.63, 1),
    pitch: 0.19 * follow - 0.23 * ease(t, 0.23, 0.52) + (excited.pitch + 0.23) * ease(t, 0.52, 1),
    distance: mix(chartDistance, 2.12, push) + (excited.distance - 2.12) * reveal,
  };
}

function spontaneous(t) {
  const push = ease(t, 0, 0.32);
  const release = ease(t, 0.32, 0.73);
  return {
    x: 1.2 * ease(t, 0.39, 1),
    y: mix(excited.y, separation, push) - 0.69 * ease(t, 0.315, 0.54),
    yaw: excited.yaw + 0.48 * push - 1.22 * ease(t, 0.28, 0.9),
    pitch: excited.pitch - 0.07 * push + 0.37 * release,
    distance: mix(excited.distance, 2.12, push) + 2.08 * ease(t, 0.31, 0.605) + 0.22 * release,
  };
}

function stimulated(t) {
  // Approach nearly along the incident wave, then sweep across the axis
  // so the two identical packets emerge side by side.
  const push = ease(t, 0, 0.42);
  const pull = ease(t, 0.405, 0.7);
  return {
    x: -1.08 * (1 - push) + 1.25 * ease(t, 0.45, 1),
    y: 0.94 + 0.22 * push - 0.56 * ease(t, 0.405, 0.615),
    yaw: -0.84 + 1.38 * ease(t, 0.04, 0.72) - 0.4 * ease(t, 0.72, 1),
    pitch: -0.09 + 0.26 * ease(t, 0.07, 0.51) - 0.21 * ease(t, 0.51, 1),
    distance: 4.38 - 1.94 * push + 2.01 * pull,
  };
}

// Reconstruct position from local time alone for reverse scrubbing and replay.
export function interactionCamera(f, aspect) {
  const pump = f.key === "absorb";
  const shot = pump ? absorption(f) : f.stimulated ? stimulated(f.progress) : spontaneous(f.progress);
  const wide = clamp(aspect / 2, 0.45, 1);
  const resolve = pump ? 0 : ease(f.progress, 0.69, 0.96);
  const target = new T.Vector3(shot.x * wide, shot.y + (pump ? 0 : heights[1]) - 0.28 * resolve, 0);
  const distance = (shot.distance + 1.36 * resolve) * Math.max(1, 6.25 / (4.5 * aspect));
  const end = new T.Vector3()
    .setFromSphericalCoords(distance, Math.PI / 2 - shot.pitch, shot.yaw)
    .add(target);
  return { target, end };
}

export function wavePose(f, aspect, index) {
  const reach = clamp(1.5 * aspect, 2.095, 4.35) * 0.95 - 0.8;
  const incoming = f.travelling;
  const out = f.outgoingProgress;
  // Decelerate into the close-up. The incident wave in stimulated emission
  // passes continuously through the origin while the second one emerges.
  const hit = f.stimulated ? -0.24 : incoming ? 0.4 : -0.34;
  const d = incoming
    ? mix(-reach, hit, f.incomingProgress * (1.15 - 0.15 * f.incomingProgress))
    : mix(hit, reach, out);
  const angle = f.key === "spontaneous" ? -0.32 : 0;
  const split = f.stimulated && !incoming ? (index === 0 ? 1 : -1) * ease(out, 0, 0.25) * 0.245 : 0;
  const position = new T.Vector3(
    d * Math.cos(angle),
    (f.key === "absorb" ? 0 : heights[2]) + d * Math.sin(angle) + split,
    0,
  );
  return { d, angle, position };
}
