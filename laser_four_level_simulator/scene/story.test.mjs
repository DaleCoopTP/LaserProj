import test from "node:test";
import assert from "node:assert/strict";
import { PerspectiveCamera, Vector3 } from "three";
import { wavePose, electronHeight } from "./direction.js";
import { atomicCamera } from "./atom.js";
import { steps, atomicFrame, isAtomic, cycle, levels } from "./story.mjs";

test("the electron and both emission paths precede the laser", () => {
  assert.deepEqual(
    steps.filter((s) => isAtomic(s.key)).map((s) => s.key),
    ["atom", "electron", "absorb", "spontaneous", "stimulated"],
  );
  assert.equal(steps[5].key, "setup");
});

test("the introduction explains four states in cycle order before the pump arrives", () => {
  assert.deepEqual(cycle, [1, 4, 3, 2, 1]);
  assert.equal(levels.length, 4);
  for (const [i, t] of [0.125, 0.375, 0.625, 0.875].entries()) {
    const f = atomicFrame("electron", t);
    assert.ok(f.state.includes(levels[cycle[i] - 1].name));
    assert.equal(f.balance, levels[cycle[i] - 1].symbol + " → " + levels[cycle[i + 1] - 1].symbol);
    assert.equal(f.position, 1);
    assert.equal(f.count, 0);
  }
});
test("absorption pumps E1 to E4, then relaxes without a photon to E3", () => {
  const snapshot = (t) => {
    const f = atomicFrame("absorb", t);
    return [f.position, f.count];
  };
  assert.deepEqual(snapshot(1), [3, 0]);
  assert.deepEqual(snapshot(0.1), [1, 1]);
  assert.deepEqual(snapshot(0.65), [4, 0]);
  assert.deepEqual(snapshot(0.9), [3, 0]);
});
for (const key of ["spontaneous", "stimulated"]) {
  test(key + " begins at E3, emits on E3 → E2 and relaxes to E1", () => {
    const incoming = key === "stimulated" ? 1 : 0;
    const snapshot = (t) => {
      const f = atomicFrame(key, t);
      return [f.position, f.count];
    };
    assert.deepEqual(snapshot(1), [1, incoming + 1]);
    assert.deepEqual(snapshot(0.1), [3, incoming]);
    assert.deepEqual(snapshot(0.68), [2, incoming + 1]);
    assert.deepEqual(snapshot(0.93), [1, incoming + 1]);
  });
}
test("zoom is seekable and the nucleus stays out of all close-ups", () => {
  const zoom = (t) => atomicFrame("atom", t).closeUp;
  assert.equal(zoom(1), 1);
  assert.equal(zoom(0), 0);
  assert.ok(zoom(0.35) < zoom(0.6) && zoom(0.6) < zoom(0.9));
  for (const key of ["electron", "absorb", "spontaneous", "stimulated"]) {
    for (const t of [0, 0.5, 1]) assert.equal(atomicFrame(key, t).closeUp, 1);
  }
});

test("the opening and absorption shots match the next camera position", () => {
  for (const aspect of [0.8, 1.65, 3]) {
    const view = (key, t) => atomicCamera(atomicFrame(key, t), aspect);
    const start = view("atom", 0);
    const close = view("atom", 1);
    assert.ok(start.end.distanceTo(start.target) > 1.8 * close.end.distanceTo(close.target));
    assert.deepEqual(close.target.toArray(), [0, 0, 0]);
    assert.deepEqual(close, view("electron", 0));
    for (const [a, b] of [
      ["electron", "absorb"],
      ["absorb", "spontaneous"],
    ]) {
      assert.ok(view(a, 1).target.distanceTo(view(b, 0).target) < 1e-8);
      assert.ok(view(a, 1).end.distanceTo(view(b, 0).end) < 1e-8);
    }
  }
});

test("close-ups keep the electron and photons framed across screen sizes", () => {
  for (const aspect of [0.72, 1.4, 1.8, 2.4, 3, 4]) {
    const camera = new PerspectiveCamera(37, aspect, 0.04, 110);
    const visible = (point) => {
      const p = point.project(camera);
      assert.ok(Math.max(Math.abs(p.x), Math.abs(p.y), Math.abs(p.z)) <= 1);
    };
    for (const key of ["absorb", "spontaneous", "stimulated"]) {
      for (let i = 0; i <= 100; i++) {
        const f = atomicFrame(key, i / 100);
        const { target, end } = atomicCamera(f, aspect);
        camera.position.copy(end);
        camera.lookAt(target);
        camera.updateMatrixWorld();
        const center = new Vector3(0, electronHeight(f.position), 0);
        for (const v of [
          [0.34, 0, 0],
          [-0.34, 0, 0],
          [0, 0.34, 0],
          [0, -0.34, 0],
        ]) {
          visible(new Vector3(...v).applyQuaternion(camera.quaternion).add(center));
        }
        for (let j = 0; j < f.count; j++) {
          const { position, angle, d } = wavePose(f, aspect, j);
          // The absorbed part of a packet has already been clipped at x = 0.
          const front = key === "absorb" ? Math.min(-d, 0.84) : 0.84;
          const tail = f.travelling || (f.stimulated && j === 0) ? -0.72 : Math.max(-d, -0.72);
          for (const x of [tail, front]) {
            visible(new Vector3(x * Math.cos(angle), x * Math.sin(angle), 0).add(position));
          }
        }
      }
    }
  }
});

test("each transition has a close-up and a fixed view with reduced motion", () => {
  for (const key of ["absorb", "spontaneous", "stimulated"]) {
    const first = atomicFrame(key, 0);
    const contact = atomicFrame(key, -first.phase);
    const distance = (f) => {
      const { end, target } = atomicCamera(f, 2);
      return end.distanceTo(target);
    };
    assert.ok(distance(contact) < distance(first) * 0.65);
    assert.deepEqual(atomicCamera(first, 2, true), atomicCamera(contact, 2, true));
  }
});

test("the incident photon continues through stimulated emission and both packets align", () => {
  const pose = (t, i) => wavePose(atomicFrame("stimulated", t), 2.6, i);
  const contact = -atomicFrame("stimulated", 0).phase;
  assert.ok(pose(contact - 1e-6, 0).position.distanceTo(pose(contact, 0).position) < 1e-4);
  for (const t of [0.6, 0.8, 1]) {
    assert.equal(pose(t, 0).position.x, pose(t, 1).position.x);
    assert.equal(pose(t, 0).angle, pose(t, 1).angle);
    assert.ok(pose(t, 0).position.y > pose(t, 1).position.y);
  }
});
