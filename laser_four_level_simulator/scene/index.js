import html from "./panel.html";
import css from "./style.css";
import { optics } from "./optics.js";

import { steps, atomicFrame, isAtomic } from "./story.mjs";
const lastStep = steps.length - 1;
const fields = {
  gain_coefficient: "Усиление g, см³/с",
  output_fraction: "Доля выхода",
  spontaneous_fraction: "Доля β",
  wavelength_nm: "Длина волны, нм",
  mode_volume_cm3: "Объём моды, см³",
  initial_photon_density: "Фотоны в начале, см⁻³",
  A: "A, с⁻¹",
  B: "B, см³/с",
  C: "C, см⁶/с",
  tau43: "τ₄₃, с",
  tau21: "τ₂₁, с",
  t_start: "Начало, с",
  t_end: "Конец, с",
  pump_center: "Центр импульса, с",
  pump_sigma: "Ширина σ, с",
  num_points: "Точек",
  rtol: "rtol",
  atol: "atol",
  N1: "Доля N₁",
  N2: "Доля N₂",
  N3: "Доля N₃",
  N4: "Доля N₄",
};
const primary = {
  pump_rate: ["Накачка G₀, см⁻³·с⁻¹", 0, 2e21],
  density: ["Концентрация, см⁻³", 1e14, 1e16],
  loss_rate: ["Потери κ, с⁻¹", 1e5, 1.5e7],
};
const fmt = (v) => Number(v.toPrecision(4)).toLocaleString("ru-RU", { maximumSignificantDigits: 4 });
function power(w) {
  for (const [scale, label] of [
    [1, "Вт"],
    [1e3, "мВт"],
    [1e6, "мкВт"],
    [1e9, "нВт"],
  ])
    if (w * scale >= 1) return fmt(w * scale) + " " + label;
  return w > 0 ? w.toExponential(2) + " Вт" : "0 Вт";
}
const max = (arr) => arr.reduce((a, b) => Math.max(a, b), 0);
function nearest(times, x) {
  let a = 0,
    b = times.length - 1;
  while (b - a > 1) {
    const m = (a + b) >> 1;
    if (times[m] < x) a = m;
    else b = m;
  }
  return x - times[a] < times[b] - x ? a : b;
}

function mount(parent, initial, send) {
  const dialog = document.createElement("dialog");
  dialog.innerHTML = "<style>" + css + '</style><div class="screen">' + html + "</div>";
  parent.append(dialog);
  dialog.showModal();
  const $ = (s) => dialog.querySelector(s),
    id = (k) => $("#" + k);
  let scene,
    levels = false;
  try {
    scene = optics(id("stage"));
  } catch (err) {
    console.error(err);
    id("stage").insertAdjacentHTML(
      "beforeend",
      '<div class="fallback">Для объёмной сцены нужен WebGL 2. График и расчёт доступны.</div>',
    );
  }
  let data = initial,
    revision = initial.revision,
    step = initial.demo ? 0 : -1,
    playing = true,
    elapsed = 0,
    clock = 0,
    fraction = 0;
  let rows,
    curve,
    peak,
    hi,
    lo,
    threshold,
    vals,
    last = performance.now(),
    raf,
    previous = -1;
  const shot = () => steps[step]?.key ?? "lab";
  const demo = initial.demo ? initial : null;
  const bars = id("bars");
  ["₄", "₃", "₂", "₁"].forEach((sub, i) => {
    const color = ["#b26123", "#cb4231", "#23688d", "#668294"][i];
    bars.insertAdjacentHTML(
      "beforeend",
      "<div>N" + sub + '<i><b style="background:' + color + '"></b></i><span></span></div>',
    );
  });
  const seriesKey = data.axis === "G0" ? "pump_rate" : "density";
  const size = data.options.length * (data.both ? 2 : 1);
  id("count").textContent =
    "Пересчёт серий — " +
    size +
    (data.options.length > 1
      ? ". Список " + (seriesKey === "pump_rate" ? "G₀" : "концентраций") + " сохранится."
      : "") +
    (data.both ? " Оба профиля." : "");
  data.methods.forEach((m) => id("method").add(new Option(m, m)));
  data.options.forEach((x) =>
    id("series").add(new Option((seriesKey === "pump_rate" ? "G₀" : "N") + " = " + x.toExponential(), x)),
  );
  id("seriesLabel").hidden = data.options.length === 1;
  id("series").value = data.source[seriesKey];
  function field(key, title, main) {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML =
      '<label for="v-' +
      key +
      '">' +
      title +
      '</label><input id="v-' +
      key +
      '" required type="number" step="any">';
    id(main ? "primary" : "fields").append(row);
    return row.lastChild;
  }
  const input = (k) => id("v-" + k);
  for (const [k, [name, min, limit]] of Object.entries(primary)) {
    const num = field(k, name, true);
    const slider = document.createElement("input");
    slider.type = "range";
    slider.id = "r-" + k;
    slider.min = min;
    slider.max = limit;
    slider.step = "any";
    slider.setAttribute("aria-label", name);
    id("primary").append(slider);
    slider.oninput = () => {
      num.value = concise(Number(Number(slider.value).toPrecision(4)));
      id("apply").disabled = true;
    };
    slider.onchange = () => submitMain(k);
    num.oninput = () => {
      id("apply").disabled = true;
    };
    num.onchange = () => submitMain(k);
  }
  for (const [k, title] of Object.entries(fields)) field(k, title, false);
  function concise(x) {
    return Math.abs(x) >= 1e6 || (Math.abs(x) > 0 && Math.abs(x) < 0.0001) ? x.toExponential() : String(x);
  }
  let editingExtra = false;
  function reflect(v) {
    vals = structuredClone(v);
    id("profile").value = v.pump_profile;
    id("series").value = v[seriesKey];

    for (const k of Object.keys(primary)) {
      const range = id("r-" + k);
      range.max = Math.max(primary[k][2], v[k]);
      range.min = Math.min(primary[k][1], v[k]);
      range.value = v[k];
      input(k).value = concise(v[k]);
      range.disabled = input(k).disabled = k === "loss_rate" && !v.cavity;
    }
    if (editingExtra) return;
    id("cavity").checked = v.cavity;
    id("method").value = v.method;
    for (const k of Object.keys(fields))
      input(k).value = concise(k.startsWith("N") ? v.initial_distribution[Number(k[1]) - 1] : v[k]);
  }
  function calculate(v) {
    vals = v;
    playing = false;
    id("status").textContent = "Идёт расчёт…";
    id("apply").disabled = true;
    send({ type: "run", values: v, revision: ++revision });
    playLabel();
  }
  function submitMain(k) {
    if (!input(k).reportValidity()) return;
    calculate({ ...vals, [k]: input(k).valueAsNumber });
  }
  id("profile").onchange = (e) => calculate({ ...vals, pump_profile: e.target.value });
  id("series").onchange = (e) => {
    editingExtra = false;
    calculate({ ...data.source, [seriesKey]: Number(e.target.value) });
  };
  id("reset").onclick = () => {
    editingExtra = false;
    calculate({ ...data.source });
  };
  id("extra").onsubmit = (e) => {
    e.preventDefault();
    const v = { ...vals, cavity: id("cavity").checked, method: id("method").value, initial_distribution: [] };
    for (const k of Object.keys(fields)) {
      if (k.startsWith("N")) v.initial_distribution.push(input(k).valueAsNumber);
      else v[k] = input(k).valueAsNumber;
    }
    editingExtra = false;
    calculate(v);
  };
  id("extra").oninput = () => {
    editingExtra = true;
    id("apply").disabled = true;
    id("status").textContent = "Подтвердите расширенные настройки.";
  };
  id("apply").onclick = () => {
    id("apply").disabled = true;
    send({ type: "apply" });
  };
  id("exit").onclick = () => send({ type: "close" });
  dialog.oncancel = (e) => {
    e.preventDefault();
    id("exit").click();
  };
  id("fs").onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await $(".screen").requestFullscreen();
    } catch {
      id("fs").textContent = "↗";
      id("fs").title = "Доступен режим на всю рабочую область";
    }
  };
  function bind(r) {
    rows = r;
    curve = r.output_power_w || r.N3_minus_N2;
    hi = max(curve);
    lo = curve.reduce((a, b) => Math.min(a, b), 0);
    peak = curve.indexOf(hi);
    if (peak < 0) peak = 0;
    threshold = r.net_gain?.findIndex((x) => x > 0) ?? -1;
    id("metric").textContent = r.output_power_w ? "Выходная мощность" : "Инверсия, см⁻³";
    id("peak").textContent = r.output_power_w
      ? "Пик " + power(hi) + " · " + fmt(r.t[peak] * 1e6) + " мкс"
      : "Без резонатора";
    previous = -1;
  }
  function playLabel() {
    id("play").textContent = playing ? "Ⅱ" : "▶";
    id("play").title = playing ? "Пауза" : "Воспроизвести";
  }
  const stepButtons = steps.map(({ name }, i) => {
    const b = document.createElement("button");
    b.textContent = i + 1 + "  " + name;
    id("steps").append(b);
    b.onclick = () => go(i);
    return b;
  });
  function go(i, animate = true) {
    const lab = i < 0;
    step = i;
    previous = -1;
    elapsed = 0;
    clock = 0;
    playing = true;
    id("story").hidden = lab;
    $("aside").hidden = !lab;
    id("lab").classList.toggle("active", lab);
    id("demo").classList.toggle("active", !lab);
    id("demo").hidden = !demo;
    id("prev").hidden = id("next").hidden = lab;
    if (!lab) {
      $("h1").textContent = steps[i].title;
      $("p").textContent = steps[i].text;
      stepButtons.forEach((b, j) => b.classList.toggle("active", i === j));
      const tabs = id("steps");
      if (tabs.scrollWidth > tabs.clientWidth) {
        const tab = stepButtons[i];
        tabs.scrollLeft = tab.offsetLeft - tabs.offsetLeft - (tabs.clientWidth - tab.offsetWidth) / 2;
      }
    }
    const atomic = isAtomic(shot());
    $(".bottom").hidden = atomic;
    id("atom-info").hidden = !atomic;
    id("atom-info").classList.toggle("interaction", atomic && shot() !== "atom" && shot() !== "electron");
    if (!atomic) bind(lab ? data.rows : shot() === "resonator" ? demo.weak : demo.rows);
    if (shot() === "experiment" || (lab && demo && data.revision === 0)) {
      fraction = (rows.t[peak] - rows.t[0]) / (rows.t.at(-1) - rows.t[0]);
      playing = !lab;
    } else fraction = 0;
    levels = false;
    id("switch").hidden = !lab;
    id("switch").textContent = "Уровни энергии";
    legend();
    scene?.view(shot(), animate);
    playLabel();
  }
  id("switch").onclick = () => {
    levels = !levels;
    id("switch").textContent = levels ? "Установка" : "Уровни энергии";
    scene?.view(levels ? "levels" : "lab");
    legend();
  };
  id("home").onclick = () => scene?.view(levels ? "levels" : shot());
  function legend() {
    const v = step < 0 ? data.values : demo.values;
    id("legend").textContent = isAtomic(shot())
      ? shot() === "atom"
        ? "Схема атома · размеры условны"
        : "Связанный электрон · по вертикали отложена энергия"
      : levels || shot() === "levels"
        ? "Схема переходов · высота означает энергию"
        : v.cavity
          ? "λ = " + fmt(v.wavelength_nm) + " нм · цвет луча условный"
          : "Без резонатора";
  }
  id("lab").onclick = () => go(-1);
  id("demo").onclick = () => go(0);
  id("prev").onclick = () => go(Math.max(0, step - 1));
  id("next").onclick = () => go(step === lastStep ? -1 : step + 1);
  id("play").onclick = () => {
    if (!playing && (step < 0 ? fraction >= 1 : elapsed >= steps[step].duration)) {
      elapsed = clock = fraction = 0;
    }
    playing = !playing;
    playLabel();
  };
  function seek(x) {
    playing = false;
    playLabel();
    const f = Math.min(1, Math.max(0, x));
    if (step < 0) fraction = f;
    else {
      elapsed = f * steps[step].duration;
      clock = elapsed;
      storyTime();
    }
  }
  id("time").oninput = (e) => seek(Number(e.target.value));
  const graph = id("graph"),
    ctx = graph.getContext("2d");
  function scrub(e) {
    if (step >= 0) go(-1);
    const rect = graph.getBoundingClientRect();
    seek((e.clientX - rect.left) / rect.width);
  }
  graph.onpointerdown = (e) => {
    graph.setPointerCapture(e.pointerId);
    scrub(e);
  };
  graph.onpointermove = (e) => {
    if (graph.hasPointerCapture(e.pointerId)) scrub(e);
  };
  function storyTime() {
    const progress = elapsed / steps[step].duration;
    if (shot() === "resonator") {
      const weak = elapsed < 4;
      const r = weak ? demo.weak : demo.rows;
      if (rows !== r) bind(r);
      fraction = weak ? elapsed / 4 : (elapsed - 4) / 12;
      $("h1").textContent = weak ? "Слабая накачка · ниже порога" : "Сильная накачка · рост мощности";
    } else if (shot() === "experiment") fraction = (rows.t[peak] - rows.t[0]) / (rows.t.at(-1) - rows.t[0]);
    else fraction = progress * (shot() === "levels" ? 0.22 : 1);
  }
  function plot(i) {
    const w = (graph.width = graph.clientWidth * 2),
      h = (graph.height = graph.clientHeight * 2);
    const px = (j) => ((rows.t[j] - rows.t[0]) / (rows.t.at(-1) - rows.t[0])) * w;
    const py = (j) => h - 9 - ((curve[j] - lo) / (hi - lo || 1)) * (h - 20);
    ctx.strokeStyle = "#cbd3d9";
    ctx.beginPath();
    for (let n = 0; n < 5; n++) {
      ctx.moveTo((n * w) / 4, 4);
      ctx.lineTo((n * w) / 4, h);
    }
    ctx.moveTo(0, h - 9);
    ctx.lineTo(w, h - 9);
    ctx.stroke();
    if (threshold >= 0) {
      ctx.strokeStyle = "#bd6322";
      ctx.setLineDash([6, 6]);
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px(threshold), 0);
      ctx.lineTo(px(threshold), h);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.lineWidth = 3.5;
    ctx.strokeStyle = "#185677";
    ctx.beginPath();
    curve.forEach((_, j) => ctx.lineTo(px(j), py(j)));
    ctx.stroke();
    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.fillStyle = "#2b749d18";
    ctx.fill();
    ctx.beginPath();
    ctx.strokeStyle = "#172f44";
    ctx.lineWidth = 2;
    ctx.moveTo(px(i), 0);
    ctx.lineTo(px(i), h);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(px(i), py(i), 7, 0, Math.PI * 2);
    ctx.fillStyle = "#172f44";
    ctx.fill();
  }
  function showAtom(dt) {
    const progress = elapsed / steps[step].duration;
    const atom = atomicFrame(shot(), progress);
    scene?.draw({ dt, clock, playing, atom, key: shot(), changed: previous !== progress });
    if (previous === progress) return;
    previous = progress;
    id("time").value = progress;
    id("stamp").textContent = elapsed.toFixed(1).replace(".", ",") + " с";
    id("caption").textContent = atom.caption;
    const single = atom.key === "atom";
    id("atom-info").classList.toggle("single", single);
    id("phase").textContent = atom.state;
    id("diagram").style.setProperty("--level", atom.position - 1);
    id("balance").textContent = atom.balance;
    id("count-label").textContent = atom.interaction
      ? "Фотонов до и после"
      : single
        ? "Заряд электрона"
        : "Переход";
  }
  function frame(now) {
    const dt = Math.min(0.25, (now - last) / 1000);
    last = now;
    if (playing) {
      const delta = dt * Number(id("rate").value);
      clock += delta;
      if (step < 0) {
        fraction = Math.min(1, fraction + delta / 14);
        if (fraction === 1) {
          playing = false;
          playLabel();
        }
      } else {
        elapsed += delta;
        if (elapsed >= steps[step].duration) go(step === lastStep ? -1 : step + 1);
        if (step >= 0) storyTime();
      }
    }
    if (isAtomic(shot())) {
      showAtom(dt);
      raf = requestAnimationFrame(frame);
      return;
    }
    const p = step < 0 ? data.values : demo.values;
    const t = rows.t[0] + fraction * (rows.t.at(-1) - rows.t[0]),
      i = nearest(rows.t, t);
    const n = [1, 2, 3, 4].map((k) => rows["N" + k][i] / p.density);
    const pump =
      (shot() === "resonator" && rows === demo.weak ? 1e20 : p.pump_rate) *
      (p.pump_profile === "constant" ? 1 : Math.exp(-0.5 * ((t - p.pump_center) / p.pump_sigma) ** 2));
    scene?.draw({
      dt,
      clock,
      key: shot(),
      playing,
      changed: i !== previous,
      pump,
      n,
      cavity: p.cavity,
      s: rows.photon_density?.[i] || 0,
      power: rows.output_power_w?.[i] || 0,
    });
    if (i !== previous || graph.width !== graph.clientWidth * 2) {
      previous = i;
      plot(i);
      [...bars.children].forEach((el, k) => {
        const percent = Math.max(0, n[3 - k] * 100);
        el.querySelector("b").style.width = Math.min(100, percent) + "%";
        el.querySelector("span").textContent =
          (percent > 0 && percent < 0.01 ? "<0,01" : percent.toFixed(2).replace(".", ",")) + " %";
      });
      id("stamp").textContent = fmt(rows.t[i] * 1e6) + " мкс";
      id("power").textContent = rows.output_power_w ? power(curve[i]) : curve[i].toExponential(2);
      id("gain").textContent = rows.net_gain
        ? rows.net_gain[i] > 0
          ? "Усиление выше потерь"
          : "Усиление ≤ потерь"
        : "N₃ − N₂";
    }
    id("time").value = step < 0 ? fraction : elapsed / steps[step].duration;
    raf = requestAnimationFrame(frame);
  }
  reflect(data.values);
  go(step, false);
  raf = requestAnimationFrame(frame);
  return {
    update(next) {
      if (next.revision < revision || next.revision === data.revision) return;
      data = next;
      revision = next.revision;
      id("status").textContent = data.error || "";
      id("apply").disabled = !!data.error || editingExtra;
      if (editingExtra && !data.error) id("status").textContent = "Подтвердите расширенные настройки.";
      if (!data.error) {
        reflect(data.values);
        legend();
        if (step < 0) {
          bind(data.rows);
          fraction = clock = 0;
          playing = true;
          playLabel();
        }
      }
    },
    dispose() {
      cancelAnimationFrame(raf);
      scene?.dispose();
      dialog.close();
      dialog.remove();
    },
  };
}

export default function component({ parentElement, data, setTriggerValue }) {
  const root = parentElement;
  if (!root.laser) root.laser = mount(root, data, (message) => setTriggerValue("action", message));
  else root.laser.update(data);
  return () =>
    requestAnimationFrame(() => {
      if (!root.isConnected && root.laser) {
        root.laser.dispose();
        delete root.laser;
      }
    });
}
