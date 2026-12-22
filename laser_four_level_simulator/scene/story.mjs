// The first five shots illustrate one bound electron. Only the later shots
// use the simulated populations of the entire active medium.
export const steps = [
  {
    key: "atom",
    name: "Атом",
    duration: 7,
    title: "Связанный электрон",
    text: "Положительное ядро удерживает электрон в атоме. Приблизимся к электрону и проследим, как меняется его энергия.",
  },
  {
    key: "electron",
    name: "Уровни энергии",
    duration: 16,
    title: "Четыре уровня энергии",
    text: "В нашей модели у связанного электрона четыре уровня энергии. Проследим по стрелкам путь от накачки до излучения и возврата в исходное состояние.",
  },
  {
    key: "absorb",
    name: "Поглощение",
    duration: 12,
    title: "Как фотон накачки возбуждает атом",
    text: "Энергия фотона накачки равна разности E₄ − E₁. После поглощения электрон оказывается на E₄ и быстро переходит на E₃, передавая часть энергии среде.",
  },
  {
    key: "spontaneous",
    name: "Спонтанное",
    duration: 10,
    title: "Спонтанное излучение",
    text: "Электрон на E₃ может самопроизвольно перейти на E₂. Атом испускает один фотон с энергией E₃ − E₂. Момент и направление излучения заранее неизвестны.",
  },
  {
    key: "stimulated",
    name: "Вынужденное",
    duration: 11,
    title: "Вынужденное излучение",
    text: "Вернёмся к тому же состоянию E₃. Теперь входящий фотон вызывает переход на E₂. Оба фотона летят в одном направлении с одинаковой частотой и поляризацией.",
  },
  {
    key: "setup",
    name: "Установка",
    duration: 8,
    title: "Как устроен лазер",
    text: "В активной среде таких излучателей много. Накачка снабжает их энергией. Два зеркала возвращают свет в среду, а правое пропускает часть света наружу.",
  },
  {
    key: "levels",
    name: "Инверсия",
    duration: 12,
    title: "От накачки к усилению",
    text: "В нашей модели накачка поднимает частицы с E₁ на E₄. После быстрого перехода на E₃ они накапливаются там. При N₃ > N₂ возникает инверсия. Лазерный переход идёт с E₃ на E₂, затем частицы возвращаются на E₁.",
  },
  {
    key: "resonator",
    name: "Резонатор",
    duration: 16,
    title: "Как возникает генерация",
    text: "Свет многократно проходит через среду. Когда усиление превышает потери, число фотонов растёт. Пик выходной мощности наступает позднее.",
  },
  {
    key: "experiment",
    name: "Опыт",
    duration: 6,
    title: "Что изменится при ослаблении накачки?",
    text: "Сейчас показан максимум мощности. Перейдите в лабораторию и уменьшите G₀ до 1e20. Сравните мощность и населённости при той же концентрации.",
  },
];

export const isAtomic = (key) => ["electron", "atom", "absorb", "spontaneous", "stimulated"].includes(key);

// The four explanations follow the pumping cycle. A highlighted level in
// the overview is distinct from the electron's actual position.
export const levels = [
  {
    symbol: "E₁",
    name: "Основной уровень",
    note: "Электрон начинает цикл здесь. Фотон накачки может поднять его на E₄.",
  },
  {
    symbol: "E₂",
    name: "Нижний лазерный",
    note: "После излучения электрон быстро возвращается с E₂ на E₁. Здесь цикл завершается.",
  },
  {
    symbol: "E₃",
    name: "Верхний лазерный",
    note: "Здесь электрон задерживается. При переходе на E₂ атом испускает фотон.",
  },
  {
    symbol: "E₄",
    name: "Уровень накачки",
    note: "После накачки электрон быстро уходит с E₄ на E₃, передавая часть энергии среде.",
  },
];
export const cycle = [1, 4, 3, 2, 1];
const describe = (level) => levels[level - 1].symbol + " · " + levels[level - 1].name;
const transition = (a, b) => levels[a - 1].symbol + " → " + levels[b - 1].symbol;
function ramp(x) {
  const t = Math.max(0, Math.min(1, x));
  return t * t * (3 - 2 * t);
}

// Continuous positions interpolate the drawing only. The intermediate
// points of the pump arrow are not occupied states.
export function atomicFrame(key, progress) {
  const absorption = key === "absorb";
  const stimulated = key === "stimulated";
  const emission = stimulated || key === "spontaneous";
  const interaction = absorption || emission;
  const incoming = absorption || stimulated;
  const hit = key === "spontaneous" ? 0.32 : stimulated ? 0.42 : 0.36;
  const phase = progress - hit;
  const after = phase >= 0;
  const jump = ramp(phase / (absorption ? 0.24 : stimulated ? 0.16 : 0.18));
  const relax = ramp((progress - (absorption ? 0.7 : 0.77)) / 0.1);
  const position = absorption ? 1 + 3 * jump - relax : emission ? 3 - jump - relax : 1;
  const travelling = incoming && !after;
  const count = travelling ? 1 : emission && after ? (stimulated ? 2 : 1) : 0;
  const closeUp = key === "atom" ? ramp((progress - 0.32) / 0.6) : 1;
  const focus = key === "electron" ? Math.min(3, Math.floor(progress * 4)) : -1;
  let state, caption, balance;
  if (key === "atom") {
    state = "Электрон в атоме";
    caption =
      closeUp < 0.7
        ? "Ядро и электрон имеют противоположные заряды"
        : "Стрелки показывают направление электрического поля электрона";
    balance = "−e";
  } else if (key === "electron") {
    const level = cycle[focus];
    state = describe(level);
    caption = levels[level - 1].note;
    balance = transition(level, cycle[focus + 1]);
  } else {
    balance = absorption ? "1 → 0" : stimulated ? "1 → 2" : "0 → 1";
    const [start, finish, rest] = absorption ? [1, 4, 3] : [3, 2, 1];
    if (!after) {
      state = describe(start);
      caption = absorption
        ? "К атому приближается фотон накачки"
        : stimulated
          ? "К возбуждённому атому приближается один фотон"
          : "Входящего фотона нет. Электрон находится на E₃";
    } else if (jump < 1) {
      state = transition(start, finish);
      caption = absorption
        ? "Атом поглощает фотон накачки и получает энергию E₄ − E₁"
        : stimulated
          ? "Входящий фотон вызывает излучение второго фотона"
          : "Атом самопроизвольно испускает один фотон";
    } else if (relax === 0) {
      state = describe(finish);
      caption = absorption
        ? "Фотон поглощён. На E₄ электрон задерживается ненадолго"
        : stimulated
          ? "Два фотона движутся согласованно"
          : "Фотон уносит энергию E₃ − E₂";
    } else if (relax < 1) {
      state = transition(finish, rest);
      caption = "Быстрый переход без излучения. Энергия передаётся среде";
    } else {
      state = describe(rest);
      caption = absorption
        ? "Электрон на E₃. Теперь возможны два вида излучения"
        : "Электрон вернулся на E₁ и снова может поглотить фотон накачки";
    }
  }
  return {
    key,
    progress,
    phase,
    closeUp,
    position,
    focus,
    jump,
    relax,
    count,
    caption,
    interaction,
    travelling,
    stimulated,
    incomingProgress: Math.min(1, progress / hit),
    outgoingProgress: Math.max(0, phase / (1 - hit)),
    flash: interaction ? Math.exp(-((phase / 0.042) ** 2)) : 0,
    state,
    balance,
  };
}
