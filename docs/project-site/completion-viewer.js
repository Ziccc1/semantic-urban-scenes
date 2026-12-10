(() => {
  const root = document.querySelector("#ssd-completion");
  let data = window.ssdCompletionData;
  if (!root || !data || !window.projectSite) return;
  const {setPressed} = window.projectSite;
  const find = (selector) => root.querySelector(selector);
  const selector = find("#completion-frame");
  const pattern = find("#completion-pattern");
  const sectorData = window.ssdCompletionSectorData;
  const levels = find("#completion-levels");
  const errors = find(".completion-errors");
  const views = find(".completion-views");
  const map = find("#completion-map");
  const caption = find("#completion-caption");
  const evidence = find("#completion-metrics");
  const chart = find("#completion-chart");
  const caseNote = find("#completion-case-note");
  const studyRows = find("#completion-study-rows");
  const study = find("#completion-study");
  const mapContext = map.getContext("2d");
  if (!mapContext) return;
  const number = new Intl.NumberFormat("zh-CN");
  const count = (value) => number.format(value);
  const percent = (value) => value == null ? "—" : (value * 100).toFixed(2) + "%";
  const level100 = data.pooled[100];
  const sequences = {heavy: "重交通", medium: "中交通", light: "轻交通"};
  const frameName = (frameId) => {
    const [, sequence, frame] = frameId.split("-");
    return `Town10 ${sequences[sequence]} · ${frame}`;
  };
  const states = {input: "稀疏输入", prediction: "模型补全", truth: "真值", errors: "占据误差"};
  const errorDetails = {
    recovered: ["正确补回", "#147864", (item) => item.recovered],
    falsePositive: ["误补", "#ba4831", (item) => item.prediction.fp],
    missed: ["漏补", "#2259b5", (item) => item.prediction.fn],
  };
  const semanticColors = [
    ["道路", "#ff00ff"], ["人行道", "#4b004b"], ["车辆", "#6496f5"],
    ["建筑", "#ffc800"], ["植被", "#00af00"], ["栏杆", "#ff7832"],
    ["地面", "#af004b"], ["行人", "#ff1e1e"], ["杆", "#fff096"], ["其他", "#375a50"],
  ];
  const lines = [
    {name: "输入占据 IoU", color: "#5d6975", value: (row) => row.baseline.iou, dashed: true},
    {name: "补全占据 IoU", color: "#147864", value: (row) => row.prediction.iou},
    {name: "道路 IoU", color: "#8c3787", value: (row) => row.classes.find((item) => item.id === 6).iou},
    {name: "车辆 IoU", color: "#2259b5", value: (row) => row.classes.find((item) => item.id === 10).iou},
  ];
  const highlightedCases = {
    "town10-heavy-000000": {box: [29, 25, 68, 49], feature: "主路和人行道"},
    "town10-light-001200": {box: [31, 109, 11, 14], feature: "真值车辆位置"},
  };
  let level = data.levels[0], view = "prediction", error = "falsePositive", request = 0;
  const images = new Map();

  function legend(element, entries) {
    element.replaceChildren(...entries.map(([label, color]) => {
      const item = document.createElement("li");
      const swatch = document.createElement("span");
      swatch.className = "completion-swatch";
      swatch.style.setProperty("--swatch", color);
      item.append(swatch, label);
      return item;
    }));
  }

  function imageFor(id) {
    if (data === sectorData) id += "-sector";
    if (!images.has(id)) {
      const load = new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = reject;
        image.src = `project-site/assets/ssd-completion/${id}.png?v=1`;
      });
      images.set(id, load.catch((cause) => { images.delete(id); throw cause; }));
    }
    return images.get(id);
  }

  async function drawMap(id) {
    const ticket = ++request;
    const title = view === "errors" ? errorDetails[error][0] : states[view];
    const column = data.views.indexOf(view === "errors" ? error : view);
    const row = data.levels.indexOf(level);
    const [width, height] = data.tile;
    const focus = highlightedCases[id];
    map.setAttribute("aria-label", `${frameName(id)}，保留 ${level}% LiDAR 命中，${title}俯视图`);
    map.setAttribute("aria-busy", "true");
    try {
      const image = await imageFor(id);
      if (ticket !== request) return;
      mapContext.imageSmoothingEnabled = false;
      mapContext.drawImage(image, column * width, row * height, width, height, 0, 0, map.width, map.height);
      if (focus) {
        const box = focus.box.map((value, index) => value * (index % 2 ? map.height / height : map.width / width));
        mapContext.lineWidth = 4;
        mapContext.strokeStyle = "white";
        mapContext.strokeRect(...box);
        mapContext.lineWidth = 2;
        mapContext.strokeStyle = "#1b2c39";
        mapContext.setLineDash([7, 5]);
        mapContext.strokeRect(...box);
        mapContext.setLineDash([]);
      }
      caption.textContent = `俯视 · 51.2 × 51.2 米${focus ? " · 虚线框标出" + focus.feature : ""}`;
    } catch {
      if (ticket !== request) return;
      mapContext.clearRect(0, 0, map.width, map.height);
      caption.textContent = "当前俯视图加载失败，仍可查看实测指标。";
    } finally {
      if (ticket === request) map.removeAttribute("aria-busy");
    }
  }

  function drawChart() {
    const width = chart.clientWidth, height = chart.clientHeight;
    if (!width || !height) return;
    const context = chart.getContext("2d");
    if (!context) return;
    const scale = window.devicePixelRatio || 1;
    chart.width = width * scale;
    chart.height = height * scale;
    context.scale(scale, scale);
    const left = 45, right = width - 24, top = 15, bottom = height - 28;
    const x = (density) => left + (100 - density) / (100 - data.levels.at(-1)) * (right - left);
    const y = (value) => bottom - value * (bottom - top);
    context.font = `12px ${getComputedStyle(root).fontFamily}`;
    context.fillStyle = "#edf3f7";
    context.fillRect(x(level) - 10, top, 20, bottom - top);
    context.textAlign = "right";
    context.textBaseline = "middle";
    for (const tick of [0, .25, .5, .75, 1]) {
      context.fillStyle = "#4c606e";
      context.fillText(Math.round(tick * 100) + "%", left - 9, y(tick));
      context.strokeStyle = "#d7e1e8";
      context.beginPath();
      context.moveTo(left, y(tick));
      context.lineTo(right, y(tick));
      context.stroke();
    }
    context.textAlign = "center";
    context.fillStyle = "#1b2c39";
    for (const density of data.levels) context.fillText(density + "%", x(density), bottom + 15);
    for (const line of lines) {
      const points = data.levels.map((density) => [x(density), y(line.value(data.pooled[density]))]);
      context.beginPath();
      context.strokeStyle = line.color;
      context.lineWidth = 2;
      context.setLineDash(line.dashed ? [5, 4] : []);
      points.forEach(([px, py], index) => index ? context.lineTo(px, py) : context.moveTo(px, py));
      context.stroke();
      context.setLineDash([]);
      context.fillStyle = line.color;
      points.forEach(([px, py]) => {
        context.beginPath();
        context.arc(px, py, 3.5, 0, 2 * Math.PI);
        context.fill();
      });
    }
  }

  function render() {
    const frame = data.frames[selector.selectedIndex];
    const reading = frame.readings[level];
    root.dataset.observationLevel = level;
    setPressed(levels, "level", String(level));
    setPressed(views, "view", view);
    setPressed(errors, "error", error);
    errors.hidden = view !== "errors";
    legend(find("#completion-legend"), view === "errors"
      ? [[errorDetails[error][0], errorDetails[error][1]], ["真值占据轮廓", "#beccd4"], ["无有效体素", "#dce5eb"]]
      : [...(view === "input" ? [["LiDAR 命中", "#175d7a"]] : semanticColors), ["无有效体素", "#dce5eb"]]);
    find("#completion-observations").textContent = `输入命中 ${count(reading.hits)} 个体素`;
    const metrics = [
      ["输入占据 IoU", percent(reading.baseline.iou)],
      ["补全占据 IoU", percent(reading.prediction.iou)],
      ["语义 mIoU", percent(reading.semantic)],
      ["道路 IoU", percent(reading.road)],
      ["车辆 IoU", percent(reading.vehicle)],
    ];
    if (view === "errors") metrics.push([errorDetails[error][0] + "体素", count(errorDetails[error][2](reading))]);
    evidence.replaceChildren(...metrics.map(([label, value]) => {
      const line = document.createElement("div");
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = label;
      dd.textContent = value;
      line.append(dt, dd);
      return line;
    }));
    caseNote.hidden = frame.id !== "town10-light-001200" || level !== 100;
    caseNote.textContent = "道路仍基本对齐，框内的真值车辆在预测中没有匹配的车辆体素。";
    for (const row of studyRows.rows) {
      const density = Number(row.dataset.level);
      const metrics = data.pooled[density];
      row.classList.toggle("is-selected", density === level);
      const values = [...lines.map((line) => percent(line.value(metrics))), count(metrics.prediction.fp)];
      values.forEach((value, index) => { row.cells[index + 1].textContent = value; });
    }
    const half = data.pooled[50];
    if (half) {
      const [, , road, vehicle] = lines;
      const kind = data === sectorData ? "连续遮挡" : "随机缺测";
      find("#completion-study-finding").textContent = `${kind}保留一半命中时，道路 IoU 为 ${percent(road.value(half))}，车辆 IoU 为 ${percent(vehicle.value(half))}。`;
    }
    drawChart();
    drawMap(frame.id);
  }

  find("#completion-headline").textContent = `${percent(level100.baseline.iou)} → ${percent(level100.prediction.iou)}`;
  for (const frame of data.frames) selector.add(new Option(frameName(frame.id), frame.id));
  if (data.levels.length > 1) {
    levels.hidden = study.hidden = false;
    for (const density of data.levels) {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.level = density;
      button.textContent = "保留 " + density + "%";
      levels.append(button);
      const row = studyRows.insertRow();
      row.dataset.level = density;
      const heading = document.createElement("th");
      heading.scope = "row";
      heading.textContent = density + "%";
      row.append(heading);
      for (let index = 0; index <= lines.length; index++) row.insertCell();
    }
    legend(find("#completion-chart-legend"), lines.map(({name, color}) => [name, color]));
    new ResizeObserver(drawChart).observe(chart);
  }
  selector.addEventListener("change", render);
  if (sectorData) {
    find("#completion-pattern-control").hidden = false;
    pattern.addEventListener("change", () => {
      data = pattern.value === "sector" ? sectorData : window.ssdCompletionData;
      render();
    });
  }
  root.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button || !(button.dataset.level || button.dataset.view || button.dataset.error)) return;
    if (button.dataset.level) level = Number(button.dataset.level);
    if (button.dataset.view) view = button.dataset.view;
    if (button.dataset.error) error = button.dataset.error;
    render();
  });
  render();
  root.dataset.ready = "true";
})();
