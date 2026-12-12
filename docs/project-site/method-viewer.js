(() => {
  const demo = document.querySelector("#method-demo");
  if (!demo) return;
  const {assets, prittiPreview, seamStates, setPressed} = window.projectSite;
  const configurations = {
    ssd: {
      description: "从随机噪声生成 CarlaSC 语义体素。切换种子，观察两份场景的道路线形。",
      states: {
        "44": {label: "种子 44", folder: "scene-scale-diffusion/carla-seed-44", id: "generated", preview: "method-ssd.webp"},
        "7392": {label: "种子 7392", folder: "scene-scale-diffusion/carla-seed-7392", id: "generated", preview: "method-ssd-7392.webp", overhead: true},
      },
    },
    pdd: {
      description: "同一座街区从粗到细。切换或播放三个尺度，观察道路边缘和建筑轮廓如何细化。",
      states: Object.fromEntries([["coarse", "粗尺度"], ["medium", "中尺度"], ["fine", "细尺度"]].map(([id, label]) => [
        id, {label, id, folder: "pdd/carlasc-v3-20261015", preview: `method-pdd-${id}.webp`},
      ])),
    },
    pritti: {
      description: "从街面看建筑、植被和车辆。切换 11227 帧的三个网格状态，观察道路接缝。",
      states: Object.fromEntries(Object.entries(seamStates).map(([id, info]) => [
        id, {label: info.name, mesh: info.mesh},
      ])),
    },
    semcity: {
      description: "从单案例复现到多场景边界、边界修正消融和重复编辑。先选择实验，再切换状态；正式案例会自动聚焦编辑区。",
      cameraDistance: 68,
      links: [
        {href: "SemCity复现与平台接入报告.md", label: "完整复现报告"},
        {href: "SemCity多场景边界与重复编辑实验报告.md", label: "新增实验报告"},
        {href: "../methods/semcity/成果与交接.md", label: "指标与结果图"},
        {href: "../reproduction/semcity/SemCity-repro/repro/README.md", label: "复现控制与证据"},
      ],
      states: {
        generation: {label: "生成 seed 0", folder: "semcity/semkitti-generation-seed-0000", id: "seed-0000", preview: "method-semcity-generation.webp"},
        condition: {label: "修补条件", folder: "semcity/semkitti-00-001335-inpaint", id: "condition", preview: "method-semcity-condition.webp"},
        inpaint0: {label: "修补 seed 0", folder: "semcity/semkitti-00-001335-inpaint", id: "output-seed-0000", preview: "method-semcity-inpaint0.webp"},
        inpaint1: {label: "修补 seed 1", folder: "semcity/semkitti-00-001335-inpaint", id: "output-seed-0001", preview: "method-semcity-inpaint1.webp"},
        inpaint2: {label: "修补 seed 2", folder: "semcity/semkitti-00-001335-inpaint", id: "output-seed-0002", preview: "method-semcity-inpaint2.webp"},
        inpaint3: {label: "修补 seed 3", folder: "semcity/semkitti-00-001335-inpaint", id: "output-seed-0003", preview: "method-semcity-inpaint3.webp"},
        inpaint4: {label: "修补 seed 4", folder: "semcity/semkitti-00-001335-inpaint", id: "output-seed-0004", preview: "method-semcity-inpaint4.webp"},
        formalCondition: {label: "Condition", folder: "semcity/semkitti-08-000285-formal-boundary", id: "condition", preview: "method-semcity-formal-condition.webp", focus: true},
        formalOriginal0: {label: "原版 seed 0", folder: "semcity/semkitti-08-000285-formal-boundary", id: "original-seed-0000", preview: "method-semcity-formal-original-seed-0000.webp", focus: true},
        formalOriginal1: {label: "原版 seed 1", folder: "semcity/semkitti-08-000285-formal-boundary", id: "original-seed-0001", preview: "method-semcity-formal-original-seed-0001.webp", focus: true},
        formalOriginal2: {label: "原版 seed 2", folder: "semcity/semkitti-08-000285-formal-boundary", id: "original-seed-0002", preview: "method-semcity-formal-original-seed-0002.webp", focus: true},
        formalDiffOriginal2: {label: "差异高亮", folder: "semcity/semkitti-08-000285-formal-boundary", id: "diff-original-seed-0002", preview: "method-semcity-formal-diff-original-seed-0002.webp", focus: true, difference: true},
        formalCorrected0: {label: "修正 seed 0", folder: "semcity/semkitti-08-000285-formal-boundary", id: "corrected-seed-0000", preview: "method-semcity-formal-corrected-seed-0000.webp", focus: true},
        formalCorrected1: {label: "修正 seed 1", folder: "semcity/semkitti-08-000285-formal-boundary", id: "corrected-seed-0001", preview: "method-semcity-formal-corrected-seed-0001.webp", focus: true},
        formalCorrected2: {label: "修正 seed 2", folder: "semcity/semkitti-08-000285-formal-boundary", id: "corrected-seed-0002", preview: "method-semcity-formal-corrected-seed-0002.webp", focus: true},
        formalDiffCorrection2: {label: "修正改动高亮", folder: "semcity/semkitti-08-000285-formal-boundary", id: "diff-correction-seed-0002", preview: "method-semcity-formal-diff-correction-seed-0002.webp", focus: true, difference: true},
        sequentialCondition: {label: "Condition", folder: "semcity/semkitti-08-001210-sequential-overlap", id: "condition", preview: "method-semcity-sequential-condition.webp", focus: true},
        sequentialEditA: {label: "第一步 Edit-A", folder: "semcity/semkitti-08-001210-sequential-overlap", id: "edit-a", preview: "method-semcity-sequential-edit-a.webp", focus: true},
        sequentialDirectB: {label: "直接编辑 B", folder: "semcity/semkitti-08-001210-sequential-overlap", id: "direct-b", preview: "method-semcity-sequential-direct-b.webp", focus: true},
        sequentialAThenB: {label: "A → B", folder: "semcity/semkitti-08-001210-sequential-overlap", id: "a-then-b", preview: "method-semcity-sequential-a-then-b.webp", focus: true},
        sequentialDiffOrder: {label: "顺序差异高亮", folder: "semcity/semkitti-08-001210-sequential-overlap", id: "diff-order", preview: "method-semcity-sequential-diff-order.webp", focus: true, difference: true},
        sequentialDiffSecond: {label: "第二步改写高亮", folder: "semcity/semkitti-08-001210-sequential-overlap", id: "diff-second-edit", preview: "method-semcity-sequential-diff-second-edit.webp", focus: true, difference: true},
      },
      groups: {
        baseline: {label: "基础复现", states: ["generation", "condition", "inpaint0", "inpaint1", "inpaint2", "inpaint3", "inpaint4"],
          title: "基础复现 · 完整生成与指定区域重生成", note: "这一组先确认模型具备两项基本能力：从零生成完整的三维语义城市，以及只重新生成红框内的内容。五个结果来自不同的随机起点，用来观察同一编辑要求可能产生的多种合理结果。",
          metrics: [["完整生成结果", "815 个"], ["同条件重复生成", "5 次"], ["红框外误改", "0"], ["重建语义准确度", "80.351%"]]},
        sc2: {label: "SC-2 多场景边界", states: ["formalCondition", "formalOriginal0", "formalOriginal1", "formalOriginal2", "formalDiffOriginal2"],
          title: "SC-2 · 多场景局部编辑是否可靠", note: "SemCity 能把改动严格限制在红框内。360 次局部生成全部成功，红框外没有体素被误改。点击“差异高亮”，可以直接看到本次编辑新增、删除或改变类别的体素。",
          metrics: [["成功生成", "360/360"], ["覆盖场景区域", "15 块"], ["红框外误改", "0"], ["道路边界语义重合", "0.6293"]]},
        sc3: {label: "SC-3 修正消融", states: ["formalOriginal2", "formalCorrected2", "formalDiffCorrection2"],
          title: "SC-3 · 简单边界修正是否有效", note: "用周围类别填补边界空洞没有改善生成结果，反而使占用和语义准确度同时下降。点击“修正改动高亮”，可以看到这一步实际修改了哪些体素。",
          metrics: [["发生边界修正", "216/360"], ["红框外误改", "0"], ["占用准确度变化", "−0.0174"], ["语义准确度变化", "−0.0099"]]},
        sc4: {label: "SC-4 重复编辑", states: ["sequentialCondition", "sequentialEditA", "sequentialDirectB", "sequentialAThenB", "sequentialDiffOrder", "sequentialDiffSecond"],
          title: "SC-4 · 重复编辑是否受先后顺序影响", note: "SemCity 能保证蓝框和红框以外的区域不被修改，但当两次编辑区域发生重叠时，先后顺序会影响最终结果。蓝框表示第一次允许修改的区域，红框表示第二次允许修改的区域。点击“顺序差异高亮”，可以查看第二次编辑范围内真正不同的体素。",
          metrics: [["实验完成", "72/72 组"], ["两个框外误改", "0"], ["重叠区平均被改写", "5.22%"], ["语义准确度平均下降", "0.0478"]]},
      },
    },
  };
  const methods = demo.querySelector(".method-list");
  const ssdModes = demo.querySelector("#ssd-modes");
  const ssdCompletion = demo.querySelector("#ssd-completion");
  const sceneGroup = demo.querySelector("#method-scene");
  const description = demo.querySelector("#method-description");
  const experiments = demo.querySelector("#method-experiments");
  const summary = demo.querySelector("#method-summary");
  const evidence = demo.querySelector("#method-evidence");
  const chart = demo.querySelector("#method-chart");
  const panel = demo.querySelector(".method-visual");
  const fallback = demo.querySelector("#method-preview");
  const voxels = demo.querySelector("#voxel-scene");
  const primitives = demo.querySelector("#primitive-scene");
  const pending = demo.querySelector(".method-pending");
  const toolbar = demo.querySelector(".method-toolbar");
  const options = demo.querySelector(".method-states");
  const street = demo.querySelector("#method-street");
  const oblique = demo.querySelector("#method-oblique");
  const top = demo.querySelector("#method-top");
  const focus = demo.querySelector("#method-focus");
  const play = demo.querySelector("#method-play");
  const status = demo.querySelector("#method-status");
  const links = demo.querySelector("#method-links");
  const homeCamera = {azimuth: -1.02, elevation: .72, distance: 77, top: false};
  const camera = {...homeCamera};
  const carlaBounds = {grid_min_xyz: [-25.6, -25.6, -2], extent_xyz: [51.2, 51.2, 3]};
  const selected = {ssd: "44", pdd: "coarse", pritti: "original", semcity: "formalCondition"};
  const selectedGroup = {semcity: "sc2"};
  const query = new URLSearchParams(location.search);
  const requestedMethod = query.get("method");
  const requestedExperiment = query.get("experiment");
  const requestedState = query.get("state");
  if (configurations.semcity.groups[requestedExperiment]) selectedGroup.semcity = requestedExperiment;
  if (configurations.semcity.states[requestedState]) selected.semcity = requestedState;
  const initialGroup = configurations.semcity.groups[selectedGroup.semcity];
  if (!initialGroup.states.includes(selected.semcity)) selected.semcity = initialGroup.states[0];
  const voxelCache = new Map();
  const manifestCache = new Map();
  let method = configurations[requestedMethod] ? requestedMethod : "ssd";
  let request = 0, active = false, live = false, fromAbove = false;
  let ssdMode = "completion";
  let meshCamera = "street";
  let mesh, renderer, libraries, frame = 0, playing = false, playbackToken = 0;
  let currentScene, focused = false;

  const chosen = () => configurations[method].states[selected[method]];
  const sample = (item) => new URL("../examples/" + item.folder + "/", location.href);

  const evidenceData = {
    baseline: {
      kind: "progress", title: "基础复现完成度",
      note: "完整生成、固定条件重生成和保护区检查均已完成；进度条同时保留实际数量和指标值。",
      rows: [
        ["正式生成", "815 / 815", 100], ["固定条件重生成", "5 / 5", 100],
        ["保护区域保持不变", "100%", 100], ["重建语义准确度", "80.351%", 80.351],
      ],
    },
    sc2: {
      kind: "grouped", title: "不同场景中的局部编辑质量",
      note: "柱越高，生成结果与真实场景越接近。道路边界的语义重合度最高，达到 0.6293。",
      legend: [["occupancy", "占用重合度"], ["semantic", "语义重合度"]],
      rows: [
        ["道路·边界", 0.8197, 0.6293], ["道路·对照", 0.3491, 0.2361],
        ["建筑·边界", 0.5018, 0.2406], ["建筑·对照", 0.5004, 0.3748],
        ["混合·边界", 0.5677, 0.3567], ["混合·对照", 0.3745, 0.2385],
      ],
    },
    sc3: {
      kind: "delta", title: "边界修正前后的总体变化",
      note: "两项指标都落在零线左侧，说明简单边界填补没有带来提升。",
      rows: [["占用准确度", -0.0174, 0.02], ["语义准确度", -0.0099, 0.02]],
    },
    sc4: {
      kind: "sequential", title: "直接编辑与连续编辑的总体对比",
      note: "两个编辑区域相离时结果基本稳定；发生重叠后，先后顺序会降低语义准确度。",
      legend: [["direct", "直接编辑 B"], ["sequential", "先 A 后 B"]],
      rows: [["两区域相离", 0.4732, 0.4813], ["两区域重叠", 0.3779, 0.3301]],
    },
  };

  function syncDeepLink() {
    const url = new URL(location.href);
    url.searchParams.set("method", method);
    if (method === "semcity") {
      url.searchParams.set("experiment", selectedGroup.semcity);
      url.searchParams.set("state", selected.semcity);
    } else {
      url.searchParams.delete("experiment");
      url.searchParams.delete("state");
    }
    history.replaceState(null, "", url);
  }

  function tell(message) {
    status.textContent = message;
    status.hidden = !message;
  }

  function draw() {
    if (!voxels.hidden) renderer?.draw(camera, false);
  }

  function showMedia(kind) {
    fallback.hidden = kind !== "image";
    voxels.hidden = kind !== "voxels";
    primitives.hidden = kind !== "primitives";
    pending.hidden = kind !== "pending";
    live = kind === "voxels" || kind === "primitives";
    street.hidden = oblique.hidden = method !== "pritti";
    top.hidden = !live && method !== "pritti";
    play.hidden = !live;
    focus.hidden = kind !== "voxels" || !chosen().focus;
    if (!live) delete panel.dataset.renderedState;
  }

  async function json(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error("找不到场景文件");
    return response.json();
  }

  function cached(cache, key, load) {
    if (!cache.has(key)) cache.set(key, load().catch((error) => { cache.delete(key); throw error; }));
    return cache.get(key);
  }

  async function readVoxels(item) {
    libraries ??= Promise.all([import("../../methods/pdd/preview/renderer.js"), import("../../methods/pdd/preview/model.js")]);
    const [{Renderer}, {prepareVoxels, resourceURL}] = await libraries;
    const root = sample(item);
    const manifest = await cached(manifestCache, root.href, () => json(new URL("manifest.json", root)));
    const state = manifest.states.find((entry) => entry.id === item.id && entry.format === "voxel_points_json");
    if (!state) throw new Error("样例缺少所选体素状态");
    const prepared = await cached(voxelCache, resourceURL(state.path, root).href, async () => {
      const data = await json(resourceURL(state.path, root));
      const labels = new Map((state.labels ?? manifest.labels).map((label) => [label.id, label]));
      return prepareVoxels(data, labels, manifest.coordinates ?? carlaBounds);
    });
    return {Renderer, prepared, regions: manifest.regions?.filter(region => region.role === "mask") ?? []};
  }

  function boundsCenter(regions) {
    if (!regions.length) return null;
    const minimum = [0, 1, 2].map(axis => Math.min(...regions.map(region => region.min_xyz[axis])));
    const maximum = [0, 1, 2].map(axis => Math.max(...regions.map(region => region.max_xyz[axis])));
    return minimum.map((value, axis) => (value + maximum[axis]) / 2);
  }

  function applyVoxelCamera(useFocus) {
    if (!currentScene) return;
    focused = Boolean(useFocus && currentScene.regions.length);
    camera.target = focused ? boundsCenter(currentScene.regions) : currentScene.prepared.center;
    camera.distance = focused ? 12 : configurations[method].cameraDistance ?? homeCamera.distance;
    focus.hidden = !currentScene.item.focus;
    focus.setAttribute("aria-pressed", String(focused));
    focus.textContent = focused ? "查看全景" : "聚焦编辑区";
    changeCamera(false);
  }

  function chartLegend(items) {
    return `<div class="chart-legend">${items.map(([className, label]) =>
      `<span><i class="${className}"></i>${label}</span>`).join("")}</div>`;
  }

  function groupedChart(data) {
    const columns = data.rows.map(([label, first, second]) =>
      `<div class="chart-group"><div class="chart-bars">
        <div class="chart-bar occupancy" style="--bar:${first * 100}%"><b>${first.toFixed(4)}</b></div>
        <div class="chart-bar semantic" style="--bar:${second * 100}%"><b>${second.toFixed(4)}</b></div>
      </div><span>${label.replace("·", "<br>")}</span></div>`).join("");
    return `${chartLegend(data.legend)}<div class="chart-scroll"><div class="grouped-chart" role="img" aria-label="${data.note}">${columns}</div></div>`;
  }

  function sequentialChart(data) {
    const columns = data.rows.map(([label, direct, sequential]) =>
      `<div class="chart-group"><div class="chart-bars">
        <div class="chart-bar direct" style="--bar:${direct * 100}%"><b>${direct.toFixed(4)}</b></div>
        <div class="chart-bar sequential" style="--bar:${sequential * 100}%"><b>${sequential.toFixed(4)}</b></div>
      </div><span>${label}</span></div>`).join("");
    return `${chartLegend(data.legend)}<div class="sequential-layout"><div class="grouped-chart sequential-chart" role="img" aria-label="${data.note}">${columns}</div>
      <div class="chart-findings">
        <div class="is-stable"><span>相离编辑</span><strong>+0.0082</strong><small>语义准确度基本稳定</small></div>
        <div class="is-negative"><span>重叠编辑</span><strong>−0.0478</strong><small>先后顺序造成下降</small></div>
        <div><span>重叠区域</span><strong>5.22%</strong><small>被第二次编辑改写</small></div>
      </div></div>`;
  }

  function renderEvidence(groupKey) {
    const data = evidenceData[groupKey];
    evidence.hidden = method !== "semcity" || !data;
    if (!data) { chart.replaceChildren(); return; }
    let body = "";
    if (data.kind === "progress") {
      body = `<div class="progress-chart" role="img" aria-label="${data.note}">${data.rows.map(([label, value, width]) =>
        `<div class="progress-row"><div><span>${label}</span><strong>${value}</strong></div><i><b style="width:${width}%"></b></i></div>`).join("")}</div>`;
    } else if (data.kind === "grouped") body = groupedChart(data);
    else if (data.kind === "delta") {
      body = `<div class="delta-key"><span>下降</span><i></i><span>0</span></div><div class="delta-chart" role="img" aria-label="${data.note}">${data.rows.map(([label, value, scale]) =>
        `<div class="delta-row"><span>${label}</span><div class="delta-track"><i style="width:${Math.abs(value / scale) * 50}%"></i></div><strong>${value.toFixed(4).replace("-", "−")}</strong></div>`).join("")}</div>`;
    } else if (data.kind === "sequential") body = sequentialChart(data);
    chart.innerHTML = `<header><h3>${data.title}</h3><p>${data.note}</p></header>${body}`;
  }

  function renderSummary(item = chosen()) {
    const groups = configurations[method].groups;
    const group = groups?.[selectedGroup[method]];
    experiments.hidden = !groups;
    summary.hidden = !group;
    renderEvidence(selectedGroup[method]);
    if (!group) return;
    summary.innerHTML = `<h3>${group.title}</h3><p>${group.note}</p><dl>${group.metrics.map(([label, value]) =>
      `<div><dt>${label}</dt><dd>${value}</dd></div>`).join("")}</dl>${item.difference ?
      `<div class="difference-legend" aria-label="差异颜色"><span><i style="background:#17a673"></i>新增</span><span><i style="background:#d1495b"></i>删除</span><span><i style="background:#f4b400"></i>类别变化</span></div>` : ""}`;
  }

  function renderStateOptions() {
    const group = configurations[method].groups?.[selectedGroup[method]];
    const entries = Object.entries(configurations[method].states)
      .filter(([key]) => !group || group.states.includes(key));
    options.innerHTML = entries.map(([key, item]) =>
      `<button type="button" data-state="${key}">${item.label}</button>`).join("");
    setPressed(options, "state", selected[method]);
  }

  function reflectTop(topView) {
    fromAbove = topView;
    top.setAttribute("aria-pressed", String(topView));
    top.textContent = topView ? "斜视" : "俯视";
  }

  function changeCamera(topView) {
    reflectTop(topView);
    camera.top = topView;
    draw();
  }

  function refreshPreview(item) {
    const preview = item.mesh ? prittiPreview(selected.pritti, meshCamera ?? "street") : item.preview ? assets + item.preview : null;
    const description = item.mesh ? {street: "街面正视", oblique: "斜视", top: "俯视"}[meshCamera ?? "street"]
      : item.overhead ? "俯视图" : "场景预览";
    if (preview) fallback.src = preview;
    else fallback.removeAttribute("src");
    fallback.alt = methods.querySelector('[aria-pressed="true"]').textContent + " · " + item.label + " · " + description;
  }

  function setMeshCamera(name, apply = true) {
    meshCamera = name;
    street.setAttribute("aria-pressed", String(name === "street"));
    oblique.setAttribute("aria-pressed", String(name === "oblique"));
    top.setAttribute("aria-pressed", String(name === "top"));
    top.textContent = "俯视";
    if (apply) {
      mesh?.preset(name);
      refreshPreview(chosen());
    }
  }

  function stop() {
    playbackToken++;
    playing = false;
    cancelAnimationFrame(frame);
    play.setAttribute("aria-pressed", "false");
    play.textContent = method === "pdd" ? "播放三尺度" : "自动旋转";
  }

  async function renderScene() {
    if (sceneGroup.hidden) return;
    const ticket = ++request;
    const item = chosen();
    panel.dataset.requestedState = selected[method];
    setPressed(options, "state", selected[method]);
    renderSummary(item);
    refreshPreview(item);
    links.replaceChildren();
    const link = document.createElement("a");
    link.href = item.mesh ? "workbench.html?case=11227&state=" + selected[method] : new URL("manifest.json", sample(item));
    link.textContent = item.mesh ? "查看接缝证据" : "查看样例数据";
    links.append(link);
    for (const extra of configurations[method].links ?? []) {
      const evidence = document.createElement("a");
      evidence.href = extra.href;
      evidence.textContent = extra.label;
      links.append(evidence);
    }
    if (!active) return;
    if (location.protocol === "file:") {
      showMedia(item.preview || item.mesh ? "image" : "pending");
      tell("通过本地静态服务打开页面可操作三维场景。");
      return;
    }
    panel.setAttribute("aria-busy", "true");
    try {
      if (item.mesh) {
        if (!mesh) {
          mesh = window.createProjectMeshViewer(primitives, window.sceneCases.centerline, {
            fitWide: true, requireFocusForZoom: true,
          });
          mesh.preset(meshCamera ?? "street");
        }
        const data = await mesh.load(item.mesh);
        if (ticket !== request) return;
        showMedia("primitives");
        mesh.show(data);
      } else {
        const {Renderer, prepared, regions} = await readVoxels(item);
        if (ticket !== request) return;
        renderer ??= new Renderer(voxels, {shaded: true, background: [.949, .963, .973]});
        renderer.setData(prepared);
        renderer.setRegions(regions);
        currentScene = {prepared, regions, item};
        showMedia("voxels");
        applyVoxelCamera(Boolean(item.focus));
      }
      panel.dataset.renderedState = panel.dataset.requestedState;
      tell("");
    } catch (error) {
      if (ticket !== request) return;
      stop();
      showMedia(item.preview || item.mesh ? "image" : "pending");
      tell(`${item.preview || item.mesh ? "三维暂时无法加载，已显示该状态的预览。" : "真实结果包尚未安装。"}${error.message ? " " + error.message : ""}`);
    } finally {
      if (ticket === request) panel.removeAttribute("aria-busy");
    }
  }

  function showMethodPanel() {
    const hasCompletion = method === "ssd" && ssdCompletion.dataset.ready === "true";
    const showCompletion = hasCompletion && ssdMode === "completion";
    ssdModes.hidden = !hasCompletion;
    setPressed(ssdModes, "mode", ssdMode);
    ssdCompletion.hidden = !showCompletion;
    sceneGroup.hidden = showCompletion;
    if (showCompletion) {
      ++request;
      panel.removeAttribute("aria-busy");
    }
  }

  function selectMethod(id) {
    method = id;
    syncDeepLink();
    stop();
    panel.dataset.method = id;
    setPressed(methods, "method", id);
    showMethodPanel();
    toolbar.hidden = !configurations[id];
    description.hidden = false;
    description.textContent = configurations[id].description;
    links.hidden = false;
    const groups = configurations[id].groups;
    experiments.hidden = !groups;
    experiments.innerHTML = groups ? Object.entries(groups).map(([key, group]) =>
      `<button type="button" data-experiment="${key}">${group.label}</button>`).join("") : "";
    if (groups) setPressed(experiments, "experiment", selectedGroup[id]);
    renderStateOptions();
    renderSummary();
    showMedia(chosen().preview || chosen().mesh ? "image" : "pending");
    tell("");
    if (method === "pritti") setMeshCamera("street");
    else {
      Object.assign(camera, homeCamera, {distance: configurations[id].cameraDistance ?? homeCamera.distance});
      changeCamera(false);
    }
    renderScene();
  }

  async function playScales(token) {
    for (const id of Object.keys(configurations.pdd.states)) {
      if (token !== playbackToken) return;
      selected.pdd = id;
      await renderScene();
      await new Promise((resolve) => setTimeout(resolve, 1200));
    }
    if (token === playbackToken) stop();
  }

  function orbit() {
    if (method === "pritti") {
      if (meshCamera === "top") setMeshCamera("street");
      setMeshCamera(null, false);
    } else if (fromAbove) changeCamera(false);
    let prior;
    function animate(now) {
      const delta = Math.min(now - (prior ?? now), 40) * .00037;
      prior = now;
      if (method === "pritti") mesh.spin(delta);
      else { camera.azimuth += delta; draw(); }
      frame = requestAnimationFrame(animate);
    }
    frame = requestAnimationFrame(animate);
  }

  methods.addEventListener("click", (event) => {
    const button = event.target.closest("[data-method]");
    if (!button || button.dataset.method === method) return;
    active = true;
    selectMethod(button.dataset.method);
  });
  ssdModes.addEventListener("click", (event) => {
    const button = event.target.closest("[data-mode]");
    if (!button || button.dataset.mode === ssdMode) return;
    stop();
    ssdMode = button.dataset.mode;
    showMethodPanel();
    renderScene();
  });
  experiments.addEventListener("click", (event) => {
    const button = event.target.closest("[data-experiment]");
    if (!button) return;
    const group = configurations[method].groups?.[button.dataset.experiment];
    if (!group) return;
    stop();
    selectedGroup[method] = button.dataset.experiment;
    if (!group.states.includes(selected[method])) selected[method] = group.states[0];
    syncDeepLink();
    setPressed(experiments, "experiment", selectedGroup[method]);
    renderStateOptions();
    renderScene();
  });
  options.addEventListener("click", (event) => {
    const button = event.target.closest("[data-state]");
    if (!button) return;
    stop();
    selected[method] = button.dataset.state;
    syncDeepLink();
    renderScene();
  });
  street.addEventListener("click", () => { stop(); setMeshCamera("street"); });
  oblique.addEventListener("click", () => { stop(); setMeshCamera("oblique"); });
  top.addEventListener("click", () => {
    stop();
    if (method === "pritti") setMeshCamera("top");
    else changeCamera(!fromAbove);
  });
  focus.addEventListener("click", () => { stop(); applyVoxelCamera(!focused); });
  play.addEventListener("click", () => {
    if (playing) { stop(); return; }
    playing = true;
    play.setAttribute("aria-pressed", "true");
    play.textContent = "暂停";
    if (method === "pdd") playScales(++playbackToken);
    else orbit();
  });

  function rotate(dx, dy) {
    camera.azimuth += dx;
    camera.elevation = Math.max(.13, Math.min(1.49, camera.elevation + dy));
    changeCamera(false);
  }
  function zoom(factor) {
    camera.distance = Math.max(5, Math.min(180, camera.distance * factor));
    draw();
  }
  let pointer;
  voxels.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    pointer = [event.clientX, event.clientY];
    voxels.setPointerCapture(event.pointerId);
    voxels.focus({preventScroll: true});
  });
  voxels.addEventListener("pointermove", (event) => {
    if (!pointer) return;
    rotate((pointer[0] - event.clientX) * .008, (event.clientY - pointer[1]) * .008);
    pointer = [event.clientX, event.clientY];
  });
  voxels.addEventListener("lostpointercapture", () => { pointer = null; });
  voxels.addEventListener("wheel", (event) => {
    if (document.activeElement !== voxels) return;
    event.preventDefault();
    zoom(Math.exp(event.deltaY * .001));
  }, {passive: false});
  voxels.addEventListener("keydown", (event) => {
    const actions = {
      ArrowLeft: () => rotate(-.12, 0), ArrowRight: () => rotate(.12, 0),
      ArrowUp: () => rotate(0, .1), ArrowDown: () => rotate(0, -.1),
      "+": () => zoom(.9), "=": () => zoom(.9), "-": () => zoom(1.11),
      Home: () => {
        Object.assign(camera, homeCamera);
        applyVoxelCamera(Boolean(chosen().focus));
      },
    };
    const action = Object.hasOwn(actions, event.key) && actions[event.key];
    if (!action) return;
    event.preventDefault();
    action();
  });
  primitives.addEventListener("pointermove", (event) => {
    if (event.buttons === 1 && meshCamera) setMeshCamera(null, false);
  });
  primitives.addEventListener("keydown", (event) => {
    if (event.key.startsWith("Arrow")) setMeshCamera(null, false);
    if (event.key === "Home") setMeshCamera("street", false);
  });
  for (const canvas of [voxels, primitives]) {
    canvas.addEventListener("pointerdown", stop);
    canvas.addEventListener("keydown", stop);
    canvas.addEventListener("webglcontextlost", (event) => {
      event.preventDefault();
      stop();
      showMedia("image");
      tell("三维视图已中断。刷新页面可重新加载。");
    });
  }
  new ResizeObserver(draw).observe(voxels);
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) { stop(); return; }
    if (active) return;
    active = true;
    renderScene();
  }, {rootMargin: "160px"}).observe(panel);
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
  selectMethod(method);
})();
