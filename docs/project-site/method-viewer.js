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
      description: "生成 SemanticKITTI 语义体素，并修补固定区域。切换状态，观察红框内的变化。",
      cameraDistance: 68,
      links: [
        {href: "SemCity复现与平台接入报告.md", label: "完整复现报告"},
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
      },
    },
  };
  const methods = demo.querySelector(".method-list");
  const ssdModes = demo.querySelector("#ssd-modes");
  const ssdCompletion = demo.querySelector("#ssd-completion");
  const sceneGroup = demo.querySelector("#method-scene");
  const description = demo.querySelector("#method-description");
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
  const play = demo.querySelector("#method-play");
  const status = demo.querySelector("#method-status");
  const links = demo.querySelector("#method-links");
  const homeCamera = {azimuth: -1.02, elevation: .72, distance: 77, top: false};
  const camera = {...homeCamera};
  const carlaBounds = {grid_min_xyz: [-25.6, -25.6, -2], extent_xyz: [51.2, 51.2, 3]};
  const selected = {ssd: "44", pdd: "coarse", pritti: "original", semcity: "generation"};
  const voxelCache = new Map();
  const manifestCache = new Map();
  let method = "ssd", request = 0, active = false, live = false, fromAbove = false;
  let ssdMode = "completion";
  let meshCamera = "street";
  let mesh, renderer, libraries, frame = 0, playing = false, playbackToken = 0;

  const chosen = () => configurations[method].states[selected[method]];
  const sample = (item) => new URL("../examples/" + item.folder + "/", location.href);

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
      const labels = new Map(manifest.labels.map((label) => [label.id, label]));
      return prepareVoxels(data, labels, manifest.coordinates ?? carlaBounds);
    });
    return {Renderer, prepared, regions: manifest.regions?.filter(region => region.role === "mask") ?? []};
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
        camera.target = prepared.center;
        showMedia("voxels");
        draw();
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
    stop();
    panel.dataset.method = id;
    setPressed(methods, "method", id);
    showMethodPanel();
    toolbar.hidden = !configurations[id];
    description.hidden = false;
    description.textContent = configurations[id].description;
    links.hidden = false;
    options.innerHTML = Object.entries(configurations[id].states).map(([key, item]) =>
      `<button type="button" data-state="${key}">${item.label}</button>`).join("");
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
  options.addEventListener("click", (event) => {
    const button = event.target.closest("[data-state]");
    if (!button) return;
    stop();
    selected[method] = button.dataset.state;
    renderScene();
  });
  street.addEventListener("click", () => { stop(); setMeshCamera("street"); });
  oblique.addEventListener("click", () => { stop(); setMeshCamera("oblique"); });
  top.addEventListener("click", () => {
    stop();
    if (method === "pritti") setMeshCamera("top");
    else changeCamera(!fromAbove);
  });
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
    camera.distance = Math.max(20, Math.min(180, camera.distance * factor));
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
        Object.assign(camera, homeCamera, {distance: configurations[method].cameraDistance ?? homeCamera.distance});
        changeCamera(false);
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
