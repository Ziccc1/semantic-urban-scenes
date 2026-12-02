(() => {
  const {assets, prittiPreview, seamStates, candidateStates, candidateView, metricsHTML, formatMeters, escape, setPressed} = window.projectSite;
  const evidence = window.sceneCases;
  const root = document.querySelector("#bench");
  const query = new URLSearchParams(window.location.search);
  const validCases = ["11227", ...Object.keys(evidence.candidates), ...Object.keys(evidence.abc), "batch"];
  const frame = validCases.includes(query.get("case")) ? query.get("case") : "11227";
  document.querySelectorAll(".case-nav a").forEach((link) => {
    if (link.getAttribute("href") === "?case=" + frame) link.setAttribute("aria-current", "page");
  });
  function updateQuery(values) {
    Object.entries(values).forEach(([name, value]) => {
      if (value === "") query.delete(name);
      else query.set(name, value);
    });
    query.set("case", frame);
    if (window.location.protocol !== "file:") history.replaceState(null, "", "?" + query.toString());
  }

  function showSeam() {
    let state = Object.hasOwn(seamStates, query.get("state")) ? query.get("state") : "original";
    let camera = "street";
    let viewer, meshActive = false, request = 0, showPath = false;
    root.innerHTML = `<h2 class="bench-title">11227 帧 · 网格接缝</h2>
    <div class="bench-grid">
      <div class="bench-main">
        <div class="visual-head"><span class="meta">KITTI-360 · FRAME 11227</span><span class="line-key">X = 64 m</span></div>
        <div class="mesh-stage">
          <img src="${prittiPreview(state, camera)}" alt="11227 帧的街面正视网格预览">
          <canvas hidden tabindex="0" aria-label="11227 帧三维网格。方向键转动，加减键缩放，Home 回到街面正视。"></canvas>
        </div>
        <p class="mesh-flags" role="status"></p>
        <div class="switcher" role="group" aria-label="网格状态">
          ${Object.entries(seamStates).map(([id, item]) => `<button type="button" data-state="${id}">${item.name}</button>`).join("")}
        </div>
        <div class="view-controls" role="group" aria-label="三维相机与叠加图层">
          <button type="button" id="mesh-toggle" aria-pressed="false">加载三维</button>
          <button type="button" data-camera="street">街面正视</button>
          <button type="button" data-camera="oblique">斜视</button>
          <button type="button" data-camera="top">俯视</button>
          <button type="button" data-camera="close">接缝近景</button>
          <button type="button" data-camera="reset" hidden>复位</button>
          <button type="button" id="centerline-toggle" aria-pressed="false">显示中心线</button>
        </div>
      </div>
      <aside class="bench-evidence">
        <h3 id="mesh-state-name"></h3><p id="mesh-note" aria-live="polite"></p>
        <figure id="bench-centerline" hidden>
          <a href="${assets}11227-centerline.webp"><img src="${assets}11227-centerline.webp" alt="中心线路径越过接缝并抵达 X = 96 m"></a>
          <figcaption>保存的中心线路径 · 384 个采样点</figcaption>
        </figure>
        <figure><a href="${assets}11227-height-profile.webp"><img src="${assets}11227-height-profile.webp" alt="Y = −12.25 m 处的对齐前后道路高程剖面"></a>
          <figcaption>高程剖面 · Y = −12.25 m</figcaption>
        </figure>
        <div class="text-links">
          <a id="mesh-download" download>下载当前 PLY</a>
          <a href="pritti-evidence/pritti-outpaint/seam-11227/visualizations/seed_0/centerlines_0.npz" download>下载中心线数据</a>
          <a href="PrITTI复现与批量接缝修复报告.md">实验报告</a>
        </div>
      </aside>
    </div>`;
    const image = root.querySelector(".mesh-stage img");
    const canvas = root.querySelector("canvas");
    const status = root.querySelector('[role="status"]');
    const toggle = root.querySelector("#mesh-toggle");

    function update() {
      const info = seamStates[state];
      image.src = prittiPreview(state, camera);
      image.alt = "11227 帧" + info.name + " · " +
        {street: "街面正视", oblique: "斜视", top: "俯视", close: "接缝近景"}[camera];
      root.querySelector("#mesh-state-name").textContent = info.name;
      root.querySelector("#mesh-note").textContent = info.note;
      const download = root.querySelector("#mesh-download");
      download.href = info.mesh;
      download.textContent = info.mesh.endsWith(".gz") ? "下载当前 PLY（gzip）" : "下载当前 PLY";
      setPressed(root, "state", state);
      setPressed(root, "camera", camera);
    }

    function displayStatic(message) {
      meshActive = false;
      request++;
      image.hidden = false;
      canvas.hidden = true;
      root.querySelector('[data-camera="reset"]').hidden = true;
      toggle.setAttribute("aria-pressed", "false");
      toggle.textContent = "加载三维";
      status.textContent = message;
      update();
    }
    async function loadMesh() {
      const loading = ++request;
      status.textContent = "正在读取当前状态的网格…";
      try {
        if (window.location.protocol === "file:") {
          throw new Error("通过本地静态服务打开页面即可加载三维；当前显示同视角图片。");
        }
        viewer ??= window.createProjectMeshViewer(canvas, evidence.centerline);
        const mesh = await viewer.load(seamStates[state].mesh);
        if (loading !== request) return;
        canvas.hidden = false;
        image.hidden = true;
        root.querySelector('[data-camera="reset"]').hidden = false;
        viewer.show(mesh);
        viewer.centerline(showPath);
        status.textContent = "拖动旋转，滚轮缩放。方向键与加减键也可操作。视图隐藏地面挤出侧壁。";
      } catch (error) {
        if (loading !== request) return;
        displayStatic(window.location.protocol === "file:" ? error.message : "三维加载失败，已切换到同视角图片。");
      }
    }
    root.addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button) return;
      if (button.dataset.state) {
        state = button.dataset.state;
        updateQuery({state});
        update();
        if (meshActive) loadMesh();
      } else if (button.dataset.camera) {
        camera = button.dataset.camera === "reset" ? "street" : button.dataset.camera;
        update();
        viewer?.preset(camera);
      } else if (button === toggle) {
        if (meshActive) {
          updateQuery({view: ""});
          displayStatic("同视角静态预览");
        } else {
          updateQuery({view: "3d"});
          meshActive = true;
          toggle.setAttribute("aria-pressed", "true");
          toggle.textContent = "返回静态图";
          loadMesh();
          viewer?.preset(camera);
        }
      } else if (button.id === "centerline-toggle") {
        showPath = !showPath;
        button.setAttribute("aria-pressed", String(showPath));
        button.textContent = showPath ? "隐藏中心线" : "显示中心线";
        root.querySelector("#bench-centerline").hidden = !showPath;
        viewer?.centerline(showPath);
      }
    });
    canvas.addEventListener("webglcontextlost", () => {
      viewer = null;
      displayStatic("三维上下文已断开，已恢复同视角图片。");
    });
    canvas.addEventListener("keydown", (event) => {
      if (event.key === "Home") {
        camera = "street";
        update();
      }
    });
    status.textContent = "同视角静态预览";
    update();
    if (query.get("view") === "3d") toggle.click();
  }

  const strategies = {A: "直接扩展", B: "整块重采样", C: "局部重生成"};
  function showABC() {
    let strategy = Object.hasOwn(strategies, query.get("strategy")) ? query.get("strategy") : "A";
    let step = query.get("step") === "2" ? 2 : 1;
    root.innerHTML = `<h2 class="bench-title">${frame} 帧 · 两步 A/B/C 对照</h2>
      <div class="bench-grid">
        <div class="bench-main">
          <div class="visual-head"><span class="meta">KITTI-360 · FRAME ${frame}</span><span class="meta">同视角 · 同尺度</span></div>
          <img class="abc-preview" alt="">
          <div class="switcher" role="group" aria-label="扩展策略">
            ${Object.entries(strategies).map(([id, name]) => `<button type="button" data-strategy="${id}">${id} · ${name}</button>`).join("")}
          </div>
          <div class="switcher" role="group" aria-label="扩展步号">
            <button type="button" data-step="1">第一步</button><button type="button" data-step="2">第二步</button>
          </div>
          <p class="result-note">第二步接续同一策略自己的第一步。A/B/C 的生成预算与百帧实验不同。</p>
        </div>
        <aside class="bench-evidence" aria-live="polite" id="abc-evidence"></aside>
      </div>`;
    const sourceDir = frame === "4733" ? "2013_05_28_drive_0000_sync_val_4733" : "2013_05_28_drive_0006_sync_val_4118";
    function render() {
      const rows = evidence.abc[frame];
      const current = rows.find((row) => row.strategy === strategy && row.step === step);
      const base = assets + frame + "-" + strategy;
      const image = root.querySelector(".abc-preview");
      image.src = base + "-" + step + ".webp";
      image.alt = `${frame} 帧策略 ${strategy} 第 ${step} 步的三维场景`;
      setPressed(root, "strategy", strategy);
      setPressed(root, "step", String(step));
      root.querySelector("#abc-evidence").innerHTML =
        `<h3>${strategy} · ${strategies[strategy]} · 第 ${step} 步</h3>
        <p>${current.adopted_retry ? "采用重试结果" : "采用首次输出"}，生成调用 ${current.calls} 次。</p>
        ${metricsHTML(current.final)}
        <figure><img src="${base}-${step}-road.webp" alt="扩展边界两侧的道路栅格，蓝色代表道路，红线定位接缝"><figcaption>接缝道路栅格 · 上方新增侧，下方原侧</figcaption></figure>
        ${step === 2 ? `<figure><img src="${base}-1.webp" alt="同策略的第一步三维状态"><figcaption>作为输入的第一步采用状态</figcaption></figure>` : ""}
        <div class="text-links"><a href="pritti-evidence/pritti-outpaint/abc/comparison/${sourceDir}/summary.json">打开六步原始记录</a></div>`;
    }
    root.addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button) return;
      if (button.dataset.strategy) strategy = button.dataset.strategy;
      if (button.dataset.step) step = Number(button.dataset.step);
      updateQuery({strategy, step: String(step)});
      render();
    });
    render();
  }

  function showBatch() {
    const batch = [...evidence.batch].sort((a, b) =>
      b.screen.longest_missing_run_m - a.screen.longest_missing_run_m || a.sample.localeCompare(b.sample));
    const evaluable = (row) => row.screen.crossing_columns + row.screen.missing_columns > 0;
    const triggered = (row) => row.screen.longest_missing_run_m >= 1;
    const adopted = (row) => row.steps[0]?.adopted === true;
    const filters = {
      all: ["全部筛查", () => true],
      evaluable: ["可评价", evaluable],
      triggered: ["触发修复", triggered],
      adopted: ["第一步采用", adopted],
      rejected: ["触发且未采用", (row) => triggered(row) && !adopted(row)],
      noRoad: ["原侧无道路", (row) => !evaluable(row)],
    };
    let filter = Object.hasOwn(filters, query.get("filter")) ? query.get("filter") : "all";
    let selected = query.get("sample");
    root.innerHTML = `<h2 class="bench-title">百帧筛查索引</h2>
      <div class="batch-layout">
        <div class="table-controls">
          <label>筛选 <select id="batch-filter">${Object.entries(filters).map(([id, [name]]) =>
            `<option value="${id}">${name}</option>`).join("")}</select></label>
          <p id="batch-count" role="status"></p>
          <div class="text-links"><a href="pritti-evidence/pritti-outpaint/batch-100/summary.csv" download>下载原始 CSV</a>
            <a href="pritti-evidence/pritti-outpaint/batch-100/state.json">完整运行记录</a></div>
        </div>
        <div id="batch-detail" class="batch-detail" aria-live="polite" hidden></div>
        <div class="table-scroll" tabindex="0" role="region" aria-label="百帧筛查表，默认按最长缺失降序">
          <table><thead><tr><th scope="col">帧</th><th scope="col">序列</th><th scope="col">可评价</th><th scope="col" aria-sort="descending">筛查最长缺失</th><th scope="col">第一步结果</th></tr></thead>
          <tbody id="batch-rows"></tbody></table>
        </div>
      </div>`;
    const select = root.querySelector("#batch-filter");
    const rows = root.querySelector("#batch-rows");
    const detail = root.querySelector("#batch-detail");
    select.value = filter;
    function renderDetail(row) {
      detail.hidden = !row;
      if (!row) return;
      const id = row.sample.split("/").at(-1);
      const final = row.steps[0]?.final ?? row.screen;
      detail.innerHTML = `<h3>${escape(id)} 帧 · ${evaluable(row) ? (triggered(row) ? "触发修复" : "低于触发阈值") : "原侧无道路"}</h3>
        <p>筛查时缺失 ${row.screen.missing_columns} 列。${row.steps.length ?
          `第一步${adopted(row) ? "采用修复" : "保留首次输出"}，最终指标如下。` : "下列为首次扩展的筛查指标。"}</p>
        ${metricsHTML(final)}
        ${Object.hasOwn(evidence.candidates, id) ? `<a class="text-link" href="?case=${id}&amp;state=adopted">查看该帧三维与候选证据</a>` :
          '<a class="text-link" href="pritti-evidence/pritti-outpaint/batch-100/state.json">打开逐帧原始记录</a>'}`;
    }
    function render() {
      const visible = batch.filter(filters[filter][1]);
      root.querySelector("#batch-count").textContent = "当前 " + visible.length + " 帧 / 总计 " + batch.length + " 帧";
      const row = visible.find((entry) => entry.sample === selected);
      rows.innerHTML = visible.map((entry) => {
        const [drive, , id] = entry.sample.split("/");
        const outcome = triggered(entry) ? (adopted(entry) ? "采用修复" : "保留首次") : "未触发";
        return `<tr${entry === row ? ' class="is-selected"' : ""}>
          <td><button type="button" data-sample="${escape(entry.sample)}" aria-pressed="${entry === row}">${escape(id)}</button></td>
          <td>${escape(drive)}</td><td>${evaluable(entry) ? "是" : "否"}</td>
          <td>${evaluable(entry) ? formatMeters(entry.screen.longest_missing_run_m) : "—"}</td><td>${outcome}</td></tr>`;
      }).join("");
      renderDetail(row);
    }
    select.addEventListener("change", () => {
      filter = select.value;
      selected = null;
      updateQuery({filter, sample: ""});
      render();
    });
    rows.addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button) return;
      selected = button.dataset.sample;
      updateQuery({filter, sample: selected});
      rows.querySelectorAll("button").forEach((item) => {
        item.setAttribute("aria-pressed", String(item === button));
        item.closest("tr").classList.toggle("is-selected", item === button);
      });
      renderDetail(batch.find((row) => row.sample === selected));
    });
    render();
  }

  if (frame === "11227") showSeam();
  else if (frame === "batch") showBatch();
  else if (Object.hasOwn(evidence.candidates, frame)) {
    root.innerHTML = `<h2 class="bench-title">${frame} 帧 · 局部重生成</h2><div data-candidate-view></div>`;
    candidateView(root.querySelector("[data-candidate-view]"), {
      frame, embedded: false,
      state: Object.hasOwn(candidateStates, query.get("state")) ? query.get("state") : "adopted",
      onChange: (state) => updateQuery({state}),
    });
  } else showABC();
})();
