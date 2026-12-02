(() => {
  const assets = "project-site/assets/";
  const prittiPreview = (state, view = "oblique") => `${assets}11227-upright-${state}-${view}.webp`;
  const seamStates = {
    original: {name: "原始", note: "两侧道路边缘有高度差，边界间缺少跨缝三角面。",
      hero: "PrITTI · 扩展后的路面仍有一条白缝。",
      mesh: "pritti-evidence/pritti-outpaint/seam-11227/expanded.ply"},
    height: {name: "仅高度对齐", note: "45 个可配对道路列的接缝高差 P95 从 0.154 m 降到 0 m，空带仍然可见。",
      hero: "仅高度对齐 · 台阶变平，白缝仍在。",
      mesh: assets + "11227-height.ply.gz"},
    stitched: {name: "网格补接", note: "在 43 段合格路面边缘之间补了 86 个三角面，目标白缝闭合。",
      hero: "网格补接 · 跨缝三角面闭合了目标白缝。",
      mesh: assets + "11227-stitched.ply.gz"},
  };
  const candidateStates = {first: "首次", candidate: "候选", adopted: "采用"};
  const formatMeters = (value, digits = 2) => value == null ? "无可比值" : value.toFixed(digits) + " m";
  const escape = (value) => String(value).replace(/[&<>"']/g, (char) => (
    {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[char]
  ));
  const setPressed = (element, attr, value) => {
    element.querySelectorAll("[data-" + attr + "]").forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset[attr] === value));
    });
  };
  function metricsHTML(metrics) {
    return `<dl class="metrics">
      <div><dt>缺失道路列</dt><dd>${metrics.missing_columns}</dd></div>
      <div><dt>最长缺失</dt><dd>${formatMeters(metrics.longest_missing_run_m)}</dd></div>
      <div><dt>高差 P95</dt><dd>${formatMeters(metrics.road_height_p95_m, 3)}</dd></div>
    </dl>`;
  }
  function candidateView(element, {frame = "2905", state = "adopted", embedded = true, onChange} = {}) {
    const data = window.sceneCases.candidates;
    const options = Object.entries(candidateStates);
    element.innerHTML = `<div class="candidate">
      <div class="candidate-top">
        ${embedded ? '<div class="candidate-frames" role="group" aria-label="候选案例">' +
          Object.keys(data).sort().map((id) => `<button type="button" data-frame="${id}">${id} 帧</button>`).join("") + '</div>' : ""}
        <div class="switcher" role="group" aria-label="候选输出状态">
          ${options.map(([key, label]) => `<button type="button" data-candidate-state="${key}">${label}</button>`).join("")}
        </div>
      </div>
      <div class="candidate-body">
        <div class="candidate-visual"></div>
        <div class="candidate-side" aria-live="polite"></div>
      </div>
    </div>`;
    const visual = element.querySelector(".candidate-visual");
    const side = element.querySelector(".candidate-side");
    function render() {
      const row = data[frame];
      setPressed(element, "frame", frame);
      element.querySelectorAll("[data-candidate-state]").forEach((button) => {
        button.setAttribute("aria-pressed", String(button.dataset.candidateState === state));
      });
      const showCandidate = state === "candidate" || (state === "adopted" && row.adopted);
      const view = showCandidate ? "candidate" : "first";
      const metric = state === "candidate" ? row.candidate.seam : state === "adopted" ? row.final : row.first;
      const label = state === "adopted" && !row.adopted ? "采用状态 · 保留首次输出" : candidateStates[state];
      const selected = row.candidate;
      const rise = selected.seam.road_height_p95_m - row.first.road_height_p95_m;
      const framePrefix = assets + frame + "-";
      const reason = state === "first" ?
        "首次扩展触发复核，红标对应原始最长缺失区间。" :
        row.adopted ? "缺失列减少，且高差、掩码外类别和高度约束均通过。" :
          `候选高差 P95 增加了 ${formatMeters(rise, 3)}，超过 0.05 m 上限。`;
      const badges = {first: "首次扩展", candidate: row.adopted ? "候选 · 可采用" : "候选 · 未采用",
        adopted: row.adopted ? "采用局部重生成" : "保留首次扩展"};
      const firstImage = `<button type="button" class="evidence-image" data-interval aria-label="查看原始最长缺失的 Y 区间"><img src="${framePrefix}first-scene.webp" alt="${frame} 帧首次扩展的三维语义布局"></button>`;
      visual.innerHTML = showCandidate ?
        `<div class="compare-panes">
           <figure>${firstImage}<figcaption>首次扩展</figcaption></figure>
           <figure><img src="${framePrefix}candidate-scene.webp" alt="${frame} 帧的同视角候选三维布局"><figcaption>${label}</figcaption></figure>
         </div>` :
        `<figure>${firstImage}<figcaption>${label}</figcaption></figure>`;
      side.innerHTML = `${embedded ? "" : `<p class="meta">KITTI-360 · FRAME ${frame} · 第一步</p>`}
        <h3 class="decision" data-rejected="${state !== "first" && !row.adopted}">${badges[state]}</h3>
        <p>${reason}</p>${metricsHTML(metric)}
        <figure><img src="${framePrefix + view}-raster.webp" alt="${frame} 帧${label}的接缝道路栅格"><figcaption>道路栅格 · Y 轴沿接缝</figcaption></figure>
        <details class="interval"><summary>原始缺失区间与候选约束</summary>
          <p>最长缺失位于 Y = ${row.interval[0]} 至 ${row.interval[1]} m。</p>
          <p>候选 ${selected.id}，种子 ${selected.seed}。掩码外类别变化率 ${(100 * selected.retention.protected_class_change_rate).toFixed(2)}%，同类高度 P95 ${formatMeters(selected.retention.protected_height_p95_m, 3)}。</p>
        </details>
        <div class="text-links">
          ${embedded ? `<a href="workbench.html?case=${frame}&amp;state=${state}">查看完整证据</a>` :
            `<a href="${row.report}">完整原始对照图</a><a href="?case=batch&amp;filter=triggered">返回触发列表</a>`}
        </div>`;
    }
    element.addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button) return;
      if (button.hasAttribute("data-interval")) {
        const interval = side.querySelector(".interval");
        interval.open = true;
        interval.querySelector("summary").focus();
        return;
      }
      if (button.dataset.frame) frame = button.dataset.frame;
      else if (button.dataset.candidateState) state = button.dataset.candidateState;
      else return;
      render();
      onChange?.(state);
    });
    render();
  }
  window.projectSite = {assets, prittiPreview, seamStates, candidateStates, candidateView, metricsHTML, formatMeters, escape, setPressed};

  const heroButton = document.querySelector("#show-repair");
  if (!heroButton) return;
  const seamSwitch = document.querySelector("[data-seam-switch]");
  let current = "original";
  function updateSeam(state) {
    current = state;
    const info = seamStates[state];
    const hero = document.querySelector("#hero-image");
    hero.src = prittiPreview(state);
    hero.alt = "从路面上方斜视 11227 帧的" + info.name + "状态，红色虚线定位接缝";
    const inset = document.querySelector("#hero-detail");
    inset.src = prittiPreview(state, "close");
    inset.alt = "从路面上方观察" + info.name + "状态的接缝";
    document.querySelector("#hero-caption").textContent = info.hero;
    heroButton.textContent = state === "stitched" ? "查看原始白缝" : "对照接缝修复";
    heroButton.setAttribute("aria-pressed", String(state === "stitched"));
    const close = document.querySelector("#seam-image");
    close.src = prittiPreview(state, "close");
    close.alt = "11227 帧接缝近景，" + info.name + "状态";
    document.querySelector("#seam-note").textContent = info.note;
    document.querySelector("#seam-workbench").href = "workbench.html?case=11227&state=" + state;
    setPressed(seamSwitch, "state", state);
  }
  heroButton.addEventListener("click", () => updateSeam(current === "stitched" ? "original" : "stitched"));
  seamSwitch.addEventListener("click", (event) => {
    const button = event.target.closest("[data-state]");
    if (button) updateSeam(button.dataset.state);
  });

  candidateView(document.querySelector("[data-candidate-view]"));
})();
