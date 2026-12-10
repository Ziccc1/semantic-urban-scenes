(() => {
  const panel = document.querySelector("#completion-runner");
  if (!panel || !document.querySelector('meta[name="ssd-local-inference"]')) return;
  const button = panel.querySelector("button");
  const status = panel.querySelector('[role="status"]');
  const controls = panel.querySelector(".switcher");
  const canvas = panel.querySelector("canvas");
  const details = panel.querySelector("details");
  const log = details.querySelector("pre");
  const image = new Image();
  let view = 1;
  const api = "/api/ssd";

  function drawResult() {
    const context = canvas.getContext("2d");
    const size = image.naturalHeight;
    context.imageSmoothingEnabled = false;
    context.drawImage(image, size * view, 0, size, size, 0, 0, canvas.width, canvas.height);
    window.projectSite.setPressed(controls, "result", String(view));
    controls.hidden = canvas.hidden = false;
  }
  image.addEventListener("load", drawResult);
  image.addEventListener("error", () => { status.textContent += " 结果图加载失败。"; });

  controls.addEventListener("click", (event) => {
    const choice = event.target.closest("[data-result]");
    if (!choice) return;
    view = Number(choice.dataset.result);
    drawResult();
  });

  async function json(response) {
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "补全服务暂不可用。");
    return result;
  }

  button.addEventListener("click", async () => {
    button.disabled = true;
    controls.hidden = canvas.hidden = details.hidden = true;
    status.textContent = "正在提交补全任务……";
    const request = {
      frame: document.querySelector("#completion-frame").value,
      pattern: document.querySelector("#completion-pattern").value,
      percent: Number(panel.closest("#ssd-completion").dataset.observationLevel),
    };
    try {
      const {id} = await json(await fetch(api + "/job", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(request),
      }));
      let job;
      do {
        await new Promise(resolve => setTimeout(resolve, 1000));
        job = await json(await fetch(api + "/job", {cache: "no-store"}));
        if (job.id !== id) throw new Error("当前任务已切换。");
        log.textContent = job.log || "";
        details.hidden = !job.log;
        status.textContent = "GPU 推理进行中……";
      } while (job.status === "running");
      if (job.status !== "complete") throw new Error(job.error || "推理失败。");
      status.textContent = `补全完成 · 占据 IoU ${(job.iou * 100).toFixed(2)}% · ${job.elapsed_s} 秒`;
      view = 1;
      image.src = api + "/result/" + id;
    } catch (error) {
      status.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  });

  fetch(api, {cache: "no-store"})
    .then(json)
    .then(result => { panel.hidden = !result.available; })
    .catch(() => {});
})();
