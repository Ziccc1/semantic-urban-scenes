import {Scene, SharedCamera, gridBounds, ownerSeams} from '/docs/project-site/pdd/showcase-camera.js';

const panel = document.querySelector('#pdd-live-experiments');
const byId = id => document.getElementById(id);
const fusion = byId('pdd-job-fusion');
const refinement = byId('pdd-job-refinement');
const status = byId('pdd-job-status');
const logs = byId('pdd-job-logs');
const cancel = byId('pdd-job-cancel');
const start = byId('pdd-job-start');
const zip = byId('pdd-job-export');
const result = byId('pdd-job-result');
const renderStatus = byId('pdd-job-metrics');
const sceneRoot = byId('pdd-job-scene');
const compareRoot = byId('pdd-job-compare-scene');
const compareButton = byId('pdd-job-compare');
const renderStage = byId('pdd-job-stage');
const camera = new SharedCamera();
const states = {validated:'粗输入已校验，细化命令已准备', queued:'排队', running:'运行中',
  complete:'成功', failed:'失败', cancelled:'已取消'};
const phases = {S2:'S2 中尺度', S3:'S3 细尺度', cpu_fusion:'CPU 融合', collecting:'核验输出',
  packaging:'打包输出', cancelling:'正在停止'};
let service, task, poll, manifest, activeSummary, activeJob, cameraRenderer, drawFrame, drawing = 0;
let pending = false;
let showSeams = false;
let grids = new Map();
let registry = new Map();
let comparison, comparisonRenderer;

async function api(path='', body) {
  const headers = body === undefined ? {} : {'Content-Type':'application/json'};
  const response = await fetch('/api/pdd'+path, body === undefined ? {cache:'no-store'} :
    {method:'POST', headers, body:JSON.stringify(body)});
  if (!response.headers.get('content-type')?.includes('application/json')) throw new Error('本机实验服务不可用。');
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? `HTTP ${response.status}`);
  return data;
}

function draw() {
  if (drawFrame) return;
  drawFrame = requestAnimationFrame(() => {
    drawFrame = 0;
    byId('pdd-job-top').setAttribute('aria-pressed',String(camera.top));
    cameraRenderer?.draw();
    comparisonRenderer?.draw();
  });
}

const resize = new ResizeObserver(draw);
resize.observe(sceneRoot);
resize.observe(compareRoot);
byId('pdd-job-top').onclick = () => {
  camera.top = !camera.top;
  byId('pdd-job-top').setAttribute('aria-pressed', String(camera.top));
  draw();
};
byId('pdd-job-reset').onclick = () => {
  camera.reset(); byId('pdd-job-top').setAttribute('aria-pressed','false'); draw();
};

async function readGrid(job, meta) {
  const response = await fetch(`/api/pdd/job/${job}/${meta.path}`);
  if (!response.ok || !response.body) throw new Error('无法读取本次体素输出。');
  const raw = new Uint8Array(await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', raw));
  const actual = Array.from(hash, b=>b.toString(16).padStart(2,'0')).join('');
  if (actual !== meta.decoded_sha256 || raw.length !== meta.shape.reduce((a,b)=>a*b,1)) {
    throw new Error('本次体素输出的尺寸或哈希不一致。');
  }
  return raw;
}

function cachedGrid(job, meta) {
  const key = job+'/'+meta.path;
  if (!grids.has(key)) grids.set(key,readGrid(job,meta));
  return grids.get(key);
}

function updateComparisonButton() {
  const groups = registry.get(fusion.elements.source.value)?.groups;
  compareButton.hidden = !(groups?.F00 && groups?.F11);
  compareButton.setAttribute('aria-pressed',String(Boolean(comparison)));
}

async function updateSources(preferred) {
  const selection = preferred ?? fusion.elements.source.value;
  const data = await api();
  registry = new Map(data.fusion_sources.map(source=>[source.id,source]));
  const select = fusion.elements.source;
  for (const existing of Array.from(select.options).slice(1)) existing.remove();
  for (const source of registry.values()) {
    const option = new Option('000609 · 网页细化 '+source.id,source.id);
    select.add(option);
  }
  select.value = registry.has(selection) ? selection : data.sample;
  updateComparisonButton();
}

function clearComparison() {
  if (comparison) {
    renderStatus.textContent = comparison.singleMetrics;
    status.textContent = states.complete;
    zip.textContent = '导出本次结果和日志';
  }
  comparison = null;
  compareRoot.hidden = true;
  renderStage.classList.remove('pdd-paired');
  updateComparisonButton();
}

async function display(stage) {
  const turn = ++drawing;
  const job = activeJob;
  const {policy, states:outputs, seam_overlay:overlay} = activeSummary;
  const meta = outputs[stage];
  const showOverlay = showSeams && stage==='S3' && overlay;
  const [raw, owner, delta] = await Promise.all([cachedGrid(job,meta),
    showOverlay && cachedGrid(job,overlay.owner), showOverlay && cachedGrid(job,overlay.road_delta)]);
  if (!manifest) {
    const labels = await fetch('/docs/project-site/pdd/data/manifest.json');
    if (!labels.ok) throw new Error('语义色表不可用。');
    manifest = await labels.json();
  }
  if (turn !== drawing) return;
  const colors = Object.fromEntries(manifest.labels.map(({id,color})=>[id,color]));
  const visible = new Set(manifest.labels.filter(l=>l.id).map(l=>l.id));
  cameraRenderer ??= new Scene(sceneRoot,camera,draw);
  const bounds = gridBounds(raw,meta);
  if (sceneRoot.dataset.job !== job) camera.setBounds([bounds], true);
  cameraRenderer.lines = owner ? {tiles:[],seams:ownerSeams(owner)} : null;
  const source = activeSummary.parent_job ? ' · 本次细化 '+activeSummary.parent_job.slice(0,8) :
    activeSummary.kind==='fusion' ? ' · 历史原生子块' : ' · 本次真实细化';
  cameraRenderer.upload({raw,meta,bounds}, `${policy} · ${stage}${source}${owner?' · 绿色为道路真阳性，橙色为道路误报':''}`,
    colors,visible,delta,new Set([21,22]),true);
  sceneRoot.dataset.job = job;
  for (const b of byId('pdd-job-scales').children) b.setAttribute('aria-pressed', String(b.dataset.scale===stage));
  draw();
}

const percent = n => n == null ? '不可评价' : (100*n).toFixed(2)+'%';

async function showResult(id) {
  clearComparison();
  grids = new Map();
  showSeams = false;
  activeJob = id;
  activeSummary = await api(`/job/${id}/result.json`);
  const metrics = activeSummary.metrics;
  const seams = byId('pdd-job-seams');
  seams.hidden = !activeSummary.seam_overlay;
  seams.setAttribute('aria-pressed','false');
  seams.onclick = () => {
    showSeams = !showSeams;
    seams.setAttribute('aria-pressed',String(showSeams));
    display('S3').catch(showError);
  };
  if (metrics) {
    const road = metrics.all;
    const seam = metrics.G2_seam;
    const changed = activeSummary.changes_vs_F00.regions.G2_seam;
    const audit = activeSummary.matching_frozen ? '与冻结结果逐元素一致。' :
      `本次输出哈希与冻结产物不同。`;
    renderStatus.textContent = `道路 IoU ${percent(road.road_iou)} · 查准率 ${percent(road.road_precision)} · 召回率 ${percent(road.road_recall)}。接缝带道路 IoU ${percent(seam.road_iou)}，有效体素 ${seam.domain_xyz.toLocaleString()}，较本次重算 F00 改动 ${changed.edited_valid_xyz.toLocaleString()} 个，其中新增道路真阳性 ${changed.road_added_correct_xyz}，新增误报 ${changed.road_added_error_xyz}。${audit}`;
  } else {
    renderStatus.textContent = '本次真实粗输入的 S1、S2 和中心融合 S3。';
  }
  byId('pdd-job-scales').replaceChildren(...Object.keys(activeSummary.states).map(stage => {
    const button = document.createElement('button');
    button.type = 'button'; button.dataset.scale = stage; button.textContent = stage;
    button.onclick = () => display(stage).catch(showError);
    return button;
  }));
  zip.href = `/api/pdd/job/${id}/result.zip`;
  zip.download = `pdd-${id}.zip`;
  zip.hidden = result.hidden = false;
  await display('S3');
  await updateSources(activeSummary.kind==='refinement' && activeSummary.source===service.sample ?
    id : activeSummary.parent_job ?? undefined);
}

async function compareResults() {
  if (comparison) return clearComparison();
  const parent = fusion.elements.source.value;
  const {F00, F11} = registry.get(parent).groups;
  task = await api(`/job/${F11}`);
  await tick();
  const other = await api(`/job/${F00}/result.json`);
  if (other.parent_job!==parent || activeSummary.parent_job!==parent) throw new Error('两组结果的细化来源不一致。');
  const meta = other.states.S3;
  const raw = await cachedGrid(F00,meta);
  const colors = Object.fromEntries(manifest.labels.map(({id,color})=>[id,color]));
  const visible = new Set(manifest.labels.filter(l=>l.id).map(l=>l.id));
  compareRoot.hidden = false;
  renderStage.classList.add('pdd-paired');
  comparisonRenderer ??= new Scene(compareRoot,camera,draw);
  const bounds = gridBounds(raw,meta);
  camera.setBounds([bounds, cameraRenderer.data.bounds],true);
  comparisonRenderer.upload({raw,meta,bounds}, `F00 · 同次细化 ${parent.slice(0,8)}`,colors,visible,null,new Set(),true);
  comparison = {singleMetrics: renderStatus.textContent};
  status.textContent = '同步对照 · 左 F11、右 F00';
  zip.textContent = '导出左侧 F11 结果和日志';
  renderStatus.textContent = `同次细化 ${parent.slice(0,8)}。全窗道路 IoU 左 F11 ${percent(activeSummary.metrics.all.road_iou)}，右 F00 ${percent(other.metrics.all.road_iou)}。接缝带道路 IoU 左 ${percent(activeSummary.metrics.G2_seam.road_iou)}，右 ${percent(other.metrics.G2_seam.road_iou)}。`;
  updateComparisonButton();
  draw();
}

function formAvailability() {
  const busy = pending || ['running','queued'].includes(task?.status);
  for (const form of [fusion,refinement]) form.querySelector('[type=submit]').disabled = !service || busy;
  compareButton.disabled = busy;
}

async function tick() {
  try {
    task = await api(`/job/${task.id}`);
    panel.dataset.status = task.status;
    status.textContent = [states[task.status], phases[task.phase], task.error].filter(Boolean).join(' · ');
    if (task.status === 'validated' && !task.start_allowed) status.textContent += '。等待本机单次 GPU 授权。';
    const idLine = byId('pdd-job-id');
    idLine.textContent = `任务 ${task.id}${task.elapsed_s == null ? '' : ' · '+task.elapsed_s.toFixed(2)+' s'}`;
    idLine.hidden = false;
    logs.hidden = false;
    logs.querySelector('pre').textContent = task.log || '等待执行日志。';
    start.hidden = !task.start_allowed;
    cancel.hidden = !['queued','running','validated'].includes(task.status) || task.phase === 'cancelling';
    formAvailability();
    if (task.status === 'complete') await showResult(task.id);
    if (['queued','running'].includes(task.status)) poll = setTimeout(tick, 450);
  } catch (error) { showError(error); }
}

function showError(error) {
  status.textContent = error.message;
  formAvailability();
}

async function submit(request) {
  pending = true;
  formAvailability();
  clearTimeout(poll);
  ++drawing;
  clearComparison();
  result.hidden = zip.hidden = start.hidden = cancel.hidden = logs.hidden = true;
  byId('pdd-job-id').hidden = true;
  status.textContent = '正在提交任务。';
  panel.dataset.status = 'submitting';
  try {
    task = await api('/job',request);
    await tick();
  } catch (error) {
    task = null;
    panel.dataset.status = 'rejected';
    showError(error);
  } finally {
    pending = false;
    formAvailability();
  }
}

fusion.onsubmit = event => {
  event.preventDefault();
  const {source,policy} = fusion.elements;
  submit({kind:'fusion',source:source.value,policy:policy.value});
};
fusion.elements.source.onchange = clearComparison;
compareButton.onclick = () => compareResults().catch(showError);
const coarseFile = byId('pdd-coarse-file');
refinement.elements.source.onchange = () => {coarseFile.hidden = refinement.elements.source.value !== 'upload';};
refinement.onsubmit = async event => {
  event.preventDefault();
  const {source,npy,coordinates} = refinement.elements;
  const body = {kind:'refinement',source:source.value};
  if (source.value === 'upload') {
    if (!coordinates.checked) return showError(new Error('请先确认上传数组的米制栅格和轴序。'));
    const file = npy.files[0];
    if (!file || file.size > service.max_npy_bytes || !file.name.toLowerCase().endsWith('.npy')) {
      return showError(new Error('请选择不超过 36 KiB 的 .npy。'));
    }
    body.coordinates = service.coordinates;
    body.npy_base64 = btoa(String.fromCharCode(...new Uint8Array(await file.arrayBuffer())));
  }
  await submit(body);
};

async function update(action) {
  clearTimeout(poll);
  start.disabled = cancel.disabled = true;
  try { task = await api(`/job/${task.id}/${action}`,{}); }
  catch (error) { showError(error); }
  finally { start.disabled = cancel.disabled = false; await tick(); }
}
start.onclick = () => update('start');
cancel.onclick = () => update('cancel');
for (const mode of panel.querySelectorAll('[data-job-mode]')) mode.onclick = () => {
  fusion.hidden = mode.dataset.jobMode !== 'fusion';
  refinement.hidden = !fusion.hidden;
  for (const b of panel.querySelectorAll('[data-job-mode]')) b.setAttribute('aria-pressed',String(b===mode));
};

formAvailability();
try {
  service = await api();
  await updateSources();
  byId('pdd-job-service').textContent = service.gpu_input ?
    '本机实验服务已就绪。已授权的粗输入可手动启动一次细化。' :
    '本机实验服务已就绪。融合可执行，细化可校验输入并准备任务。';
} catch (error) { byId('pdd-job-service').textContent = error.message; }
formAvailability();
