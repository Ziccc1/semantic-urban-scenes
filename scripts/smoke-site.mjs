import {mkdir, writeFile} from "node:fs/promises";
import path from "node:path";

const debugPort = process.env.EDGE_DEBUG_PORT ?? "9222";
const siteURL = process.env.SITE_URL ?? "http://127.0.0.1:8000/docs/index.html";
const outputDir = process.env.SITE_SMOKE_OUTPUT ?? "tmp/site-smoke";
const previewDir = process.env.SITE_PREVIEW_OUTPUT;

async function openTarget(url) {
  const response = await fetch(`http://127.0.0.1:${debugPort}/json/new?${encodeURIComponent(url)}`, {method: "PUT"});
  if (!response.ok) throw new Error(`cannot create browser target: ${response.status}`);
  return response.json();
}

const target = await openTarget(siteURL);
const socket = new WebSocket(target.webSocketDebuggerUrl);
const pending = new Map();
const events = [];
let nextId = 0;

socket.addEventListener("message", ({data}) => {
  const message = JSON.parse(data);
  if (message.id) {
    const request = pending.get(message.id);
    if (!request) return;
    pending.delete(message.id);
    if (message.error) request.reject(new Error(message.error.message));
    else request.resolve(message.result);
    return;
  }
  if (message.method === "Runtime.exceptionThrown") {
    events.push({type: "exception", text: message.params.exceptionDetails.text,
      description: message.params.exceptionDetails.exception?.description});
  }
  if (message.method === "Log.entryAdded" && message.params.entry.level === "error") {
    events.push({type: "log", text: message.params.entry.text, url: message.params.entry.url});
  }
  if (message.method === "Network.responseReceived" && message.params.response.status >= 400) {
    events.push({type: "http", status: message.params.response.status, url: message.params.response.url});
  }
});

await new Promise((resolve, reject) => {
  socket.addEventListener("open", resolve, {once: true});
  socket.addEventListener("error", reject, {once: true});
});

function send(method, params = {}) {
  const id = ++nextId;
  socket.send(JSON.stringify({id, method, params}));
  return new Promise((resolve, reject) => pending.set(id, {resolve, reject}));
}

async function evaluate(expression) {
  const {result, exceptionDetails} = await send("Runtime.evaluate", {
    expression, awaitPromise: true, returnByValue: true,
  });
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
  return result.value;
}

async function pause(milliseconds) {
  await new Promise((resolve) => setTimeout(resolve, milliseconds));
}

async function waitFor(method, stateId, timeout = 30000) {
  const started = Date.now();
  while (Date.now() - started < timeout) {
    const state = await evaluate(`(() => {
      const panel = document.querySelector("#method-demo .method-visual");
      const status = document.querySelector("#method-status");
      const preview = document.querySelector("#method-preview");
      return {
        method: document.querySelector('[data-method][aria-pressed="true"]')?.dataset.method,
        requested: panel?.dataset.requestedState ?? null,
        rendered: panel?.dataset.renderedState ?? null,
        status: status?.hidden ? "" : status?.textContent,
        imageVisible: !preview?.hidden,
        imageLoaded: Boolean(preview?.complete && preview?.naturalWidth),
        voxelsVisible: !document.querySelector("#voxel-scene")?.hidden,
        meshVisible: !document.querySelector("#primitive-scene")?.hidden,
        pendingVisible: !document.querySelector(".method-pending")?.hidden,
      };
    })()`);
    if (state.method === method && state.requested === stateId && (state.rendered === stateId || state.status)) return state;
    await pause(250);
  }
  throw new Error(`${method} did not settle within ${timeout} ms`);
}

async function captureElement(selector, destination) {
  const clip = await evaluate(`(() => {
    const box = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();
    return {x: box.left + scrollX, y: box.top + scrollY, width: box.width, height: box.height, scale: 1};
  })()`);
  const image = await send("Page.captureScreenshot", {format: "webp", quality: 90, fromSurface: true, clip});
  await mkdir(path.dirname(destination), {recursive: true});
  await writeFile(destination, Buffer.from(image.data, "base64"));
}

await Promise.all(["Page.enable", "Runtime.enable", "Log.enable", "Network.enable"].map((method) => send(method)));
await send("Page.navigate", {url: siteURL});
await evaluate(`new Promise((resolve) => {
  if (document.readyState === "complete") resolve();
  else addEventListener("load", resolve, {once: true});
})`);
await evaluate(`document.querySelector("#method-demo").scrollIntoView({block: "center"})`);

const results = {};
const stateChecks = {
  pritti: ["original", "height", "stitched"],
  semcity: ["generation", "condition", "inpaint0", "inpaint1", "inpaint2", "inpaint3", "inpaint4"],
};
for (const [method, stateIds] of Object.entries(stateChecks)) {
  await evaluate(`document.querySelector('[data-method="${method}"]').click()`);
  results[method] = {};
  for (const stateId of stateIds) {
    await evaluate(`document.querySelector('[data-state="${stateId}"]').click()`);
    results[method][stateId] = await waitFor(method, stateId);
  }
  const image = await send("Page.captureScreenshot", {format: "png", fromSurface: true});
  await mkdir(outputDir, {recursive: true});
  await writeFile(path.join(outputDir, `${method}.png`), Buffer.from(image.data, "base64"));
}

if (previewDir) {
  const stateIds = ["generation", "condition", "inpaint0", "inpaint1", "inpaint2", "inpaint3", "inpaint4"];
  for (const stateId of stateIds) {
    await evaluate(`document.querySelector('[data-state="${stateId}"]').click()`);
    const state = await waitFor("semcity", stateId);
    if (state.status) throw new Error(`${stateId}: ${state.status}`);
    await captureElement("#method-demo .method-visual", path.join(previewDir, `method-semcity-${stateId}.webp`));
  }
}

const report = {url: siteURL, results, events};
await mkdir(outputDir, {recursive: true});
await writeFile(path.join(outputDir, "report.json"), JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify(report, null, 2));
socket.close();
