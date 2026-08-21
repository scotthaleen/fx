#!/usr/bin/env node
import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(fileURLToPath(new URL("../..", import.meta.url)));
const chatUrl = "https://litellm.clyde.blinkyhub.com/v1/chat/completions";
const model = "bedrock-openai-gpt-5-5";
const sentinel = "browser-memory-only-sentinel";
const contentTypes = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".wasm": "application/wasm" };
const server = createServer(async (request, response) => {
  try {
    const path = resolve(root, `.${new URL(request.url, "http://localhost").pathname}`);
    if (path !== root && !path.startsWith(`${root}${sep}`)) throw new Error();
    if (!(await stat(path)).isFile()) throw new Error();
    response.writeHead(200, { "content-type": contentTypes[extname(path)] || "application/octet-stream" });
    response.end(await readFile(path));
  } catch { response.writeHead(404).end(); }
});
await new Promise((resolveListen) => server.listen(0, "127.0.0.1", resolveListen));
const port = server.address().port;

const candidates = [
  process.env.CHROME_PATH,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
  "/Applications/Chromium.app/Contents/MacOS/Chromium",
  "google-chrome",
  "chromium",
].filter(Boolean);
let chrome;
let debugUrl;
for (const candidate of candidates) {
  try {
    const args = ["--headless=new", "--no-first-run", "--disable-background-networking", "--remote-debugging-port=0", "about:blank"];
    if (process.platform === "linux") args.unshift("--no-sandbox", "--disable-dev-shm-usage");
    chrome = spawn(candidate, args, { stdio: ["ignore", "ignore", "pipe"] });
    debugUrl = await new Promise((resolveStart, reject) => {
      let stderr = "";
      const timeout = setTimeout(() => reject(new Error("Chrome startup timed out")), 15000);
      chrome.once("error", reject);
      chrome.stderr.on("data", (chunk) => {
        stderr += chunk;
        const match = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
        if (match) { clearTimeout(timeout); resolveStart(match[1]); }
      });
    });
    break;
  } catch {
    chrome?.kill();
    chrome = null;
  }
}
if (!chrome) {
  server.close();
  console.error("Chrome could not be started");
  process.exit(2);
}

let nextId = 1;
const pending = new Map();
const listeners = new Map();
const browserExceptions = [];
const socket = new WebSocket(debugUrl);
await new Promise((resolveOpen, reject) => {
  socket.addEventListener("open", resolveOpen, { once: true });
  socket.addEventListener("error", reject, { once: true });
});
socket.addEventListener("message", ({ data }) => {
  const message = JSON.parse(data);
  if (message.id) {
    const waiter = pending.get(message.id);
    pending.delete(message.id);
    if (message.error) waiter.reject(new Error(message.error.message));
    else waiter.resolve(message.result);
  } else for (const listener of listeners.get(message.method) || []) listener(message.params);
});
const command = (method, params = {}, sessionId) => {
  const id = nextId++;
  socket.send(JSON.stringify({ id, method, params, sessionId }));
  return new Promise((resolveCommand, reject) => pending.set(id, { resolve: resolveCommand, reject }));
};
const waitFor = async (expression, sessionId, timeout = 20000) => {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const result = await command("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true }, sessionId);
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.text);
    if (result.result.value) return result.result.value;
    await new Promise((resolveWait) => setTimeout(resolveWait, 25));
  }
  throw new Error(`timed out waiting for ${expression}`);
};

let sessionId;
let postSeen = false;
let requestValid = false;
const networkUrls = [];
try {
  const target = await command("Target.createTarget", { url: "about:blank" });
  ({ sessionId } = await command("Target.attachToTarget", { targetId: target.targetId, flatten: true }));
  await command("Runtime.enable", {}, sessionId);
  await command("Page.enable", {}, sessionId);
  await command("Network.enable", {}, sessionId);
  await command("Fetch.enable", { patterns: [{ urlPattern: chatUrl, requestStage: "Request" }] }, sessionId);
  listeners.set("Runtime.exceptionThrown", [({ exceptionDetails }) => browserExceptions.push(exceptionDetails?.exception?.description || exceptionDetails?.text || "browser exception")]);
  listeners.set("Network.requestWillBeSent", [({ request }) => networkUrls.push(request.url)]);
  listeners.set("Fetch.requestPaused", [({ requestId, request }) => {
    const headers = Object.fromEntries(Object.entries(request.headers).map(([name, value]) => [name.toLowerCase(), value]));
    if (request.method === "OPTIONS") {
      void command("Fetch.fulfillRequest", {
        requestId,
        responseCode: 204,
        responseHeaders: [
          { name: "access-control-allow-origin", value: `http://127.0.0.1:${port}` },
          { name: "access-control-allow-methods", value: "POST, OPTIONS" },
          { name: "access-control-allow-headers", value: "authorization, content-type, accept" },
        ],
      }, sessionId);
      return;
    }
    postSeen = true;
    const body = JSON.parse(request.postData || "{}");
    requestValid = request.method === "POST" && body.model === model && Array.isArray(body.messages) &&
      headers.authorization === `Bearer ${sentinel}` && headers["content-type"] === "application/json" &&
      headers.accept === "text/event-stream" && !Object.keys(headers).some((name) => name.startsWith("x-vercel") || name.startsWith("ai-language-model"));
    const sse = 'data: {"choices":[{"delta":{"content":"Z"},"finish_reason":null}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n';
    void command("Fetch.fulfillRequest", {
      requestId,
      responseCode: 200,
      responseHeaders: [
        { name: "content-type", value: "text/event-stream" },
        { name: "access-control-allow-origin", value: `http://127.0.0.1:${port}` },
      ],
      body: Buffer.from(sse).toString("base64"),
    }, sessionId);
  }]);
  await command("Page.navigate", { url: `http://127.0.0.1:${port}/sdk/term-demo.html` }, sessionId);
  await waitFor("document.querySelector('#litellm-key')?.type === 'password' && document.querySelector('#credential-form')?.dataset.ready === 'true'", sessionId);
  await command("Runtime.evaluate", {
    expression: `document.querySelector('#litellm-key').value=${JSON.stringify(sentinel)}; document.querySelector('#credential-form').requestSubmit()`
  }, sessionId);
  try {
    await waitFor("window.__fxTerminal?.runtime && true", sessionId);
  } catch (error) {
    throw new Error(`${error.message}; exceptions=${browserExceptions.join(" | ")}`);
  }
  await command("Runtime.evaluate", { expression: "window.__fxTerminal.runtime.write('hello\\r')" }, sessionId);
  await waitFor("Array.from({ length: window.__fxTerminal.terminal.buffer.active.length }, (_, i) => window.__fxTerminal.terminal.buffer.active.getLine(i)?.translateToString() || '').some(line => line.includes('Z'))", sessionId);
  const leakCheck = await command("Runtime.evaluate", {
    expression: `({ dom: document.documentElement.innerHTML.includes(${JSON.stringify(sentinel)}), local: Object.values(localStorage).some(v => v.includes(${JSON.stringify(sentinel)})), session: Object.values(sessionStorage).some(v => v.includes(${JSON.stringify(sentinel)})), inputGone: !document.querySelector('#litellm-key') })`,
    returnByValue: true,
  }, sessionId);
  await command("Runtime.evaluate", { expression: "window.__fxTerminal.runtime.write('/exit\\r')" }, sessionId);
  await waitFor("window.__fxTerminal.runtime.exited.then(() => true)", sessionId);
  const forbidden = networkUrls.filter((url) => url.includes("vercel.com") || url.includes("ai-gateway.vercel.sh"));
  if (!postSeen || !requestValid) throw new Error("browser LiteLLM request contract mismatch");
  if (forbidden.length) throw new Error("browser attempted Vercel egress");
  const leaks = leakCheck.result.value;
  if (leaks.dom || leaks.local || leaks.session || !leaks.inputGone) throw new Error("browser credential retention check failed");
  console.error("term demo browser BYOK smoke passed");
} finally {
  socket.close();
  chrome.kill();
  server.close();
}
