#!/usr/bin/env node
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createFxTerminal, supportsJspi } from "../node.js";

const scriptDir = fileURLToPath(new URL(".", import.meta.url));
const wasmPath = resolve(process.argv[2] || resolve(scriptDir, "../../zig-out/bin/fx-term.wasm"));
if (!supportsJspi()) process.exit(2);

const chatUrl = "https://litellm.clyde.blinkyhub.com/v1/chat/completions";
const model = "bedrock-openai-gpt-5-5";
const sentinelKey = "litellm-memory-only-sentinel";
const output = [];
const events = [];
const requests = [];
const dataListeners = new Set();
const resizeListeners = new Set();
const encoder = new TextEncoder();
const terminal = {
  cols: 80,
  rows: 24,
  write(value) { output.push(value instanceof Uint8Array ? value.slice() : encoder.encode(value)); },
  drain() {},
  onData(callback) { dataListeners.add(callback); return () => dataListeners.delete(callback); },
  onResize(callback) { resizeListeners.add(callback); return () => resizeListeners.delete(callback); },
};

const guardedFetch = async (input, init = {}) => {
  const url = String(input);
  if (url !== chatUrl) throw new Error(`unexpected egress URL: ${url}`);
  if (init.method !== "POST") throw new Error(`unexpected method: ${init.method}`);
  const headers = new Headers(init.headers);
  const headerNames = [...headers.keys()].sort();
  if (headerNames.join(",") !== "accept,authorization,content-type") {
    throw new Error(`unexpected headers: ${headerNames.join(",")}`);
  }
  if (headers.get("authorization") !== `Bearer ${sentinelKey}`) throw new Error("LiteLLM authorization mismatch");
  const body = JSON.parse(new TextDecoder().decode(init.body));
  if (body.model !== model || !Array.isArray(body.messages) || "prompt" in body) {
    throw new Error("request did not use the OpenAI messages contract and fixed model");
  }
  requests.push({ url, method: init.method, body, redirect: init.redirect });
  return new Response(new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode('data: {"choices":[{"delta":{"content":"Z"},"finish_reason":null}]}\n\n'));
      controller.enqueue(encoder.encode('data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}\n\n'));
      controller.enqueue(encoder.encode("data: [DONE]\n\n"));
      controller.close();
    },
  }), { status: 200, headers: { "content-type": "text/event-stream" } });
};

const runtime = await createFxTerminal({
  backend: "wasm",
  wasm: await readFile(wasmPath),
  terminal,
  env: {
    FX_PROVIDER: "litellm",
    FX_MODEL: model,
    LITELLM_CHAT_URL: chatUrl,
    AI_GATEWAY_API_KEY: sentinelKey,
  },
  fetch: guardedFetch,
  onEvent(event) { events.push(event); },
});
await Promise.race([
  runtime.interactive,
  new Promise((_, reject) => setTimeout(() => reject(new Error("LiteLLM terminal startup timed out")), 5000)),
]);
runtime.write("say hello\r");
const decoder = new TextDecoder();
const text = () => decoder.decode(Buffer.concat(output.map((chunk) => Buffer.from(chunk))));
const deadline = Date.now() + 5000;
while (requests.length === 0) {
  if (Date.now() >= deadline) throw new Error("LiteLLM request timed out");
  await new Promise((resolveWait) => setTimeout(resolveWait, 10));
}
const renderDeadline = Date.now() + 10_000;
while (!text().includes("Z")) {
  if (Date.now() >= renderDeadline) throw new Error("OpenAI SSE rendering timed out");
  await new Promise((resolveWait) => setTimeout(resolveWait, 10));
}
runtime.write("/credits\r");
await new Promise((resolveWait) => setTimeout(resolveWait, 50));
runtime.write("/login\r");
await new Promise((resolveWait) => setTimeout(resolveWait, 50));
runtime.write("/exit\r");
const exitCode = await runtime.exited;
const terminalText = text();
const serializedEvents = JSON.stringify(events);
if (exitCode !== 0) throw new Error(`unexpected exit code ${exitCode}`);
if (requests.length !== 1) throw new Error(`expected one LiteLLM request, got ${requests.length}`);
if (!terminalText.includes("Z")) throw new Error("OpenAI SSE content was not rendered");
if (terminalText.includes(sentinelKey) || serializedEvents.includes(sentinelKey)) throw new Error("credential leaked to output or events");
if (!terminalText.includes("credits are unavailable for LiteLLM")) throw new Error("LiteLLM credits were not disabled");
if (!terminalText.includes("Login and account switching are unavailable")) throw new Error("LiteLLM login was not disabled");
if (dataListeners.size || resizeListeners.size) throw new Error("terminal listeners leaked");
console.error("term LiteLLM BYOK smoke passed");
