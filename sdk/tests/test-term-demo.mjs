#!/usr/bin/env node
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = fileURLToPath(new URL(".", import.meta.url));
const html = await readFile(resolve(scriptDir, "../term-demo.html"), "utf8");
const expect = (condition, message) => { if (!condition) throw new Error(message); };

expect(/<input[^>]+type="password"[^>]+required/.test(html), "LiteLLM password form is missing");
expect(html.includes('const litellmChatUrl = "https://litellm.clyde.blinkyhub.com/v1/chat/completions"'), "exact LiteLLM URL is missing");
expect(html.includes('const litellmModel = "bedrock-openai-gpt-5-5"'), "fixed LiteLLM model is missing");
expect(html.includes('url !== litellmChatUrl'), "URL egress guard is missing");
expect(html.includes('init.method !== "POST"'), "method egress guard is missing");
expect(html.includes('body.model !== litellmModel'), "model egress guard is missing");
expect(html.includes('redirect: "error"'), "redirect rejection is missing");
expect(html.includes('credentialInput.value = ""') && html.includes("credentialGate.remove()"), "submitted key is retained in the DOM");
expect(!html.includes("oauthSessionStore"), "demo still installs an OAuth session store");
expect(!html.includes("FX_API_KEY") && !html.includes("fx.term.oauth-session"), "demo still reads or stores a browser credential");
expect(!/localStorage\.(?:setItem|getItem)\([^\n]*litellm/i.test(html), "demo browser storage references the LiteLLM credential");
console.error("term demo BYOK boundary passed");
