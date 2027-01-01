import { test } from "node:test";
import assert from "node:assert/strict";
import {
  extractApiErrorMessage,
  readApiErrorMessage,
} from "../src/lib/utils/api_errors.ts";

test("reads an OpenAI-style error body", () => {
  assert.equal(
    extractApiErrorMessage({ error: { message: "No instance found" } }),
    "No instance found",
  );
});

test("reads a FastAPI detail body", () => {
  assert.equal(extractApiErrorMessage({ detail: "Not found" }), "Not found");
});

test("returns null for a body without an error", () => {
  assert.equal(extractApiErrorMessage({ choices: [] }), null);
  assert.equal(extractApiErrorMessage("text"), null);
});

test("readApiErrorMessage reads an OpenAI-style error body", async () => {
  const response = new Response(
    JSON.stringify({
      error: {
        message:
          "Failed to fetch model: exo-test/does-not-exist-2170 was not found on Hugging Face.",
        type: "Bad Request",
        code: 400,
      },
    }),
    { status: 400, statusText: "Bad Request" },
  );
  assert.equal(
    await readApiErrorMessage(response),
    "Failed to fetch model: exo-test/does-not-exist-2170 was not found on Hugging Face.",
  );
});

test("readApiErrorMessage keeps FastAPI detail messages", async () => {
  const response = new Response(JSON.stringify({ detail: "Not found" }), {
    status: 400,
    statusText: "Bad Request",
  });
  assert.equal(await readApiErrorMessage(response), "Not found");
});

test("readApiErrorMessage falls back to a non-JSON body", async () => {
  const response = new Response("Bad gateway", {
    status: 502,
    statusText: "Bad Gateway",
  });
  assert.equal(await readApiErrorMessage(response), "Bad gateway");
});

test("readApiErrorMessage falls back to the status line for an empty body", async () => {
  const response = new Response("", {
    status: 400,
    statusText: "Bad Request",
  });
  assert.equal(await readApiErrorMessage(response), "400 Bad Request");
});
