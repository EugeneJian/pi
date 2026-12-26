import { describe, expect, it, vi } from "vitest";
import { stream } from "../src/api/openai-responses.ts";
import { getModel, normalizeContext } from "../src/compat.ts";
import { isContextOverflow, isRecoverableOverflow } from "../src/utils/overflow.ts";
import { isRetryableAssistantError, retryAssistantCall } from "../src/utils/retry.ts";

const model = getModel("openai", "gpt-5.4");
const context = normalizeContext({ messages: [{ role: "user", content: "hi", timestamp: 0 }] });
const veto = { "X-Should-Retry": "false" };

describe("OpenAI Responses retry decisions", () => {
	it.each([
		["HTTP failure", () => Response.json({ error: { message: "Unavailable" } }, { status: 503, headers: veto })],
		["interrupted stream", () => new Response("", { headers: { ...veto, "content-type": "text/event-stream" } })],
	] as const)("honors a provider veto across both retry loops on %s", async (_, respond) => {
		const fetch = vi.fn(async () => respond());
		const onResponse = vi.fn();
		const result = await retryAssistantCall(
			() => stream(model, context, { apiKey: "test", fetch, onResponse, maxRetries: 1 }).result(),
			{ enabled: true, maxRetries: 1, baseDelayMs: 1 },
			undefined,
		);

		expect(fetch).toHaveBeenCalledTimes(1);
		expect(onResponse).toHaveBeenCalledExactlyOnceWith(
			expect.objectContaining({ headers: expect.objectContaining({ "x-should-retry": "false" }) }),
			model,
		);
		expect(result.stopReason).toBe("error");
		expect(result.errorMessage).toMatch(/503|stream ended before a terminal response event/);
		expect(result.retryable).toBe(false);
		expect(isRetryableAssistantError(result)).toBe(false);
	});

	it("keeps the overflow diagnosis when the last attempt forbids recovery", async () => {
		const fetch = vi
			.fn()
			.mockResolvedValueOnce(
				Response.json({}, { status: 400, headers: { "x-should-retry": "true", "retry-after-ms": "0" } }),
			)
			.mockResolvedValueOnce(
				Response.json({ error: { code: "request_too_large" } }, { status: 413, headers: veto }),
			);
		const result = await stream(model, context, { apiKey: "test", fetch, maxRetries: 2 }).result();
		expect(fetch).toHaveBeenCalledTimes(2);
		expect(isContextOverflow(result)).toBe(true);
		expect(isRecoverableOverflow(result)).toBe(false);
	});

	it.each([
		{ directive: "true", providerRetries: 1, attempts: 2 },
		{ directive: "true", providerRetries: 0, attempts: 2 },
		{ directive: undefined, providerRetries: 1, attempts: 4 },
	])(
		"uses one budget for explicit permission, preserving defaults ($directive, $providerRetries)",
		async ({ directive, providerRetries, attempts }) => {
			const headers = new Headers({ "retry-after-ms": "0" });
			if (directive) headers.set("x-should-retry", directive);
			const fetch = vi.fn(async () =>
				Response.json({ error: { message: "Unavailable" } }, { status: 503, headers }),
			);
			const result = await retryAssistantCall(
				() => stream(model, context, { apiKey: "test", fetch, maxRetries: providerRetries }).result(),
				{ enabled: true, maxRetries: 1, baseDelayMs: 1 },
				undefined,
			);
			expect(fetch).toHaveBeenCalledTimes(attempts);
			expect(result.stopReason).toBe("error");
		},
	);
});
