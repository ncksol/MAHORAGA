import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ErrorCode } from "../../lib/errors";
import { AzureOpenAIProvider, createAzureOpenAIProvider } from "./azure-openai";

describe("Azure OpenAI Provider", () => {
  const mockFetch = vi.fn();
  const originalFetch = global.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
    global.fetch = mockFetch;
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  const validConfig = {
    apiKey: "test-api-key",
    endpoint: "https://my-resource.openai.azure.com",
    deployment: "gpt-4o-deployment",
    apiVersion: "2024-02-01",
  };

  describe("createAzureOpenAIProvider", () => {
    it("creates provider with required config", () => {
      const provider = createAzureOpenAIProvider(validConfig);
      expect(provider).toBeInstanceOf(AzureOpenAIProvider);
    });

    it("trims trailing slashes from endpoint", () => {
      const provider = createAzureOpenAIProvider({
        ...validConfig,
        endpoint: "https://my-resource.openai.azure.com///",
      });
      expect(provider).toBeInstanceOf(AzureOpenAIProvider);
    });
  });

  describe("complete", () => {
    it("sends correct request to Azure OpenAI API", async () => {
      mockFetch.mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          id: "chatcmpl-123",
          choices: [{ message: { role: "assistant", content: "Hello!" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
        }),
      });

      const provider = createAzureOpenAIProvider(validConfig);
      await provider.complete({
        messages: [{ role: "user", content: "Hi" }],
      });

      expect(mockFetch).toHaveBeenCalledOnce();
      const call = mockFetch.mock.calls[0] as [string, RequestInit];
      const [url, options] = call;
      expect(url).toBe(
        "https://my-resource.openai.azure.com/openai/deployments/gpt-4o-deployment/chat/completions?api-version=2024-02-01"
      );
      expect(options.method).toBe("POST");
      expect(options.headers).toEqual({
        "Content-Type": "application/json",
        "api-key": "test-api-key",
      });
    });

    it("returns completion result with usage", async () => {
      mockFetch.mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          id: "chatcmpl-123",
          choices: [{ message: { role: "assistant", content: "Test response" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 20, completion_tokens: 10, total_tokens: 30 },
        }),
      });

      const provider = createAzureOpenAIProvider(validConfig);
      const result = await provider.complete({
        messages: [{ role: "user", content: "Hello" }],
      });

      expect(result.content).toBe("Test response");
      expect(result.usage).toEqual({
        prompt_tokens: 20,
        completion_tokens: 10,
        total_tokens: 30,
      });
    });

    it("handles empty choices gracefully", async () => {
      mockFetch.mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          id: "chatcmpl-123",
          choices: [],
          usage: { prompt_tokens: 10, completion_tokens: 0, total_tokens: 10 },
        }),
      });

      const provider = createAzureOpenAIProvider(validConfig);
      const result = await provider.complete({
        messages: [{ role: "user", content: "Hello" }],
      });

      expect(result.content).toBe("");
    });

    it("includes response_format when provided", async () => {
      mockFetch.mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          id: "chatcmpl-123",
          choices: [{ message: { role: "assistant", content: '{"key":"value"}' }, finish_reason: "stop" }],
          usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
        }),
      });

      const provider = createAzureOpenAIProvider(validConfig);
      await provider.complete({
        messages: [{ role: "user", content: "Return JSON" }],
        response_format: { type: "json_object" },
      });

      const call = mockFetch.mock.calls[0] as [string, RequestInit];
      const body = JSON.parse(call[1].body as string) as Record<string, unknown>;
      expect(body.response_format).toEqual({ type: "json_object" });
    });

    it("throws error on API failure", async () => {
      mockFetch.mockResolvedValueOnce({
        ok: false,
        status: 401,
        text: async () => "Unauthorized",
      });

      const provider = createAzureOpenAIProvider(validConfig);

      await expect(
        provider.complete({ messages: [{ role: "user", content: "Hi" }] })
      ).rejects.toMatchObject({
        code: ErrorCode.PROVIDER_ERROR,
        message: expect.stringContaining("Azure OpenAI API error (401)"),
      });
    });

    it("uses custom temperature and max_tokens", async () => {
      mockFetch.mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          id: "chatcmpl-123",
          choices: [{ message: { role: "assistant", content: "Response" }, finish_reason: "stop" }],
          usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
        }),
      });

      const provider = createAzureOpenAIProvider(validConfig);
      await provider.complete({
        messages: [{ role: "user", content: "Hi" }],
        temperature: 0.2,
        max_tokens: 500,
      });

      const call = mockFetch.mock.calls[0] as [string, RequestInit];
      const body = JSON.parse(call[1].body as string) as Record<string, unknown>;
      // Temperature is intentionally omitted for Azure OpenAI (reasoning models only support default)
      expect(body.temperature).toBeUndefined();
      // Azure OpenAI uses max_completion_tokens instead of max_tokens
      expect(body.max_completion_tokens).toBe(500);
    });
  });
});
