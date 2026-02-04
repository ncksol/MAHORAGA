import { createError, ErrorCode } from "../../lib/errors";
import type { CompletionParams, CompletionResult, LLMProvider } from "../types";

export interface AzureOpenAIConfig {
  endpoint: string;
  deployment: string;
  apiVersion: string;
  // API Key auth
  apiKey?: string;
  // Entra ID auth (client credentials flow)
  tenantId?: string;
  clientId?: string;
  clientSecret?: string;
}

interface AzureOpenAIResponse {
  id: string;
  choices: Array<{
    message: {
      role: string;
      content: string;
    };
    finish_reason: string;
  }>;
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
}

interface TokenResponse {
  access_token: string;
  expires_in: number;
  token_type: string;
}

export class AzureOpenAIProvider implements LLMProvider {
  private endpoint: string;
  private deployment: string;
  private apiVersion: string;
  private apiKey?: string;
  private tenantId?: string;
  private clientId?: string;
  private clientSecret?: string;
  private accessToken?: string;
  private tokenExpiry?: number;

  constructor(config: AzureOpenAIConfig) {
    this.endpoint = config.endpoint.trim().replace(/\/+$/, "");
    this.deployment = config.deployment;
    this.apiVersion = config.apiVersion;
    this.apiKey = config.apiKey;
    this.tenantId = config.tenantId;
    this.clientId = config.clientId;
    this.clientSecret = config.clientSecret;
  }

  private async getAccessToken(): Promise<string> {
    // Return cached token if still valid (with 5 min buffer)
    if (this.accessToken && this.tokenExpiry && Date.now() < this.tokenExpiry - 300000) {
      return this.accessToken;
    }

    if (!this.tenantId || !this.clientId || !this.clientSecret) {
      throw createError(ErrorCode.INVALID_INPUT, "Entra ID credentials not configured");
    }

    const tokenUrl = `https://login.microsoftonline.com/${this.tenantId}/oauth2/v2.0/token`;
    const params = new URLSearchParams({
      grant_type: "client_credentials",
      client_id: this.clientId,
      client_secret: this.clientSecret,
      scope: "https://cognitiveservices.azure.com/.default",
    });

    const response = await fetch(tokenUrl, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: params.toString(),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw createError(ErrorCode.PROVIDER_ERROR, `Azure AD token error (${response.status}): ${errorText}`);
    }

    const data = (await response.json()) as TokenResponse;
    this.accessToken = data.access_token;
    this.tokenExpiry = Date.now() + data.expires_in * 1000;
    return this.accessToken;
  }

  async complete(params: CompletionParams): Promise<CompletionResult> {
    const url = `${this.endpoint}/openai/deployments/${this.deployment}/chat/completions?api-version=${this.apiVersion}`;

    // Note: Some Azure OpenAI models (like o1/GPT-5) only support temperature=1
    // We omit temperature to use the model's default
    const body: Record<string, unknown> = {
      messages: params.messages,
      max_completion_tokens: params.max_tokens ?? 1024,
    };

    if (params.response_format) {
      body.response_format = params.response_format;
    }

    // Use API key if available, otherwise use Entra ID token
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (this.apiKey) {
      headers["api-key"] = this.apiKey;
    } else {
      const token = await this.getAccessToken();
      headers["Authorization"] = `Bearer ${token}`;
    }

    const response = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw createError(ErrorCode.PROVIDER_ERROR, `Azure OpenAI API error (${response.status}): ${errorText}`);
    }

    const data = (await response.json()) as AzureOpenAIResponse;

    const content = data.choices[0]?.message?.content ?? "";

    return {
      content,
      usage: {
        prompt_tokens: data.usage.prompt_tokens,
        completion_tokens: data.usage.completion_tokens,
        total_tokens: data.usage.total_tokens,
      },
    };
  }
}

export function createAzureOpenAIProvider(config: AzureOpenAIConfig): AzureOpenAIProvider {
  return new AzureOpenAIProvider(config);
}
