/**
 * One place that knows how to talk to the backend.
 *
 * Every call goes through `request`, so a failed fetch has one shape and one
 * place to change. The API is same-origin in development (Vite proxies
 * /api), which keeps the session cookie working without any CORS dance.
 */

import type {
  ChatResponse,
  EvalRun,
  MarketCheck,
  Order,
  Policy,
  Product,
} from "./types";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      ...init,
    });
  } catch {
    // A network failure is almost always "the backend is not running", and
    // saying so is more use than "Failed to fetch".
    throw new ApiError(
      "Could not reach the server. Is the backend running on port 8000?",
      0,
    );
  }

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
      else if (Array.isArray(body?.detail)) detail = body.detail[0]?.msg ?? detail;
    } catch {
      /* a non-JSON error body is not worth a second failure */
    }
    throw new ApiError(detail, response.status);
  }

  return response.json() as Promise<T>;
}

// --- assistant -------------------------------------------------------------

export const sendMessage = (message: string, threadId?: string) =>
  request<ChatResponse>("/chat", {
    method: "POST",
    body: JSON.stringify({ message, thread_id: threadId }),
  });

export const answerGate = (
  threadId: string,
  gate: 1 | 2,
  decision: "approve" | "reject" | "edit",
  lines?: Array<Record<string, unknown>>,
) =>
  request<ChatResponse>("/resume", {
    method: "POST",
    body: JSON.stringify({ thread_id: threadId, gate, decision, lines }),
  });

export const loadThread = (threadId: string) =>
  request<ChatResponse>(`/threads/${threadId}`);

// --- catalogue -------------------------------------------------------------

export interface ProductQuery {
  category?: string;
  max_price?: number;
  feature?: string[];
  in_stock?: boolean;
  q?: string;
}

export function listProducts(query: ProductQuery = {}) {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === "" || value === null) continue;
    if (Array.isArray(value)) value.forEach((v) => params.append(key, String(v)));
    else params.set(key, String(value));
  }
  const qs = params.toString();
  return request<Product[]>(`/products${qs ? `?${qs}` : ""}`);
}

export const getProduct = (id: string) => request<Product>(`/products/${id}`);
/** 404 when the product has no sampled prices, which is not an error. */
export const getMarketCheck = (id: string) =>
  request<MarketCheck>(`/products/${id}/market`);

export const listCategories = () => request<string[]>("/categories");
export const listPolicies = () => request<Policy[]>("/policies");
export const getPolicy = (id: string) => request<Policy>(`/policies/${id}`);

// --- orders ----------------------------------------------------------------

export const listOrders = () => request<Order[]>("/orders");
export const getOrder = (id: string) => request<Order>(`/orders/${id}`);

// --- meta ------------------------------------------------------------------

export const getHealth = () => request<Record<string, unknown>>("/health");
/** 404 until `python -m eval.run` has written a results file. */
export const getEval = (run?: string) =>
  request<EvalRun>(`/eval${run ? `?run=${encodeURIComponent(run)}` : ""}`);

export const listEvalRuns = () => request<string[]>("/eval/runs");
