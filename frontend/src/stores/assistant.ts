/**
 * The assistant conversation.
 *
 * The server is the source of truth for everything here - the cart, the
 * trace, whether a gate is open. This store holds what the last response
 * said, plus the message history the server does not send back.
 *
 * `threadId` is kept in localStorage so a refresh resumes the conversation
 * rather than orphaning a paused graph. A gate left open in a thread nobody
 * can reach again is a cart approval the shopper can never answer.
 */

import { create } from "zustand";

import * as api from "../lib/api";
import type { Cart, PendingGate, Source, TraceEvent } from "../lib/types";

const THREAD_KEY = "agentic-shop.thread";

function rememberThread(id: string | null) {
  try {
    if (id) localStorage.setItem(THREAD_KEY, id);
    else localStorage.removeItem(THREAD_KEY);
  } catch {
    /* private browsing, blocked storage - the conversation still works */
  }
}

function recallThread(): string | null {
  try {
    return localStorage.getItem(THREAD_KEY);
  } catch {
    return null;
  }
}

export interface Message {
  id: string;
  role: "shopper" | "assistant";
  text: string;
  sources?: Source[];
  fallback?: boolean;
}

interface AssistantState {
  threadId: string | null;
  messages: Message[];
  trace: TraceEvent[];
  cart: Cart | null;
  pendingGate: PendingGate | null;
  products: string[];
  orderId: string | null;
  busy: boolean;
  error: string | null;

  send: (text: string) => Promise<void>;
  answer: (
    decision: "approve" | "reject" | "edit",
    lines?: Array<Record<string, unknown>>,
  ) => Promise<void>;
  restore: () => Promise<void>;
  reset: () => void;
  dismissError: () => void;
}

const emptyCart: Cart = {
  lines: [],
  subtotal: "£0.00",
  delivery_option: "standard",
  delivery_fee: "£0.00",
  total: "£0.00",
  is_empty: true,
};

let counter = 0;
const nextId = () => `m${++counter}`;

export const useAssistant = create<AssistantState>((set, get) => ({
  threadId: recallThread(),
  messages: [],
  trace: [],
  cart: null,
  pendingGate: null,
  products: [],
  orderId: null,
  busy: false,
  error: null,

  async send(text) {
    const trimmed = text.trim();
    if (!trimmed || get().busy) return;

    set((s) => ({
      busy: true,
      error: null,
      messages: [...s.messages, { id: nextId(), role: "shopper", text: trimmed }],
    }));

    try {
      const reply = await api.sendMessage(trimmed, get().threadId ?? undefined);
      rememberThread(reply.thread_id);
      set((s) => ({
        threadId: reply.thread_id,
        // Trace events are cumulative on the server; appending what this
        // turn returned keeps the panel in order without re-fetching.
        trace: [...s.trace, ...reply.trace],
        cart: reply.cart,
        pendingGate: reply.pending_gate,
        products: reply.products,
        orderId: reply.order_id ?? s.orderId,
        messages: reply.answer
          ? [
              ...s.messages,
              {
                id: nextId(),
                role: "assistant" as const,
                text: reply.answer,
                sources: reply.sources,
                fallback: reply.fallback_used,
              },
            ]
          : s.messages,
        error: reply.error,
      }));
    } catch (error) {
      set({ error: error instanceof Error ? error.message : String(error) });
    } finally {
      set({ busy: false });
    }
  },

  async answer(decision, lines) {
    const { threadId, pendingGate, busy } = get();
    if (!threadId || !pendingGate || busy) return;

    set({ busy: true, error: null });
    try {
      const reply = await api.answerGate(threadId, pendingGate.gate, decision, lines);
      set((s) => ({
        trace: [...s.trace, ...reply.trace],
        cart: reply.cart,
        pendingGate: reply.pending_gate,
        orderId: reply.order_id ?? s.orderId,
        messages: reply.answer
          ? [
              ...s.messages,
              {
                id: nextId(),
                role: "assistant" as const,
                text: reply.answer,
                sources: reply.sources,
                fallback: reply.fallback_used,
              },
            ]
          : s.messages,
        error: reply.error,
      }));
    } catch (error) {
      set({ error: error instanceof Error ? error.message : String(error) });
    } finally {
      set({ busy: false });
    }
  },

  async restore() {
    const id = get().threadId;
    if (!id) return;
    try {
      const reply = await api.loadThread(id);
      set({
        trace: reply.trace,
        cart: reply.cart,
        pendingGate: reply.pending_gate,
        products: reply.products,
        orderId: reply.order_id,
        // The server does not store the conversation as prose, so a reload
        // recovers the open gate and the cart but not the chat history.
        // Saying so beats pretending the messages were lost to a bug.
        messages: reply.answer
          ? [
              {
                id: nextId(),
                role: "assistant" as const,
                text: reply.answer,
                sources: reply.sources,
              },
            ]
          : [],
      });
    } catch {
      // The thread is gone - the server restarted, most likely. Start fresh
      // rather than leaving a dead id in storage forever.
      rememberThread(null);
      set({ threadId: null });
    }
  },

  reset() {
    rememberThread(null);
    set({
      threadId: null,
      messages: [],
      trace: [],
      cart: null,
      pendingGate: null,
      products: [],
      orderId: null,
      error: null,
    });
  },

  dismissError: () => set({ error: null }),
}));

export const cartOrEmpty = (cart: Cart | null) => cart ?? emptyCart;
