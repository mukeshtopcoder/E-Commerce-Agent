/**
 * Gate 1: the cart the agent proposes, and the shopper's answer to it.
 *
 * This card is the first of the two human approvals, and the reason the
 * agent cannot quietly buy anything. Three rules it enforces:
 *
 * - Nothing is in the cart yet. The wording is "add to cart", never
 *   "confirm", because approving here only fills a basket.
 *
 * - Changing a field turns Approve into "Approve with changes". A shopper
 *   who picked a different size and then pressed a plain Approve would get
 *   the agent's original choice, which is exactly the silent override the
 *   gate exists to prevent.
 *
 * - Only size, colour and quantity are editable, because they are the only
 *   fields the backend reads back from an edit. Offering an editable price
 *   would be theatre.
 */

import { useMemo, useState } from "react";

import type { GateOne, GateOneLine } from "../lib/types";
import { useAssistant } from "../stores/assistant";

interface Draft {
  size: string;
  colour: string;
  qty: number;
}

const draftOf = (line: GateOneLine): Draft => ({
  size: line.size,
  colour: line.colour,
  qty: line.qty,
});

export default function ApprovalCard({ gate }: { gate: GateOne }) {
  const answer = useAssistant((s) => s.answer);
  const busy = useAssistant((s) => s.busy);

  // Keyed by product_id because that is what an edit is matched on; a
  // proposed cart never holds the same product twice.
  const [drafts, setDrafts] = useState<Record<string, Draft>>(() =>
    Object.fromEntries(gate.lines.map((line) => [line.product_id, draftOf(line)])),
  );

  const changed = useMemo(
    () =>
      gate.lines.some((line) => {
        const draft = drafts[line.product_id];
        if (!draft) return false;
        return (
          draft.size !== line.size ||
          draft.colour !== line.colour ||
          draft.qty !== line.qty
        );
      }),
    [drafts, gate.lines],
  );

  const set = (productId: string, patch: Partial<Draft>) =>
    setDrafts((current) => ({
      ...current,
      [productId]: { ...current[productId], ...patch },
    }));

  const approve = () => {
    if (!changed) {
      void answer("approve");
      return;
    }
    void answer(
      "edit",
      gate.lines.map((line) => ({
        product_id: line.product_id,
        ...drafts[line.product_id],
      })),
    );
  };

  return (
    <section className="rounded-xl border-2 border-accent/40 bg-accent-soft p-5">
      <header className="flex items-baseline gap-2">
        <h2 className="text-sm font-semibold text-ink">
          Approve before this goes in your cart
        </h2>
        <span className="ml-auto rounded-full bg-accent/10 px-2 py-0.5 text-[11px] font-medium text-accent">
          Gate 1 of 2
        </span>
      </header>

      {gate.problem && (
        <p className="mt-3 rounded-md border border-warn/40 bg-warn-soft px-3 py-2 text-xs text-warn">
          {gate.problem}
        </p>
      )}

      <ul className="mt-4 space-y-4">
        {gate.lines.map((line) => {
          const draft = drafts[line.product_id] ?? draftOf(line);
          return (
            <li
              key={line.product_id}
              className="rounded-lg border border-line bg-white p-4"
            >
              <div className="flex items-baseline justify-between gap-4">
                <p className="text-sm font-medium text-ink">{line.name}</p>
                <p className="shrink-0 text-sm text-ink">{line.line_total}</p>
              </div>
              <p className="mt-0.5 font-mono text-[11px] text-muted">
                {line.product_id} &middot; {line.unit_price} each
              </p>

              <div className="mt-3 flex flex-wrap gap-3">
                <label className="text-xs text-muted">
                  Size
                  <select
                    value={draft.size}
                    disabled={busy}
                    onChange={(e) => set(line.product_id, { size: e.target.value })}
                    className="ml-2 rounded border border-line bg-white px-2 py-1 text-xs text-ink"
                  >
                    {/* The agent's own choice stays selectable even if it is
                        out of stock, so the gate never silently rewrites it. */}
                    {[...new Set([line.size, ...line.sizes_available])].map((size) => (
                      <option key={size} value={size}>
                        {size}
                        {line.sizes_available.includes(size) ? "" : " (out of stock)"}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="text-xs text-muted">
                  Colour
                  <select
                    value={draft.colour}
                    disabled={busy}
                    onChange={(e) => set(line.product_id, { colour: e.target.value })}
                    className="ml-2 rounded border border-line bg-white px-2 py-1 text-xs text-ink"
                  >
                    {[...new Set([line.colour, ...line.colours_available])].map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="text-xs text-muted">
                  Qty
                  <input
                    type="number"
                    min={1}
                    max={9}
                    value={draft.qty}
                    disabled={busy}
                    onChange={(e) =>
                      set(line.product_id, {
                        qty: Math.max(1, Math.min(9, Number(e.target.value) || 1)),
                      })
                    }
                    className="ml-2 w-14 rounded border border-line bg-white px-2 py-1 text-xs text-ink"
                  />
                </label>
              </div>
            </li>
          );
        })}
      </ul>

      {gate.cart_total_after && (
        <p className="mt-4 text-xs text-muted">
          Cart total if you approve: <span className="text-ink">{gate.cart_total_after}</span>
          {changed && " (before your changes)"}
        </p>
      )}

      <div className="mt-4 flex items-center gap-3">
        <button
          type="button"
          onClick={approve}
          disabled={busy}
          className="rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white disabled:opacity-40"
        >
          {changed ? "Approve with changes" : "Add to cart"}
        </button>
        <button
          type="button"
          onClick={() => void answer("reject")}
          disabled={busy}
          className="rounded-lg border border-line bg-white px-4 py-2 text-sm text-muted transition-colors hover:border-ink hover:text-ink disabled:opacity-40"
        >
          No thanks
        </button>
        <p className="text-xs text-muted">Nothing is bought at this step.</p>
      </div>
    </section>
  );
}
