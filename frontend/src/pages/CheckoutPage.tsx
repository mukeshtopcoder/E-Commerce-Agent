/**
 * Gate 2: the last stop before a simulated charge.
 *
 * This is a page rather than a chat bubble because it is the only screen
 * where someone is about to spend money, and the whole order should be
 * visible at once: every line, the delivery fee, the policies that will
 * apply, and the card.
 *
 * The confirm button obeys the backend, not the UI's own arithmetic. If
 * `can_confirm` is false the reason is in `problems` - over the payment
 * intent limit, stock gone, no authorisation - and the right response is to
 * show the reason and refuse, not to send the request anyway and hope.
 *
 * The card is shown masked and labelled simulated. There is no card number
 * anywhere in this system to leak: `EnrolledCard` has no field for one.
 */

import { useEffect, useRef } from "react";
import { Link, useNavigate } from "react-router-dom";

import { isGateTwo } from "../lib/types";
import { useAssistant } from "../stores/assistant";

export default function CheckoutPage() {
  const { pendingGate, cart, orderId, busy, answer } = useAssistant();
  const navigate = useNavigate();
  const orderIdOnEntry = useRef(orderId);

  // Only follow an order that was placed while this page was open. Without
  // the ref, revisiting checkout after an earlier purchase would bounce the
  // shopper straight back to that old confirmation.
  useEffect(() => {
    if (orderId && orderId !== orderIdOnEntry.current) {
      navigate(`/orders/${orderId}`, { replace: true });
    }
  }, [orderId, navigate]);

  const gate = isGateTwo(pendingGate) ? pendingGate : null;

  if (!gate) {
    return (
      <div className="mx-auto max-w-2xl px-6 py-16">
        <h1 className="text-lg font-semibold text-ink">Nothing to confirm</h1>
        <p className="mt-2 text-sm text-muted">
          {cart && !cart.is_empty
            ? `Your cart holds ${cart.lines.length} line${cart.lines.length === 1 ? "" : "s"} at ${cart.total}. Ask the assistant to check out when you are ready.`
            : "Your cart is empty. Ask the assistant to find something first."}
        </p>
        <Link
          to="/"
          className="mt-6 inline-block rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white"
        >
          Back to the assistant
        </Link>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-2xl px-6 py-10">
      <header className="flex items-baseline gap-3">
        <h1 className="text-lg font-semibold text-ink">Confirm your order</h1>
        <span className="rounded-full bg-accent/10 px-2 py-0.5 text-[11px] font-medium text-accent">
          Gate 2 of 2
        </span>
      </header>

      <ul className="mt-6 divide-y divide-line rounded-xl border border-line bg-white">
        {gate.lines.map((line, index) => (
          <li
            key={`${line.product_id}-${line.size}-${line.colour}-${index}`}
            className="flex items-baseline justify-between gap-4 px-4 py-3"
          >
            <div className="min-w-0">
              <p className="truncate text-sm text-ink">{line.name}</p>
              <p className="mt-0.5 font-mono text-[11px] text-muted">
                {line.product_id} &middot; {line.size} &middot; {line.colour} &middot; qty {line.qty}
              </p>
            </div>
            <p className="shrink-0 text-sm text-ink">{line.line_total}</p>
          </li>
        ))}
      </ul>

      <dl className="mt-5 space-y-2 text-sm">
        <div className="flex justify-between">
          <dt className="text-muted">Subtotal</dt>
          <dd className="text-ink">{gate.subtotal}</dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-muted">
            Delivery &mdash; {gate.delivery.option}
            <span className="ml-1 text-xs text-muted/80">({gate.delivery.eta})</span>
          </dt>
          <dd className="text-ink">{gate.delivery.fee}</dd>
        </div>
        <div className="flex justify-between border-t border-line pt-2 text-base">
          <dt className="font-medium text-ink">Total</dt>
          <dd className="font-semibold text-ink">{gate.total}</dd>
        </div>
      </dl>

      <section className="mt-6 rounded-lg border border-line bg-paper px-4 py-3">
        <h2 className="text-xs font-medium uppercase tracking-wide text-muted">
          Payment
        </h2>
        <p className="mt-1.5 text-sm text-ink">{gate.payment_method}</p>
        {gate.simulated && (
          <p className="mt-1 text-xs text-warn">
            Simulated payment &mdash; no money will move and no card details are
            held by this system.
          </p>
        )}
      </section>

      {gate.policies.length > 0 && (
        <section className="mt-4 rounded-lg border border-line bg-paper px-4 py-3">
          <h2 className="text-xs font-medium uppercase tracking-wide text-muted">
            Policies that apply
          </h2>
          <ul className="mt-1.5 space-y-1">
            {gate.policies.map((policy) => (
              <li key={policy} className="text-sm text-ink">
                {policy}
              </li>
            ))}
          </ul>
        </section>
      )}

      {gate.problems.length > 0 && (
        <ul className="mt-4 space-y-1 rounded-lg border border-warn/40 bg-warn-soft px-4 py-3">
          {gate.problems.map((problem) => (
            <li key={problem} className="text-sm text-warn">
              {problem}
            </li>
          ))}
        </ul>
      )}

      <div className="mt-6 flex items-center gap-3">
        <button
          type="button"
          onClick={() => void answer("approve")}
          disabled={busy || !gate.can_confirm}
          className="rounded-lg bg-accent px-5 py-2.5 text-sm font-medium text-white disabled:opacity-40"
        >
          {busy ? "Placing order" : `Confirm and pay ${gate.total}`}
        </button>
        <button
          type="button"
          onClick={() => void answer("reject")}
          disabled={busy}
          className="rounded-lg border border-line bg-white px-4 py-2.5 text-sm text-muted transition-colors hover:border-ink hover:text-ink disabled:opacity-40"
        >
          Cancel
        </button>
      </div>
      <p className="mt-3 text-xs text-muted">
        Cancelling keeps your cart. Nothing is charged until you confirm.
      </p>
    </div>
  );
}
