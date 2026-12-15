/**
 * The order, after the fact.
 *
 * Doubles as the order detail page (/orders/:orderId), because "the order
 * you just placed" and "an order you placed last week" want the same
 * information. The page reads it back from the API rather than from the
 * store, which is the point: if it renders, the order really was written to
 * disk and can be read again.
 *
 * "Simulated payment - no money moved" is design rule 5 and is not
 * negotiable. A confirmation screen is the single most screenshotted part
 * of a shopping flow, and this one must never be mistaken for a receipt.
 */

import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";

import { ApiError, getOrder } from "../lib/api";
import type { Order } from "../lib/types";

const STATUS_WORDING: Record<string, string> = {
  captured: "Payment simulated and captured",
  declined: "Payment declined",
  error: "Payment could not be processed",
};

export default function ConfirmationPage() {
  const { orderId = "" } = useParams();
  const [order, setOrder] = useState<Order | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    setOrder(null);
    setError(null);
    getOrder(orderId)
      .then((found) => live && setOrder(found))
      .catch((caught: unknown) =>
        live &&
        setError(
          caught instanceof ApiError && caught.status === 404
            ? `No order ${orderId}. It may have been placed before the server last restarted.`
            : caught instanceof Error
              ? caught.message
              : String(caught),
        ),
      );
    return () => {
      live = false;
    };
  }, [orderId]);

  if (error) {
    return (
      <div className="mx-auto max-w-2xl px-6 py-16">
        <h1 className="text-lg font-semibold text-ink">Order not found</h1>
        <p className="mt-2 text-sm text-muted">{error}</p>
        <Link to="/orders" className="mt-6 inline-block text-sm text-accent underline-offset-2 hover:underline">
          All orders
        </Link>
      </div>
    );
  }

  if (!order) {
    return <p className="mx-auto max-w-2xl px-6 py-16 text-sm text-muted">Loading order&hellip;</p>;
  }

  const placed = new Date(order.created_at).toLocaleString("en-GB", {
    dateStyle: "long",
    timeStyle: "short",
  });

  return (
    <div className="mx-auto max-w-2xl px-6 py-10">
      <p className="text-xs font-medium uppercase tracking-wide text-accent">
        {STATUS_WORDING[order.payment.status] ?? order.payment.status}
      </p>
      <h1 className="mt-1 text-2xl font-semibold tracking-tight text-ink">
        Order {order.order_id}
      </h1>
      <p className="mt-1 text-sm text-muted">Placed {placed}</p>

      {order.payment.simulated && (
        <p className="mt-4 rounded-lg border border-warn/40 bg-warn-soft px-4 py-3 text-sm font-medium text-warn">
          Simulated payment &mdash; no money moved.
          <span className="mt-1 block text-xs font-normal">
            Nothing was charged, nothing was shipped, and no card details exist
            in this system to store. {order.payment.message}
          </span>
        </p>
      )}

      <ul className="mt-6 divide-y divide-line rounded-xl border border-line bg-white">
        {order.lines.map((line) => (
          <li
            key={line.product_id + line.size + line.colour}
            className="flex items-baseline justify-between gap-4 px-4 py-3"
          >
            <div className="min-w-0">
              <p className="font-mono text-xs text-muted">{line.product_id}</p>
              <p className="mt-0.5 text-sm text-ink">
                {line.size} &middot; {line.colour} &middot; qty {line.qty}
              </p>
            </div>
            <p className="shrink-0 text-sm text-ink">{line.line_total_display}</p>
          </li>
        ))}
      </ul>

      <dl className="mt-5 space-y-2 text-sm">
        <div className="flex justify-between">
          <dt className="text-muted">
            Delivery &mdash; {order.delivery.option}
            <span className="ml-1 text-xs text-muted/80">({order.delivery.eta_days})</span>
          </dt>
          <dd className="text-ink">{order.delivery.fee_display}</dd>
        </div>
        <div className="flex justify-between border-t border-line pt-2 text-base">
          <dt className="font-medium text-ink">Total</dt>
          <dd className="font-semibold text-ink">{order.total_display}</dd>
        </div>
      </dl>

      {order.policies_shown.length > 0 && (
        <section className="mt-6 rounded-lg border border-line bg-paper px-4 py-3">
          <h2 className="text-xs font-medium uppercase tracking-wide text-muted">
            Policies shown at checkout
          </h2>
          <ul className="mt-1.5 flex flex-wrap gap-2">
            {order.policies_shown.map((policy) => (
              <li key={policy} className="font-mono text-xs text-accent">
                {policy}
              </li>
            ))}
          </ul>
        </section>
      )}

      {/* The audit trail is the evidence that both gates were answered by a
          human. It is small print, but it is the whole safety story. */}
      {Object.keys(order.approvals).length > 0 && (
        <p className="mt-4 text-xs text-muted">
          Approved at{" "}
          {Object.entries(order.approvals)
            .map(
              ([gate, at]) =>
                `${gate.replace("_at", "")} ${new Date(at).toLocaleTimeString("en-GB")}`,
            )
            .join(", ")}
        </p>
      )}

      <div className="mt-8 flex gap-3">
        <Link
          to="/"
          className="rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white"
        >
          Keep shopping
        </Link>
        <Link
          to="/orders"
          className="rounded-lg border border-line bg-white px-4 py-2 text-sm text-muted transition-colors hover:border-ink hover:text-ink"
        >
          All orders
        </Link>
      </div>
    </div>
  );
}
