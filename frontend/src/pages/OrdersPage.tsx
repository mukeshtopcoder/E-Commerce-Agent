/**
 * Order history - optional, and the first thing to cut if time runs short.
 *
 * It earns its place for one reason: it is the proof that an order outlived
 * the conversation that created it. Everything else in this build lives in
 * memory; orders.json is the only thing written to disk, and this page is
 * where that shows.
 */

import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { listOrders } from "../lib/api";
import type { Order } from "../lib/types";

export default function OrdersPage() {
  const [orders, setOrders] = useState<Order[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    listOrders()
      .then((found) => live && setOrders(found))
      .catch(
        (caught: unknown) =>
          live && setError(caught instanceof Error ? caught.message : String(caught)),
      );
    return () => {
      live = false;
    };
  }, []);

  if (error) {
    return <p className="mx-auto max-w-3xl px-6 py-16 text-sm text-warn">{error}</p>;
  }

  if (!orders) {
    return <p className="mx-auto max-w-3xl px-6 py-16 text-sm text-muted">Loading&hellip;</p>;
  }

  if (orders.length === 0) {
    return (
      <div className="mx-auto max-w-3xl px-6 py-16">
        <h1 className="text-lg font-semibold text-ink">No orders yet</h1>
        <p className="mt-2 text-sm text-muted">
          Orders placed through the assistant appear here, and survive a restart
          because they are written to disk.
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

  // Newest first. The API returns them in the order they were appended.
  const newest = [...orders].reverse();

  return (
    <div className="mx-auto max-w-3xl px-6 py-10">
      <h1 className="text-lg font-semibold text-ink">Your orders</h1>
      <p className="mt-1 text-sm text-muted">
        {orders.length} simulated order{orders.length === 1 ? "" : "s"} &middot; no
        money moved for any of them
      </p>

      <ul className="mt-6 divide-y divide-line rounded-xl border border-line bg-white">
        {newest.map((order) => {
          const items = order.lines.reduce((n, line) => n + line.qty, 0);
          return (
            <li key={order.order_id}>
              <Link
                to={`/orders/${order.order_id}`}
                className="flex items-baseline justify-between gap-4 px-4 py-3 transition-colors hover:bg-paper"
              >
                <div className="min-w-0">
                  <p className="font-mono text-sm text-ink">{order.order_id}</p>
                  <p className="mt-0.5 text-xs text-muted">
                    {new Date(order.created_at).toLocaleDateString("en-GB", {
                      dateStyle: "medium",
                    })}{" "}
                    &middot; {items} item{items === 1 ? "" : "s"} &middot;{" "}
                    {order.delivery.option} delivery
                  </p>
                </div>
                <div className="shrink-0 text-right">
                  <p className="text-sm text-ink">{order.total_display}</p>
                  <p
                    className={
                      order.payment.status === "captured"
                        ? "text-xs text-muted"
                        : "text-xs text-warn"
                    }
                  >
                    {order.payment.status}
                  </p>
                </div>
              </Link>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
