/**
 * One product, as the assistant's answer refers to it.
 *
 * It takes an id, not a product, because the chat response returns ids and
 * the card is the thing that knows how to turn one into a card. The fetch is
 * cached at module level: a conversation mentions the same jacket across
 * several turns, and re-fetching it each time would be a round trip to say
 * the same thing.
 *
 * The price shown is `product.price`, the string the server formatted. The
 * UI formats no money anywhere, because `format_pence` is the one place
 * money becomes text and two places would eventually disagree.
 */

import { useEffect, useState } from "react";

import PriceBar from "./PriceBar";
import { getProduct } from "../lib/api";
import type { Product } from "../lib/types";

const cache = new Map<string, Promise<Product>>();

const load = (id: string) => {
  const hit = cache.get(id);
  if (hit) return hit;
  const promise = getProduct(id);
  cache.set(id, promise);
  // A failed fetch must not be cached, or the card can never recover.
  promise.catch(() => cache.delete(id));
  return promise;
};

export default function ProductCard({ productId }: { productId: string }) {
  const [product, setProduct] = useState<Product | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let live = true;
    setProduct(null);
    setFailed(false);
    load(productId)
      .then((found) => live && setProduct(found))
      .catch(() => live && setFailed(true));
    return () => {
      live = false;
    };
  }, [productId]);

  if (failed) {
    return (
      <article className="rounded-xl border border-line bg-white p-4">
        <p className="font-mono text-xs text-muted">{productId}</p>
        <p className="mt-1 text-sm text-warn">
          This product could not be loaded from the catalogue.
        </p>
      </article>
    );
  }

  if (!product) {
    return (
      <article className="h-56 animate-pulse rounded-xl border border-line bg-white" />
    );
  }

  return (
    <article className="flex flex-col rounded-xl border border-line bg-white p-4">
      <div className="flex gap-4">
        <img
          src={product.image}
          alt=""
          width={72}
          height={72}
          className="h-18 w-18 shrink-0 rounded-lg border border-line bg-paper object-cover"
        />
        <div className="min-w-0">
          <p className="text-xs text-muted">{product.brand}</p>
          <h3 className="truncate text-sm font-medium text-ink">{product.name}</h3>
          <p className="mt-1 text-sm font-semibold text-ink">{product.price}</p>
          <p className="mt-0.5 text-[11px] text-muted">
            <span className="font-mono">{product.id}</span>
            {" \u00b7 "}
            {product.rating.toFixed(1)}/5
            {" \u00b7 "}
            {product.in_stock ? (
              <span>{product.sizes_in_stock.join(", ")} in stock</span>
            ) : (
              <span className="text-warn">out of stock</span>
            )}
          </p>
        </div>
      </div>

      <p className="mt-3 line-clamp-3 text-xs leading-relaxed text-muted">
        {product.description}
      </p>

      {product.features.length > 0 && (
        <ul className="mt-2 flex flex-wrap gap-1.5">
          {product.features.slice(0, 4).map((feature) => (
            <li
              key={feature}
              className="rounded border border-line px-1.5 py-0.5 text-[10px] text-muted"
            >
              {feature}
            </li>
          ))}
        </ul>
      )}

      <PriceBar productId={product.id} />
    </article>
  );
}
