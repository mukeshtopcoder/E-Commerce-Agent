/**
 * Our price against the sampled market, as a bar.
 *
 * The honest version of a price comparison. Three things keep it honest:
 *
 * - The retailers are fictional and the links go to example.com. Attributing
 *   invented prices to real shops would be fabricated competitive data, which
 *   is not a thing this project will produce even as demo content.
 *
 * - The illustrative-sample label is rendered every time, next to the
 *   numbers, not tucked into a tooltip (design rule 6).
 *
 * - Every figure shown is a string the server formatted. The component uses
 *   the integers only to place the marker, never to display a number.
 *
 * It renders nothing when there is no sample. An empty bar would imply our
 * price sits at the bottom of a range of nothing.
 */

import { useEffect, useState } from "react";

import { getMarketCheck } from "../lib/api";
import type { MarketCheck } from "../lib/types";

const POSITION_WORDING: Record<MarketCheck["position"], string> = {
  below: "below the sample range",
  within: "inside the sample range",
  above: "above the sample range",
  unknown: "not comparable",
};

const POSITION_TONE: Record<MarketCheck["position"], string> = {
  below: "text-accent",
  within: "text-muted",
  above: "text-warn",
  unknown: "text-muted",
};

export default function PriceBar({ productId }: { productId: string }) {
  const [check, setCheck] = useState<MarketCheck | null>(null);

  useEffect(() => {
    let live = true;
    getMarketCheck(productId)
      .then((found) => live && setCheck(found))
      // A 404 means this product is not in the sample, which is ordinary.
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, [productId]);

  if (!check || check.low_pence === null || check.high_pence === null) return null;

  // Pad the span so a price sitting exactly at an end is still visible, and
  // so a single-quote sample does not divide by zero.
  const span = Math.max(check.high_pence - check.low_pence, 1);
  const pad = Math.round(span * 0.35);
  const floor = check.low_pence - pad;
  const ceiling = check.high_pence + pad;
  const at = (pence: number) =>
    `${Math.min(100, Math.max(0, ((pence - floor) / (ceiling - floor)) * 100))}%`;

  return (
    <div className="mt-3 border-t border-line pt-3">
      <div className="flex items-baseline justify-between text-[11px]">
        <span className="text-muted">
          Sample market: {check.low} &ndash; {check.high}
        </span>
        <span className={POSITION_TONE[check.position]}>
          ours is {POSITION_WORDING[check.position]}
        </span>
      </div>

      <div className="relative mt-2 h-1.5">
        <div className="absolute inset-y-0 left-0 right-0 rounded-full bg-line" />
        <div
          className="absolute inset-y-0 rounded-full bg-accent/25"
          style={{ left: at(check.low_pence), right: `calc(100% - ${at(check.high_pence)})` }}
        />
        {check.median_pence !== null && (
          <div
            className="absolute -top-0.5 h-2.5 w-px bg-muted/60"
            style={{ left: at(check.median_pence) }}
            title={`Sample median ${check.median}`}
          />
        )}
        <div
          className="absolute -top-1 h-3.5 w-1 -translate-x-1/2 rounded-full bg-accent"
          style={{ left: at(check.our_price_pence) }}
          title={`Our price ${check.our_price}`}
        />
      </div>

      <ul className="mt-2 space-y-0.5">
        {check.quotes.map((quote) => (
          <li key={quote.store} className="flex justify-between text-[11px] text-muted">
            <span>{quote.store}</span>
            <span>{quote.price}</span>
          </li>
        ))}
      </ul>

      <p className="mt-1.5 text-[10px] uppercase tracking-wide text-muted/80">
        {check.label}
        {check.sampled_days_ago !== null &&
          ` \u00b7 sampled ${check.sampled_days_ago} days ago`}
      </p>
    </div>
  );
}
