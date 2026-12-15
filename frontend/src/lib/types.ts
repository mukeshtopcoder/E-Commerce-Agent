/**
 * The shapes the API actually returns.
 *
 * Hand-mirrored from the Pydantic models rather than generated, which is a
 * deliberate trade for a project this size: one file to keep in step, and
 * no build step between changing a schema and seeing the type. The cost is
 * that drift is possible, so anything that matters - money, ids - is
 * checked at the point of use rather than trusted because it type-checks.
 *
 * Money arrives twice: a formatted string for display and an integer of
 * pence for arithmetic. The UI never formats money itself and never adds up
 * a price, because both have a right answer that already exists.
 */

export interface Product {
  id: string;
  name: string;
  brand: string;
  category: string;
  price: string;
  price_pence: number;
  description: string;
  features: string[];
  specs: Record<string, unknown>;
  season: string[];
  activity: string[];
  sizes: string[];
  sizes_in_stock: string[];
  colours: string[];
  rating: number;
  image: string;
  in_stock: boolean;
  policy_tags: string[];
}

export interface Policy {
  id: string;
  title: string;
  category: string;
  applies_to: string[];
  body: string;
  effective_date: string;
}

export interface Source {
  id: string;
  kind: "product" | "policy";
  title: string;
  snippet: string;
}

/** One sampled competitor price. Fictional retailers, example.com links. */
export interface MarketQuote {
  store: string;
  price: string;
  price_pence: number;
  link: string;
  checked_at: string;
}

/**
 * Our price against the sample. Every figure comes formatted as well as
 * numeric, so the bar can position a marker without the UI formatting money.
 * `label` is the illustrative-sample wording and must be rendered with it.
 */
export interface MarketCheck {
  product_id: string;
  our_price: string;
  our_price_pence: number;
  quotes: MarketQuote[];
  low: string | null;
  low_pence: number | null;
  high: string | null;
  high_pence: number | null;
  median: string | null;
  median_pence: number | null;
  position: "below" | "within" | "above" | "unknown";
  label: string;
  sampled_days_ago: number | null;
  summary: string;
}

export interface CartLine {
  line_id: string;
  product_id: string;
  name: string;
  size: string;
  colour: string;
  qty: number;
  unit_price: string;
  line_total: string;
  source: "agent" | "shopper";
}

export interface Cart {
  lines: CartLine[];
  subtotal: string;
  delivery_option: string;
  delivery_fee: string;
  total: string;
  is_empty: boolean;
}

export interface TraceEvent {
  agent: string;
  step: string;
  status: "running" | "done" | "error";
  detail: string | null;
  tool: string | null;
  duration_ms: number | null;
}

/** What Gate 1 shows: proposed lines, with what can be changed. */
export interface GateOneLine {
  product_id: string;
  name: string;
  size: string;
  colour: string;
  qty: number;
  unit_price: string;
  line_total: string;
  sizes_available: string[];
  colours_available: string[];
}

export interface GateOne {
  gate: 1;
  action: "approve_cart";
  lines: GateOneLine[];
  cart_total_after: string | null;
  problem: string | null;
}

/** What Gate 2 shows: the order, the fee, the card, the total. */
export interface GateTwo {
  gate: 2;
  action: "confirm_order";
  lines: Array<{
    product_id: string;
    name: string;
    size: string;
    colour: string;
    qty: number;
    line_total: string;
  }>;
  delivery: { option: string; fee: string; eta: string };
  subtotal: string;
  total: string;
  policies: string[];
  payment_method: string;
  simulated: boolean;
  can_confirm: boolean;
  problems: string[];
}

export type PendingGate = GateOne | GateTwo;

export interface ChatResponse {
  thread_id: string;
  route: string | null;
  answer: string | null;
  sources: Source[];
  products: string[];
  cart: Cart;
  trace: TraceEvent[];
  pending_gate: PendingGate | null;
  order_id: string | null;
  error: string | null;
  fallback_used: boolean;
}

export interface Order {
  order_id: string;
  created_at: string;
  session_id: string;
  lines: Array<{
    product_id: string;
    size: string;
    colour: string;
    qty: number;
    unit_price_pence: number;
    line_total_display: string;
  }>;
  // The fee crosses the wire as pounds under the key `fee` (the field is
  // named fee_pence server-side and aliased). `fee_display` is the string to
  // render - the UI never formats money itself.
  delivery: {
    option: string;
    fee: number;
    fee_display: string;
    eta_days: string;
  };
  total_pence: number;
  total_display: string;
  payment: {
    intent_id: string;
    token_ref: string;
    status: "captured" | "declined" | "error";
    simulated: boolean;
    message: string | null;
  };
  approvals: Record<string, string>;
  policies_shown: string[];
}

export const isGateOne = (gate: PendingGate | null): gate is GateOne =>
  gate?.gate === 1;

export const isGateTwo = (gate: PendingGate | null): gate is GateTwo =>
  gate?.gate === 2;
