/**
 * The routing shell.
 *
 * Three jobs live here and nowhere else:
 *
 * 1. The route table. Five surfaces, one of which (/checkout) exists only
 *    because Gate 2 is a decision that deserves a page rather than a chat
 *    bubble - a shopper about to spend money should see the whole order.
 *
 * 2. Restoring the thread once on mount. The thread id survives a refresh in
 *    localStorage, so the graph paused at a gate is reachable again. Without
 *    this the shopper reloads and the approval they were asked for is
 *    stranded in a checkpoint nobody can answer.
 *
 * 3. Moving the shopper to checkout when Gate 2 opens. The chat page can
 *    render Gate 1 inline because it is small; Gate 2 is a page.
 */

import { useEffect, useRef } from "react";
import { Link, Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";

import ChatPage from "./pages/ChatPage";
import CheckoutPage from "./pages/CheckoutPage";
import ConfirmationPage from "./pages/ConfirmationPage";
import EvalPage from "./pages/EvalPage";
import OrdersPage from "./pages/OrdersPage";
import { useAssistant } from "./stores/assistant";
import { isGateTwo } from "./lib/types";

function NavLink({ to, children }: { to: string; children: React.ReactNode }) {
  const { pathname } = useLocation();
  const active = to === "/" ? pathname === "/" : pathname.startsWith(to);
  return (
    <Link
      to={to}
      className={
        active
          ? "border-b-2 border-accent pb-1 text-sm font-medium text-ink"
          : "border-b-2 border-transparent pb-1 text-sm text-muted transition-colors hover:text-ink"
      }
    >
      {children}
    </Link>
  );
}

function Header() {
  const cart = useAssistant((s) => s.cart);
  const reset = useAssistant((s) => s.reset);
  const count = cart?.lines.reduce((n, line) => n + line.qty, 0) ?? 0;

  return (
    <header className="border-b border-line bg-paper">
      <div className="mx-auto flex max-w-6xl items-center gap-8 px-6 py-4">
        <Link to="/" className="text-base font-semibold tracking-tight text-ink">
          Northpeak <span className="font-normal text-muted">Outdoors</span>
        </Link>
        <nav className="flex items-center gap-6">
          <NavLink to="/">Assistant</NavLink>
          <NavLink to="/orders">Orders</NavLink>
          <NavLink to="/eval">Evaluation</NavLink>
        </nav>
        <div className="ml-auto flex items-center gap-4">
          {count > 0 && (
            <span className="text-sm text-muted">
              {count} item{count === 1 ? "" : "s"} &middot; {cart?.total}
            </span>
          )}
          <button
            type="button"
            onClick={reset}
            className="rounded-md border border-line px-3 py-1.5 text-sm text-muted transition-colors hover:border-ink hover:text-ink"
          >
            New conversation
          </button>
        </div>
      </div>
    </header>
  );
}

/**
 * A simulated-payment build should say so on every page, not only on the
 * confirmation. Design rule 5: nobody should be able to mistake this for a
 * real checkout, least of all in a screenshot taken out of context.
 */
function SimulationBanner() {
  return (
    <div className="border-b border-warn/30 bg-warn-soft">
      <p className="mx-auto max-w-6xl px-6 py-1.5 text-xs text-warn">
        Demonstration build &middot; catalogue, prices and payments are simulated &middot;
        no money moves and no card is stored
      </p>
    </div>
  );
}

function ErrorStrip() {
  const error = useAssistant((s) => s.error);
  const dismiss = useAssistant((s) => s.dismissError);
  if (!error) return null;

  return (
    <div className="border-b border-warn/40 bg-warn-soft">
      <div className="mx-auto flex max-w-6xl items-start gap-3 px-6 py-2">
        <p className="text-sm text-warn">{error}</p>
        <button
          type="button"
          onClick={dismiss}
          className="ml-auto text-xs text-warn underline-offset-2 hover:underline"
        >
          Dismiss
        </button>
      </div>
    </div>
  );
}

export default function App() {
  const restore = useAssistant((s) => s.restore);
  const pendingGate = useAssistant((s) => s.pendingGate);
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const restored = useRef(false);

  // Once per load, not once per render. StrictMode mounts twice in
  // development and a second restore would be a wasted round trip.
  useEffect(() => {
    if (restored.current) return;
    restored.current = true;
    void restore();
  }, [restore]);

  useEffect(() => {
    if (isGateTwo(pendingGate) && pathname !== "/checkout") {
      navigate("/checkout");
    }
  }, [pendingGate, pathname, navigate]);

  return (
    <div className="flex min-h-screen flex-col bg-paper text-ink">
      <SimulationBanner />
      <Header />
      <ErrorStrip />
      <main className="flex-1">
        <Routes>
          <Route path="/" element={<ChatPage />} />
          <Route path="/checkout" element={<CheckoutPage />} />
          <Route path="/orders" element={<OrdersPage />} />
          <Route path="/orders/:orderId" element={<ConfirmationPage />} />
          <Route path="/eval" element={<EvalPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}
