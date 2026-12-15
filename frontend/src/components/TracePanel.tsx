/**
 * The live agent trace.
 *
 * Supporting for function, critical for the demo: without it six agents are
 * a black box and the whole system looks like one chat completion. The panel
 * is the only place a viewer can see that routing, retrieval, comparison,
 * policy lookup and grounding are separate steps with separate costs.
 *
 * Two things it does on purpose:
 *
 * - It collapses the `running` event once its `done` arrives. Responses come
 *   back whole, so every "running" is already superseded by the time it is
 *   rendered; showing both would double every step for no information.
 *
 * - It shows tool calls indented under the agent that made them, because
 *   "discovery called search_products with these filters" is the line that
 *   answers "did it really look at the catalogue?".
 */

import { useAssistant } from "../stores/assistant";
import type { TraceEvent } from "../lib/types";

const LABELS: Record<string, string> = {
  orchestrator: "Orchestrator",
  discovery: "Discovery",
  comparison: "Comparison",
  policy: "Policy",
  assemble: "Answer",
  cart: "Cart \u00b7 gate 1",
  checkout: "Checkout \u00b7 gate 2",
};

const label = (agent: string) => LABELS[agent] ?? agent;

/** Drop a `running` event when a terminal event for the same step follows. */
function collapse(trace: TraceEvent[]): TraceEvent[] {
  return trace.filter((event, index) => {
    if (event.status !== "running") return true;
    return !trace
      .slice(index + 1)
      .some(
        (later) =>
          later.agent === event.agent &&
          later.step === event.step &&
          later.status !== "running",
      );
  });
}

function Dot({ status }: { status: TraceEvent["status"] }) {
  const colour =
    status === "error"
      ? "bg-warn"
      : status === "running"
        ? "bg-accent animate-pulse"
        : "bg-accent/40";
  return <span className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${colour}`} />;
}

export default function TracePanel() {
  const trace = useAssistant((s) => s.trace);
  const events = collapse(trace);

  if (events.length === 0) {
    return (
      <p className="px-4 pb-4 text-xs leading-relaxed text-muted">
        Agent steps appear here as the assistant works &mdash; which agent ran,
        which tool it called, and how long it took.
      </p>
    );
  }

  const total = events.reduce((ms, event) => ms + (event.duration_ms ?? 0), 0);

  return (
    <div className="px-4 pb-6">
      <ol className="space-y-3">
        {events.map((event, index) => {
          const isTool = event.step === "tool";
          return (
            <li
              key={`${event.agent}-${event.step}-${index}`}
              className={isTool ? "ml-4 flex gap-2" : "flex gap-2"}
            >
              {!isTool && <Dot status={event.status} />}
              <div className="min-w-0">
                {isTool ? (
                  <p className="font-mono text-[11px] text-accent">
                    {event.tool}
                  </p>
                ) : (
                  <p className="flex items-baseline gap-2 text-xs">
                    <span className="font-medium text-ink">{label(event.agent)}</span>
                    <span className="text-muted">{event.step}</span>
                    {event.duration_ms !== null && (
                      <span className="ml-auto shrink-0 font-mono text-[10px] text-muted">
                        {event.duration_ms} ms
                      </span>
                    )}
                  </p>
                )}
                {event.detail && (
                  <p
                    className={
                      event.status === "error"
                        ? "mt-0.5 break-words text-[11px] leading-relaxed text-warn"
                        : "mt-0.5 break-words text-[11px] leading-relaxed text-muted"
                    }
                  >
                    {event.detail}
                  </p>
                )}
              </div>
            </li>
          );
        })}
      </ol>
      <p className="mt-4 border-t border-line pt-3 font-mono text-[10px] text-muted">
        {events.length} steps &middot; {total} ms of agent time
      </p>
    </div>
  );
}
