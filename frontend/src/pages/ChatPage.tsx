/**
 * The assistant surface: messages, the products a turn referenced, the
 * sources it cited, and the composer.
 *
 * Two decisions worth stating:
 *
 * - The composer is disabled while Gate 1 is open. The backend already
 *   rejects a new message on a thread waiting at a gate (there is no sane
 *   merge of "approve" and "actually make it blue"), so the UI should not
 *   offer an input that will come back as an error. Disabling it is honest;
 *   letting the shopper type and then refusing them is not.
 *
 * - Sources render under the answer, not behind a toggle. The whole claim of
 *   this build is that answers are grounded in the catalogue; hiding the
 *   evidence by default would undercut it.
 */

import { useEffect, useRef, useState } from "react";

import ApprovalCard from "../components/ApprovalCard";
import ProductCard from "../components/ProductCard";
import TracePanel from "../components/TracePanel";
import { isGateOne } from "../lib/types";
import type { Source } from "../lib/types";
import { useAssistant } from "../stores/assistant";
import { useUi } from "../stores/ui";

const OPENERS = [
  "I need a waterproof jacket under \u00a3100 for winter hiking",
  "What is your returns policy on sale items?",
  "Compare the two warmest sleeping bags you have",
  "Show me trail shoes for wet ground under \u00a380",
];

function SourceChips({ sources }: { sources: Source[] }) {
  if (sources.length === 0) return null;
  return (
    <ul className="mt-3 flex flex-wrap gap-2">
      {sources.map((source) => (
        <li
          key={`${source.kind}-${source.id}`}
          title={source.snippet}
          className="rounded-full border border-line bg-paper px-2.5 py-1 text-xs text-muted"
        >
          <span className="font-mono text-[11px] text-accent">{source.id}</span>
          <span className="mx-1.5 text-line">|</span>
          {source.title}
        </li>
      ))}
    </ul>
  );
}

function Composer({ locked }: { locked: boolean }) {
  const send = useAssistant((s) => s.send);
  const busy = useAssistant((s) => s.busy);
  const [text, setText] = useState("");

  const submit = (event: React.FormEvent) => {
    event.preventDefault();
    const value = text;
    setText("");
    void send(value);
  };

  return (
    <form onSubmit={submit} className="border-t border-line bg-paper px-6 py-4">
      <div className="mx-auto flex max-w-3xl gap-3">
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          disabled={locked || busy}
          placeholder={
            locked
              ? "Answer the approval above to carry on"
              : "Tell me what you are looking for"
          }
          className="flex-1 rounded-lg border border-line bg-white px-4 py-2.5 text-sm text-ink placeholder:text-muted/70 focus:border-accent focus:outline-none disabled:bg-paper disabled:text-muted"
        />
        <button
          type="submit"
          disabled={locked || busy || text.trim() === ""}
          className="rounded-lg bg-accent px-5 py-2.5 text-sm font-medium text-white transition-opacity disabled:opacity-40"
        >
          {busy ? "Thinking" : "Send"}
        </button>
      </div>
    </form>
  );
}

export default function ChatPage() {
  const { messages, products, pendingGate, busy, send } = useAssistant();
  const traceOpen = useUi((s) => s.traceOpen);
  const toggleTrace = useUi((s) => s.toggleTrace);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, pendingGate, busy]);

  const gateOne = isGateOne(pendingGate) ? pendingGate : null;

  return (
    <div className="mx-auto flex h-[calc(100vh-7.5rem)] max-w-6xl">
      <section className="flex min-w-0 flex-1 flex-col">
        <div className="flex-1 overflow-y-auto px-6 py-6">
          <div className="mx-auto max-w-3xl space-y-5">
            {messages.length === 0 && (
              <div className="pt-8">
                <h1 className="text-xl font-semibold text-ink">
                  What are you shopping for?
                </h1>
                <p className="mt-2 max-w-prose text-sm text-muted">
                  Describe the trip, the weather and your budget in your own words.
                  Everything quoted back to you comes from this shop&rsquo;s catalogue
                  and policies, with the source shown.
                </p>
                <ul className="mt-6 space-y-2">
                  {OPENERS.map((opener) => (
                    <li key={opener}>
                      <button
                        type="button"
                        onClick={() => void send(opener)}
                        className="w-full rounded-lg border border-line bg-white px-4 py-2.5 text-left text-sm text-ink transition-colors hover:border-accent"
                      >
                        {opener}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {messages.map((message) =>
              message.role === "shopper" ? (
                <div key={message.id} className="flex justify-end">
                  <p className="max-w-[80%] rounded-2xl rounded-br-sm bg-accent px-4 py-2.5 text-sm text-white">
                    {message.text}
                  </p>
                </div>
              ) : (
                <div key={message.id} className="max-w-[90%]">
                  <p className="whitespace-pre-wrap text-sm leading-relaxed text-ink">
                    {message.text}
                  </p>
                  {message.fallback && (
                    <p className="mt-2 text-xs text-warn">
                      This answer fell back to a plain summary because the drafted
                      version cited something the catalogue does not contain.
                    </p>
                  )}
                  <SourceChips sources={message.sources ?? []} />
                </div>
              ),
            )}

            {products.length > 0 && (
              <div className="grid gap-4 pt-2 sm:grid-cols-2">
                {products.map((id) => (
                  <ProductCard key={id} productId={id} />
                ))}
              </div>
            )}

            {gateOne && <ApprovalCard gate={gateOne} />}

            {busy && (
              <p className="text-sm text-muted">
                <span className="inline-block animate-pulse">Working&hellip;</span>
              </p>
            )}

            <div ref={bottom} />
          </div>
        </div>

        <Composer locked={gateOne !== null} />
      </section>

      <aside
        className={
          traceOpen
            ? "w-80 shrink-0 overflow-y-auto border-l border-line bg-white"
            : "shrink-0 border-l border-line"
        }
      >
        <button
          type="button"
          onClick={toggleTrace}
          className="w-full px-4 py-3 text-left text-xs font-medium uppercase tracking-wide text-muted transition-colors hover:text-ink"
        >
          {traceOpen ? "Hide trace" : "Trace"}
        </button>
        {traceOpen && <TracePanel />}
      </aside>
    </div>
  );
}
