/**
 * The evaluation run, read back.
 *
 * Optional, and named in the plan as the first thing to cut. It earns its
 * place by making one claim checkable in public: that the assistant is
 * measured against a fixed test set whose expectations come from the
 * catalogue, not from a previous run someone accepted.
 *
 * The page does not run the evaluation. A web request that kicks off a full
 * test-set run is a way to make a server unresponsive by refreshing a page;
 * the endpoint reads what `python -m eval.run` wrote.
 *
 * Two things it must never soften:
 *
 * - A stub run's cost is a guess from character counts. The money is shown
 *   with that said plainly beside it, not in a footnote, because a figure
 *   that small is exactly the kind someone drops into a slide.
 *
 * - A stub-limited case is not a pass. It is shown in its own colour and
 *   counted separately, so "26/30 with four known stub limits" can never be
 *   read as thirty out of thirty.
 */

import { useEffect, useState } from "react";

import { ApiError, getEval, listEvalRuns } from "../lib/api";
import type { EvalResult, EvalRun } from "../lib/types";

function Stat({
  label,
  value,
  note,
}: {
  label: string;
  value: string;
  note?: string;
}) {
  return (
    <div className="rounded-lg border border-line bg-white px-4 py-3">
      <p className="text-xs uppercase tracking-wide text-muted">{label}</p>
      <p className="mt-1 text-lg font-semibold text-ink">{value}</p>
      {note && <p className="mt-0.5 text-[11px] text-muted">{note}</p>}
    </div>
  );
}

function CaseRow({ result }: { result: EvalResult }) {
  const [open, setOpen] = useState(false);
  const stubLimited = Boolean(result.requires_real_model) && !result.passed;
  const failed = !result.passed && !stubLimited;

  const badge = result.passed
    ? { text: "pass", tone: "text-accent" }
    : stubLimited
      ? { text: "stub", tone: "text-muted" }
      : { text: "FAIL", tone: "text-warn" };

  return (
    <li className={failed ? "bg-warn-soft/40" : undefined}>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-baseline gap-3 px-4 py-2.5 text-left transition-colors hover:bg-paper"
      >
        <span className={`w-10 shrink-0 font-mono text-[11px] ${badge.tone}`}>
          {badge.text}
        </span>
        <span className="w-10 shrink-0 font-mono text-xs text-muted">{result.id}</span>
        <span className="min-w-0 flex-1 truncate text-sm text-ink">{result.query}</span>
        <span className="shrink-0 font-mono text-[11px] text-muted">
          {result.elapsed_ms}ms
        </span>
      </button>

      {open && (
        <div className="border-t border-line px-4 py-3 pl-[4.75rem]">
          <p className="text-[11px] text-muted">
            route <span className="font-mono text-ink">{result.route ?? "none"}</span>
            {result.products.length > 0 && (
              <>
                {" \u00b7 "}products{" "}
                <span className="font-mono text-ink">{result.products.join(", ")}</span>
              </>
            )}
            {result.policies.length > 0 && (
              <>
                {" \u00b7 "}policies{" "}
                <span className="font-mono text-ink">{result.policies.join(", ")}</span>
              </>
            )}
          </p>

          {stubLimited && (
            <p className="mt-2 text-[11px] text-muted">
              Known stub limit: {result.requires_real_model}
            </p>
          )}

          <ul className="mt-2 space-y-1">
            {result.checks.map((check, index) => (
              <li
                key={`${check.check}-${index}`}
                className={check.ok ? "text-[11px] text-muted" : "text-[11px] text-warn"}
              >
                {check.ok ? "\u2713" : "\u2717"} {check.check}
                {check.detail && <span className="ml-1">&mdash; {check.detail}</span>}
              </li>
            ))}
          </ul>

          {result.answer && (
            <p className="mt-3 whitespace-pre-wrap border-l-2 border-line pl-3 text-xs leading-relaxed text-muted">
              {result.answer}
            </p>
          )}
        </div>
      )}
    </li>
  );
}

export default function EvalPage() {
  const [run, setRun] = useState<EvalRun | null>(null);
  const [runs, setRuns] = useState<string[]>([]);
  const [selected, setSelected] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    listEvalRuns()
      .then(setRuns)
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    let live = true;
    setError(null);
    getEval(selected || undefined)
      .then((found) => live && setRun(found))
      .catch((caught: unknown) => {
        if (!live) return;
        setError(
          caught instanceof ApiError && caught.status === 404
            ? "No evaluation has been run yet. Run `python -m eval.run` in the backend directory."
            : caught instanceof Error
              ? caught.message
              : String(caught),
        );
      });
    return () => {
      live = false;
    };
  }, [selected]);

  if (error) {
    return (
      <div className="mx-auto max-w-3xl px-6 py-16">
        <h1 className="text-lg font-semibold text-ink">No results</h1>
        <p className="mt-2 text-sm text-muted">{error}</p>
      </div>
    );
  }

  if (!run) {
    return <p className="mx-auto max-w-4xl px-6 py-16 text-sm text-muted">Loading&hellip;</p>;
  }

  const { summary, results } = run;
  const money =
    summary.usd === null
      ? "unpriced"
      : `$${summary.usd.toFixed(4)}`;

  return (
    <div className="mx-auto max-w-4xl px-6 py-10">
      <header className="flex items-baseline gap-4">
        <h1 className="text-lg font-semibold text-ink">Evaluation</h1>
        {runs.length > 1 && (
          <select
            value={selected}
            onChange={(e) => setSelected(e.target.value)}
            className="ml-auto rounded border border-line bg-white px-2 py-1 text-xs text-ink"
          >
            <option value="">latest ({runs[0]})</option>
            {runs.slice(1).map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        )}
      </header>

      <div className="mt-5 grid gap-3 sm:grid-cols-4">
        <Stat
          label="Cases"
          value={`${summary.cases_passed}/${summary.cases}`}
          note={
            summary.stub_limited_failing
              ? `${summary.stub_limited_failing} known stub limit${summary.stub_limited_failing === 1 ? "" : "s"}, not failures`
              : undefined
          }
        />
        <Stat label="Checks" value={`${summary.checks_passed}/${summary.checks}`} />
        <Stat
          label="Latency"
          value={`${summary.p50_ms}ms`}
          note={`p90 ${summary.p90_ms}ms \u00b7 max ${summary.max_ms}ms`}
        />
        <Stat
          label="Spend"
          value={money}
          note={
            summary.cost_estimated
              ? `estimated \u2014 ${summary.calls} stub calls, tokens counted from characters`
              : `${summary.calls} calls \u00b7 ${summary.input_tokens} in / ${summary.output_tokens} out`
          }
        />
      </div>

      {summary.cost_estimated && (
        <p className="mt-3 rounded-lg border border-warn/40 bg-warn-soft px-4 py-2 text-xs text-warn">
          This run used the stub provider. No model was called, so the spend
          figure is arithmetic over estimated tokens &mdash; it is not a bill.
          {summary.judged === 0 &&
            " Groundedness was not judged for the same reason: the stub judging the stub proves nothing."}
        </p>
      )}

      {summary.judged > 0 && !summary.cost_estimated && (
        <p className="mt-3 text-sm text-muted">
          Grounded:{" "}
          <span className="text-ink">
            {summary.judged_grounded}/{summary.judged}
          </span>{" "}
          answers fully supported by the sources they were given.
        </p>
      )}

      <section className="mt-6">
        <h2 className="text-xs font-medium uppercase tracking-wide text-muted">
          By group
        </h2>
        <ul className="mt-2 space-y-1.5">
          {Object.entries(summary.by_group)
            .sort(([a], [b]) => a.localeCompare(b))
            .map(([group, counts]) => (
              <li key={group} className="flex items-center gap-3">
                <span className="w-24 shrink-0 text-xs text-muted">{group}</span>
                <span className="w-10 shrink-0 font-mono text-[11px] text-ink">
                  {counts.passed}/{counts.total}
                </span>
                <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-line">
                  <span
                    className="block h-full rounded-full bg-accent"
                    style={{ width: `${(counts.passed / counts.total) * 100}%` }}
                  />
                </span>
              </li>
            ))}
        </ul>
      </section>

      <section className="mt-8">
        <h2 className="text-xs font-medium uppercase tracking-wide text-muted">
          Cases
        </h2>
        <ul className="mt-2 divide-y divide-line overflow-hidden rounded-xl border border-line bg-white">
          {results.map((result) => (
            <CaseRow key={result.id} result={result} />
          ))}
        </ul>
      </section>
    </div>
  );
}
