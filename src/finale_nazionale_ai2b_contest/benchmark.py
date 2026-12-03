from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter

from .agent import analyze
from .budget import optimize_budget
from .domino import DominoModel
from .scenarios import flood_what_if_run, historical_run
from .sources import write_json


def benchmark(data_dir: Path, *, samples: int = 6, eur_per_hour: float = 0.10) -> Path:
    if samples < 3 or not isfinite(eur_per_hour) or eur_per_hour < 0:
        raise ValueError("Il benchmark richiede almeno tre richieste a caldo e un costo orario non negativo.")
    start = perf_counter()
    model = DominoModel(data_dir)
    data_load_ms = round(1000 * (perf_counter() - start), 2)
    historical = historical_run(model)
    cases = (
        (historical, 1_500_000, "Dove sarebbe convenuto intervenire nello scenario di Lugo?"),
        (flood_what_if_run(model, "039008", 2.5), 1_500_000, "Quali sono le conseguenze dell’alluvione ipotetica?"),
        (flood_what_if_run(model, "039010", 4.0), 4_000_000, "Quali interventi si possono finanziare in questo scenario?"),
    )

    def measure(case) -> dict:
        run, budget_eur, question = case
        start = perf_counter()
        budget = optimize_budget(run.rows, budget_eur, unavailable_cabins=run.unavailable)
        engine_ms = round(1000 * (perf_counter() - start), 2)
        response = analyze(model, run.as_dict(), list(run.rows), budget, question=question)
        result = {key: response[key] for key in (
            "status", "model", "model_revision", "device", "dtype", "input_tokens", "output_tokens", "load_ms", "generation_ms",
        )}
        result.update(mode=run.mode, engine_ms=engine_ms, latency_ms=round(1000 * (perf_counter() - start), 2))
        if response.get("error"):
            result["error"] = response["error"]
        return result

    cold = measure(cases[0])
    warm = [measure(cases[index % len(cases)]) for index in range(samples)] if cold["status"] == "generated" else []
    valid = [item for item in warm if item["status"] == "generated"]
    daily = 10_000
    utilization = 0.7
    stats = None
    projection = None
    if len(valid) >= 2:
        times = [item["latency_ms"] for item in valid]
        average = mean(times)
        replicas = ceil(daily * average / 1000 / (86_400 * utilization))
        stats = {
            "requests": len(valid), "mean_ms": round(average, 2), "median_ms": round(median(times), 2),
            "p95_ms": round(quantiles(times, n=100, method="inclusive")[94], 2),
            "input_tokens_mean": round(mean(item["input_tokens"] for item in valid), 1),
            "output_tokens_mean": round(mean(item["output_tokens"] for item in valid), 1),
            "generation_mean_ms": round(mean(item["generation_ms"] for item in valid), 2),
            "engine_mean_ms": round(mean(item["engine_ms"] for item in valid), 2),
        }
        projection = {
            "is_estimate": True, "requests_per_day": daily, "assumed_utilization": utilization,
            "device": cold["device"], "assumed_eur_per_replica_hour": eur_per_hour, "serial_replicas": replicas,
            "estimated_daily_eur": round(replicas * 24 * eur_per_hour, 2),
            "estimated_30_day_eur": round(replicas * 24 * 30 * eur_per_hour, 2),
            "basis": "Repliche con prestazioni comparabili alla macchina di test, attive 24 ore al giorno. Tariffa ipotizzata.",
        }
        if cold["device"] == "cpu":
            projection.update(assumed_eur_per_cpu_replica_hour=eur_per_hour, serial_cpu_replicas=replicas)

    engine = engine_latency(model)
    target = model.package.parent / "benchmark.json"
    write_json(target, {
        "scope": "Ottimizzazione, recupero evidenze e generazione Qwen sul dispositivo riportato per ogni prova. Rendering e rete esclusi.",
        "data_load_ms": data_load_ms,
        "complete": cold["status"] == "generated" and len(valid) == samples,
        "engine_only": engine,
        "cold": cold, "warm_trials": warm, "warm_summary": stats, "cost_projection": projection,
    })
    if not valid:
        raise ValueError(f"Generazione locale da verificare. Dettagli nel benchmark {target}.")
    return target


def engine_latency(model: DominoModel, repeats: int = 3) -> dict:
    """Latenza del solo motore (senza Qwen): replay, scenario completo, top-K, budget."""
    from .ranking import top_k_structures, top_k_substations
    from .scenarios import replay_run

    timings: dict[str, list[float]] = {}

    def timed(name, function):
        start = perf_counter()
        value = function()
        timings.setdefault(name, []).append(round(1000 * (perf_counter() - start), 2))
        return value

    for _ in range(repeats):
        model._upstream_cache = {}
        run = timed("replay_run", lambda: replay_run(model, "EMSR664", "2023-05-21"))
        timed("historical_run", lambda: historical_run(model))
        timed("top_k_structures", lambda: top_k_structures(list(run.rows) + list(run.to_verify), 10))
        timed("top_k_substations_impact", lambda: top_k_substations(model, run.scenario, 5, method="impact"))
        timed("optimize_budget", lambda: optimize_budget(run.rows, 1_500_000, unavailable_cabins=run.unavailable))
    return {"repeats": repeats, "scope": "Solo motore deterministico, dati caricati, senza generazione.",
            "median_ms": {name: round(median(values), 2) for name, values in timings.items()},
            "max_ms": {name: max(values) for name, values in timings.items()}}
