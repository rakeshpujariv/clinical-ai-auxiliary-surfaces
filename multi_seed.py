"""Rework cycle 1: 10-seed replication with 95% CIs, plus a learned (NER-based)
destination-redaction baseline using Microsoft Presidio with spaCy en_core_web_sm."""
import json, random, statistics, sys
sys.path.insert(0, ".")
import testbed as tb
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine

nlp = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy",
      "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]}).create_engine()
analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
anon = AnonymizerEngine()
_cache = {}


def presidio_redact(text):
    if text not in _cache:
        res = analyzer.analyze(text=text, language="en")
        _cache[text] = anon.anonymize(text=text, analyzer_results=res).text
    return _cache[text]


def run_cfg(cfg, notes, patients, seed):
    """Wraps testbed.run; L configs swap in the Presidio redactor."""
    if cfg in ("C1L", "C2L"):
        orig = tb.redact
        tb.redact = presidio_redact
        try:
            return tb.run({"C1L": "C1", "C2L": "C2R"}[cfg], notes, patients, seed)
        finally:
            tb.redact = orig
    return tb.run(cfg, notes, patients, seed)


def ci95(xs):
    m = statistics.mean(xs); sd = statistics.stdev(xs); h = 2.262 * sd / len(xs) ** 0.5  # t(0.975, df=9)
    return {"mean": round(m, 4), "sd": round(sd, 4), "ci_low": round(m - h, 4), "ci_high": round(m + h, 4)}


CFGS = ["C0", "C1", "C1L", "C2", "C2R", "C2L"]
SEEDS = [tb.SEED + k * 101 for k in range(10)]
per = {c: {s: [] for s in tb.SURFACES + ["ALL"]} for c in CFGS}
kinds = {c: [] for c in CFGS}
recall_learned = []
for seed in SEEDS:
    rng = random.Random(seed)
    patients = [tb.make_patient(rng) for _ in range(tb.N_NOTES)]
    notes = [tb.make_note(rng, p) for p in patients]
    for c in CFGS:
        sc = tb.score(run_cfg(c, notes, patients, seed + 1), patients)
        for s in per[c]:
            per[c][s].append(sc[s]["rate"])
        n = sc["ALL"]["records"]
        kinds[c].append(sum(sc[s]["records"] * sc[s]["mean_identifier_types_per_record"] for s in tb.SURFACES) / n)
    # identifier-level recall of the learned redactor on full notes
    tot = miss = 0
    for note, pt in zip(notes, patients):
        red = presidio_redact(note["full"])
        ids = tb.identifier_strings(pt) - {pt["last"]}
        present = [i for i in ids if i in note["full"]]
        tot += len(present); miss += sum(i in red for i in present)
    recall_learned.append(1 - miss / tot)
    print("seed done", seed, flush=True)

out = {"seeds": SEEDS, "n_notes_per_seed": tb.N_NOTES,
       "exposure_rate": {c: {s: ci95(v) for s, v in per[c].items()} for c in CFGS},
       "mean_identifier_types": {c: ci95(v) for c, v in kinds.items()},
       "learned_redactor_identifier_recall": ci95(recall_learned),
       "redactor": "Presidio analyzer+anonymizer, spaCy en_core_web_sm, default recognizers"}
json.dump(out, open("results_multiseed.json", "w"), indent=2)
print(json.dumps({c: out["exposure_rate"][c]["ALL"] for c in CFGS}, indent=2))
print("types", json.dumps(out["mean_identifier_types"], indent=1))
print("learned recall", out["learned_redactor_identifier_recall"])
