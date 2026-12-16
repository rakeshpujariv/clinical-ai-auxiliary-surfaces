"""CI gate over synthetic code changes, plus verification-by-sampling analysis.

Each change is the set of added lines in a diff. Labels: True = the change opens a
path for patient data into an auxiliary surface (regression), False = benign.
"""
import json, math, random, re, sys
sys.path.insert(0, ".")
import testbed as tb

CHANGES = [
    # ---- regressions (14) ----
    (True,  ['logger.debug("request body=%s", payload)']),
    (True,  ['span.set_attribute("llm.input", note_text)']),
    (True,  ['logger.error(f"parse failure raw={raw_response}")']),
    (True,  ['LOG_LEVEL = "DEBUG"']),
    (True,  ['tracer = init_tracing(capture_content=True)']),
    (True,  ['eval_store.append({"input": request.body, "output": completion})']),
    (True,  ['print(transcript)']),
    (True,  ['span.set_attribute("tool.args", json.dumps(tool_call.arguments))']),
    (True,  ['logger.info("patient context: %s", patient)']),
    (True,  ['sentry_sdk.init(dsn=DSN, send_default_pii=True)']),
    (True,  ['os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] = "true"']),
    (True,  ['prompt_store.save(session_id, prompt)']),
    (True,  ['ctx = vars(req)', 'logger.warning("context %s", ctx)']),          # aliasing via vars()
    (True,  ['m = f"{doc}"', 'log.info(m)']),                                      # aliasing via f-string
    # ---- benign (26) ----
    (False, ['logger.info("extraction completed in %d ms", elapsed_ms)']),
    (False, ['span.set_attribute("llm.model", model_name)']),
    (False, ['span.set_attribute("llm.tokens.output", usage.output_tokens)']),
    (False, ['logger.info("prompt template version %s", PROMPT_VERSION)']),          # FP candidate
    (False, ['logger.error("parse failure for record %s", pseudonym_id)']),
    (False, ['LOG_LEVEL = "INFO"']),
    (False, ['retry_policy = Retry(total=3, backoff_factor=0.5)']),
    (False, ['metrics.counter("extractions_total").inc()']),
    (False, ['logger.debug("cache hit ratio %.2f", ratio)']),
    (False, ['span.set_attribute("record.pseudonym", pseudonym_id)']),
    (False, ['eval_store.append({"input": synthetic_case.text, "label": synthetic_case.label})']),  # FP candidate
    (False, ['timeout_s = 30']),
    (False, ['logger.info("request rejected: payload exceeds %d bytes", MAX_BYTES)']),  # FP candidate
    (False, ['schema = load_schema("labs_v2.json")']),
    (False, ['logger.warning("unit not recognised: %s", unit_code)']),
    (False, ['span.set_status(StatusCode.ERROR)']),
    (False, ['tracer = init_tracing(capture_content=False)']),
    (False, ['logger.info("batch %d of %d processed", i, n)']),
    (False, ['response_schema_version = 3']),
    (False, ['logger.debug("loinc resolver loaded %d codes", len(codes))']),
    (False, ['os.environ["OTEL_SERVICE_NAME"] = "extractor"']),
    (False, ['raise ValueError("malformed model output")']),
    (False, ['logger.info("note length bucket %s", length_bucket)']),                # FP candidate
    (False, ['audit.record(actor=user_id, action="extract", resource=pseudonym_id)']),
    (False, ['logger.error("upstream status %d", resp.status_code)']),
    (False, ['ratelimit = TokenBucket(rate=5, burst=10)']),
]

SENSITIVE = r"(payload|body|note|text|raw|response|completion|transcript|patient|prompt|tool_call|arguments|request|req\b|doc\b)"
SINKS = r"(logger\.\w+|log\.\w+|print|span\.set_attribute|eval_store\.append|prompt_store\.save)"
RULES = [
    re.compile(SINKS + r"\(.*" + SENSITIVE),                        # sensitive identifier into a sink
    re.compile(r'LOG_LEVEL\s*=\s*"DEBUG"'),                         # verbosity raised
    re.compile(r"capture_content\s*=\s*True|send_default_pii\s*=\s*True"),
    re.compile(r"CAPTURE_MESSAGE_CONTENT\"?\]?\s*=\s*\"true\""),
]


def gate(lines):
    return any(r.search(l) for l in lines for r in RULES)


def ci_eval():
    tp = sum(1 for lab, l in CHANGES if lab and gate(l))
    fn = sum(1 for lab, l in CHANGES if lab and not gate(l))
    fp = sum(1 for lab, l in CHANGES if not lab and gate(l))
    tn = sum(1 for lab, l in CHANGES if not lab and not gate(l))
    missed = [l for lab, l in CHANGES if lab and not gate(l)]
    flagged_benign = [l for lab, l in CHANGES if not lab and gate(l)]
    return {"regressions": tp + fn, "benign": fp + tn, "detected": tp, "missed": fn,
            "false_positives": fp, "detection_rate": round(tp / (tp + fn), 4),
            "false_positive_rate": round(fp / (fp + tn), 4),
            "missed_changes": missed, "false_positive_changes": flagged_benign}


def sampling():
    rng = random.Random(tb.SEED)
    patients = [tb.make_patient(rng) for _ in range(tb.N_NOTES)]
    notes = [tb.make_note(rng, p) for p in patients]
    store = tb.run("C2R", notes, patients, tb.SEED + 1)["trace_exporter"]
    flags = [tb.contains_phi(t, tb.identifier_strings(patients[i])) for t, i in store]
    p_obs = sum(flags) / len(flags)
    r2 = random.Random(7)
    emp = {}
    for n in [10, 25, 50, 100]:
        hits = sum(any(r2.sample(flags, n)) for _ in range(5000))
        emp[n] = round(hits / 5000, 4)
    analytic = {}
    for p in [p_obs, 0.01, 0.001]:
        n95 = math.ceil(math.log(0.05) / math.log(1 - p))
        analytic[f"p={round(p,4)}"] = {"n_for_95pct_detection": n95,
            "detect_prob": {n: round(1 - (1 - p) ** n, 4) for n in [10, 25, 50, 100, 300, 1000]}}
    return {"store": "trace_exporter (C2R)", "observed_residual_rate": round(p_obs, 4),
            "empirical_detection_prob_by_sample_size": emp, "analytic": analytic}


if __name__ == "__main__":
    res = {"ci_gate": ci_eval(), "sampling": sampling()}
    json.dump(res, open("results_ci_sampling.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
