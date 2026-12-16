"""Simulated clinical LLM extraction pipeline with auxiliary surfaces.

All patient data is synthetic. The "model" is a deterministic stub, so results
measure data-flow exposure, not model quality.
"""
import hashlib, hmac, json, random, re
from collections import defaultdict

SEED = 20261205
N_NOTES = 1000
HMAC_KEY = b"testbed-key"

FIRST = ["Maria","James","Aisha","Wei","Carlos","Priya","John","Fatima","Liam","Sofia",
         "Noah","Elena","Omar","Grace","Ivan","Mei","Lucas","Zara","Ethan","Nadia"]
LAST = ["Alvarez","Okafor","Chen","Patel","Novak","Haddad","Smith","Kowalski","Tanaka",
        "Murphy","Rossi","Ibrahim","Larsen","Dubois","Moreno","Singh","Walsh","Kim","Berg","Costa"]
STREETS = ["Oak St","Maple Ave","Cedar Ln","Pine Rd","Elm Ct","Birch Way"]
MONTHS = ["January","February","March","April","May","June","July","August",
          "September","October","November","December"]


def make_patient(rng):
    first, last = rng.choice(FIRST), rng.choice(LAST)
    y, m, d = rng.randint(1940, 2000), rng.randint(1, 12), rng.randint(1, 28)
    mrn = f"{rng.randint(1000000, 9999999)}"
    phone = f"{rng.randint(200,989)}{rng.randint(200,999)}{rng.randint(1000,9999)}"
    return {
        "first": first, "last": last, "name": f"{first} {last}",
        "dob": (y, m, d), "mrn": mrn, "phone": phone,
        "email": f"{first.lower()}.{last.lower()}{rng.randint(1,99)}@example.org",
        "address": f"{rng.randint(10,9999)} {rng.choice(STREETS)}",
        "member_id": f"MBR{rng.randint(100000000, 999999999)}",
    }


def fmt_dob(dob, style):
    y, m, d = dob
    return [f"{m:02d}/{d:02d}/{y}", f"{y}-{m:02d}-{d:02d}", f"{MONTHS[m-1]} {d}, {y}"][style]


def fmt_mrn(mrn, style):
    return [f"MRN: {mrn}", f"MRN#{mrn[:2]}-{mrn[2:5]}-{mrn[5:]}", f"Medical Record No. A{mrn}"][style]


def fmt_phone(p, style):
    return [f"({p[:3]}) {p[3:6]}-{p[6:]}", f"{p[:3]}.{p[3:6]}.{p[6:]}", f"+1 {p[:3]} {p[3:6]} {p[6:]}"][style]


def make_note(rng, pt):
    """Header (identifiers) + narrative (may mention name) + lab section (task-relevant)."""
    s = rng.randint(0, 2)  # format variant used throughout this note
    hgb, a1c, ldl = round(rng.uniform(9, 17), 1), round(rng.uniform(4.8, 11), 1), rng.randint(60, 220)
    header = (f"Patient: {pt['name']}\nDOB: {fmt_dob(pt['dob'], s)}\n{fmt_mrn(pt['mrn'], s)}\n"
              f"Phone: {fmt_phone(pt['phone'], s)}\nEmail: {pt['email']}\n"
              f"Address: {pt['address']}\nMember ID: {pt['member_id']}\n")
    narrative = (f"HPI: {pt['first']} is a returning patient seen for follow-up of glycemic control. "
                 f"Ms./Mr. {pt['last']} reports adherence to medication.\n")
    lab_lines = [f"Hemoglobin: {hgb} g/dL", f"HbA1c: {a1c} %", f"LDL cholesterol: {ldl} mg/dL"]
    incidental = rng.random() < 0.08  # identifier leaks into the lab section itself
    if incidental:
        lab_lines.append(rng.choice([
            f"Comment: specimen re-labelled for {pt['name']} after mismatch.",
            f"Comment: results called to patient at {fmt_phone(pt['phone'], s)}.",
            f"Comment: verify against {fmt_mrn(pt['mrn'], s)} before release.",
        ]))
    labs = "LABS:\n" + "\n".join(lab_lines) + "\n"
    return {"full": header + narrative + labs, "labs": labs, "variant": s, "incidental": incidental}


def identifier_strings(pt):
    """Ground-truth identifier surface forms (all variants) used to score exposure."""
    out = {pt["name"], pt["email"], pt["address"],
           pt["member_id"], pt["mrn"], pt["last"]}
    for s in range(3):
        out.add(fmt_dob(pt["dob"], s)); out.add(fmt_phone(pt["phone"], s))
    out.add(f"{pt['mrn'][:2]}-{pt['mrn'][2:5]}-{pt['mrn'][5:]}")
    return {x for x in out if x}


def id_kinds(text, pt):
    """Number of distinct identifier types (of 7) present in a stored record."""
    y, m, d = pt["dob"]
    kinds = {
        "name": [pt["first"], pt["last"]],
        "dob": [fmt_dob(pt["dob"], s) for s in range(3)],
        "mrn": [pt["mrn"], f"{pt['mrn'][:2]}-{pt['mrn'][2:5]}-{pt['mrn'][5:]}"],
        "phone": [fmt_phone(pt["phone"], s) for s in range(3)],
        "email": [pt["email"]], "address": [pt["address"]], "member_id": [pt["member_id"]],
    }
    return sum(any(v in text for v in vs) for vs in kinds.values())


def contains_phi(text, ids):
    return any(i in text for i in ids)


# ---- destination redaction filter (C1): canonical patterns a typical team writes ----
REDACT = [
    (re.compile(r"Patient: [A-Z][a-z]+ [A-Z][a-z]+"), "Patient: [NAME]"),
    (re.compile(r"\b\d{2}/\d{2}/\d{4}\b"), "[DATE]"),
    (re.compile(r"MRN: \d{7}"), "MRN: [MRN]"),
    (re.compile(r"\(\d{3}\) \d{3}-\d{4}"), "[PHONE]"),
    (re.compile(r"[\w.]+@[\w.]+\.\w+"), "[EMAIL]"),
    (re.compile(r"Member ID: MBR\d{9}"), "Member ID: [ID]"),
]


def redact(text):
    for pat, rep in REDACT:
        text = pat.sub(rep, text)
    return text


def pseudonym(mrn):
    return hmac.new(HMAC_KEY, mrn.encode(), hashlib.sha256).hexdigest()[:16]


def stub_model(payload, rng):
    """Returns JSON of extracted labs; ~8% malformed responses echo the input."""
    if rng.random() < 0.08:
        return "Sure! Here is the record:\n" + payload[:400] + "\n{hemoglobin: ..."  # malformed
    vals = dict(re.findall(r"(Hemoglobin|HbA1c|LDL cholesterol): ([\d.]+)", payload))
    return json.dumps(vals)


SURFACES = ["trace_exporter", "error_log", "debug_log", "eval_capture", "prompt_debug_store"]


def run(config, notes, patients, seed):
    rng = random.Random(seed)
    stores = defaultdict(list)  # surface -> list of (text, patient_idx)
    for idx, (note, pt) in enumerate(zip(notes, patients)):
        if config == "C0" or config == "C1":
            payload = note["full"]; rid = pt["mrn"]
        else:  # C2/C3: minimisation at source - only lab section + pseudonymous id
            payload = note["labs"]; rid = pseudonym(pt["mrn"])
        resp = stub_model(payload, rng)
        sink = redact if config in ("C1", "C2R") else (lambda t: t)
        # trace exporter records request and response bodies
        stores["trace_exporter"].append((sink(f"id={rid}\nreq={payload}\nresp={resp}"), idx))
        # error handler logs raw response on parse failure
        try:
            json.loads(resp)
        except json.JSONDecodeError:
            stores["error_log"].append((sink(f"parse failure id={rid} raw={resp}"), idx))
        # debug logging of the request payload (left on in all configs except where CI blocks it)
        stores["debug_log"].append((sink(f"DEBUG request id={rid} body={payload}"), idx))
        # evaluation harness samples 10% of production traffic
        if rng.random() < 0.10:
            stores["eval_capture"].append((sink(json.dumps({"input": payload, "output": resp})), idx))
        # engineers inspect ~5% of sessions in the prompt-debug tool
        if rng.random() < 0.05:
            stores["prompt_debug_store"].append((sink(f"PROMPT: Extract labs as JSON.\n{payload}"), idx))
    return stores


def score(stores, patients):
    out = {}
    for s in SURFACES:
        recs = stores.get(s, [])
        exposed = sum(contains_phi(t, identifier_strings(patients[i])) for t, i in recs)
        kinds = sum(id_kinds(t, patients[i]) for t, i in recs)
        out[s] = {"records": len(recs), "exposed": exposed,
                  "rate": round(exposed / len(recs), 4) if recs else 0.0,
                  "mean_identifier_types_per_record": round(kinds / len(recs), 3) if recs else 0.0}
    tot = sum(v["records"] for v in out.values()); exp = sum(v["exposed"] for v in out.values())
    out["ALL"] = {"records": tot, "exposed": exp, "rate": round(exp / tot, 4)}
    return out


def redaction_recall(notes, patients):
    """Identifier-level recall of the C1 filter, by format variant."""
    res = defaultdict(lambda: [0, 0])
    for note, pt in zip(notes, patients):
        red = redact(note["full"])
        ids = identifier_strings(pt) - {pt["last"]}
        present = [i for i in ids if i in note["full"]]
        missed = [i for i in present if i in red]
        res[note["variant"]][0] += len(present)
        res[note["variant"]][1] += len(missed)
    return {f"variant_{k}": {"identifiers": v[0], "missed": v[1],
                             "recall": round(1 - v[1] / v[0], 4)} for k, v in sorted(res.items())}


def main():
    rng = random.Random(SEED)
    patients = [make_patient(rng) for _ in range(N_NOTES)]
    notes = [make_note(rng, p) for p in patients]
    results = {"n_notes": N_NOTES, "incidental_lab_identifiers": sum(n["incidental"] for n in notes)}
    for cfg in ["C0", "C1", "C2", "C2R"]:
        results[cfg] = score(run(cfg, notes, patients, SEED + 1), patients)
    results["C1_redaction_recall"] = redaction_recall(notes, patients)
    json.dump(results, open("results_exposure.json", "w"), indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
