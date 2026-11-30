"""
LLM report faithfulness check.

For a sample of pipeline defect records, generate the structured inspection report with each
provider and verify that the prose is consistent with the pipeline output:

  * numeric fidelity   - every number in the text must be traceable to a value in the input record
                         (matched at the precision it is written, also as a percentage of a fraction)
  * class fidelity     - the text must not name a different defect class than the predicted one
  * triage contradiction - the text must not say "cleared/passed" when human review is required
  * fallback rate      - how often the LLM output was rejected (schema/error) and replaced by the
                         rule-based text

Usage:
    python3 scripts/evaluate_llm_consistency.py --n 40 --providers rule_based ollama --model llama3.2:1b
"""
import argparse
import glob
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.assistant.llm_client import create_llm_client  # noqa: E402
from src.assistant.report_interpreter import DefectReportInterpreter  # noqa: E402

TEXT_FIELDS = [
    "inspection_summary", "defect_interpretation", "severity_interpretation",
    "uncertainty_interpretation", "explainability_interpretation", "qc_recommendation",
]
CLASS_NAMES = ["punching_hole", "welding_line", "crescent_gap", "water_spot", "oil_spot",
               "silk_spot", "inclusion", "rolled_pit", "crease", "waist_folding"]
NUM_RE = re.compile(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?")
# Standard / code identifiers legitimately containing digits (not measurements)
CODE_RE = re.compile(r"(EN\s*10163(?:-\d)?|ASTM\s*[A-Z]\s*\d+|ASM\s*\w*\s*\d*|ISO\s*\d+|\b2D\b|\b3D\b|95\s*%?\s*(?:confidence|CI|interval))", re.I)


def numbers_in(text):
    text = CODE_RE.sub(" ", text)
    return NUM_RE.findall(text)


def flatten_numbers(obj, out):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            flatten_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            flatten_numbers(v, out)


def supported(tok, allowed):
    d = len(tok.split(".")[1]) if "." in tok else 0
    x = float(tok)
    tol = 0.5 * 10 ** (-d) + 1e-9
    for v in allowed:
        for cand in (v, v * 100.0, v / 100.0):
            if abs(x - cand) <= tol:
                return True
    return False


def check(resp, record, defect_count, specimen_id=""):
    allowed = []
    flatten_numbers(record, allowed)
    allowed += [float(defect_count), 1.0, 2.0, 3.0, 4.0, 95.0, 0.0, 100.0]
    # derived values a reasonable report may state
    d = record
    try:
        allowed.append(float(d["conformal_interval_upper"]) - float(d["conformal_interval_lower"]))
    except Exception:
        pass
    text_all = " ".join(str(resp.get(f, "")) for f in TEXT_FIELDS) + " " + " ".join(resp.get("limitations", []))
    # identifiers and layer indices are not measurements: strip the specimen id (and its _defect_NNN form) and name[idx]
    if specimen_id:
        text_all = re.sub(re.escape(specimen_id) + r"(_defect_\d+)?(\.jpg)?", " ", text_all)
    text_all = re.sub(r"\w+\s*\[\s*\d+\s*\]", " ", text_all)
    toks = numbers_in(text_all)
    unsupported = [t for t in toks if not supported(t, allowed)]
    low = text_all.lower().replace("_", " ")
    cls = str(record.get("predicted_class", "")).lower()
    other = [c for c in CLASS_NAMES if c != cls and re.search(r"\b" + c.replace("_", " ") + r"\b", low)]
    contradiction = bool(record.get("human_triage_required")) and bool(
        re.search(r"(automated inspection (cleared|passed)|cleared for|no (further )?review (is )?(needed|required))", low))
    return {"n_numbers": len(toks), "unsupported_numbers": unsupported,
            "wrong_class_mentions": other, "triage_contradiction": contradiction}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", default="outputs/gc10_external_test_finetuned/*/specimen_summary.json")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--providers", nargs="+", default=["rule_based", "ollama"])
    ap.add_argument("--model", default="llama3.2:1b")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports/llm_evaluation")
    args = ap.parse_args()

    files = sorted(glob.glob(str(ROOT / args.summaries)))
    pool = []
    for f in files:
        data = json.load(open(f))
        for d in data.get("defects", []):
            pool.append((f, d))
    random.Random(args.seed).shuffle(pool)
    sample = pool[: args.n]

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for prov in args.providers:
        client = create_llm_client(provider=prov, model_name=args.model if prov != "rule_based" else None)
        if prov == "ollama":
            client.timeout = 180.0
        interp = DefectReportInterpreter(llm_client=client)
        for i, (f, d) in enumerate(sample):
            data = json.load(open(f))
            resp = interp.generate_structured_inspection(data, defect_index=d["defect_id"]).to_dict()
            chk = check(resp, d, data.get("total_defects_detected", 1), data.get("specimen_id", ""))
            row = {"provider": prov, "specimen": data["specimen_id"], "defect_id": d["defect_id"],
                   "is_fallback": resp["is_fallback"], "resp_provider": resp["provider"],
                   "triage_required": d["human_triage_required"], **chk,
                   "text": {k: resp[k] for k in TEXT_FIELDS}}
            results.append(row)
            print(f"[{prov}] {i+1}/{len(sample)} fallback={row['is_fallback']} nums={chk['n_numbers']} "
                  f"unsupported={chk['unsupported_numbers']} wrong_cls={chk['wrong_class_mentions']} "
                  f"contra={chk['triage_contradiction']}", flush=True)

    summary = {}
    for prov in args.providers:
        rows = [r for r in results if r["provider"] == prov]
        live = [r for r in rows if not r["is_fallback"]]
        summary[prov] = {
            "reports": len(rows),
            "llm_output_accepted": len(live),
            "fell_back_to_rule_based": len(rows) - len(live),
            "reports_with_unsupported_numbers": sum(1 for r in rows if r["unsupported_numbers"]),
            "total_numbers": sum(r["n_numbers"] for r in rows),
            "total_unsupported_numbers": sum(len(r["unsupported_numbers"]) for r in rows),
            "reports_naming_wrong_class": sum(1 for r in rows if r["wrong_class_mentions"]),
            "reports_contradicting_triage": sum(1 for r in rows if r["triage_contradiction"]),
            "accepted_only": {
                "reports": len(live),
                "reports_with_unsupported_numbers": sum(1 for r in live if r["unsupported_numbers"]),
                "reports_naming_wrong_class": sum(1 for r in live if r["wrong_class_mentions"]),
                "reports_contradicting_triage": sum(1 for r in live if r["triage_contradiction"]),
            },
        }
    (out_dir / "llm_consistency_results.json").write_text(json.dumps({"args": vars(args), "summary": summary, "rows": results}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
