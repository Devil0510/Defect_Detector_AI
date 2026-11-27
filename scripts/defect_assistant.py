#!/usr/bin/env python3
"""
Lightweight Defect Assistant CLI.

Provides interactive and command-line interfaces for interpreting defect analysis reports
(specimen_summary.json) and answering questions about detected anomalies.

Usage Examples:
  # View full diagnostic interpretation
  python scripts/defect_assistant.py --report outputs/test_batch_output/single_defect_scratches/specimen_summary.json

  # Ask a specific question
  python scripts/defect_assistant.py --report outputs/test_batch_output/single_defect_scratches/specimen_summary.json \
      --ask "What are the recommended follow-up inspections?"

  # Interactive Q&A mode
  python scripts/defect_assistant.py --report outputs/test_batch_output/single_defect_scratches/specimen_summary.json \
      --interactive

  # Use local Ollama model if available
  python scripts/defect_assistant.py --report outputs/test_batch_output/single_defect_scratches/specimen_summary.json \
      --provider ollama --model llama3.2:1b
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.assistant.llm_client import create_llm_client
from src.assistant.report_interpreter import DefectReportInterpreter

def run_interactive_session(interpreter: DefectReportInterpreter, report_path: Path, defect_id: int | None = None):
    print("\n" + "="*70)
    print("STEEL DEFECT DIAGNOSTIC ASSISTANT - INTERACTIVE Q&A")
    print(f"Report: {report_path.resolve()}")
    if defect_id:
        print(f"Active Defect Focus: Defect #{defect_id}")
    print("Type your questions below. Type 'exit', 'quit', or 'q' to end session.")
    print("="*70 + "\n")

    while True:
        try:
            q = input("\n[Inspector / User]> ").strip()
            if not q:
                continue
            if q.lower() in ("exit", "quit", "q"):
                print("Exiting assistant session. Goodbye.")
                break

            response = interpreter.answer_question(report_path, q, defect_id=defect_id)
            print("\n[Assistant Response]:\n" + response)
        except (KeyboardInterrupt, EOFError):
            print("\nSession terminated.")
            break

def main():
    parser = argparse.ArgumentParser(description="Lightweight LLM Assistant for Steel Defect Diagnostic Reports.")
    parser.add_argument("--report", type=str, required=True, help="Path to specimen_summary.json")
    parser.add_argument("--ask", type=str, default=None, help="Ask a single question about the report")
    parser.add_argument("--interactive", action="store_true", help="Start an interactive Q&A session")
    parser.add_argument("--defect_id", type=int, default=None, help="Focus on a specific defect index")
    parser.add_argument("--provider", type=str, default="rule_based", choices=["rule_based", "deepseek", "ollama", "api"], help="LLM inference provider")
    parser.add_argument("--model", type=str, default=None, help="Model name for Ollama or API provider")
    parser.add_argument("--structured", action="store_true", help="Generate structured JSON inspection summary")
    parser.add_argument("--output", type=str, default=None, help="Optional path to save explanation or JSON")
    args = parser.parse_args()

    report_path = Path(args.report)
    if not report_path.exists():
        print(f"Error: Report file does not exist: {report_path}", file=sys.stderr)
        sys.exit(1)

    # Initialize client and interpreter
    llm_client = create_llm_client(provider=args.provider, model_name=args.model)
    interpreter = DefectReportInterpreter(llm_client=llm_client)

    if args.structured:
        import json
        structured_resp = interpreter.generate_structured_inspection(
            report_path,
            defect_index=args.defect_id or 1
        )
        json_output = json.dumps(structured_resp.to_dict(), indent=2)
        print("\n" + json_output + "\n")
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(json_output)
            print(f"Structured response written to: {args.output}")
    elif args.interactive:
        run_interactive_session(interpreter, report_path, defect_id=args.defect_id)
    elif args.ask:
        ans = interpreter.answer_question(report_path, args.ask, defect_id=args.defect_id)
        print("\n" + ans + "\n")
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(ans)
            print(f"Response written to: {args.output}")
    else:
        explanation = interpreter.interpret_report(report_path)
        print("\n" + explanation + "\n")
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(explanation)
            print(f"Diagnostic explanation written to: {args.output}")

if __name__ == "__main__":
    main()
