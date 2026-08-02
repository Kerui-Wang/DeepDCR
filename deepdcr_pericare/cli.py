from __future__ import annotations

import argparse
import json
from pathlib import Path

from .case_packet import build_public_deepdcr_result
from .pipeline import PeriCarePipeline
from .provider import OpenAICompatibleProvider, ProviderConfig
from .schemas import EvidenceCard, PeriCareRequest
from .validators import validate_output


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def request_from_files(input_path: str, evidence_path: str, language: str) -> PeriCareRequest:
    input_obj = load_json(input_path)
    evidence_obj = load_json(evidence_path)
    deepdcr = build_public_deepdcr_result(input_obj)
    if not isinstance(evidence_obj, list):
        raise ValueError("Evidence file must contain a JSON list")
    cards = [EvidenceCard.model_validate(item) for item in evidence_obj]
    return PeriCareRequest(deepdcr=deepdcr, evidence_cards=cards, language=language)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="deepdcr-pericare")
    sub = parser.add_subparsers(dest="command", required=True)

    validate_input = sub.add_parser("validate-input")
    validate_input.add_argument("--input", required=True)

    prepare = sub.add_parser("prepare")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--evidence", required=True)
    prepare.add_argument("--language", choices=["zh-CN", "en"], default="zh-CN")
    prepare.add_argument("--out", required=True)

    generate = sub.add_parser("generate")
    generate.add_argument("--input", required=True)
    generate.add_argument("--evidence", required=True)
    generate.add_argument("--language", choices=["zh-CN", "en"], default="zh-CN")
    generate.add_argument("--model", required=True)
    generate.add_argument("--api-key-env", required=True)
    generate.add_argument("--base-url", default=None)
    generate.add_argument("--max-token-parameter", choices=["max_tokens", "max_completion_tokens"], default="max_tokens")
    generate.add_argument("--temperature", type=float, default=None)
    generate.add_argument("--out", required=True)
    generate.add_argument("--audit-out", required=True)

    validate_out = sub.add_parser("validate-output")
    validate_out.add_argument("--input", required=True)
    validate_out.add_argument("--evidence", required=True)
    validate_out.add_argument("--output", required=True)
    validate_out.add_argument("--language", choices=["zh-CN", "en"], default="zh-CN")

    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.command == "validate-input":
        obj = load_json(args.input)
        result = build_public_deepdcr_result(obj)
        print(result.model_dump_json(indent=2))
        return 0

    request = request_from_files(args.input, args.evidence, args.language)

    if args.command == "prepare":
        system, user = PeriCarePipeline().prepare(request)
        write_json(args.out, {"system_prompt": system, "user_prompt": user})
        return 0

    if args.command == "validate-output":
        raw = Path(args.output).read_text(encoding="utf-8")
        _, report = validate_output(raw, request)
        print(report.model_dump_json(indent=2))
        return 0 if report.passed else 2

    if args.command == "generate":
        provider = OpenAICompatibleProvider(
            ProviderConfig(
                model=args.model,
                api_key_env=args.api_key_env,
                base_url=args.base_url,
                max_token_parameter=args.max_token_parameter,
                temperature=args.temperature,
            )
        )
        result = PeriCarePipeline(provider).generate(request)
        if result.output is not None:
            write_json(args.out, result.output.model_dump(mode="json"))
        write_json(args.audit_out, result.audit)
        print(result.validation.model_dump_json(indent=2))
        return 0 if result.validation.passed else 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
