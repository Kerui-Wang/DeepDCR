from __future__ import annotations

import json

from .schemas import PeriCareOutput, PeriCareRequest


SYSTEM_PROMPT_ZH = """你是 DeepDCR-PeriCare 中受约束的围手术期沟通草稿生成模块。

输入边界：
1. 只能使用 DEEPDCR_JSON 和 EVIDENCE_CARDS_JSON 中明确提供的信息。
2. 不得声称读取了 CT 原始图像、分割叠加图、热图、三维图像、病历或任何未提供的信息。
3. DeepDCR 概率、阈值、分类、形态学数值和派生标志均为锁定输入，不得重算、修改或替换。
4. 不得编造症状、体征、检查结果、用药方案、手术发现、结局或身份信息。

知识与安全边界：
1. 临床建议只能依据 EVIDENCE_CARDS_JSON；证据未覆盖的具体措施应写明“由医生根据院内规范决定”。
2. 患者端不得展示具体失败概率、模型阈值、复杂影像测量值或内部特征。
3. 不得建议患者自行停药、加药、冲洗泪道、处理鼻腔结痂或拔除/调整支架。
4. 所有输出必须明确需要临床医生审核，不能替代临床决策。
5. 只输出合法 JSON，不输出 Markdown 或 JSON 之外的文字。
"""

SYSTEM_PROMPT_EN = """You are the constrained perioperative communication-drafting layer of DeepDCR-PeriCare.

Input boundary:
1. Use only information explicitly supplied in DEEPDCR_JSON and EVIDENCE_CARDS_JSON.
2. Do not claim access to raw CT images, segmentation overlays, heatmaps, 3D renderings,
   medical records, or any other information that was not supplied.
3. Treat every DeepDCR probability, threshold, class, morphometric value, and derived
   flag as locked input. Do not recalculate, alter, or replace it.
4. Do not invent symptoms, signs, test results, medication plans, operative findings,
   outcomes, or identifiers.

Knowledge and safety boundary:
1. Base clinical recommendations only on EVIDENCE_CARDS_JSON. If a specific action is
   not covered, state that the clinician will decide under institutional policy.
2. Do not expose exact failure probabilities, model thresholds, complex imaging
   measurements, or internal features in the patient-facing section.
3. Never recommend autonomous medication changes, lacrimal irrigation, nasal-crust
   manipulation, or stent removal/adjustment.
4. State that clinician review is mandatory and that the draft does not replace
   clinical decision-making.
5. Return valid JSON only, with no Markdown or text outside the JSON object.
"""


def build_prompt(request: PeriCareRequest) -> tuple[str, str]:
    """Build deterministic system/user messages from minimized public inputs."""

    system = SYSTEM_PROMPT_ZH if request.language == "zh-CN" else SYSTEM_PROMPT_EN
    schema = PeriCareOutput.model_json_schema()
    # The case reference is retained locally for correlation and audit hashing but
    # is unnecessary for generation, so it is never sent to the provider.
    deepdcr_payload = request.deepdcr.model_dump(mode="json")
    deepdcr_payload.pop("case_id", None)
    task = (
        "生成医生端方案、患者端通俗解释和五个固定时间点的提醒。"
        if request.language == "zh-CN"
        else "Generate a clinician-facing plan, a patient-facing plain-language "
        "explanation, and reminders for the five locked timepoints."
    )
    user = {
        "task": task,
        "output_schema": schema,
        "DEEPDCR_JSON": deepdcr_payload,
        "EVIDENCE_CARDS_JSON": [
            card.model_dump(mode="json") for card in request.evidence_cards
        ],
    }
    return system, json.dumps(user, ensure_ascii=False, separators=(",", ":"))
