"""Build paper-faithful LCoT2Tree annotations for ReasoningTracePairs."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable, Iterable

from datasets import Dataset, load_dataset
from openai import AsyncOpenAI
from tqdm import tqdm
from transformers import AutoTokenizer


EXPERIMENT_ID = "lcot2tree_trace_pairs"
TREE_SCHEMA_VERSION = "1.0"
DATASET_ID = "Ki-Seki/ReasoningTracePairs"
DATASET_REVISION = "74408dea2b9f5adcafe6192ee6fa129a8c3bb617"
SUPPORTED_SUBSETS = (
    "openr1-math",
    "acemath-mixed",
    "opencode-reasoning2",
    "general-agentbench",
)
OFFICIAL_REPOSITORY = "GangweiJiang/LCoT2Tree"
OFFICIAL_COMMIT = "0681bc5b83008ea7d492deec5cea524692825a0f"
ANNOTATOR_MODEL = "deepseek-v4-flash"
API_BASE_URL = "https://api.deepseek.com"
TEMPERATURE = 0.6
TOKENIZER_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
TOKENIZER_REVISION = "711ad2e"
RANDOM_SEED = 42
MAX_ATTEMPTS = 5
PRICE_CNY_PER_MILLION = {
    "prompt_cache_hit_tokens": 0.02,
    "prompt_cache_miss_tokens": 1.0,
    "completion_tokens": 2.0,
}
NODE_FEATURE_NAMES = (
    "thought_index",
    "reasoning_depth",
    "cumulative_token_count_div_100",
    "child_count",
    "cumulative_same_depth_node_count",
)
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "experiment_outputs"
    / "exp_lcot2tree_trace_pairs"
)
TEMP_ROOT = (
    Path(os.environ.get("LCOT2TREE_TEMP_ROOT", Path.home() / "trace-structure-tmp"))
    / "exp_lcot2tree_trace_pairs"
)

THOUGHT_SPLIT_WORDS = (
    "Alternatively",
    "Wait, no",
    "Hmm",
    "But wait",
    "Let me verify",
    "let's verify",
    "Or wait",
    "To verify",
    "Wait",
    "Verify",
    "Let's confirm",
    "Let's check",
    "Another example",
    "But let's",
    "No:",
    "no:",
)
FUNCTION_STRIP_WORDS = THOUGHT_SPLIT_WORDS[:10]
FUNCTION_NAMES = {
    1: "continuous_logic",
    2: "exploration",
    3: "backtracking",
    4: "validation",
}

SKETCH_PROMPT = """Analyze the following reasoning text and extract a strictly ordered, atomic sequence of key reasoning steps. Focus on extracting the validated, logically essential progression of thoughts while excluding backtracking, rechecks, or redundant details.

Reasoning text:
<reasoning_text>
{text}
</reasoning_text>

Please read the entire text carefully and generate by following these rules:
1. Find the key steps and the logical flow of reasoning.
2. Each step must represent a single, indivisible logical action that directly advances the reasoning.
3. Determine the correct version of the step, ignoring redundant information. A correct step should be able to push the reasoning logic forward and have no errors in itself.
4. Do not skip steps. Do not merge steps. Use the original phrasing where possible.
5. Do not include verification steps unless it introduces new constraints.
6. Organize the steps into a coherent sequence of key reasoning steps and number it sequentially (1., 2., 3., ...).
7. Maintain strict output format.

Output format:
<reasoning_process>
Step 1. concise statement: Detail step
Step 2. concise statement: Detail step
Step 3. concise statement: Detail step
</reasoning_process>

Please list the key reasoning steps of the provided text.
"""

ASSIGN_PROMPT = """Your task is to match each reasoning thought from List B to corresponding step number(s) in the List A. Follow the following process:

1. FIRST UNDERSTAND LIST B:
   - For each thought in List B, identify if it describes some SPECIFIC CALCULATION PROCESSes (mathematical operation, logical transformation, or data manipulation)
   - If a thought only states a conclusion, concept, transition, or notation fragment, still match it to the closest step by its semantic and logical context

2. THEN MATCH TO LIST A:
   - For each thought from List B, find all steps in List A that:
     * Show the same underlying calculation (even with different numbers/words)
     * Represent the partial or same reasoning process
   - Ignore superficial wording differences and focus on logical equivalence

3. OUTPUT REQUIREMENTS:
   - Return ALL plausible matches where computational processes align
   - Include every List B key exactly once, using the original B indices
   - Never return an empty array for any thought except B0; use the closest contextual step when no exact calculation match exists
   - List matched A keys in ascending numerical order without duplicates
   - Multiple matches are encouraged when justified
   - Maintain strict JSON format

Input:
- List A (Detailed Steps):
<list_a>
{reasoning_step}
</list_a>

- List B (Reasoning Thoughts):
<list_b>
{thoughts}
</list_b>

Output Format (strict JSON):
```json
{{
  "B0": ["A1"],
  "B1": ["A3"],
  "B2": ["A1", "A4"]
}}
```

Please match the reasoning thoughts in List B to steps in List A.
"""

FUNCTION_PROMPT = """Your task is to classify Text2's purpose relative to Text1 using these categories:

Categories:
1. Continuous Logic - Direct continuation/extension of Text1's reasoning flow
2. Exploration - Introduces parallel/unrelated concepts from Text1, alternative reasoning paths, or new topics
3. Backtracking - Revises, corrects, or adjusts previous step
4. Validation - Provides supporting evidence, logical justification, or examples for Text1's claims

Input:
{{
  "Text1": {text1},
  "Text2": {text2}
}}

Output Format:
Return only JSON format ```json{{"Category": "Name of Category"}}```
"""

_THINK_PATTERNS = (
    ("think_tag", re.compile(r"<think>\s*([\s\S]*?)\s*</think>", re.IGNORECASE)),
    (
        "think_bracket",
        re.compile(r"\[THINK\]\s*([\s\S]*?)\s*\[/THINK\]", re.IGNORECASE),
    ),
)
_STEP_PATTERN = re.compile(r"Step\s+(\d+)\.\s*(.*?)(?=(?:Step\s+\d+\.)|$)", re.DOTALL)


class BudgetExceeded(RuntimeError):
    pass


class AnnotationFailed(RuntimeError):
    def __init__(self, stage: str, attempts: list[dict[str, Any]]) -> None:
        detail = attempts[-1].get("error", "unknown error") if attempts else "no attempts"
        super().__init__(
            f"{stage} failed after {len(attempts)} attempts; last error: {detail}"
        )
        self.stage = stage
        self.attempts = attempts


@dataclass
class ParsedCall:
    value: Any
    attempts: list[dict[str, Any]]


def is_transport_failure(error: AnnotationFailed) -> bool:
    return bool(error.attempts) and all(
        attempt.get("status") == "request_error" for attempt in error.attempts
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build LCoT2Tree annotations.")
    parser.add_argument("--subset", required=True, choices=SUPPORTED_SUBSETS)
    parser.add_argument(
        "--max-groups",
        type=int,
        default=0,
        help="Maximum selected groups; zero processes the complete config.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=256,
        help="Maximum concurrent DeepSeek requests.",
    )
    parser.add_argument(
        "--max-cost-cny",
        type=float,
        default=0.0,
        help="Optional estimated cost cap; zero disables the cap.",
    )
    parser.add_argument("--request-timeout", type=float, default=600.0)
    args = parser.parse_args()
    if args.max_groups < 0:
        parser.error("--max-groups must be zero or positive")
    if not 1 <= args.concurrency <= 2500:
        parser.error("--concurrency must be between 1 and 2500")
    if args.max_cost_cny < 0:
        parser.error("--max-cost-cny must be zero or positive")
    return args


def package_versions() -> dict[str, str]:
    return {
        name: version(name) for name in ("datasets", "openai", "torch", "transformers")
    }


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def run_signature(subset: str) -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "tree_schema_version": TREE_SCHEMA_VERSION,
        "dataset_repo_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "dataset_config": subset,
        "official_repository": OFFICIAL_REPOSITORY,
        "official_commit": OFFICIAL_COMMIT,
        "fidelity_policy": "paper_explicit_then_official_code_details",
        "annotator_model": ANNOTATOR_MODEL,
        "annotator_mode": "non_thinking",
        "temperature": TEMPERATURE,
        "split_words": list(THOUGHT_SPLIT_WORDS),
        "minimum_preceding_split_chars": 31,
        "assign_chunk_max_words": 600,
        "function_calls": "all_n_minus_1_adjacent_pairs",
        "edge_encoding": "forward_plus_role_reverse_minus_role",
        "tokenizer_id": TOKENIZER_ID,
        "tokenizer_revision": TOKENIZER_REVISION,
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "prompt_sha256": {
            "extract_sketch": prompt_sha256(SKETCH_PROMPT),
            "assign_step": prompt_sha256(ASSIGN_PROMPT),
            "identify_function": prompt_sha256(FUNCTION_PROMPT),
        },
        "package_versions": package_versions(),
    }


def extract_reasoning_text(trace_text: str) -> tuple[str, str]:
    for mode, pattern in _THINK_PATTERNS:
        match = pattern.search(trace_text)
        if match:
            return match.group(1).strip(), mode
    if "</think>" in trace_text.lower():
        end = trace_text.lower().find("</think>")
        return trace_text[:end].strip(), "implicit_think_prefix"
    return trace_text.strip(), "full_trace_fallback"


def split_thoughts(text: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    index = 0
    while index < len(text):
        matched: str | None = None
        if len(current) > 30:
            for word in THOUGHT_SPLIT_WORDS:
                if text.startswith(word, index):
                    matched = word
                    break
        if matched is None:
            current.append(text[index])
            index += 1
            continue
        part = "".join(current)
        if part:
            parts.append(part)
        current = [matched]
        index += len(matched)
    tail = "".join(current)
    if tail:
        parts.append(tail)
    return parts


def parse_sketch(text: str) -> dict[int, str]:
    start = text.find("<reasoning_process>")
    end = text.find("</reasoning_process>")
    body = (
        text[start + len("<reasoning_process>") : end]
        if start >= 0 and end > start
        else text
    )
    steps: dict[int, str] = {}
    for match in _STEP_PATTERN.finditer(body):
        step = int(match.group(1))
        value = match.group(2).strip()
        if step in steps or not value:
            raise ValueError("Sketch contains duplicate or empty steps")
        steps[step] = value
    if not steps or sorted(steps) != list(range(1, len(steps) + 1)):
        raise ValueError("Sketch steps must be a non-empty contiguous sequence from 1")
    return steps


def extract_json_object(text: str) -> dict[str, Any]:
    candidates = re.findall(
        r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE
    )
    if not candidates:
        start = text.find("{")
        if start >= 0:
            try:
                value, _ = json.JSONDecoder().raw_decode(text[start:])
                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                pass
        raise ValueError("Response does not contain a JSON object")
    value = json.loads(candidates[-1])
    if not isinstance(value, dict):
        raise ValueError("Parsed JSON is not an object")
    return value


def parse_assignments(
    text: str,
    expected_indices: set[int],
    valid_steps: set[int],
) -> dict[int, list[int]]:
    raw = extract_json_object(text)
    assignments: dict[int, list[int]] = {}
    for key, values in raw.items():
        key_match = re.fullmatch(r"[Bb]?(\d+)", str(key).strip())
        if not key_match or not isinstance(values, list):
            raise ValueError("Invalid assignment key or value")
        thought_index = int(key_match.group(1))
        parsed_steps: list[int] = []
        for value in values:
            value_match = re.fullmatch(r"[Aa]?(\d+)", str(value).strip())
            if not value_match:
                raise ValueError("Invalid assigned step")
            parsed_steps.append(int(value_match.group(1)))
        if thought_index in assignments:
            raise ValueError("Duplicate thought assignment")
        if len(parsed_steps) != len(set(parsed_steps)) or parsed_steps != sorted(
            parsed_steps
        ):
            raise ValueError("Assigned steps must be unique and ordered")
        if not set(parsed_steps).issubset(valid_steps):
            raise ValueError("Assignment references an unknown sketch step")
        assignments[thought_index] = parsed_steps
    if set(assignments) != expected_indices:
        raise ValueError(
            "Assignment response does not cover its complete thought chunk"
        )
    for thought_index, steps in assignments.items():
        if thought_index != 0 and not steps:
            raise ValueError("Only thought B0 may have an empty assignment")
    return assignments


def parse_function(text: str) -> int:
    raw = extract_json_object(text)
    category = str(raw.get("Category", "")).strip().lower()
    normalized = re.sub(r"[^a-z]", "", category)
    mapping = {
        "continuouslogic": 1,
        "continuation": 1,
        "exploration": 2,
        "backtracking": 3,
        "backtrack": 3,
        "validation": 4,
        "verification": 4,
    }
    if normalized not in mapping:
        raise ValueError(f"Unknown thought function: {category}")
    return mapping[normalized]


def strip_function_marker(thought: str) -> str:
    for word in FUNCTION_STRIP_WORDS:
        if thought.startswith(word):
            return thought[len(word) :].lstrip(" \t\n\r.,;:!?")
    return thought


def assignment_chunks(
    thoughts: list[str], max_words: int = 600
) -> list[dict[int, str]]:
    chunks: list[dict[int, str]] = []
    current: dict[int, str] = {}
    for index, thought in enumerate(thoughts):
        candidate = {**current, index: thought}
        candidate_words = len(json.dumps(candidate, ensure_ascii=False).split())
        if current and candidate_words > max_words:
            chunks.append(current)
            current = {index: thought}
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def labelled_items(items: dict[int, str], prefix: str) -> str:
    return json.dumps(
        {f"{prefix}{index}": text for index, text in items.items()},
        ensure_ascii=False,
    )


def usage_from_response(response: Any) -> dict[str, int]:
    usage = response.usage
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    hit = int(getattr(usage, "prompt_cache_hit_tokens", 0) or 0)
    miss_value = getattr(usage, "prompt_cache_miss_tokens", None)
    miss = int(miss_value if miss_value is not None else max(0, prompt_tokens - hit))
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    return {
        "prompt_tokens": prompt_tokens,
        "prompt_cache_hit_tokens": hit,
        "prompt_cache_miss_tokens": miss,
        "completion_tokens": completion,
        "total_tokens": int(
            getattr(usage, "total_tokens", prompt_tokens + completion) or 0
        ),
    }


def estimate_cost(usage: dict[str, int]) -> float:
    return float(
        sum(usage[name] * price for name, price in PRICE_CNY_PER_MILLION.items())
        / 1_000_000
    )


class ApiExecutor:
    def __init__(
        self,
        client: AsyncOpenAI,
        concurrency: int,
        max_cost_cny: float,
    ) -> None:
        self.client = client
        self.semaphore = asyncio.Semaphore(concurrency)
        self.max_cost_cny = max_cost_cny
        self.calls = 0
        self.failed_attempts = 0
        self.cost_cny = 0.0
        self.usage: Counter[str] = Counter()
        self.stage_calls: Counter[str] = Counter()

    def snapshot(self) -> dict[str, Any]:
        return {
            "successful_api_calls": self.calls,
            "failed_attempts": self.failed_attempts,
            "estimated_cost_cny": self.cost_cny,
            "usage": dict(self.usage),
            "stage_calls": dict(self.stage_calls),
        }

    async def call(
        self,
        stage: str,
        prompt: str,
        parser: Callable[[str], Any],
        max_tokens: int,
        json_mode: bool = False,
    ) -> ParsedCall:
        attempts: list[dict[str, Any]] = []
        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
        for attempt_index in range(1, MAX_ATTEMPTS + 1):
            if self.max_cost_cny > 0 and self.cost_cny >= self.max_cost_cny:
                raise BudgetExceeded(f"Estimated cost reached {self.cost_cny:.4f} CNY")
            started = time.perf_counter()
            try:
                async with self.semaphore:
                    request_options: dict[str, Any] = {
                        "model": ANNOTATOR_MODEL,
                        "messages": messages,
                        "stream": False,
                        "temperature": TEMPERATURE,
                        "max_tokens": max_tokens,
                        "extra_body": {"thinking": {"type": "disabled"}},
                    }
                    if json_mode:
                        request_options["response_format"] = {"type": "json_object"}
                    response = await self.client.chat.completions.create(
                        **request_options
                    )
                raw = response.choices[0].message.content or ""
                usage = usage_from_response(response)
                cost = estimate_cost(usage)
                self.calls += 1
                self.stage_calls[stage] += 1
                self.cost_cny += cost
                self.usage.update(usage)
                attempt = {
                    "attempt": attempt_index,
                    "status": "response_received",
                    "response_id": str(response.id),
                    "response_model": str(response.model),
                    "system_fingerprint": getattr(response, "system_fingerprint", None),
                    "raw_response": raw,
                    "usage": usage,
                    "estimated_cost_cny": cost,
                    "elapsed_seconds": time.perf_counter() - started,
                }
                try:
                    value = parser(raw)
                    attempt["status"] = "ok"
                    attempts.append(attempt)
                    return ParsedCall(value=value, attempts=attempts)
                except Exception as error:
                    attempt["status"] = "parse_error"
                    attempt["error"] = f"{type(error).__name__}: {error}"
                    attempts.append(attempt)
                    self.failed_attempts += 1
                    messages.extend(
                        [
                            {"role": "assistant", "content": raw},
                            {
                                "role": "user",
                                "content": (
                                    "The previous response failed strict validation: "
                                    f"{attempt['error']}. Return the complete corrected "
                                    "output only, following every original requirement."
                                ),
                            },
                        ]
                    )
            except BudgetExceeded:
                raise
            except Exception as error:
                self.failed_attempts += 1
                attempts.append(
                    {
                        "attempt": attempt_index,
                        "status": "request_error",
                        "error": f"{type(error).__name__}: {error}",
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                )
            if attempt_index < MAX_ATTEMPTS:
                await asyncio.sleep(
                    min(30.0, 2.0 ** (attempt_index - 1)) + random.random()
                )
        raise AnnotationFailed(stage, attempts)


def aggregate_attempt_usage(call_groups: Iterable[dict[str, Any]]) -> dict[str, Any]:
    usage: Counter[str] = Counter()
    cost = 0.0
    attempts = 0
    successful_calls = 0
    for call in call_groups:
        for attempt in call.get("attempts", []):
            attempts += 1
            if "usage" in attempt:
                usage.update(attempt["usage"])
                cost += float(attempt.get("estimated_cost_cny", 0.0))
                successful_calls += 1
    return {
        "attempt_count": attempts,
        "response_count": successful_calls,
        "usage": dict(usage),
        "estimated_cost_cny": cost,
    }


def build_tree(
    thoughts: list[str],
    assignments: dict[int, list[int]],
    functions: dict[int, int],
    thought_token_counts: list[int],
) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = [
        {
            "tree_node_id": 0,
            "parent_tree_node_id": None,
            "thought_index": 0,
            "assignment_offset": 0,
            "reasoning_depth": 0,
            "function": 0,
            "children": [],
        }
    ]
    current_id = 0
    for thought_index in range(1, len(thoughts)):
        steps = assignments[thought_index]
        first_step = steps[0]
        while int(nodes[current_id]["reasoning_depth"]) >= first_step:
            parent = nodes[current_id]["parent_tree_node_id"]
            if parent is None:
                raise ValueError("Tree insertion backtracked above the root")
            current_id = int(parent)
        for offset, step in enumerate(steps):
            parent_id = current_id
            node_id = len(nodes)
            node = {
                "tree_node_id": node_id,
                "parent_tree_node_id": parent_id,
                "thought_index": thought_index,
                "assignment_offset": offset,
                "reasoning_depth": step,
                "function": functions[thought_index],
                "children": [],
            }
            nodes.append(node)
            nodes[parent_id]["children"].append(node_id)
            current_id = node_id

    postorder: list[int] = []
    stack: list[tuple[int, bool]] = [(0, False)]
    while stack:
        node_id, visited = stack.pop()
        if visited:
            postorder.append(node_id)
            continue
        stack.append((node_id, True))
        for child_id in reversed(nodes[node_id]["children"]):
            stack.append((int(child_id), False))

    cumulative_tokens = [0]
    for count in thought_token_counts:
        cumulative_tokens.append(cumulative_tokens[-1] + count)
    same_depth_counts: defaultdict[int, int] = defaultdict(int)
    graph_index_by_tree_id: dict[int, int] = {}
    graph_nodes: list[dict[str, Any]] = []
    for graph_index, tree_node_id in enumerate(postorder):
        node = nodes[tree_node_id]
        depth = int(node["reasoning_depth"])
        same_depth_counts[depth] += 1
        thought_index = int(node["thought_index"])
        feature_values = [
            float(thought_index),
            float(depth),
            float(cumulative_tokens[thought_index] / 100.0),
            float(len(node["children"])),
            float(same_depth_counts[depth]),
        ]
        graph_index_by_tree_id[tree_node_id] = graph_index
        graph_nodes.append(
            {
                "graph_index": graph_index,
                "tree_node_id": tree_node_id,
                "thought_index": thought_index,
                "reasoning_depth": depth,
                "function": int(node["function"]),
                "features": feature_values,
            }
        )

    graph_edges: list[dict[str, Any]] = []
    for node in nodes[1:]:
        parent_id = int(node["parent_tree_node_id"])
        child_id = int(node["tree_node_id"])
        role = int(node["function"])
        if role not in FUNCTION_NAMES:
            raise ValueError("Non-root tree edge has an invalid function")
        parent_graph = graph_index_by_tree_id[parent_id]
        child_graph = graph_index_by_tree_id[child_id]
        graph_edges.extend(
            [
                {
                    "source": parent_graph,
                    "target": child_graph,
                    "edge_feature": role,
                    "direction": "parent_to_child",
                    "function": FUNCTION_NAMES[role],
                },
                {
                    "source": child_graph,
                    "target": parent_graph,
                    "edge_feature": -role,
                    "direction": "child_to_parent",
                    "function": FUNCTION_NAMES[role],
                },
            ]
        )
    return {
        "root_tree_node_id": 0,
        "tree_nodes": nodes,
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "graph_nodes_postorder": graph_nodes,
        "graph_edges": graph_edges,
        "graph_node_count": len(graph_nodes),
        "directed_edge_count": len(graph_edges),
    }


async def build_trace(
    trace: dict[str, str],
    api: ApiExecutor,
    tokenizer: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    reasoning_text, extraction_mode = extract_reasoning_text(trace["trace_text"])
    thoughts = split_thoughts(reasoning_text)
    output: dict[str, Any] = {
        "trace_id": trace["trace_id"],
        "trace_text": trace["trace_text"],
        "reasoning_text": reasoning_text,
        "extraction_mode": extraction_mode,
        "trace_char_count": len(trace["trace_text"]),
        "reasoning_char_count": len(reasoning_text),
        "thoughts": thoughts,
        "thought_count": len(thoughts),
        "status": "pending",
        "errors": [],
        "annotation": {
            "extract_sketch": None,
            "assign_step": [],
            "identify_function": [],
        },
        "tree": None,
    }
    if not reasoning_text or not thoughts:
        output["status"] = "invalid"
        output["errors"].append("empty_reasoning_or_thought_list")
        output["elapsed_seconds"] = time.perf_counter() - started
        output["api_totals"] = aggregate_attempt_usage([])
        return output

    thought_token_counts = [
        len(tokenizer.encode(thought, add_special_tokens=False)) for thought in thoughts
    ]
    output["thought_token_counts"] = thought_token_counts
    output["reasoning_token_count"] = len(
        tokenizer.encode(reasoning_text, add_special_tokens=False)
    )

    try:
        sketch_outcome: ParsedCall | AnnotationFailed = await api.call(
            "extract_sketch",
            SKETCH_PROMPT.format(text=reasoning_text),
            parse_sketch,
            max_tokens=8192,
        )
    except AnnotationFailed as error:
        if is_transport_failure(error):
            raise
        sketch_outcome = error

    sketch_steps: dict[int, str] | None = None
    if isinstance(sketch_outcome, ParsedCall):
        sketch_steps = sketch_outcome.value
        output["annotation"]["extract_sketch"] = {
            "steps": {str(key): value for key, value in sketch_steps.items()},
            "attempts": sketch_outcome.attempts,
        }
    else:
        attempts = (
            sketch_outcome.attempts
            if isinstance(sketch_outcome, AnnotationFailed)
            else []
        )
        output["annotation"]["extract_sketch"] = {"steps": None, "attempts": attempts}
        output["errors"].append(f"extract_sketch: {sketch_outcome}")

    assignments: dict[int, list[int]] = {}
    if sketch_steps is not None:
        chunks = assignment_chunks(thoughts)
        assign_tasks = []
        for chunk in chunks:
            parser = lambda text, indices=set(chunk): parse_assignments(  # noqa: E731
                text, indices, set(sketch_steps)
            )
            assign_tasks.append(
                asyncio.create_task(
                    api.call(
                        "assign_step",
                        ASSIGN_PROMPT.format(
                            reasoning_step=labelled_items(sketch_steps, "A"),
                            thoughts=labelled_items(chunk, "B"),
                        ),
                        parser,
                        max_tokens=8192,
                        json_mode=True,
                    )
                )
            )
        assign_outcomes = await asyncio.gather(*assign_tasks, return_exceptions=True)
        if any(isinstance(value, BudgetExceeded) for value in assign_outcomes):
            raise BudgetExceeded("Cost limit reached while assigning steps")
        transport_error = next(
            (
                value
                for value in assign_outcomes
                if isinstance(value, AnnotationFailed) and is_transport_failure(value)
            ),
            None,
        )
        if transport_error is not None:
            raise transport_error
        for chunk, outcome in zip(chunks, assign_outcomes, strict=True):
            if isinstance(outcome, ParsedCall):
                assignments.update(outcome.value)
                output["annotation"]["assign_step"].append(
                    {
                        "thought_indices": list(chunk),
                        "assignments": {
                            str(key): value for key, value in outcome.value.items()
                        },
                        "attempts": outcome.attempts,
                    }
                )
            else:
                attempts = (
                    outcome.attempts if isinstance(outcome, AnnotationFailed) else []
                )
                output["annotation"]["assign_step"].append(
                    {
                        "thought_indices": list(chunk),
                        "assignments": None,
                        "attempts": attempts,
                    }
                )
                output["errors"].append(
                    f"assign_step[{min(chunk)}:{max(chunk)}]: {outcome}"
                )

    functions = {0: 0}
    expected = set(range(len(thoughts)))
    if not output["errors"] and set(assignments) == expected:
        cleaned = [strip_function_marker(thought) for thought in thoughts]
        function_tasks = [
            asyncio.create_task(
                api.call(
                    "identify_function",
                    FUNCTION_PROMPT.format(
                        text1=json.dumps(cleaned[index - 1], ensure_ascii=False),
                        text2=json.dumps(cleaned[index], ensure_ascii=False),
                    ),
                    parse_function,
                    max_tokens=128,
                    json_mode=True,
                )
            )
            for index in range(1, len(thoughts))
        ]
        function_outcomes = await asyncio.gather(
            *function_tasks, return_exceptions=True
        )
        if any(isinstance(value, BudgetExceeded) for value in function_outcomes):
            raise BudgetExceeded("Cost limit reached while identifying functions")
        transport_error = next(
            (
                value
                for value in function_outcomes
                if isinstance(value, AnnotationFailed) and is_transport_failure(value)
            ),
            None,
        )
        if transport_error is not None:
            raise transport_error
        for thought_index, outcome in enumerate(function_outcomes, start=1):
            if isinstance(outcome, ParsedCall):
                functions[thought_index] = int(outcome.value)
                output["annotation"]["identify_function"].append(
                    {
                        "previous_thought_index": thought_index - 1,
                        "thought_index": thought_index,
                        "function": int(outcome.value),
                        "function_name": FUNCTION_NAMES[int(outcome.value)],
                        "attempts": outcome.attempts,
                    }
                )
            else:
                attempts = (
                    outcome.attempts if isinstance(outcome, AnnotationFailed) else []
                )
                output["annotation"]["identify_function"].append(
                    {
                        "previous_thought_index": thought_index - 1,
                        "thought_index": thought_index,
                        "function": None,
                        "function_name": None,
                        "attempts": attempts,
                    }
                )
                output["errors"].append(
                    f"identify_function[{thought_index}]: {outcome}"
                )

    output["assignments"] = {str(key): value for key, value in assignments.items()}
    output["thought_functions"] = {
        str(key): {
            "id": value,
            "name": "root" if value == 0 else FUNCTION_NAMES[value],
        }
        for key, value in functions.items()
    }
    if not output["errors"]:
        if set(assignments) != expected or set(functions) != expected:
            output["errors"].append("incomplete_annotation_after_successful_calls")
        else:
            try:
                output["tree"] = build_tree(
                    thoughts, assignments, functions, thought_token_counts
                )
            except Exception as error:
                output["errors"].append(f"build_tree: {type(error).__name__}: {error}")

    calls: list[dict[str, Any]] = []
    sketch_annotation = output["annotation"]["extract_sketch"]
    if sketch_annotation:
        calls.append(sketch_annotation)
    calls.extend(output["annotation"]["assign_step"])
    calls.extend(output["annotation"]["identify_function"])
    output["api_totals"] = aggregate_attempt_usage(calls)
    output["status"] = (
        "ok" if output["tree"] is not None and not output["errors"] else "invalid"
    )
    output["elapsed_seconds"] = time.perf_counter() - started
    return output


def validate_dataset_row(row: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "group_id",
        "dataset_id",
        "subset",
        "split",
        "problem_id",
        "problem_text",
        "model_id",
        "positive_traces",
        "negative_traces",
    }
    missing = sorted(required - set(row))
    if missing:
        raise ValueError(f"Dataset row is missing fields: {missing}")
    if row["schema_version"] != "1.0":
        raise ValueError(f"Unsupported dataset schema: {row['schema_version']}")
    if len(row["positive_traces"]) != 1 or len(row["negative_traces"]) != 1:
        raise ValueError(
            f"Group {row['group_id']} must contain exactly one positive and one negative trace"
        )
    for field in ("positive_traces", "negative_traces"):
        if set(row[field][0]) != {"trace_id", "trace_text"}:
            raise ValueError(f"Unexpected trace fields in group {row['group_id']}")


def select_groups(dataset: Dataset, max_groups: int) -> Dataset:
    count = len(dataset) if max_groups == 0 else min(max_groups, len(dataset))
    return dataset.shuffle(seed=RANDOM_SEED).select(range(count))


def load_source_dataset(subset: str) -> Dataset:
    local_root = os.environ.get("REASONING_TRACE_PAIRS_DATA_ROOT")
    if local_root:
        data_files = sorted((Path(local_root) / subset).glob("*.parquet"))
        if not data_files:
            raise FileNotFoundError(
                f"No parquet files found for {subset} under {local_root}"
            )
        print(
            f"Loading local parquet config={subset} from {Path(local_root) / subset}"
        )
        return load_dataset(
            "parquet",
            data_files={"train": [str(path) for path in data_files]},
            split="train",
        )
    print(f"Loading {DATASET_ID} config={subset} revision={DATASET_REVISION}")
    return load_dataset(
        DATASET_ID,
        subset,
        split="train",
        revision=DATASET_REVISION,
    )


def iter_jsonl_tolerate_partial_tail(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open("rb") as handle:
        while True:
            offset = handle.tell()
            raw = handle.readline()
            if not raw:
                break
            if not raw.strip():
                continue
            try:
                yield json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                if handle.read().strip():
                    raise ValueError(
                        f"Malformed non-final JSONL row in {path}"
                    ) from error
                print(f"Ignored a partial trailing row at byte {offset} in {path}")
                break


def load_reusable_records(
    paths: Iterable[Path],
    expected_signature: dict[str, Any],
    target_ids: set[str],
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in paths:
        for record in iter_jsonl_tolerate_partial_tail(path):
            group_id = record.get("dataset", {}).get("group_id")
            if not group_id:
                raise ValueError(f"Missing group_id in {path}")
            if group_id not in target_ids:
                raise ValueError(
                    f"Existing group {group_id} is outside the selected sample"
                )
            if record.get("run_signature") != expected_signature:
                raise ValueError(
                    f"Run signature mismatch for existing group {group_id}"
                )
            records[group_id] = record
    return records


def write_jsonl_line(handle: Any, value: dict[str, Any]) -> None:
    handle.write(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
    handle.flush()


async def build_group(
    row: dict[str, Any],
    subset: str,
    signature: dict[str, Any],
    api: ApiExecutor,
    tokenizer: Any,
    group_semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    async with group_semaphore:
        started = time.perf_counter()
        positive, negative = await asyncio.gather(
            build_trace(row["positive_traces"][0], api, tokenizer),
            build_trace(row["negative_traces"][0], api, tokenizer),
        )
        return {
            "tree_schema_version": TREE_SCHEMA_VERSION,
            "experiment_id": EXPERIMENT_ID,
            "dataset": {
                "repo_id": DATASET_ID,
                "revision": DATASET_REVISION,
                "config": subset,
                "source_schema_version": row["schema_version"],
                "group_id": row["group_id"],
                "dataset_id": row["dataset_id"],
                "source_subset": row["subset"],
                "split": row["split"],
                "problem_id": row["problem_id"],
                "problem_text": row["problem_text"],
                "model_id": row["model_id"],
            },
            "run_signature": signature,
            "positive": positive,
            "negative": negative,
            "runtime": {
                "group_wall_seconds": time.perf_counter() - started,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        }


async def run_build(args: argparse.Namespace) -> None:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is required")
    api_key = api_key.strip().lstrip("\ufeff")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is empty after normalization")
    dataset = load_source_dataset(args.subset)
    selected = select_groups(dataset, args.max_groups)
    selected_rows = [dict(row) for row in selected]
    for row in selected_rows:
        validate_dataset_row(row)
    selected_ids = [row["group_id"] for row in selected_rows]
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("Selected dataset contains duplicate group_id values")
    print(f"Selected {len(selected_rows):,} of {len(dataset):,} groups")

    print(f"Loading tokenizer {TOKENIZER_ID} revision={TOKENIZER_REVISION} on CPU")
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_ID,
        revision=TOKENIZER_REVISION,
        use_fast=True,
    )
    signature = run_signature(args.subset)
    temp_dir = TEMP_ROOT / args.subset
    temp_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = temp_dir / f"trees_{args.subset}.jsonl"
    final_path = OUTPUT_DIR / f"trees_{args.subset}.jsonl"
    reusable = load_reusable_records(
        (final_path, checkpoint_path), signature, set(selected_ids)
    )
    pending = [row for row in selected_rows if row["group_id"] not in reusable]
    if not pending:
        print("All selected trees are reusable; no API calls are needed")
    else:
        client = AsyncOpenAI(
            api_key=api_key,
            base_url=API_BASE_URL,
            timeout=args.request_timeout,
            max_retries=0,
        )
        api = ApiExecutor(client, args.concurrency, args.max_cost_cny)
        group_concurrency = min(64, max(1, args.concurrency // 4))
        group_semaphore = asyncio.Semaphore(group_concurrency)
        with checkpoint_path.open("w", encoding="utf-8") as handle:
            for group_id in selected_ids:
                if group_id in reusable:
                    write_jsonl_line(handle, reusable[group_id])
            tasks = [
                asyncio.create_task(
                    build_group(
                        row,
                        args.subset,
                        signature,
                        api,
                        tokenizer,
                        group_semaphore,
                    )
                )
                for row in pending
            ]
            progress = tqdm(
                total=len(pending),
                unit="group",
                dynamic_ncols=True,
                desc=f"build:{args.subset}",
            )
            try:
                for task in asyncio.as_completed(tasks):
                    record = await task
                    group_id = record["dataset"]["group_id"]
                    reusable[group_id] = record
                    write_jsonl_line(handle, record)
                    snapshot = api.snapshot()
                    progress.set_postfix(
                        calls=snapshot["successful_api_calls"],
                        cost=f"{snapshot['estimated_cost_cny']:.4f} CNY",
                        invalid=int(record["positive"]["status"] != "ok")
                        + int(record["negative"]["status"] != "ok"),
                        refresh=False,
                    )
                    progress.update(1)
            except Exception:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            finally:
                progress.close()
                await client.close()
        print(json.dumps({"api_totals": api.snapshot()}, ensure_ascii=False))

    if set(reusable) != set(selected_ids):
        missing = sorted(set(selected_ids) - set(reusable))
        raise AssertionError(f"Tree build is incomplete; missing {len(missing)} groups")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = final_path.with_suffix(final_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for group_id in selected_ids:
            write_jsonl_line(handle, reusable[group_id])
        os.fsync(handle.fileno())
    os.replace(temporary, final_path)
    checkpoint_path.unlink(missing_ok=True)
    try:
        temp_dir.rmdir()
    except OSError:
        pass
    valid_pairs = sum(
        record["positive"]["status"] == "ok" and record["negative"]["status"] == "ok"
        for record in reusable.values()
    )
    print(
        f"Wrote {len(reusable):,} groups with {valid_pairs:,} valid tree pairs to {final_path}"
    )


def main() -> None:
    args = parse_args()
    random.seed(RANDOM_SEED)
    asyncio.run(run_build(args))


if __name__ == "__main__":
    main()
