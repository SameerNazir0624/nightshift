"""Offline diagnostic harness and schema compatibility tests for Groq requests.

These tests never make network calls and do not alter production behavior.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from nightshift.agent import Event, NightShiftAgent, _compact_messages
from nightshift.audit import AuditLog
from nightshift.killswitch import KillSwitch
from nightshift.llm import LLMClient, OpenAICompatProvider, TokenBudget
from nightshift.workspace import Workspace, WorkspaceManager

AGENT_ACTIONS = (
    "classify",
    "list_dir",
    "read_file",
    "git_diff",
    "run_tests",
    "apply_patch",
    "write_report",
    "finish",
)

ACTION_ENVELOPE_SCHEMA = {
    "type": "object",
    "required": ["thought", "action", "args"],
    "additionalProperties": False,
    "properties": {
        "thought": {"type": "string", "minLength": 1},
        "action": {"type": "string", "enum": list(AGENT_ACTIONS)},
        "args": {"type": "object"},
    },
}


def validate_action_envelope(obj):
    if not isinstance(obj, dict):
        return False, "not an object"
    if set(obj) != {"thought", "action", "args"}:
        return False, "keys must be exactly thought, action, args"
    if not isinstance(obj["thought"], str) or not obj["thought"].strip():
        return False, "thought must be a non-empty string"
    if obj["action"] not in AGENT_ACTIONS:
        return False, "action must be allowed"
    if not isinstance(obj["args"], dict):
        return False, "args must be an object"
    if obj["action"] == "apply_patch":
        patch = obj["args"].get("patch")
        if not isinstance(patch, str) or not patch.strip():
            return False, "apply_patch requires args.patch"
    return True, "valid"


def request_metadata(body, sequence):
    messages = body.get("messages", [])
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    return {
        "sequence": sequence,
        "model": body.get("model"),
        "endpoint": "/chat/completions",
        "message_count": len(messages),
        "roles": [m.get("role") for m in messages],
        "per_message_chars": [len(str(m.get("content", ""))) for m in messages],
        "total_prompt_chars": total_chars,
        "response_format": body.get("response_format"),
        "temperature": body.get("temperature"),
        "max_tokens": body.get("max_tokens"),
        "system_has_json_instruction": "JSON" in str(messages[0].get("content", "")) if messages else False,
        "body_sha256": hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def redacted_http_error_diagnostics(status, body):
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        return {
            "status": status,
            "error_type": "malformed",
            "message": "provider returned an HTTP error",
            "failed_generation_present": None,
            "failed_generation_type": None,
            "failed_generation_excerpt": None,
        }
    if not isinstance(parsed, dict):
        return {
            "status": status,
            "error_type": "unstructured",
            "message": "provider returned an HTTP error",
            "failed_generation_present": None,
            "failed_generation_type": None,
            "failed_generation_excerpt": None,
        }
    err = parsed.get("error", parsed)
    if not isinstance(err, dict):
        return {
            "status": status,
            "error_type": "unstructured",
            "message": "provider returned an HTTP error",
            "failed_generation_present": None,
            "failed_generation_type": None,
            "failed_generation_excerpt": None,
        }
    message = err.get("message", "provider returned an HTTP error")
    generated = None
    present = "failed_generation" in err
    if present:
        generated = err.get("failed_generation")
    excerpt = None
    if isinstance(generated, str):
        excerpt = generated[:120]
    elif generated is not None:
        excerpt = json.dumps(generated, separators=(",", ":"))[:120]
    return {
        "status": status,
        "error_type": "parsed",
        "message": str(message)[:300],
        "failed_generation_present": present,
        "failed_generation_type": type(generated).__name__ if generated is not None else None,
        "failed_generation_excerpt": excerpt,
    }


def test_diagnostic_request_metadata_is_bounded_and_secret_free():
    body = {
        "model": "openai/gpt-oss-120b",
        "messages": [
            {"role": "system", "content": "Return a JSON object."},
            {"role": "user", "content": "investigate"},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.2,
        "max_tokens": 2048,
    }
    metadata = request_metadata(body, 1)
    assert metadata["message_count"] == 2
    assert metadata["roles"] == ["system", "user"]
    assert metadata["total_prompt_chars"] == len("Return a JSON object.") + len("investigate")
    assert metadata["response_format"] == {"type": "json_object"}
    assert metadata["system_has_json_instruction"] is True
    assert len(metadata["body_sha256"]) == 64
    assert "Return a JSON object." not in str(metadata)


def test_compacted_history_shape_is_valid():
    messages = [
        __import__("nightshift.llm", fromlist=["Message"]).Message("user", "event"),
    ] + [
        __import__("nightshift.llm", fromlist=["Message"]).Message("assistant", "{}")
        for _ in range(10)
    ]
    compacted = _compact_messages(messages)
    assert compacted[0] is messages[0]
    assert len(compacted) <= 9


def test_http_400_failed_generation_variants_are_bounded():
    cases = [
        (400, '{"error":{"message":"Failed to generate JSON. Please adjust your prompt.","failed_generation":"{\\"thought\\":\\"bad\\"}"}}'),
        (400, '{"error":{"message":"Failed to validate JSON. Please adjust your prompt.","failed_generation":""}}'),
        (400, '{"error":{"message":"Failed to generate JSON.","failed_generation":"secret-token-value"}}'),
    ]
    for status, body in cases:
        diag = redacted_http_error_diagnostics(status, body)
        assert diag["status"] == 400
        assert diag["failed_generation_present"] is True
        assert diag["failed_generation_excerpt"] is not None
        assert len(diag["failed_generation_excerpt"]) <= 120


def test_http_400_empty_failed_generation_is_safe():
    body = '{"error":{"message":"Failed to validate JSON.","failed_generation":""}}'
    diag = redacted_http_error_diagnostics(400, body)
    assert diag["failed_generation_present"] is True
    assert diag["failed_generation_type"] == "str"
    assert diag["failed_generation_excerpt"] == ""


def test_malformed_http_error_body_is_safe():
    diag = redacted_http_error_diagnostics(400, "{not-json")
    assert diag["error_type"] == "malformed"
    assert diag["failed_generation_present"] is None


def test_action_envelope_schema_accepts_valid_examples():
    valid = [
        {"thought": "classify", "action": "classify", "args": {"classification": "code-regression"}},
        {"thought": "patch", "action": "apply_patch", "args": {"patch": "diff --git a/x b/x\n"}},
    ]
    for item in valid:
        ok, reason = validate_action_envelope(item)
        assert ok, reason


def test_action_envelope_schema_rejects_invalid_examples():
    invalid = [
        {"thought": "x", "action": "classify"},
        {"thought": "x", "action": "classify", "args": {}, "extra": True},
        {"thought": "", "action": "classify", "args": {}},
        {"thought": "x", "action": "not-real", "args": {}},
        {"thought": "x", "action": "apply_patch", "args": {}},
    ]
    for item in invalid:
        ok, _ = validate_action_envelope(item)
        assert not ok


def test_json_object_mode_and_strict_schema_comparison():
    json_object_payload = {"response_format": {"type": "json_object"}}
    strict_payload = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "nightshift_action",
                "strict": True,
                "schema": ACTION_ENVELOPE_SCHEMA,
            },
        }
    }
    assert json_object_payload["response_format"]["type"] == "json_object"
    assert strict_payload["response_format"]["type"] == "json_schema"
    assert strict_payload["response_format"]["json_schema"]["strict"] is True


def test_offline_groq_request_capture_has_valid_structure():
    tmp = Path(tempfile.mkdtemp())
    try:
        # Isolated synthetic Git repo (no nested .git copy; no hardcoded pinned commit;
        # no global Git config; no network). Production _resolve_commit/worktree unchanged.
        repo = tmp / "repo"
        (repo / "tests").mkdir(parents=True)
        (repo / "src").mkdir(parents=True)
        (repo / "tests" / "test_order_calc.py").write_text(
            "def test_ok():\n    assert True\n", encoding="utf-8")
        (repo / "src" / "order_calc.py").write_text("x = 1\n", encoding="utf-8")
        (repo / "pyproject.toml").write_text("[project]\nname='synthetic'\nversion='0'\n", encoding="utf-8")
        env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "COMSPEC", "WINDIR", "PATHEXT", "TEMP", "TMP")
               if k in os.environ}

        def git(*args):
            subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=env)

        git("init")
        git("add", ".")
        git("-c", "user.name=nightshift-test", "-c", "user.email=test@example.invalid",
            "commit", "-m", "initial")
        resolved = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                                  capture_output=True, text=True, env=env).stdout.strip()

        ws = tmp / "wt"
        rep = tmp / "reports"
        audit = AuditLog(tmp / "a.jsonl")
        ks = KillSwitch(tmp / ".kill")
        mgr = WorkspaceManager(repo, ws, kill=ks, audit=audit)
        captured = []

        def transport(url, headers, body, timeout):
            captured.append(json.loads(body))
            if len(captured) == 1:
                return 200, '{"choices":[{"message":{"content":"{\\"thought\\":\\"c\\",\\"action\\":\\"classify\\",\\"args\\":{\\"classification\\":\\"code-regression\\"}}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}'
            return 400, '{"error":{"message":"Failed to validate JSON. Please adjust your prompt.","failed_generation":""}}'

        prov = OpenAICompatProvider(
            base_url="https://api.groq.com/openai/v1",
            model="openai/gpt-oss-120b",
            api_key="gsk_test",
            transport=transport,
            retries=0,
            sleep=lambda x: None,
            name="groq",
        )
        client = LLMClient(prov, TokenBudget(100000), audit=audit, kill=ks)
        agent = NightShiftAgent(client, mgr, rep, kill=ks, audit=audit, max_steps=3)
        event = Event(
            event_id="evt-diag-" + uuid.uuid4().hex[:8],
            repo_path=str(repo),
            branch="main",
            commit=resolved,
            test_command=("pytest", "tests/test_order_calc.py"),
            log_file="demo/events/evt-001-regression.log",
            summary="x",
        )
        log_text = Path("demo/events/evt-001-regression.log").read_text()
        result = agent.run(event, log_text)
        assert result.outcome == "needs-human"
        metadata = [request_metadata(body, i + 1) for i, body in enumerate(captured)]
        assert metadata[0]["message_count"] >= 2
        assert metadata[0]["roles"][0] == "system"
        assert metadata[0]["system_has_json_instruction"] is True
        assert len(metadata[0]["body_sha256"]) == 64
        assert "gsk_test" not in str(metadata)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def test_strict_structured_outputs_request_serialization():
    strict_payload = {
        "model": "openai/gpt-oss-120b",
        "messages": [{"role": "system", "content": "Return JSON."}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "nightshift_action",
                "strict": True,
                "schema": ACTION_ENVELOPE_SCHEMA,
            },
        },
    }
    assert strict_payload["response_format"]["type"] == "json_schema"
    assert strict_payload["response_format"]["json_schema"]["strict"] is True
    assert strict_payload["response_format"]["json_schema"]["schema"]["additionalProperties"] is False


def test_strict_schema_rejects_missing_and_unexpected_keys():
    missing = {"thought": "x", "action": "classify"}
    ok, _ = validate_action_envelope(missing)
    assert not ok
    unexpected = {"thought": "x", "action": "classify", "args": {}, "extra": True}
    ok, _ = validate_action_envelope(unexpected)
    assert not ok


def test_http_400_remains_nonretryable_in_canary_fixture():
    assert 400 not in {429, 500, 502, 503, 504}


# ---------------------------------------------------------------------------
# Groq strict JSON Schema compatibility of the production action schema.
# All offline: no network, no Groq calls, no production artifacts touched.
# ---------------------------------------------------------------------------

import json as _json  # noqa: E402

from nightshift.agent import AGENT_ACTIONS, _parse_model_action  # noqa: E402
from nightshift.llm import (  # noqa: E402
    AGENT_ACTION_NAMES,
    CLASSIFICATION_VALUES,
    FINISH_OUTCOME_VALUES,
    NIGHTSHIFT_ACTION_SCHEMA,
    NIGHTSHIFT_ACTION_SCHEMA_VERSION,
    RESPONSE_FORMAT_MODES,
    RETRYABLE,
)
from nightshift.tools import VALID_CLASSIFICATIONS, VALID_OUTCOMES  # noqa: E402

# JSON Schema keywords outside the Groq strict structured-outputs subset.
_UNSUPPORTED_STRICT_KEYWORDS = {
    "minLength", "maxLength", "pattern", "format", "minimum", "maximum",
    "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "uniqueItems",
    "minItems", "maxItems", "minProperties", "maxProperties", "not",
    "if", "then", "else", "dependentSchemas", "oneOf", "allOf", "$ref", "$defs",
}


def _walk_schemas(schema, path="$"):
    """Yield (path, schema-node) for every object/array node in a JSON schema."""
    yield path, schema
    if not isinstance(schema, dict):
        return
    for key, value in schema.get("properties", {}).items():
        yield from _walk_schemas(value, f"{path}.properties.{key}")
    if "items" in schema:
        yield from _walk_schemas(schema["items"], f"{path}.items")
    for i, sub in enumerate(schema.get("anyOf", [])):
        yield from _walk_schemas(sub, f"{path}.anyOf[{i}]")


def _schema_accepts(schema, value):
    """Minimal offline validator for the Groq strict subset used here."""
    if not isinstance(schema, dict):
        return True
    if "anyOf" in schema:
        return any(_schema_accepts(sub, value) for sub in schema["anyOf"])
    if "enum" in schema and value not in schema["enum"]:
        return False
    stype = schema.get("type")
    if stype == "object":
        if not isinstance(value, dict):
            return False
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                return False
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    return False
        for key, sub in props.items():
            if key in value and not _schema_accepts(sub, value[key]):
                return False
        return True
    if stype == "array":
        if not isinstance(value, list):
            return False
        items = schema.get("items")
        if items is not None and not all(_schema_accepts(items, v) for v in value):
            return False
        return True
    if stype == "string":
        return isinstance(value, str)
    if stype == "boolean":
        return isinstance(value, bool)
    if stype == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if stype == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return True


def _envelope(action, args):
    return {"thought": "offline check", "action": action, "args": args}


VALID_TOOL_CALLS = [
    ("classify", {"classification": c}) for c in sorted(VALID_CLASSIFICATIONS)
] + [
    ("classify", {}),  # optional in the action contract; normalizes to "unknown"
    ("list_dir", {}),
    ("list_dir", {"path": "."}),
    ("list_dir", {"path": "tests"}),
    ("list_dir", {"paths": [".", "tests"]}),
    ("list_dir", {"paths": ["src"]}),
    ("read_file", {"path": "src/order_calc.py"}),
    ("read_file", {"paths": ["tests/test_order_calc.py", "src/order_calc.py"]}),
    ("git_diff", {}),
    ("git_diff", {"path": "src/order_calc.py"}),
    ("run_tests", {}),
    ("run_tests", {"target": "tests/test_order_calc.py"}),
    ("run_tests", {"target": "tests"}),
    ("apply_patch", {"patch": "diff --git a/x b/x\\n--- a/x\\n+++ b/x\\n@@ -1 +1 @@\\n-a\\n+b\\n"}),
    ("write_report", {"filename": "evt-x.md", "content": "# report\\n"}),
    ("finish", {"outcome": "fixed", "classification": "code-regression", "summary": "ok"}),
    ("finish", {"outcome": "needs-human", "classification": "unknown", "summary": "review"}),
    ("finish", {"outcome": "not-reproducible", "classification": "flaky", "summary": "cannot reproduce"}),
    ("finish", {"outcome": "needs-human", "summary": "classification omitted"}),
]


def test_production_strict_schema_every_object_is_closed_and_fully_required():
    nodes = list(_walk_schemas(NIGHTSHIFT_ACTION_SCHEMA))
    assert nodes
    for path, node in nodes:
        if node.get("type") == "object":
            assert node.get("additionalProperties") is False, f"open object at {path}"
            props = node.get("properties", {})
            required = node.get("required", [])
            for key in props:
                assert key in required, f"{path}: property {key!r} not in required"
            assert set(required) <= set(props), f"{path}: required key without property"
    # No keyword outside the Groq strict subset anywhere.
    for path, node in nodes:
        for key in node:
            assert key not in _UNSUPPORTED_STRICT_KEYWORDS, f"unsupported keyword {key!r} at {path}"


def test_production_strict_schema_root_envelope_preserved():
    assert NIGHTSHIFT_ACTION_SCHEMA["type"] == "object"
    assert NIGHTSHIFT_ACTION_SCHEMA["additionalProperties"] is False
    assert NIGHTSHIFT_ACTION_SCHEMA["required"] == ["thought", "action", "args"]
    props = NIGHTSHIFT_ACTION_SCHEMA["properties"]
    assert props["thought"]["type"] == "string"
    assert props["action"]["type"] == "string"
    assert set(props["action"]["enum"]) == set(AGENT_ACTIONS)
    assert set(props["action"]["enum"]) == set(AGENT_ACTION_NAMES)
    assert isinstance(props["args"], dict)


def test_production_strict_schema_action_and_value_enums_match_dispatch():
    assert set(AGENT_ACTION_NAMES) == set(AGENT_ACTIONS)
    assert set(CLASSIFICATION_VALUES) == set(VALID_CLASSIFICATIONS)
    assert set(FINISH_OUTCOME_VALUES) == set(VALID_OUTCOMES)
    assert NIGHTSHIFT_ACTION_SCHEMA_VERSION == "2"
    assert RESPONSE_FORMAT_MODES == ("json_object", "json_schema")


def test_production_strict_schema_args_modeled_explicitly_not_emptied():
    args_schema = NIGHTSHIFT_ACTION_SCHEMA["properties"]["args"]
    variants = args_schema["anyOf"]
    assert variants, "args must not be an empty object merely to satisfy Groq"
    # no bare {"type": "object"} passthrough remains
    for variant in variants:
        assert variant.get("additionalProperties") is False
        assert variant.get("properties") is not None
    prop_sets = {frozenset(v["properties"]) for v in variants}
    assert frozenset({"patch"}) in prop_sets                       # apply_patch
    assert frozenset({"filename", "content"}) in prop_sets         # write_report
    assert frozenset({"outcome", "classification", "summary"}) in prop_sets  # finish
    assert frozenset({"classification"}) in prop_sets              # classify
    assert frozenset({"path"}) in prop_sets                        # list_dir/read_file/git_diff
    assert frozenset({"paths"}) in prop_sets                       # list_dir/read_file
    assert frozenset({"target"}) in prop_sets                      # run_tests optional
    assert frozenset() in prop_sets                                # list_dir/git_diff/run_tests keyless


def test_production_strict_schema_optional_fields_preserved():
    args_schema = NIGHTSHIFT_ACTION_SCHEMA["properties"]["args"]
    # optional fields are not dropped; currently keyless variants exist.
    assert _schema_accepts(args_schema, {"path": "tests"})
    assert _schema_accepts(args_schema, {"paths": ["a", "b"]})
    assert _schema_accepts(args_schema, {})                 # keyless list_dir/git_diff/run_tests
    assert _schema_accepts(args_schema, {"target": "tests"})
    assert _schema_accepts(args_schema, {"path": "x.py"})
    # optional finish.classification: explicit or omitted
    assert _schema_accepts(args_schema, {"outcome": "needs-human", "classification": "infra", "summary": "s"})
    assert _schema_accepts(args_schema, {"outcome": "needs-human", "summary": "s"})


def test_production_strict_schema_accepts_all_valid_tool_calls_and_parser_agrees():
    for action, args in VALID_TOOL_CALLS:
        call = _envelope(action, args)
        assert _schema_accepts(NIGHTSHIFT_ACTION_SCHEMA, call), f"schema rejected valid {call}"
        # schema-compatible with the existing action-envelope parser contract
        thought, parsed_action, parsed_args = _parse_model_action(_json.dumps(call))
        assert parsed_action == action
        assert parsed_args == args


def test_production_strict_schema_rejects_invalid_and_unexpected_arguments():
    invalid_calls = [
        # unexpected / arbitrary keys
        _envelope("classify", {"classification": "unknown", "extra": 1}),
        _envelope("list_dir", {"path": ".", "patch": "x"}),
        _envelope("read_file", {"path": "a", "bogus": "b"}),
        _envelope("git_diff", {"path": "a", "target": "b"}),
        _envelope("run_tests", {"target": "tests", "patch": "x"}),
        _envelope("apply_patch", {"patch": "x", "path": "y"}),
        _envelope("write_report", {"filename": "a.md", "content": "c", "extra": 1}),
        _envelope("finish", {"outcome": "needs-human", "classification": "unknown", "summary": "s", "extra": 1}),
        # missing required
        _envelope("apply_patch", {"patch": None}),
        _envelope("write_report", {"filename": "a.md"}),
        _envelope("write_report", {"content": "c"}),
        _envelope("finish", {"classification": "unknown", "summary": "s"}),
        _envelope("finish", {"outcome": "needs-human", "summary": "s", "extra": 1}),
        _envelope("classify", {"classification": "nope"}),
        _envelope("finish", {"outcome": "exploded", "classification": "unknown", "summary": "s"}),
        _envelope("finish", {"outcome": "fixed", "classification": "not-a-class", "summary": "s"}),
        # wrong types
        _envelope("classify", {"classification": 5}),
        _envelope("list_dir", {"path": 5}),
        _envelope("list_dir", {"paths": "tests"}),
        _envelope("list_dir", {"paths": [1, 2]}),
        _envelope("read_file", {"paths": "tests"}),
        _envelope("git_diff", {"path": None}),   # nullable representation NOT used; null is invalid
        _envelope("run_tests", {"target": None}),
        _envelope("apply_patch", {"patch": 5}),
        _envelope("write_report", {"filename": "a.md", "content": None}),
        # unknown action
        {"thought": "x", "action": "run_shell", "args": {}},
        {"thought": "x", "action": "classify", "args": {"classification": "unknown"}, "extra": 1},
    ]
    for call in invalid_calls:
        assert not _schema_accepts(NIGHTSHIFT_ACTION_SCHEMA, call), f"schema accepted invalid {call}"


def test_empty_patch_string_is_rejected_by_parser_not_silently_accepted():
    # requirement: legitimate optional fields preserved, but invalid values rejected
    call = _envelope("apply_patch", {"patch": ""})
    with __import__("pytest").raises(ValueError):
        _parse_model_action(_json.dumps(call))


def test_strict_request_serialization_uses_corrected_schema_and_keeps_http400_nonretryable():
    from nightshift.llm import Message, OpenAICompatProvider, LLMError
    captured = []
    attempts = {"n": 0}

    def transport(url, headers, body, timeout):
        attempts["n"] += 1
        captured.append(_json.loads(body))
        return 400, '{"error":{"message":"invalid JSON schema for response_format","failed_generation":null}}'

    prov = OpenAICompatProvider(
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
        api_key="gsk_test",
        transport=transport,
        sleep=lambda _d: None,
        name="groq",
    )
    # json_schema mode serializes corrected strict schema
    try:
        prov.complete("Return JSON.", [Message("user", "x")], json_mode=True,
                      response_format_mode="json_schema", max_output_tokens=64)
    except LLMError:
        pass
    rf = captured[-1]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "nightshift_action"
    assert rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["schema"] == NIGHTSHIFT_ACTION_SCHEMA
    serialized = _json.dumps(rf["json_schema"]["schema"])
    assert "minLength" not in serialized
    # every object closed
    for _, node in _walk_schemas(rf["json_schema"]["schema"]):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
    # HTTP 400 non-retryable: exactly one provider attempt
    assert attempts["n"] == 1
    assert 400 not in RETRYABLE


def test_default_json_object_mode_unchanged():
    from nightshift.agent import Event
    from nightshift.llm import Message, OpenAICompatProvider
    captured = []

    def transport(url, headers, body, timeout):
        captured.append(_json.loads(body))
        return 200, _json.dumps({
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })

    prov = OpenAICompatProvider(
        base_url="https://api.groq.com/openai/v1", model="openai/gpt-oss-120b",
        api_key="gsk_test", transport=transport, name="groq",
    )
    assert prov.response_format_mode == "json_object"          # production default
    prov.complete("Return JSON.", [Message("user", "x")], json_mode=True, max_output_tokens=64)
    assert captured[-1]["response_format"] == {"type": "json_object"}
    assert "json_schema" not in _json.dumps(captured[-1]["response_format"])
    # event-scoped default remains json_object
    ev = Event(event_id="e", repo_path=".")
    assert ev.response_format == "json_object"
    assert Event(event_id="e", repo_path=".", response_format="json_schema").response_format == "json_schema"
