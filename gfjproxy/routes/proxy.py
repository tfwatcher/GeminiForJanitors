import json
import os
import threading
from traceback import print_exception

from flask import Blueprint, abort, request
from redis.exceptions import RedisError

from .._globals import PROCESS_TIMEOUT
from ..cooldown import get_cooldown
from ..handlers import PROVIDER_FUNCS, handle_chat_message, handle_proxy_test
from ..logging import xlog, xlogtime
from ..models import JaiRequest
from ..providers.gemini import (
    gemini_key_candidates,
    gemini_max_lock_seconds,
    gemini_no_timeout,
    gemini_wait_token,
)
from ..providers.lorebary import LOREBARY_ENDPOINTS, lorebary_generate_content
from ..response_recovery import (
    extract_control_requests_with_stop,
    remember_response,
    restore_response,
    strip_saved_recovery_markers,
)
from ..storage import storage
from ..utils import MessageKind, ResponseHelper, comma_split, is_proxy_test
from ..wait_control import (
    WAIT_LEASE_SECONDS,
    WaitControlUnavailable,
    begin_wait,
    end_wait,
    stop_wait,
)
from ..xuid_secret import xuid_secret
from ..xuiduser import XUID, RedisUserStorage, UserSettings

# Install LoreBary as a separate provider in the existing dispatch table.
# No changes to gemini.py or to the original handlers.py are required.
PROVIDER_FUNCS["lorebary"] = lorebary_generate_content

proxy = Blueprint("proxy", __name__)

# Redis request locks are renewed ONLY for explicit //notimeout requests.
# If the worker dies, the lock expires shortly after the last renewal.
_NO_TIMEOUT_LOCK_LEASE = WAIT_LEASE_SECONDS  # seconds
_NO_TIMEOUT_LOCK_RENEW = 60  # seconds
_LOCK_RENEW_LUA = """
-- Never extend a lock that belongs to somebody else. Verify that this
-- no-timeout request still owns BOTH the lock and the active cancellation
-- marker before renewing the lease for either one.
if redis.call('get', KEYS[1]) == ARGV[1]
   and redis.call('get', KEYS[2]) == ARGV[2] then
    redis.call('pexpire', KEYS[1], ARGV[3])
    redis.call('expire', KEYS[2], ARGV[4])
    return 1
end
return 0
"""


# Context diagnostics are enabled by default for troubleshooting. Set
# GFJPROXY_CONTEXT_DIAGNOSTICS=0 to disable them without changing code.
# Log only counts and UTF-8 byte lengths, never message text, headers or keys.
_CONTEXT_ROLES = ("system", "user", "assistant", "developer", "tool", "function", "other")
_CONTEXT_ROLE_CODES = {
    "system": "s", "user": "u", "assistant": "a", "developer": "d",
    "tool": "t", "function": "f", "other": "?",
}


def _context_sizes(messages: object) -> list[tuple[str, int, bool]] | None:
    """Measure message text without changing or retaining the content.

    Return (role, UTF-8 text bytes, non-text flag) for each message.
    Stringified message objects are supported by JaiRequest.parse as well.
    Non-text content is marked separately rather than pretending its size
    is comparable with ordinary text or with the serialized API payload.
    """
    if not isinstance(messages, list):
        return None
    sizes = []
    for message in messages:
        if isinstance(message, str):
            try:
                message = json.loads(message)
            except ValueError:
                sizes.append(("other", 0, True))
                continue
        if isinstance(message, dict):
            role = message.get("role")
            content = message.get("content")
        else:
            role = getattr(message, "role", None)
            content = getattr(message, "content", None)
        if not isinstance(role, str) or role not in _CONTEXT_ROLES:
            role = "other"
        non_text = not isinstance(content, str)
        size = len(content.encode("utf-8", errors="replace")) if isinstance(content, str) else 0
        sizes.append((role, size, non_text))
    return sizes


def _log_context_sizes(
    user: UserSettings,
    stage: str,
    sizes: list[tuple[str, int, bool]] | None,
    *,
    details: bool = True,
) -> None:
    if sizes is None:
        xlog(user, f"[Context diag] {stage}: messages unavailable")
        return
    counts = dict.fromkeys(_CONTEXT_ROLES, 0)
    totals = dict.fromkeys(_CONTEXT_ROLES, 0)
    for role, size, _ in sizes:
        counts[role] += 1
        totals[role] += size
    xlog(
        user,
        f"[Context diag] {stage}: messages={len(sizes)} "
        f"text_bytes={sum(totals.values())} non_text={sum(item[2] for item in sizes)}",
    )
    xlog(
        user,
        f"[Context diag] {stage} role totals (count/bytes): "
        + " ".join(f"{role}={counts[role]}/{totals[role]}B" for role in _CONTEXT_ROLES if counts[role]),
    )
    if details:
        # Chunk output to avoid very long log lines in long conversations.
        for start in range(0, len(sizes), 25):
            entries = []
            for i, (role, size, non_text) in enumerate(sizes[start:start + 25], start=start + 1):
                label = "nontext" if non_text else f"{size}B"
                entries.append(f"{i}:{_CONTEXT_ROLE_CODES[role]}:{label}")
            xlog(user, f"[Context diag] {stage} individual: " + " ".join(entries))


def _renew_no_timeout_lock(
    redis_storage: RedisUserStorage,
    xuid: XUID,
    owned_token: bytes,
    wait_token: str,
    stopped: threading.Event,
) -> None:
    """Renew only a lock still owned by this request; no unsafe TTL resets.

    The redis-py lock token is normally thread-local, so a background thread
    cannot call Lock.extend() directly. Lua checks the captured owner token
    atomically before extending, preventing extension of another user's lock.
    """
    while not stopped.wait(_NO_TIMEOUT_LOCK_RENEW):
        try:
            result = redis_storage._client.eval(
                _LOCK_RENEW_LUA, 2, xuid.lockid(),
                f":notimeout:active:{xuid!r}",
                owned_token, wait_token,
                _NO_TIMEOUT_LOCK_LEASE * 1000, WAIT_LEASE_SECONDS,
            )
            if not result:
                xlog(xuid, "//notimeout Redis lock no longer owned; renewal stopped")
                return
        except RedisError as exc:
            xlog(xuid, f"//notimeout Redis lock renewal failed: {type(exc).__name__}")
            return


# Agnaistic probes <base>/models before sending chat requests. Keep discovery
# local: it must not spend quota, rotate a key, or take an active chat's lock.
# This is a menu, not an allowlist or a statement of current availability.
_DEFAULT_CHAT_MODELS = (
    "google/gemini-helium",
    "google/gemini-4-hydrogen",
    "google/gemini-3.8-flash",
    "google/gemini-3.7-flash",
    "google/gemini-3.6-flash",
    "google/gemini-3.5-flash-lite",
)


def _bearer_keys() -> list[str]:
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    return comma_split(value) if scheme.lower() == "bearer" else []


# Also accept probes from Agnaistic presets saved with the full JanitorAI
# endpoint. New presets should use /quiet/v1 or /v1 as the provider base.
@proxy.route("/chat/completions/models", methods=["GET"], strict_slashes=False)
@proxy.route("/quiet/chat/completions/models", methods=["GET"], strict_slashes=False)
@proxy.route("/models", methods=["GET"], strict_slashes=False)
@proxy.route("/quiet/models", methods=["GET"], strict_slashes=False)
@proxy.route("/v1/models", methods=["GET"], strict_slashes=False)
@proxy.route("/quiet/v1/models", methods=["GET"], strict_slashes=False)
def list_models():
    if not _bearer_keys():
        return {"error": {"message": "Unauthorized. API key required."}}, 401

    # Optional comma-separated model IDs only. Never put API keys in this setting.
    models = comma_split(os.getenv("GFJPROXY_DISCOVERY_MODELS", "")) or _DEFAULT_CHAT_MODELS
    return {
        "object": "list",
        "data": [
            {
                "id": model,
                "object": "model",
                "created": 0,
                "owned_by": model.partition("/")[0] if "/" in model else "google",
            }
            for model in dict.fromkeys(models)
        ],
    }


def _is_direct_gemini(model: object) -> bool:
    """Match a Gemini-only preset using GFJ's normal provider parsing."""
    if not isinstance(model, str):
        return False
    models = JaiRequest.parse({"model": model}).models
    return len(models) == 1 and models.get("google", "").startswith("gemini-")


def _openai_text_messages(messages: object) -> list[dict]:
    """Translate OpenAI text parts to GFJ strings before parsing commands."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a non-empty messages array.")
    normalized = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in (
            "system", "developer", "user", "assistant"
        ):
            raise ValueError("Expected system, developer, user or assistant messages.")
        content = msg.get("content")
        if isinstance(content, list):
            if not all(
                isinstance(part, dict) and part.get("type") == "text"
                and isinstance(part.get("text"), str)
                for part in content
            ):
                raise ValueError("GFJ supports text only. Remove images, audio and other non-text parts.")
            content = "\n".join(part["text"] for part in content)
        if not isinstance(content, str):
            raise TypeError("Expected text in each message.")
        role = "system" if msg["role"] == "developer" else msg["role"]
        normalized.append({**msg, "role": role, "content": content})
    if len(normalized) == 1 and normalized[0]["role"] == "assistant":
        raise ValueError("An assistant prefill needs a preceding message.")
    return normalized


# When given a full, unversioned completion URL, Agnaistic appends /v1
# but sees "/completion" and skips the normal chat/completions suffix.
@proxy.route("/chat/completions/v1", methods=["POST"], strict_slashes=False)
@proxy.route("/quiet/chat/completions/v1", methods=["POST"], strict_slashes=False)
@proxy.route("/v1/chat/completions", methods=["POST"], strict_slashes=False)
@proxy.route("/quiet/v1/chat/completions", methods=["POST"], strict_slashes=False)
@proxy.route("/", methods=["POST"])
@proxy.route("/chat/completions", methods=["POST"])
@proxy.route("/quiet/", methods=["POST"])
@proxy.route("/quiet/chat/completions", methods=["POST"])
@proxy.route("/lorebary/<route_name>/chat/completions", methods=["POST"])
@proxy.route("/quiet/lorebary/<route_name>/chat/completions", methods=["POST"])
def handle(route_name: str | None = None):
    assert storage is not None  # Make type checkers happy

    request_json = request.get_json(silent=True)
    # Use the same input format for direct Gemini chats on all URL aliases.
    # Other providers keep their existing v1 / legacy handling.
    model = request_json.get("model") if isinstance(request_json, dict) else None
    direct_gemini = route_name is None and _is_direct_gemini(model)
    if direct_gemini or (route_name is None and "v1" in request.path.split("/")):
        if not isinstance(request_json, dict):
            return {"error": {"message": "Expected a JSON object."}}, 400
        if not isinstance(model, str) or not model.strip():
            return {"error": {"message": "Select a model in your provider preset."}}, 400
        try:
            text_messages = _openai_text_messages(request_json.get("messages"))
        except (TypeError, ValueError) as exc:
            return {"error": {"message": str(exc)}}, 400
        request_json = {**request_json, "messages": text_messages}

    if not request_json:  # This should never happen.
        abort(400, "Bad Request. Missing or invalid JSON.")
        return  # Some type checkers don't realize abort exits the function

    # Snapshot lengths before control extraction, command parsing or any
    # other message processing. Nothing in the raw prompt is retained here.
    context_diagnostics = os.getenv("GFJPROXY_CONTEXT_DIAGNOSTICS", "1").strip().lower() not in {
        "0", "false", "no", "off", "",
    }
    raw_context_sizes = None
    if context_diagnostics:
        try:
            raw_context_sizes = _context_sizes(request_json.get("messages"))
        except Exception:  # noqa: BLE001, S110
            # Diagnostic failure must never interfere with a generation.
            pass

    request_path = request.path

    # Extract special controls from the RAW latest user message before GFJ's
    # regular command parser modifies content. Older messages cannot activate
    # either command. Ordinary prompts never change the timeout behavior.
    proxy_test = is_proxy_test(request_json)
    if proxy_test:
        wants_recovery, wants_no_timeout, wants_stop_wait, cleaned_json = (
            False, False, False, request_json
        )
    else:
        wants_recovery, wants_no_timeout, wants_stop_wait, cleaned_json = (
            extract_control_requests_with_stop(request_json)
        )
    jai_req = JaiRequest.parse(cleaned_json)
    jai_req.quiet = "/quiet/" in request_path

    if route_name is not None:
        # Optional dedicated GFJ proxy URL, e.g.
        #   /quiet/lorebary/aistudio/chat/completions
        # The JanitorAI model may remain "gemini-3.8-flash" on this URL.
        if route_name not in LOREBARY_ENDPOINTS:
            return ResponseHelper().build_error("Unknown LoreBary route.", 400)
        raw_model = request_json.get("model")
        if not isinstance(raw_model, str) or not raw_model.strip():
            return ResponseHelper().build_error("Missing LoreBary model.", 400)
        selected_model = raw_model.strip()
        if selected_model.lower().startswith("lorebary/"):
            selected_model = selected_model.split("/", maxsplit=1)[1]
            if selected_model.split("/", maxsplit=1)[0].lower() != route_name:
                return ResponseHelper().build_error(
                    "The LoreBary URL and model route do not match.", 400
                )
        else:
            # Strip a redundant provider prefix for non-OpenRouter routes.
            # OpenRouter needs its vendor/model syntax preserved.
            prefix = {
                "aistudio": "google/",
                "anthropic": "anthropic/",
                "openai": "openai/",
                "deepseek": "deepseek/",
                "mistral": "mistral/",
                "chutes": "chutes/",
                "lorellm": "lorellm/",
            }.get(route_name)
            if prefix and selected_model.lower().startswith(prefix):
                selected_model = selected_model[len(prefix):]
            selected_model = f"{route_name}/{selected_model}"
        jai_req.models = {"lorebary": selected_model}

    response = ResponseHelper(use_stream=jai_req.stream, wrap_errors=proxy_test)

    # Both JanitorAI and Agnaistic pass one key or a comma-separated key list.
    api_keys = _bearer_keys()
    if not api_keys:
        return response.build_error("Unauthorized. API key required.", 401)

    xuid = XUID(api_keys[0], xuid_secret)

    # //stopwait bypasses the existing user's request lock, so a second
    # JanitorAI request can stop a FIRST request that is still awaiting Google.
    # This route doesn't call Google and changes no future timeout settings.
    if wants_stop_wait:
        try:
            stopped = stop_wait(xuid)
        except WaitControlUnavailable:
            return response.build_error(
                "Cannot cancel the pending wait: Redis is unavailable.", 503
            )
        if stopped:
            xlog(xuid, "//stopwait cancellation requested")
            return response.build_error("Processing failed: Gateway Timeout", 504)
        return response.add_proxy_message(
            "No active //notimeout request was found; nothing to stop."
        ).build()

    # Recovery uses the latest successful reply for this proxy user, regardless
    # of changes to the original conversation, model, or provider route.
    cache_request = request_json

    # Explicit recovery bypasses cooldown, key rotation, and upstream entirely.
    # Ordinary identical requests (including Regenerate) always reach Google.
    if wants_recovery:
        cached = restore_response(xuid, cleaned_json)
        if cached is None:
            xlog(xuid, "Response recovery MISS (no saved reply available)")
            return response.build_error(
                "No saved reply available for this proxy user. "
                "It may have been evicted or saved under a different first API key. "
                "Remove //recover to generate a new reply.",
                404,
            )
        xlog(xuid, "Response recovery HIT (upstream was not contacted)")
        return response.add_message(cached).build()

    # An earlier recovered message may be part of later JanitorAI history.
    # Keep its control marker out of future model prompts.
    strip_saved_recovery_markers(jai_req.messages)

    # The override is deliberately limited to the direct Google Gemini route.
    # It never changes LoreBary, provider tests, or other models.
    no_timeout_mode = (
        wants_no_timeout and not proxy_test and "google" in jai_req.models
        and "lorebary" not in jai_req.models
    )
    if wants_no_timeout and not no_timeout_mode:
        xlog(xuid, "//notimeout ignored: selected provider is not direct Google")

    if no_timeout_mode and not isinstance(storage, RedisUserStorage):
        return response.build_error(
            "//notimeout with //stopwait requires Redis storage.", 503
        )

    if not storage.lock(xuid):
        xlog(xuid, "User attempted concurrent use")
        return response.build_error(
            "Concurrent use is not allowed. Please wait a moment.", 403
        )

    # Extend this owned Redis lock to cover every possible Gemini attempt,
    # including retry delays and a cleanup margin. 429 key switches share an
    # attempt's timeout, so the number of keys does not multiply the lock.
    # Other providers retain the original PROCESS_TIMEOUT + 120s lease.
    # Finishing early still releases the lock immediately.
    if isinstance(storage, RedisUserStorage):
        try:
            lock_lease_seconds = (
                _NO_TIMEOUT_LOCK_LEASE
                if no_timeout_mode
                else gemini_max_lock_seconds()
                if not proxy_test and "google" in jai_req.models
                else PROCESS_TIMEOUT + 120
            )
            storage._locks[xuid.lockid()].extend(
                lock_lease_seconds, replace_ttl=True
            )
        except (KeyError, RedisError) as exc:
            xlog(xuid, f"Could not extend Redis request lock: {type(exc).__name__}")
            storage.unlock(xuid)
            return response.build_error(
                "Could not secure request lock. Please retry later.", 503
            )

    user = UserSettings(storage, xuid)

    # Cheap and easy rate limiting

    if (
        (seconds := user.last_seen())
        and (cooldown := get_cooldown())
        and (delay := cooldown - seconds) > 0
    ):
        xlog(user, f"User told to wait {delay} seconds")
        storage.unlock(xuid)
        return response.build_error(f"Please wait {delay} seconds.", 429)

    # Register a unique cross-worker cancellation target while holding
    # the per-user lock. Never overwrite another active waiting request.
    wait_token = None
    if no_timeout_mode:
        try:
            wait_token = begin_wait(xuid)
        except WaitControlUnavailable:
            storage.unlock(xuid)
            return response.build_error(
                "Cannot register cancellable //notimeout request in Redis.", 503
            )
        if wait_token is None:
            storage.unlock(xuid)
            return response.build_error(
                "An earlier //notimeout wait is still registered. "
                "Send //stopwait or allow its lease to expire.", 409
            )

    # Handle user's request

    rcounter = user.get_rcounter()
    api_key_index = rcounter % len(api_keys)
    user.inc_rcounter()

    # Do not require users to rewrite their comma-separated API key lists.
    # The internal prefix selects the dedicated LoreBary provider; it is not
    # forwarded to LoreBary itself, which receives the ONE selected key.
    selected_key = api_keys[api_key_index]
    if "lorebary" in jai_req.models:
        jai_req.api_key = f"lorebary/{selected_key}"
    else:
        jai_req.api_key = selected_key
    jai_req.api_key_index = api_key_index
    jai_req.api_key_count = len(api_keys)

    log_details = [
        f"User {user.last_seen_msg()}",
        f"Request #{user.get_rcounter()}",
    ]

    if len(api_keys) > 1:
        log_details.append(f"Key {api_key_index + 1}/{len(api_keys)}")

    ref_time = xlogtime(
        user,
        f"Processing {'stream ' if jai_req.stream else ''}{request_path} ({', '.join(log_details)})",
    )

    if context_diagnostics and not proxy_test:
        try:
            parsed_context_sizes = _context_sizes(jai_req.messages)
            _log_context_sizes(user, "RAW", raw_context_sizes)
            _log_context_sizes(
                user, "PARSED", parsed_context_sizes,
                details=parsed_context_sizes != raw_context_sizes,
            )
            if parsed_context_sizes is not None and parsed_context_sizes == raw_context_sizes:
                xlog(user, "[Context diag] PARSED individual sizes match RAW")
        except Exception:  # ruff: ignore[BLE001]
            # Never log exception text: a malformed request might contain secrets.
            xlog(user, "[Context diag] unavailable; continuing normally")

    # In no-timeout mode, renew the Redis lease while waiting. The renewal
    # stops when processing ends, and a dead worker cannot extend it.
    lease_stop = None
    if no_timeout_mode and isinstance(storage, RedisUserStorage):
        try:
            owned_token = storage._locks[xuid.lockid()].local.token
            if not isinstance(owned_token, bytes):
                raise TypeError("Cannot get Redis lock owner token")
            lease_stop = threading.Event()
            threading.Thread(
                target=_renew_no_timeout_lock,
                args=(storage, xuid, owned_token, wait_token, lease_stop),
                daemon=True,
                name="gfj-notimeout-redis-lock",
            ).start()
        except (KeyError, TypeError, RuntimeError) as exc:
            if lease_stop is not None:
                lease_stop.set()
            if wait_token is not None:
                end_wait(xuid, wait_token)
            storage.unlock(xuid)
            xlog(xuid, f"//notimeout cannot secure lock renewal: {type(exc).__name__}")
            return response.build_error(
                "Unable to establish the //notimeout request lock renewal.", 503
            )

    # Only the direct-Google provider gets a per-request ordered key list.
    # A ContextVar keeps concurrent users' API keys isolated from each other.
    key_token = None
    if not proxy_test and "google" in jai_req.models and "lorebary" not in jai_req.models:
        order = list(range(api_key_index, len(api_keys))) + list(range(api_key_index))
        candidates = tuple((i + 1, api_keys[i]) for i in order)
        key_token = gemini_key_candidates.set(candidates)

    no_timeout_token = gemini_no_timeout.set(True) if no_timeout_mode else None
    wait_token_context = gemini_wait_token.set(wait_token) if wait_token else None
    try:
        if not jai_req.models:
            response.add_error("Please specify a model.", 400)
        if unknown := jai_req.models.get("unknown"):
            response.add_error(
                (
                    f"Unknown model(s): {unknown}\n"
                    + "Make sure to use OpenRouter syntax `provider/model`.\n"
                    + "Examples: `google/gemini-2.5-flash`, `cerebras/llama3.1-8b`, `deepseek/deepseek-chat`, etc."
                ),
                400,
            )
        elif proxy_test:
            response = handle_proxy_test(user, jai_req, response)
        else:
            # Same as //fixturns this, without writing a shared user setting.
            # The handler checks the final turn after applying commands/prefills.
            if direct_gemini:
                jai_req.use_fixturns = True
            response = handle_chat_message(user, jai_req, response)
    except Exception as e:  # ruff: ignore[BLE001]
        response.add_error("Internal Proxy Error", 500)
        print_exception(e)
    finally:
        if key_token is not None:
            gemini_key_candidates.reset(key_token)
        if no_timeout_token is not None:
            gemini_no_timeout.reset(no_timeout_token)
        if wait_token_context is not None:
            gemini_wait_token.reset(wait_token_context)
        if lease_stop is not None:
            lease_stop.set()

    if 200 <= response.status <= 299:
        xlogtime(user, "Processing succeeded", ref_time)

        if not proxy_test and (announcement := storage.announcement):
            response.add_proxy_message(f"***\n{announcement}\n***")
    else:
        messages = response.message.split("\n")
        xlogtime(user, f"Processing failed: {messages[0]}", ref_time)
        for message in messages[1:]:
            xlog(user, f"> {message}")

    # Save only a completed, successful assistant reply, not error responses,
    # proxy-only command output, or API-key/model test responses. Caching is
    # best effort: its failure must never prevent the real response returning.
    if (
        not proxy_test
        and response.status == 200
        and any(item.kind is MessageKind.CHAT for item in response._messages)
        and remember_response(xuid, cache_request, response.message)
    ):
        xlog(user, "Response recovery: saved successful reply in Redis")

    if user.valid:
        user.save()
    else:
        xlog(user, "Invalid user not saved")

    # Clear only this request's cancellation marker; normal requests are
    # unaffected, and a stale //stopwait cannot cancel later attempts.
    if wait_token is not None:
        end_wait(xuid, wait_token)
    storage.unlock(xuid)

    return response.build()
