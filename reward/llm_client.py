"""Shared API request controller copied for the PreVisit reward runtime."""

import asyncio
import hashlib
import uuid
import json
import logging
import random
import re
import time
import traceback

import httpx
import ray
from openai import APITimeoutError, AsyncOpenAI, Timeout
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from .errors import LLMTimeoutError, NonRetryableLLMError, TransientLLMError
from .llm_config import get_reward_llm_config

try:
    from openai.types.chat.chat_completion_message_tool_call import (
        ChatCompletionMessageToolCall,
        Function,
    )
except Exception:
    ChatCompletionMessageToolCall = None
    Function = None

logger = logging.getLogger(__name__)

# 根据当前的设计，我们要求一次训练必须只使用一个模型进行打分
GLOBAL_ACTOR_NAME_PREFIX = "PreVisitRewardLLMFlowRegistry"
MODEL_NAME = "judge-model"
REQUEST_INTERVAL = 0.25
# 最大 in-flight 并发，不是 QPS
MAX_CONCURRENT_WORKERS = 600
# 防止上游无限堆积请求，把 Actor 内存打爆
QUEUE_MAXSIZE = 10000
# 429 后默认暂停时间；如果服务端返回 retry-after，则优先使用 retry-after
WAIT_TIME_429 = 10.0
UPSTREAM_PAUSE_SECONDS = 10.0
UPSTREAM_RETRY_SECONDS = 30.0
HTTP_CONNECT_TIMEOUT_SECONDS = 60.0
HTTP_READ_TIMEOUT_SECONDS = 210.0
HTTP_WRITE_TIMEOUT_SECONDS = 90.0
HTTP_POOL_TIMEOUT_SECONDS = 60.0
FIRST_CHUNK_TIMEOUT_SECONDS = 60.0
CHUNK_INTERVAL_TIMEOUT_SECONDS = 60.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 600.0
RETRY_ATTEMPTS = 6
RETRY_BASE_DELAY = 1.0
RETRY_MAX_DELAY = 30.0
TRANSIENT_LOG_INTERVAL_SECONDS = 30.0
NON_RETRYABLE_ERROR_PREFIX = "NON_RETRYABLE;"
UPSTREAM_UNAVAILABLE_PREFIX = "UPSTREAM_UNAVAILABLE;"
REQUEST_TIMEOUT_PREFIX = "REQUEST_TIMEOUT;"
# 每个 Python 进程内缓存一次 Actor handle，避免每个请求都 ray.get_actor
_GLOBAL_REGISTRY = None
_CONFIGURED_MODELS = set()

REQUEST_CONFIG = get_reward_llm_config()
if REQUEST_CONFIG is not None:
    # Replace configuration values only; the existing scheduler is unchanged.
    REQUEST_INTERVAL = REQUEST_CONFIG.request_interval
    MAX_CONCURRENT_WORKERS = REQUEST_CONFIG.max_in_flight
    QUEUE_MAXSIZE = REQUEST_CONFIG.queue_capacity
    WAIT_TIME_429 = REQUEST_CONFIG.rate_limit_backoff_s
    UPSTREAM_PAUSE_SECONDS = REQUEST_CONFIG.upstream_cooldown_s
    UPSTREAM_RETRY_SECONDS = REQUEST_CONFIG.upstream_retry_s
    HTTP_CONNECT_TIMEOUT_SECONDS = REQUEST_CONFIG.connect_timeout_s
    HTTP_READ_TIMEOUT_SECONDS = REQUEST_CONFIG.read_timeout_s
    HTTP_WRITE_TIMEOUT_SECONDS = REQUEST_CONFIG.write_timeout_s
    HTTP_POOL_TIMEOUT_SECONDS = REQUEST_CONFIG.pool_timeout_s
    FIRST_CHUNK_TIMEOUT_SECONDS = REQUEST_CONFIG.first_chunk_timeout_s
    CHUNK_INTERVAL_TIMEOUT_SECONDS = REQUEST_CONFIG.chunk_interval_timeout_s
    DEFAULT_REQUEST_TIMEOUT_SECONDS = REQUEST_CONFIG.request_timeout_s
    RETRY_ATTEMPTS = REQUEST_CONFIG.retry_attempts
    RETRY_BASE_DELAY = REQUEST_CONFIG.retry_base_s
    RETRY_MAX_DELAY = REQUEST_CONFIG.retry_max_s

# Use the timeout type exported by the installed SDK for its HTTP backend.
HTTP_TIMEOUT = Timeout(
    timeout=HTTP_READ_TIMEOUT_SECONDS,
    connect=HTTP_CONNECT_TIMEOUT_SECONDS,
    read=HTTP_READ_TIMEOUT_SECONDS,
    write=HTTP_WRITE_TIMEOUT_SECONDS,
    pool=HTTP_POOL_TIMEOUT_SECONDS,
)


def _create_openai_client(client_kwargs):
    return AsyncOpenAI(
        **client_kwargs,
        timeout=HTTP_TIMEOUT,
        max_retries=0,
    )


def _calculate_code_version():
    """
    Detached Ray Actor 会跨任务存活；用当前文件内容做 actor 名称后缀，
    避免新代码误连到旧代码创建的同名 Actor。
    """
    try:
        with open(__file__, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:12]
    except Exception:
        return "unknown"


REGISTRY_CODE_VERSION = _calculate_code_version()
GLOBAL_ACTOR_NAME = f"{GLOBAL_ACTOR_NAME_PREFIX}_{REGISTRY_CODE_VERSION}"
if REQUEST_CONFIG is not None:
    # Identical snapshots share an actor; distinct endpoints/policies do not.
    GLOBAL_ACTOR_NAME += f"_{REQUEST_CONFIG.fingerprint()}"


def _short_error(e, max_len=256):
    return str(e).replace("\n", ".")[:max_len]


class _TransientFailureLogFilter(logging.Filter):
    """Coalesce retryable failures per model, without changing request behavior."""

    def __init__(self):
        super().__init__()
        self.last_logged = {}
        self.counts = {}

    def filter(self, record):
        model = getattr(record, "llm_model", None)
        if model is None:
            return True
        now = time.monotonic()
        counts = self.counts.setdefault(model, {})
        kind = record.llm_error_kind
        counts[kind] = counts.get(kind, 0) + 1
        if (
            now - self.last_logged.get(model, float("-inf"))
            < TRANSIENT_LOG_INTERVAL_SECONDS
        ):
            return False
        record.msg = "API retryable failures: model=%s counts=%s last_request_id=%s (coalesced, interval=%ss)"
        record.args = (
            model,
            dict(counts),
            record.llm_request_id,
            TRANSIENT_LOG_INTERVAL_SECONDS,
        )
        self.last_logged[model] = now
        counts.clear()
        return True


def _is_timeout_exception(exc):
    return isinstance(exc, (TimeoutError, httpx.TimeoutException, APITimeoutError))


def _is_timeout_error_string(error_str):
    return bool(
        re.match(
            rf"^(?:{UPSTREAM_UNAVAILABLE_PREFIX}\s+retry_after=[0-9.]+;\s*)?{REQUEST_TIMEOUT_PREFIX}",
            str(error_str),
        )
    )


def _extract_retry_after_seconds(exc):
    """
    尽量从 OpenAI-compatible SDK 异常里取 Retry-After。
    取不到就返回 None。
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None

    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
    except Exception:
        return None

    if value is None:
        return None

    try:
        return max(float(value), 0.0)
    except Exception:
        return None


def _parse_retry_after_from_error(error_str):
    """
    _core_llm_executor 会把 retry_after 写进错误字符串；
    _run_worker 从字符串里取出来，避免改变原有 5 元组返回格式。
    """
    if not error_str:
        return None

    match = re.search(r"retry_after=([0-9.]+)", error_str)
    if not match:
        return None

    try:
        return max(float(match.group(1)), 0.0)
    except Exception:
        return None


def _is_rate_limit_exception(exc):
    """
    尽量用结构化 status_code 判断 429；
    兼容服务商异常不规范的情况，再兜底检查明确的限流字符串。
    """
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True

    error_str = f"{exc.__class__.__name__}: {exc}"
    return _looks_like_rate_limit_text(error_str)


def _looks_like_rate_limit_text(error_str):
    if not error_str:
        return False

    lower_error = error_str.lower()
    if (
        "rate limit" in lower_error
        or "ratelimit" in lower_error
        or "too many requests" in lower_error
    ):
        return True

    return (
        re.search(
            r"\b(error code|status code|http status|status|code)\D{0,20}429\b",
            lower_error,
        )
        is not None
        or re.search(
            r"\b429\b\D{0,80}\b(rate limit|ratelimit|too many requests)\b",
            lower_error,
        )
        is not None
        or re.search(
            r"\b(rate limit|ratelimit|too many requests)\b\D{0,80}\b429\b",
            lower_error,
        )
        is not None
    )


def _is_rate_limit_error_string(error_str):
    if not error_str:
        return False

    return "RATE_LIMIT_429" in error_str or _looks_like_rate_limit_text(error_str)


def _is_upstream_connection_error_string(error_str):
    if not error_str:
        return False
    compact = error_str.lower().replace("_", "")
    return any(
        marker in compact
        for marker in (
            "connecttimeout",
            "readtimeout",
            "pooltimeout",
            "connecterror",
            "remoteprotocolerror",
            "connectionreseterror",
            "apitimeouterror",
            "timeouterror",
        )
    )


def _is_non_retryable_exception(exc):
    status_code = getattr(exc, "status_code", None)
    if status_code is not None:
        if status_code in {408, 409, 425, 429} or status_code >= 500:
            return False
        # 400/401/403/404/422 等通常是请求参数、认证、权限或模型配置问题。
        if 400 <= status_code < 500:
            return True

    if isinstance(exc, (TypeError, AssertionError)):
        return True

    if isinstance(exc, json.JSONDecodeError):
        return False

    if isinstance(exc, ValueError):
        error_str = str(exc)
        retryable_value_errors = (
            "No valid JSON object found",
            "Response is empty",
        )
        return not any(text in error_str for text in retryable_value_errors)

    return False


def _is_non_retryable_error_string(error_str):
    return bool(error_str and NON_RETRYABLE_ERROR_PREFIX in error_str)


def _compute_retry_delay(failed_time, error_str):
    # The failing request backs off separately from the shared dispatch pause.
    if str(error_str).startswith(UPSTREAM_UNAVAILABLE_PREFIX):
        return UPSTREAM_RETRY_SECONDS

    retry_after = _parse_retry_after_from_error(error_str)
    if retry_after is not None:
        return max(retry_after + 0.5, 1.0)

    if _is_rate_limit_error_string(error_str):
        base_delay = WAIT_TIME_429
    else:
        base_delay = min(
            RETRY_BASE_DELAY * (2**failed_time),
            RETRY_MAX_DELAY,
        )

    jitter = random.uniform(0.0, min(base_delay * 0.2, 3.0))
    return base_delay + jitter


def _coordinate_upstream_failure(error_str, current_pause_until, now):
    """Join an active cooldown instead of extending it for every in-flight failure."""
    if current_pause_until > now:
        pause_until = current_pause_until
        started = False
    else:
        pause_until = now + UPSTREAM_PAUSE_SECONDS
        started = True
    retry_after = max(pause_until - now, 1.0)
    tagged_error = (
        f"{UPSTREAM_UNAVAILABLE_PREFIX} retry_after={retry_after:.3f}; {error_str}"
    )
    return tagged_error, pause_until, started


async def _await_ray_obj_ref(obj_ref):
    """
    兼容不同 Ray / Python 版本的 ObjectRef await 写法。
    """
    try:
        return await obj_ref
    except TypeError:
        return await asyncio.wrap_future(obj_ref.future())


@ray.remote(max_concurrency=5000)
class GlobalFlowRegistry:
    def __init__(self):
        self.configs = {}
        self.queues = {}
        self.semaphores = {}
        self.scheduler_tasks = {}

        # 使用 monotonic 时间做间隔控制，避免系统时间调整影响限流
        self.last_submit_time = {}
        self.pause_until = {}
        self.wait_time_429 = WAIT_TIME_429

        # OpenAI Async client 缓存；缓存键只保留 key 指纹，不复制明文凭据。
        self.client_cache = {}

        self.logger = logging.getLogger("GlobalFlowRegistry")
        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        self.logger.propagate = False
        if not any(
            isinstance(item, _TransientFailureLogFilter) for item in self.logger.filters
        ):
            self.logger.addFilter(_TransientFailureLogFilter())
        for name in ("httpx", "httpcore", "openai"):
            logging.getLogger(name).setLevel(logging.WARNING)

        self.logger.info("GlobalFlowRegistry Actor 初始化完成")

    def get_code_version(self):
        return REGISTRY_CODE_VERSION

    def set_policy(self, model_name, request_interval, max_concurrent_workers):
        """
        设置模型限流策略。

        注意：
        - interval 可以运行时更新；
        - 如果模型已经初始化，max_concurrent_workers 不建议运行时改，
          因为 asyncio.Semaphore 动态缩放容易引入复杂行为。
        """
        old_config = self.configs.get(model_name)

        self.configs[model_name] = {
            "interval": float(request_interval),
            "max_workers": int(max_concurrent_workers),
        }

        if model_name in self.semaphores and old_config is not None:
            old_workers = old_config.get("max_workers")
            if old_workers != int(max_concurrent_workers):
                self.logger.warning(
                    f"[GlobalRegistry] {model_name} 已初始化，"
                    f"max_workers 从 {old_workers} 改为 {max_concurrent_workers} "
                    f"不会影响已创建的 semaphore；建议启动前设置好。"
                )

        self.logger.info(
            f"[GlobalRegistry] Policy Set: {model_name} | "
            f"Interval: {request_interval}s | "
            f"Concurrency: {max_concurrent_workers}"
        )

    def _get_client(self, client_kwargs):
        """
        Actor 内复用 AsyncOpenAI client，避免每个请求都创建/关闭连接池。
        """
        base_url = client_kwargs.get("base_url")
        api_key = client_kwargs.get("api_key")
        key_fingerprint = hashlib.sha256(api_key.encode("utf-8")).digest()
        key = (base_url, key_fingerprint)

        client = self.client_cache.get(key)
        if client is None:
            client = _create_openai_client(client_kwargs)
            self.client_cache[key] = client
            self.logger.info(f"创建并缓存 AsyncOpenAI client: base_url={base_url}")

        return client

    async def close_clients(self):
        """
        可选：需要手动清理 Actor 时调用。
        K8s 每次重启新环境的话，一般不需要主动调用。
        """
        for client in list(self.client_cache.values()):
            try:
                await client.close()
            except Exception as e:
                self.logger.warning(f"关闭 AsyncOpenAI client 失败: {_short_error(e)}")

        self.client_cache.clear()
        self.logger.info("已关闭并清空全部 AsyncOpenAI client cache")

    async def _ensure_model_init(self, model_name):
        """
        确保模型对应的队列、semaphore 和后台 scheduler 已初始化。
        """
        if model_name not in self.configs:
            assert model_name in self.configs, f"模型 {model_name} 未初始化"

        if model_name not in self.queues:
            config = self.configs[model_name]

            self.queues[model_name] = asyncio.Queue(maxsize=QUEUE_MAXSIZE)
            self.semaphores[model_name] = asyncio.Semaphore(config["max_workers"])
            self.last_submit_time[model_name] = 0.0
            self.pause_until[model_name] = 0.0

            self.scheduler_tasks[model_name] = asyncio.create_task(
                self._scheduler_loop(model_name)
            )
            self.logger.info(f"[GlobalRegistry] {model_name} 初始化完成")

    async def _wait_until_allowed(self, model_name):
        """
        同时考虑：
        1. request_interval
        2. 429 pause_until

        用循环重新检查，是为了修复：
        scheduler 在 sleep interval 时，另一个 worker 刚好触发 429，
        导致醒来后没重新检查 pause_until 就继续发请求的问题。
        """
        while True:
            now = time.monotonic()

            interval = self.configs[model_name]["interval"]
            next_by_interval = self.last_submit_time.get(model_name, 0.0) + interval
            next_by_pause = self.pause_until.get(model_name, 0.0)

            next_allowed_time = max(next_by_interval, next_by_pause)
            sleep_time = next_allowed_time - now

            if sleep_time <= 0:
                return

            await asyncio.sleep(sleep_time)

    async def _scheduler_loop(self, model_name):
        q = self.queues[model_name]
        self.logger.info(f"[GlobalRegistry] Scheduler loop started for {model_name}")

        while True:
            request_params, result_future = await q.get()
            acquired = False

            try:
                await self.semaphores[model_name].acquire()
                acquired = True

                await self._wait_until_allowed(model_name)

                # 记录真实启动请求的时间
                self.last_submit_time[model_name] = time.monotonic()

                asyncio.create_task(
                    self._run_worker(model_name, request_params, result_future)
                )

                # semaphore 由 _run_worker 释放
                acquired = False

            except Exception as e:
                error_message = traceback.format_exc() + f"\n调度 LLM 请求出错: {e}"

                if not result_future.done():
                    result_future.set_result(("FAILED", error_message, "", "", None))

                self.logger.warning(
                    f"_scheduler_loop unexpected error: {_short_error(e)}"
                )

            finally:
                if acquired:
                    self.semaphores[model_name].release()

                q.task_done()

    async def _core_llm_executor(
        self,
        client_kwargs,
        messages,
        model_name,
        thinking_flag,
        tools,
        temperature,
        is_json,
        request_timeout=None,
    ):
        """
        真正执行 LLM 调用。
        这里不再每次创建/关闭 AsyncOpenAI，而是复用 Actor 内 client cache。

        改动：
        - 使用 stream=True，避免长时间无响应导致网关超时(API可能在超过90秒的回复中超时)
        - timeout 从请求出队并开始调用 SDK 时计时，不包含 Actor 排队。
        """
        request_id = uuid.uuid4().hex
        stream = None
        client = self._get_client(client_kwargs)

        def _get_extra(obj, key, default=None):
            """
            兼容 OpenAI SDK pydantic object / dict / model_extra。
            """
            if obj is None:
                return default

            if isinstance(obj, dict):
                return obj.get(key, default)

            val = getattr(obj, key, default)
            if val is not default:
                return val

            model_extra = getattr(obj, "model_extra", None)
            if isinstance(model_extra, dict):
                return model_extra.get(key, default)

            return default

        def _build_tool_calls_from_stream(tool_call_parts):
            """
            将 streaming delta 里的 tool_calls 增量拼回接近
            completion.choices[0].message.tool_calls 的结构。

            优先构造 OpenAI SDK 的 ChatCompletionMessageToolCall 对象；
            如果当前环境 import 不到，则降级为 dict。
            """
            if not tool_call_parts:
                return None

            sorted_parts = [tool_call_parts[i] for i in sorted(tool_call_parts.keys())]

            if ChatCompletionMessageToolCall is None or Function is None:
                tool_calls = []
                for idx, part in enumerate(sorted_parts):
                    function = part.get("function") or {}
                    tool_calls.append(
                        {
                            "id": part.get("id") or f"call_{idx}",
                            "type": part.get("type") or "function",
                            "function": {
                                "name": function.get("name") or "",
                                "arguments": function.get("arguments") or "",
                            },
                        }
                    )
                return tool_calls

            try:
                tool_calls = []
                for idx, part in enumerate(sorted_parts):
                    function = part.get("function") or {}

                    tool_calls.append(
                        ChatCompletionMessageToolCall(
                            id=part.get("id") or f"call_{idx}",
                            type=part.get("type") or "function",
                            function=Function(
                                name=function.get("name") or "",
                                arguments=function.get("arguments") or "",
                            ),
                        )
                    )

                return tool_calls

            except Exception:
                # 兜底：保持 OpenAI-compatible 的 dict 结构
                tool_calls = []
                for idx, part in enumerate(sorted_parts):
                    function = part.get("function") or {}

                    tool_calls.append(
                        {
                            "id": part.get("id") or f"call_{idx}",
                            "type": part.get("type") or "function",
                            "function": {
                                "name": function.get("name") or "",
                                "arguments": function.get("arguments") or "",
                            },
                        }
                    )
                self.logger.warning(
                    "Failed to import ChatCompletionMessageToolCall, "
                    "falling back to dict structure"
                )
                return tool_calls

        try:
            chat_kwargs = {
                "model": model_name,
                "messages": messages,
                "stream": True,
                "temperature": temperature,
            }

            if tools is not None:
                chat_kwargs["tools"] = tools

            chat_kwargs["extra_body"] = {
                "chat_template_kwargs": {
                    "thinking": bool(thinking_flag),
                    "enable_thinking": bool(thinking_flag),
                }
            }

            total_timeout = float(
                DEFAULT_REQUEST_TIMEOUT_SECONDS
                if request_timeout is None
                else request_timeout
            )
            if not 0 < total_timeout < float("inf"):
                raise ValueError("request_timeout must be a finite positive number")

            async def _open_stream():
                nonlocal stream
                stream = await client.chat.completions.create(**chat_kwargs)
                chunk_iter = stream.__aiter__()
                first_chunk = await chunk_iter.__anext__()
                return chunk_iter, first_chunk

            stream_started_at = time.monotonic()
            stream_deadline = stream_started_at + total_timeout
            first_timeout = min(FIRST_CHUNK_TIMEOUT_SECONDS, total_timeout)
            chunk_iter, first_chunk = await asyncio.wait_for(
                _open_stream(),
                timeout=first_timeout,
            )
            last_chunk_received_at = time.monotonic()
            pending_chunk = first_chunk

            content_chunks = []
            reasoning_chunks = []

            # index -> partial tool call
            tool_call_parts = {}

            while True:
                if pending_chunk is not None:
                    chunk = pending_chunk
                    pending_chunk = None
                else:
                    now = time.monotonic()
                    remaining_total = stream_deadline - now
                    remaining_chunk = (
                        last_chunk_received_at + CHUNK_INTERVAL_TIMEOUT_SECONDS - now
                    )
                    next_timeout = min(remaining_total, remaining_chunk)
                    if next_timeout <= 0:
                        raise TimeoutError(
                            f"API stream timeout; request_id={request_id}; "
                            f"elapsed={now - stream_started_at:.1f}s"
                        )
                    try:
                        chunk = await asyncio.wait_for(
                            chunk_iter.__anext__(),
                            timeout=next_timeout,
                        )
                    except StopAsyncIteration:
                        break
                    last_chunk_received_at = time.monotonic()
                if not getattr(chunk, "choices", None):
                    continue

                choice = chunk.choices[0]
                delta = getattr(choice, "delta", None)

                if delta is None:
                    continue

                # 1. 普通文本内容
                delta_content = _get_extra(delta, "content")
                if delta_content:
                    content_chunks.append(delta_content)

                # 2. reasoning_content / thinking 内容
                # 不同 OpenAI-compatible 服务商可能字段名不完全一致
                delta_reasoning = (
                    _get_extra(delta, "reasoning_content")
                    or _get_extra(delta, "reasoning")
                    or _get_extra(delta, "thinking")
                )

                if delta_reasoning:
                    reasoning_chunks.append(delta_reasoning)

                # 3. streaming tool_calls 增量拼接
                delta_tool_calls = _get_extra(delta, "tool_calls")
                if delta_tool_calls:
                    for tc in delta_tool_calls:
                        tc_index = _get_extra(tc, "index", 0)

                        if tc_index not in tool_call_parts:
                            tool_call_parts[tc_index] = {
                                "id": "",
                                "type": "function",
                                "function": {
                                    "name": "",
                                    "arguments": "",
                                },
                            }

                        part = tool_call_parts[tc_index]

                        tc_id = _get_extra(tc, "id")
                        if tc_id:
                            part["id"] = tc_id

                        tc_type = _get_extra(tc, "type")
                        if tc_type:
                            part["type"] = tc_type

                        tc_function = _get_extra(tc, "function")
                        if tc_function:
                            fn_name = _get_extra(tc_function, "name")
                            if fn_name:
                                # name 一般只来一次，但按增量拼接更稳
                                part["function"]["name"] += fn_name

                            fn_args = _get_extra(tc_function, "arguments")
                            if fn_args:
                                # arguments 通常是分片增量，必须 append
                                part["function"]["arguments"] += fn_args

            original_response = "".join(content_chunks)
            tool_calls = _build_tool_calls_from_stream(tool_call_parts)

            thinking = "".join(reasoning_chunks)
            response = original_response

            # 处理 <think>...</think>
            # 有些服务商不会走 reasoning_content，而是直接塞在 content 里
            if (
                original_response
                and "<think>" in original_response
                and "</think>" in original_response
            ):
                start_idx = original_response.find("<think>")
                end_idx = original_response.find("</think>") + len("</think>")
                thinking = original_response[start_idx:end_idx]
                response = original_response[end_idx:].strip()

            # Explicit raw-text callers own validation; preserve legacy defaults.
            if (
                (response is None or len(response) == 0)
                and tool_calls is None
                and is_json is not False
            ):
                raise Exception("Response is empty")

            if is_json:
                if not isinstance(response, str):
                    raise ValueError("Response is not string, cannot parse JSON")

                start_idx = response.find("{")
                end_idx = response.rfind("}") + 1

                if start_idx < 0 or end_idx <= start_idx:
                    raise ValueError(
                        f"No valid JSON object found in response: {response[:256]}"
                    )

                response = json.loads(response[start_idx:end_idx])

            return "SUCCESS", "SUCCESS", response, thinking, tool_calls

        except Exception as e:
            # 不 raise，避免 Ray dump 写满磁盘
            if _is_rate_limit_exception(e):
                retry_after = _extract_retry_after_seconds(e)
                retry_after_text = (
                    f" retry_after={retry_after};" if retry_after is not None else ""
                )

                error_message = (
                    f"RATE_LIMIT_429;{retry_after_text} request_id={request_id}; "
                    + traceback.format_exc()
                    + f"\n调用LLM出错: {_short_error(e, 2048)}"
                )

                self.logger.warning(
                    "API rate limit",
                    extra={
                        "llm_model": model_name,
                        "llm_error_kind": "429",
                        "llm_request_id": request_id,
                    },
                )
                return "FAILED", error_message, "", "", None

            if _is_non_retryable_exception(e):
                error_message = (
                    f"{NON_RETRYABLE_ERROR_PREFIX} request_id={request_id}; "
                    + traceback.format_exc()
                    + f"\n调用LLM出现不可重试错误: {_short_error(e, 2048)}"
                )

                self.logger.warning(f"调用LLM出现不可重试错误: {_short_error(e)}")
                return "FAILED", error_message, "", "", None

            error_prefix = REQUEST_TIMEOUT_PREFIX if _is_timeout_exception(e) else ""
            error_message = (
                f"{error_prefix} request_id={request_id}; "
                + traceback.format_exc()
                + f"\n调用LLM出错: {_short_error(e, 2048)}"
            )

            self.logger.warning(
                "API request failed",
                extra={
                    "llm_model": model_name,
                    "llm_error_kind": str(
                        getattr(e, "status_code", None) or type(e).__name__
                    ),
                    "llm_request_id": request_id,
                },
            )
            return "FAILED", error_message, "", "", None

        finally:
            if stream is not None:
                try:
                    await stream.close()
                except Exception as close_error:
                    self.logger.warning(
                        f"request_id={request_id}; 关闭流失败: {_short_error(close_error)}"
                    )

    async def _run_worker(self, model_name, request_params, result_future):
        """
        执行异步 LLM 调用，写入 result_future，并释放 semaphore。
        """
        try:
            result = await self._core_llm_executor(*request_params)

            if result[0] != "SUCCESS":
                error_str = result[1]

                if _is_rate_limit_error_string(error_str):
                    retry_after = _parse_retry_after_from_error(error_str)
                    wait_seconds = (
                        retry_after if retry_after is not None else self.wait_time_429
                    )

                    # 额外加一点 buffer，避免刚恢复就再次打满
                    wait_seconds = max(float(wait_seconds) + 0.5, 1.0)

                    new_pause_until = time.monotonic() + wait_seconds
                    old_pause_until = self.pause_until.get(model_name, 0.0)
                    self.pause_until[model_name] = max(
                        old_pause_until,
                        new_pause_until,
                    )

                    self.logger.debug(f"{model_name} 触发429，暂停 {wait_seconds:.2f}s")
                elif _is_upstream_connection_error_string(error_str):
                    now = time.monotonic()
                    tagged_error, pause_until, started = _coordinate_upstream_failure(
                        error_str,
                        self.pause_until.get(model_name, 0.0),
                        now,
                    )
                    self.pause_until[model_name] = pause_until
                    result = (
                        result[0],
                        tagged_error,
                        *result[2:],
                    )
                    if started:
                        self.logger.debug(
                            f"{model_name} 连接上游失败，暂停 {pause_until - now:.2f}s"
                        )

            # 先更新全局暂停状态，再唤醒调用方，避免 retry 抢在 pause_until 前入队。
            if not result_future.done():
                result_future.set_result(result)

        except Exception as e:
            error_message = (
                traceback.format_exc()
                + f"\n_run_worker unexpected error: {_short_error(e, 2048)}"
            )

            if not result_future.done():
                result_future.set_result(("FAILED", error_message, "", "", None))

            self.logger.warning(f"_run_worker unexpected error: {_short_error(e)}")

        finally:
            self.semaphores[model_name].release()

    async def submit_task(
        self,
        client_kwargs,
        message,
        model_name,
        thinking_flag,
        tools,
        temperature,
        is_json,
        request_timeout=None,
    ):
        """
        外部调用入口。
        """
        await self._ensure_model_init(model_name)

        loop = asyncio.get_running_loop()
        result_future = loop.create_future()

        params = (
            client_kwargs,
            message,
            model_name,
            thinking_flag,
            tools,
            temperature,
            is_json,
            request_timeout,
        )

        await self.queues[model_name].put((params, result_future))

        return await result_future


def get_registry(
    request_interval=REQUEST_INTERVAL,
    max_concurrent_workers=MAX_CONCURRENT_WORKERS,
    model_name=MODEL_NAME,
):
    """
    获取全局 Registry Actor。

    actor 名称包含当前文件内容的短 hash，避免同一个 Ray 集群里
    新代码误连到旧代码创建的 detached Actor。
    """
    actor_name = GLOBAL_ACTOR_NAME

    try:
        registry = ray.get_actor(actor_name)

    except ValueError:
        try:
            current_node_id = ray.get_runtime_context().get_node_id()
            print(
                f"Create New GlobalFlowRegistry Instance, "
                f"actor_name: {actor_name}, current node_id: {current_node_id}"
            )

            registry = GlobalFlowRegistry.options(
                name=actor_name,
                lifetime="detached",
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=current_node_id,
                    soft=False,
                ),
            ).remote()

        except ValueError:
            # 并发创建时，可能另一个 worker 已经创建成功
            registry = ray.get_actor(actor_name)

    # 无论是新建还是拿到已有 Actor，都设置一次策略；
    # 在fresh Ray 环境里基本只会初始化一次，多次设置也没副作用。
    ray.get(
        registry.set_policy.remote(
            model_name,
            request_interval,
            max_concurrent_workers,
        )
    )
    _CONFIGURED_MODELS.add(model_name)

    return registry


def get_registry_cached(model_name=MODEL_NAME):
    """
    每个 Python 进程内缓存一次 Actor handle，避免每次调用 LLM 都 ray.get_actor。
    """
    global _GLOBAL_REGISTRY

    if _GLOBAL_REGISTRY is None:
        _GLOBAL_REGISTRY = get_registry(model_name=model_name)
    elif model_name not in _CONFIGURED_MODELS:
        ray.get(
            _GLOBAL_REGISTRY.set_policy.remote(
                model_name,
                REQUEST_INTERVAL,
                MAX_CONCURRENT_WORKERS,
            )
        )
        _CONFIGURED_MODELS.add(model_name)

    return _GLOBAL_REGISTRY


async def invoke_llm_async(
    base_url,
    api_key,
    message,
    model_name,
    thinking_flag,
    tools,
    temperature,
    is_json,
    request_timeout=None,
):
    """
    异步调用；配合 asyncio 使用。
    """
    registry = get_registry_cached(model_name)

    client_kwargs = {
        "api_key": api_key,
        "base_url": base_url,
    }

    obj_ref = registry.submit_task.remote(
        client_kwargs,
        message,
        model_name,
        thinking_flag,
        tools,
        temperature,
        is_json,
        request_timeout,
    )

    return await _await_ray_obj_ref(obj_ref)


async def retry_n_times_async(
    func,
    argument_list,
    n_times=RETRY_ATTEMPTS,
    timeout=None,
):
    """
    异步重试包装器。timeout 仅限制请求出队后的单次 SDK 调用。
    """
    last_result = None

    for failed_time in range(n_times):
        try:
            result = await func(*argument_list, request_timeout=timeout)
        except asyncio.TimeoutError:
            model_name = argument_list[3] if len(argument_list) > 3 else "UNKNOWN_MODEL"
            result = (
                "FAILED",
                (
                    f"{REQUEST_TIMEOUT_PREFIX} {func.__name__} 未在 timeout={timeout}s 内完成; "
                    f"model={model_name}"
                ),
                "",
                "",
                None,
            )

        last_result = result

        if result[0] == "SUCCESS":
            return result

        if result[0] != "FAILED":
            raise RuntimeError(
                f"{func.__name__} 返回未知状态: {result[0]}, "
                f"result={str(result)[:1024]}"
            )

        if _is_non_retryable_error_string(result[1]):
            model_name = argument_list[3] if len(argument_list) > 3 else "UNKNOWN_MODEL"
            raise NonRetryableLLMError(
                f"不可重试错误，停止重试。"
                f"func={func.__name__}, model={model_name}, "
                f"last_error={str(result[1])[:1024]}"
            )

        if failed_time + 1 < n_times:
            delay = _compute_retry_delay(failed_time, result[1])
            error_summary = str(result[1]).strip().splitlines()[-1]
            logger.debug(
                f"FAILED TIME: {failed_time + 1}, "
                f"error: {_short_error(error_summary, 512)}; "
                f"{delay:.2f}s 后重试"
            )
            await asyncio.sleep(delay)

    # 这里不要打印 argument_list，因为里面包含 api_key 和完整 messages
    model_name = argument_list[3] if len(argument_list) > 3 else "UNKNOWN_MODEL"
    last_error = ""
    if last_result is not None and len(last_result) > 1:
        last_error = str(last_result[1])[:1024]

    error_type = (
        LLMTimeoutError if _is_timeout_error_string(last_error) else TransientLLMError
    )
    error_kwargs = {"attempts": n_times} if error_type is LLMTimeoutError else {}
    raise error_type(
        f"重复{n_times}次报错，抛出异常。"
        f"func={func.__name__}, model={model_name}, last_error={last_error}",
        **error_kwargs,
    )


async def call_llm_with_retry_async(
    base_url,
    api_key,
    messages,
    llm_name,
    thinking_flag,
    tools=None,
    temperature=1,
    timeout=600,
    is_json=None,
):
    resp = await retry_n_times_async(
        invoke_llm_async,
        [
            base_url,
            api_key,
            messages,
            llm_name,
            thinking_flag,
            tools,
            temperature,
            is_json,
        ],
        timeout=timeout,
    )

    _, __, response, thinking, tool_calls = resp
    return response, thinking, tool_calls
