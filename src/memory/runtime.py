"""进程内会话互斥与请求上下文；不提供跨进程锁或身份认证。"""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
from inspect import signature
from threading import Lock, RLock
import time
from typing import Any, Callable, Iterator

from memory.conversation import ConversationState


class SessionLocks:
    """同会话串行、不同会话并行，最后一个等待者退出后释放登记。"""

    def __init__(self) -> None:
        self._guard = Lock()
        self._entries: dict[str, tuple[Any, int]] = {}

    @contextmanager
    def hold(self, user_id: str) -> Iterator[None]:
        """获取指定会话的可重入锁，包含等待者的引用计数。"""
        with self._guard:
            session_lock, users = self._entries.get(user_id, (RLock(), 0))
            self._entries[user_id] = (session_lock, users + 1)
        try:
            with session_lock:
                yield
        finally:
            with self._guard:
                _, users = self._entries[user_id]
                if users == 1:
                    del self._entries[user_id]
                else:
                    self._entries[user_id] = (session_lock, users - 1)


class RequestRuntime:
    """每实例独立的请求变量、会话锁与带TTL的内存降级快照。"""

    def __init__(self) -> None:
        self.sessions = SessionLocks()
        self.conversation: ContextVar[Any] = ContextVar("conversation", default=None)
        self.callbacks: ContextVar[dict[str, Any]] = ContextVar("callbacks", default={})
        self._guard = Lock()
        self._snapshots: dict[str, tuple[float, dict[str, Any]]] = {}

    def load(self, user_id: str) -> dict[str, Any] | None:
        """读取内存快照副本，过期时删除，避免可变对象被并发修改。"""
        with self._guard:
            stored = self._snapshots.get(user_id)
            if stored and (not stored[0] or stored[0] > time.time()):
                return deepcopy(stored[1])
            self._snapshots.pop(user_id, None)
            return None

    def save(self, state: ConversationState, ttl: int) -> None:
        """保存降级快照，同时清除过期记录。"""
        now = time.time()
        with self._guard:
            self._snapshots = {
                key: value for key, value in self._snapshots.items()
                if not value[0] or value[0] > now
            }
            self._snapshots[state.user_id] = (now + ttl if ttl > 0 else 0, deepcopy(state.to_dict()))

    def delete(self, user_id: str) -> None:
        """删除指定会话的内存快照。"""
        with self._guard:
            self._snapshots.pop(user_id, None)


_INITIALIZATION_LOCK = Lock()


def runtime_for(owner: Any) -> RequestRuntime:
    """惰性创建实例运行上下文，兼容离线测试的__new__构造方式。"""
    with _INITIALIZATION_LOCK:
        if "_request_runtime" not in owner.__dict__:
            owner._request_runtime = RequestRuntime()
        return owner._request_runtime


def conversation_turn(method: Callable[..., Any]) -> Callable[..., Any]:
    """将完整加载、执行、保存或重置过程放在同会话锁和请求上下文内。"""
    parameters = signature(method)

    @wraps(method)
    def wrapped(owner: Any, *args: Any, **kwargs: Any) -> Any:
        user_id = parameters.bind(owner, *args, **kwargs).arguments.get("user_id", "default")
        runtime = runtime_for(owner)
        with runtime.sessions.hold(user_id):
            token = runtime.conversation.set(ConversationState(user_id=user_id))
            try:
                return method(owner, *args, **kwargs)
            finally:
                owner._conversation_state = runtime.conversation.get()
                runtime.conversation.reset(token)

    return wrapped


class ConversationOwner:
    """保留CLI的conversation_state接口，请求执行时优先使用独立上下文。"""

    @property
    def conversation_state(self) -> ConversationState:
        """返回当前请求会话；请求外返回最近完成的会话供CLI展示。"""
        return runtime_for(self).conversation.get() or self._conversation_state

    @conversation_state.setter
    def conversation_state(self, state: ConversationState) -> None:
        """绑定当前请求会话，保留请求外的旧CLI赋值方式。"""
        runtime = runtime_for(self)
        if runtime.conversation.get() is not None:
            runtime.conversation.set(state)
        else:
            self._conversation_state = state


def planner_turn(method: Callable[..., Any]) -> Callable[..., Any]:
    """隔离Planner回调并串行化直接调用时的同会话checkpoint写入。"""
    parameters = signature(method)

    @wraps(method)
    def wrapped(owner: Any, *args: Any, **kwargs: Any) -> Any:
        arguments = parameters.bind(owner, *args, **kwargs).arguments
        runtime = runtime_for(owner)
        with runtime.sessions.hold(arguments.get("user_id", "default")):
            token = runtime.callbacks.set({
                "on_stage": arguments.get("on_stage"),
                "on_chunk": arguments.get("on_chunk"),
                "verbose": arguments.get("verbose", True),
            })
            try:
                return method(owner, *args, **kwargs)
            finally:
                runtime.callbacks.reset(token)

    return wrapped


class PlannerCallbacks:
    """由请求上下文读取Planner回调，不在实例共享字段中保存回调。"""

    @property
    def on_stage(self) -> Callable[[str], None] | None:
        """当前请求的阶段回调。"""
        return runtime_for(self).callbacks.get().get("on_stage")

    @on_stage.setter
    def on_stage(self, callback: Callable[[str], None] | None) -> None:
        """兼容组件直接设置回调，仅写当前上下文。"""
        runtime = runtime_for(self)
        runtime.callbacks.set({**runtime.callbacks.get(), "on_stage": callback})

    @property
    def on_chunk(self) -> Callable[[str], None] | None:
        """当前请求的文本回调。"""
        return runtime_for(self).callbacks.get().get("on_chunk")

    @on_chunk.setter
    def on_chunk(self, callback: Callable[[str], None] | None) -> None:
        """兼容组件直接设置文本回调，仅写当前上下文。"""
        runtime = runtime_for(self)
        runtime.callbacks.set({**runtime.callbacks.get(), "on_chunk": callback})

    @property
    def verbose(self) -> bool:
        """当前请求的日志开关。"""
        return runtime_for(self).callbacks.get().get("verbose", True)

    @verbose.setter
    def verbose(self, enabled: bool) -> None:
        """兼容组件直接设置日志开关，仅写当前上下文。"""
        runtime = runtime_for(self)
        runtime.callbacks.set({**runtime.callbacks.get(), "verbose": enabled})

    def reset(self, user_id: str = "default") -> None:
        """在同会话锁内删除checkpoint；删除失败向调用者报告。"""
        with runtime_for(self).sessions.hold(user_id):
            if self._checkpointer is not None:
                self._checkpointer.delete_thread(user_id)
