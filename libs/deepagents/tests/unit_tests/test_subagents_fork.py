import pytest
from langchain_core.messages import AIMessage, HumanMessage
from typing import Any
from deepagents.graph import create_deep_agent
from deepagents.middleware.subagents import SubAgent, SubAgentMiddleware
from tests.unit_tests.chat_model import GenericFakeChatModel as FakeChatModelWithHistory

def test_task_fork_inherits_parent_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepagents.middleware import subagents as subagents_module
    original_build = subagents_module._build_task_tool
    def new_build(*args: Any, **kwargs: Any) -> Any:
        kwargs["allow_fork"] = True
        return original_build(*args, **kwargs)
    monkeypatch.setattr(subagents_module, "_build_task_tool", new_build)

    captured_messages = []
    class _CaptureModel(FakeChatModelWithHistory):
        def invoke(self, input: Any, config: Any | None = None, **kwargs: Any) -> Any:
            captured_messages.extend(input)
            return AIMessage(content="subagent done")

    subagent_model = _CaptureModel(messages=iter([AIMessage(content="subagent done")]))
    root_model = FakeChatModelWithHistory(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "Do the thing",
                            "subagent_type": "test-worker",
                            "fork": True,
                        },
                        "id": "call_123",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Parent done"),
        ])
    )
    
    agent = create_deep_agent(
        model=root_model,
        subagents=[SubAgent(name="test-worker", description="worker", model=subagent_model, system_prompt="worker sys")]
    )
    
    agent.invoke({
        "messages": [
            HumanMessage(content="Hello"),
            AIMessage(content="Hi"),
            HumanMessage(content="Task")
        ]
    })
    
    assert len(captured_messages) > 0
    assert captured_messages[-1].content == "Do the thing"
    assert captured_messages[1].content == "Hello"

def test_task_fork_false_is_isolated_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepagents.middleware import subagents as subagents_module
    original_build = subagents_module._build_task_tool
    def new_build(*args: Any, **kwargs: Any) -> Any:
        kwargs["allow_fork"] = True
        return original_build(*args, **kwargs)
    monkeypatch.setattr(subagents_module, "_build_task_tool", new_build)

    captured_messages = []
    class _CaptureModel(FakeChatModelWithHistory):
        def invoke(self, input: Any, config: Any | None = None, **kwargs: Any) -> Any:
            captured_messages.extend(input)
            return AIMessage(content="subagent done")

    subagent_model = _CaptureModel(messages=iter([AIMessage(content="subagent done")]))
    root_model = FakeChatModelWithHistory(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "Do the thing",
                            "subagent_type": "test-worker",
                            "fork": False,
                        },
                        "id": "call_123",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Parent done"),
        ])
    )
    
    agent = create_deep_agent(
        model=root_model,
        subagents=[SubAgent(name="test-worker", description="worker", model=subagent_model, system_prompt="worker sys")]
    )
    
    agent.invoke({
        "messages": [
            HumanMessage(content="Hello"),
        ]
    })
    
    assert len(captured_messages) == 2
    assert captured_messages[-1].content == "Do the thing"

def test_task_fork_rejected_when_not_allowed() -> None:
    captured_messages = []
    class _CaptureModel(FakeChatModelWithHistory):
        def invoke(self, input: Any, config: Any | None = None, **kwargs: Any) -> Any:
            captured_messages.extend(input)
            return AIMessage(content="subagent done")

    subagent_model = _CaptureModel(messages=iter([AIMessage(content="subagent done")]))
    root_model = FakeChatModelWithHistory(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "Do the thing",
                            "subagent_type": "test-worker",
                            "fork": True,
                        },
                        "id": "call_123",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Parent done"),
        ])
    )
    
    agent = create_deep_agent(
        model=root_model,
        subagents=[SubAgent(name="test-worker", description="worker", model=subagent_model, system_prompt="worker sys")]
    )
    
    result = agent.invoke({
        "messages": [
            HumanMessage(content="Hello"),
        ]
    })
    
    assert len(captured_messages) == 0
    assert "The `fork` option is not allowed" in root_model.call_history[1]["messages"][-1].content
