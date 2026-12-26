import gc
import tracemalloc

import pytest

from shin_ai.utils.context_manager import ChatHistoryStore


@pytest.mark.memory
def test_oversized_chat_messages_are_not_retained_at_full_size() -> None:
    store = ChatHistoryStore(
        None,
        max_chats=128,
        messages_per_chat=4,
        max_text_chars=1_000,
    )
    oversized = "x" * 100_000
    tracemalloc.start()
    baseline, _ = tracemalloc.get_traced_memory()

    try:
        for index in range(1_000):
            store.upsert(
                f"chat-{index}",
                [
                    {
                        "platform": "telegram",
                        "msg_id": index,
                        "text": f"{oversized}{index}",
                        "timestamp": 1000.0 + index,
                    }
                ],
            )

        gc.collect()
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        chat_count = store.chat_count()
        store.close()

    assert chat_count == 128
    assert retained - baseline < 2_000_000
    assert peak - baseline < 4_000_000
