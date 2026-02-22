"""MADA memory package — conversation history management.

Public API
----------
    from src.mada.memory import conversation_manager, ConversationManager

    # Add a turn after every graph invocation
    conversation_manager.add_turn(session_id, user_query, answer, intent)

    # Retrieve history to pass into run_query()
    history = conversation_manager.get_history(session_id)

    # Inspect or clear sessions
    info = conversation_manager.get_session_info(session_id)
    conversation_manager.clear_session(session_id)
"""

from src.mada.memory.conversation import ConversationManager, conversation_manager

__all__ = [
    "ConversationManager",
    "conversation_manager",
]
