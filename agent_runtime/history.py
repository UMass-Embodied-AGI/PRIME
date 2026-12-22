# Appended to the system prompt (prompt.py).
TRUNCATION_RULE = (
    'When a response reaches its per-turn generation-token limit, the returned '
    'visible text is retained in conversation history; thinking is omitted. A host user message identifies '
    'the truncated turn; no tool calls from that turn are executed. Continue '
    'using the retained visible text and tool results, and finish a complete next output within the '
    'new turn budget. Truncation does not end the episode.'
)


def truncation_feedback(turn, max_tokens):
    return (
        f'Host feedback: turn {turn} reached its generation budget '
        f'(configured maximum {max_tokens} tokens); the response was truncated '
        '(finish_reason=length). No tools from that turn were executed. '
        'The returned visible text remains in history; thinking is not included. '
        'Use the visible text and tool results to continue and complete your next output '
        'within the current turn budget.'
    )


OLD_IMAGE_PLACEHOLDER = "[Old RGB image omitted. This message describes a past observation.]"


def prune_image_batches(messages, count):
    """In place. One message holds every image of a turn, so a turn's images are kept or dropped together."""
    batches = [message for message in messages
               if isinstance(message.get("content"), list)
               and any(block.get("type") == "image_url" for block in message["content"])]
    for message in batches[:-count]:
        content = message["content"]
        for index, block in enumerate(content):
            if block.get("type") == "image_url":
                content[index] = {"type": "text", "text": OLD_IMAGE_PLACEHOLDER}


def drop_oldest_turn(messages):
    """Drop the oldest assistant turn with its tool results, keeping the prefix before the first assistant message
    (system prompt, first observation) and the newest turn. Returns (messages, dropped)."""
    starts = [i for i, message in enumerate(messages) if message.get("role") == "assistant"]
    if len(starts) < 2:
        return messages, 0
    return [*messages[:starts[0]], *messages[starts[1]:]], 1
