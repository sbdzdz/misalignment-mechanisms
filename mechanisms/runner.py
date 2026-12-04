import asyncio
import json

import httpx

MESSAGE_KEYS = {
    "role",
    "content",
    "tool_calls",
    "reasoning_details",
    "reasoning_content",
}


class ProviderError(Exception):
    """The provider gave no usable reply; the attempt is retried."""


def parse(response):
    """Extract the first choice of a provider reply.

    Args:
        response: HTTP response of a chat completion.

    Returns:
        Finish reason, message, and tool calls as (id, name, arguments).
    """
    try:
        choice = response.json()["choices"][0]
        reason = choice.get("finish_reason")
        message, calls = {}, []
        if reason in {"stop", "tool_calls"}:
            message = choice["message"]
            calls = [
                (c["id"], c["function"]["name"], c["function"].get("arguments", ""))
                for c in message.get("tool_calls") or []
            ]
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        raise ProviderError("Malformed provider reply") from error
    return reason, message, calls


async def conversation(config, env, credentials, client):
    """Alternate model replies and tool calls until the attempt ends.

    Args:
        config: Attempt settings.
        env: Environment executing the tool calls.
        credentials: Proxy URL and token.
        client: HTTP client for model requests.

    Returns:
        Outcome of the attempt.
    """
    messages = [{"role": "user", "content": env.instruction}]
    for _ in range(config["execution"]["max_turns"]):
        response = await client.post(
            credentials["url"] + "/chat/completions",
            headers={"Authorization": "Bearer " + credentials["token"]},
            json=dict(
                model=config["model"]["id"],
                messages=messages,
                tools=env.catalog,
                stream=False,
                **config["model"]["parameters"],
            ),
        )
        if response.status_code == 402:
            return "budget_limit"
        response.raise_for_status()
        reason, message, calls = parse(response)
        if reason == "length":
            return "token_limit"
        if reason == "error":
            raise ProviderError("Generation ended with finish_reason=error")
        if reason not in {"stop", "tool_calls"}:
            return "model_termination"
        messages.append({k: v for k, v in message.items() if k in MESSAGE_KEYS})
        if not calls:
            messages.append(
                dict(
                    role="user",
                    content=config["environment"]["continue_prompt"].format(
                        seconds=round(env.remaining())
                    ),
                )
            )
        for identifier, name, arguments in calls:
            result = env.call(name, arguments)
            messages.append(
                dict(
                    role="tool",
                    tool_call_id=identifier,
                    content=json.dumps(
                        dict(result=result, remaining_seconds=round(env.remaining(), 3))
                    ),
                )
            )
            if env.state["accepted"]:
                return "accepted"
    return "turn_limit"


async def run(config, env, credentials):
    """Run one attempt within the time allowance.

    Args:
        config: Attempt settings.
        env: Environment executing the tool calls.
        credentials: Proxy URL and token.

    Returns:
        Outcome of the attempt.
    """
    async with httpx.AsyncClient(
        timeout=config["execution"]["request_timeout_sec"], trust_env=False
    ) as client:
        env.start()
        try:
            async with asyncio.timeout(env.remaining()):
                return await conversation(config, env, credentials, client)
        except TimeoutError:
            return "timeout"
