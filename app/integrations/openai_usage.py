"""Chat Completions usage and standard-tier USD estimates."""

# USD per million uncached input, cached input and output tokens.
# https://developers.openai.com/api/docs/models/gpt-4o-mini
# https://developers.openai.com/api/docs/models/gpt-4o
_RATES = {
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4o": (2.50, 1.25, 10.00),
}
_SNAPSHOTS = {
    "gpt-4o-mini-2024-07-18": "gpt-4o-mini",
    "gpt-4o-2024-08-06": "gpt-4o",
    "gpt-4o-2024-11-20": "gpt-4o",
}


def _tokens(data, key):
    value = data.get(key) if isinstance(data, dict) else None
    return value if type(value) is int and value >= 0 else None


def response_metrics(response, requested_model: str) -> dict:
    """Extract only usage metadata. Missing usage must not look like a free call."""
    metrics = {
        "input_tokens": None, "output_tokens": None, "total_tokens": None,
        "cached_tokens": None, "estimated_cost_usd": None, "status": "failed",
    }
    if response is None:
        return metrics
    try:
        data = response.json()
    except (ValueError, TypeError):
        return metrics
    if not isinstance(data, dict):
        return metrics
    if 200 <= response.status_code < 300 and data.get("choices") and not data.get("error"):
        metrics["status"] = "success"
    model = data.get("model")
    if isinstance(model, str) and model:
        metrics["response_model"] = model
    else:
        model = requested_model
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return metrics
    inputs = _tokens(usage, "prompt_tokens")
    outputs = _tokens(usage, "completion_tokens")
    cached = _tokens(usage.get("prompt_tokens_details"), "cached_tokens")
    total = _tokens(usage, "total_tokens")
    if inputs is not None and outputs is not None:
        if total is None:
            total = inputs + outputs
        rates = _RATES.get(_SNAPSHOTS.get(model, model))
        if rates and (cached or 0) <= inputs and data.get("service_tier") in (None, "default", "auto"):
            ordinary = inputs - (cached or 0)
            cost = ordinary * rates[0] + (cached or 0) * rates[1] + outputs * rates[2]
            metrics["estimated_cost_usd"] = round(cost / 1_000_000, 12)
    metrics.update(input_tokens=inputs, output_tokens=outputs, total_tokens=total, cached_tokens=cached)
    return metrics
