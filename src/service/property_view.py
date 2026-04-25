from __future__ import annotations

from src.core.contracts import Event


def render_property_snapshot(event: Event) -> str:
    event.validate_required({"frame_id", "size_histogram", "avg_lifetime_ms", "p95_lifetime_ms", "birth_rate", "death_rate", "calibrated", "calibration_id", "bubbles"})
    bars = []
    for bucket in event.payload["size_histogram"]:
        left = int(bucket["left"])
        right = int(bucket["right"])
        count = int(bucket["count"])
        bars.append(f"[{left:>4},{right:>4}) {'#' * count} ({count})")

    return (
        f"frame={event.payload['frame_id']} "
        f"avg_lifetime_ms={event.payload['avg_lifetime_ms']:.2f} "
        f"p95_lifetime_ms={event.payload['p95_lifetime_ms']:.2f} "
        f"birth_rate={event.payload['birth_rate']} death_rate={event.payload['death_rate']} "
        f"calibrated={event.payload['calibrated']}\n"
        + "\n".join(bars)
    )
