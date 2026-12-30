"""Consume messages from a Kafka topic from Python or the command line."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from threading import Event
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from confluent_kafka import Message


def consume_messages(
    topic: str,
    on_message: Callable[[Message], None],
    *,
    group_id: str,
    bootstrap_server: str = "localhost:9092",
    from_beginning: bool = False,
    stop_event: Event | None = None,
) -> None:
    """Poll Kafka and call on_message synchronously with each raw Kafka record.

    Blocks until stop_event is set, interrupted, or an error occurs. Offsets
    are stored for commit only after the callback returns successfully.
    Kafka and callback errors propagate to the caller after the consumer closes.
    """
    from confluent_kafka import Consumer, KafkaException

    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap_server,
            "group.id": group_id,
            "auto.offset.reset": "earliest" if from_beginning else "latest",
            "enable.auto.offset.store": False,
        }
    )
    try:
        consumer.subscribe([topic])
        while stop_event is None or not stop_event.is_set():
            record = consumer.poll(timeout=1)
            if record is None:
                continue
            error = record.error()
            if error is not None:
                raise KafkaException(error)

            on_message(record)
            consumer.store_offsets(message=record)
    finally:
        consumer.close()


def _print_message(record: Message) -> None:
    value = record.value()
    text = "<null>" if value is None else value.decode("utf-8", errors="replace")
    print(text, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic", help="Kafka topic to consume from")
    parser.add_argument("--group-id", required=True, help="Consumer group that tracks offsets")
    parser.add_argument("--bootstrap-server", default="localhost:9092")
    parser.add_argument(
        "--from-beginning",
        action="store_true",
        help="Start at the earliest available offset when the group has no committed offset",
    )
    args = parser.parse_args()

    try:
        from confluent_kafka import KafkaException
    except ModuleNotFoundError as error:
        if error.name != "confluent_kafka":
            raise
        print(
            "Install the Kafka client with python -m pip install confluent-kafka.",
            file=sys.stderr,
        )
        return 1

    try:
        consume_messages(
            args.topic,
            _print_message,
            group_id=args.group_id,
            bootstrap_server=args.bootstrap_server,
            from_beginning=args.from_beginning,
        )
    except KeyboardInterrupt:
        return 0
    except (KafkaException, ValueError) as error:
        print(f"Consume failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
