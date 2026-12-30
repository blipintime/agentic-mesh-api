"""Publish a Kafka message from Python or the command line."""

import argparse
import sys


def produce_message(
    topic: str, message: str | bytes, *, bootstrap_server: str = "localhost:9092"
) -> tuple[int, int]:
    """Publish one message and return its partition and offset.

    Encode strings as UTF-8. Raise KafkaException on a Kafka error or
    TimeoutError if delivery is still unconfirmed after 10 seconds.
    """
    from confluent_kafka import KafkaException, Producer

    delivery_error = None
    location = None

    def on_delivery(error, record):
        nonlocal delivery_error, location
        delivery_error = error
        if error is None:
            location = record.partition(), record.offset()

    value = message.encode("utf-8") if isinstance(message, str) else message
    producer = Producer({"bootstrap.servers": bootstrap_server, "acks": "all"})
    producer.produce(topic, value=value, on_delivery=on_delivery)
    pending = producer.flush(timeout=10)

    if delivery_error is not None:
        raise KafkaException(delivery_error)
    if pending or location is None:
        raise TimeoutError("Kafka delivery was not confirmed within 10 seconds.")
    return location


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic", help="Kafka topic to publish to")
    parser.add_argument("message", help="Message text, such as a JSON string")
    parser.add_argument("--bootstrap-server", default="localhost:9092")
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
        partition, offset = produce_message(
            args.topic, args.message, bootstrap_server=args.bootstrap_server
        )
    except (KafkaException, TimeoutError, ValueError) as error:
        print(f"Publish failed: {error}", file=sys.stderr)
        return 1

    print(f"Published to {args.topic} partition {partition} at offset {offset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
