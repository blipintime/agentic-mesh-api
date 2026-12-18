"""Seed and query a small document graph on a running Neo4j instance.

Install the driver with: python -m pip install 'neo4j>=5.8,<7'
Set NEO4J_PASSWORD, then run: python rag_graph_neo4j.py
Optionally set NEO4J_URI, NEO4J_USERNAME, and NEO4J_DATABASE.
"""

import os

DOCUMENTS = [
    {
        "id": "onboarding",
        "title": "Onboarding checklist",
        "text": "Set up your account, then follow the deployment guide.",
    },
    {
        "id": "deployment",
        "title": "Deployment guide",
        "text": "Deploy to staging first and follow the rollback runbook if needed.",
    },
    {
        "id": "rollback",
        "title": "Rollback runbook",
        "text": "Restore the previous release and verify the health checks.",
    },
]

REFERENCES = [
    {"source": "onboarding", "target": "deployment"},
    {"source": "deployment", "target": "rollback"},
]

UPSERT_DOCUMENTS = """
UNWIND $documents AS document
MERGE (node:DemoDocument {id: document.id})
SET node.title = document.title, node.text = document.text
"""

UPSERT_REFERENCES = """
UNWIND $references AS reference
MATCH (source:DemoDocument {id: reference.source})
MATCH (target:DemoDocument {id: reference.target})
MERGE (source)-[:REFERENCES]->(target)
"""

FIND_REFERENCES = """
MATCH path = (:DemoDocument {id: $start_id})-[:REFERENCES*1..2]->(target:DemoDocument)
RETURN [document IN nodes(path) | document.title] AS titles,
       target.text AS text, length(path) AS hops
ORDER BY hops, titles
"""


def seed_documents(transaction):
    transaction.run(UPSERT_DOCUMENTS, documents=DOCUMENTS).consume()
    transaction.run(UPSERT_REFERENCES, references=REFERENCES).consume()


def main():
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise SystemExit("Set NEO4J_PASSWORD to your Neo4j password.")

    try:
        from neo4j import GraphDatabase
    except ModuleNotFoundError as error:
        if error.name != "neo4j":
            raise
        raise SystemExit("Install the Neo4j driver with: python -m pip install 'neo4j>=5.8,<7'") from error

    uri = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
    username = os.getenv("NEO4J_USERNAME", "neo4j")
    database = os.getenv("NEO4J_DATABASE", "neo4j")

    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        with driver.session(database=database) as session:
            session.execute_write(seed_documents)

        records, _, _ = driver.execute_query(
            FIND_REFERENCES, start_id="onboarding", database_=database, routing_="r"
        )
        for record in records:
            print(" -> ".join(record["titles"]))
            print(f"  {record['text']}")


if __name__ == "__main__":
    main()
