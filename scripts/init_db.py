"""Create constraints and indexes. Safe to run repeatedly.

    python scripts/init_db.py
    python scripts/init_db.py --reset   # also wipes all data (asks first)
"""
import argparse

from graphRAG.db import constraints
from graphRAG.db.neo4j_client import Neo4jClient


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reset", action="store_true", help="delete ALL nodes and relationships first")
    args = p.parse_args()

    with Neo4jClient() as db:
        print("Waiting for Neo4j...")
        db.wait_until_ready()
        if args.reset:
            if input("This deletes everything in the database. Type 'yes' to continue: ") != "yes":
                raise SystemExit("aborted")
            db.run("MATCH (n) DETACH DELETE n")
        constraints.apply(db)
        info = constraints.show(db)
        print(f"constraints: {info['constraints']}")
        print(f"indexes: {len(info['indexes'])} total")
        print("Database ready.")


if __name__ == "__main__":
    main()
