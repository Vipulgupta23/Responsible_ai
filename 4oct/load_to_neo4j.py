# load_to_neo4j.py
from neo4j import GraphDatabase
import json
import sys

class Neo4jLoader:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def create_constraints(self, tx):
        
        try:
            tx.run("""
                CREATE CONSTRAINT section_name_unique IF NOT EXISTS 
                FOR (s:Section) REQUIRE s.name IS UNIQUE
            """)
            tx.run("""
                CREATE CONSTRAINT entity_name_unique IF NOT EXISTS 
                FOR (e:Entity) REQUIRE e.name IS UNIQUE
            """)
        except Exception as e:
            print(f"Warning: Could not create new constraints: {e}")

    def create_document(self, tx, data):
        # Create document node
        tx.run("""
            CREATE (d:Document {
                file_path: $file_path,
                file_size_bytes: $file_size_bytes,
                file_size_human: $file_size_human,
                page_count: $page_count,
                pdf_version: $pdf_version
            })
        """, data)

    def create_sections(self, tx, sections):
        for section_name, section_data in sections.items():
            # Create section node with text content
            tx.run("""
                MERGE (s:Section {
                    name: $section_name, 
                    text: $section_text
                })
                WITH s
                MATCH (d:Document)
                CREATE (d)-[:HAS_SECTION]->(s)
            """, section_name=section_name,
                section_text=section_data.get('text', ''))  # Get text if exists, empty string if not

            # Create entities if they exist
            if 'entities' in section_data and section_data['entities']:
                for entity_type, entities in section_data['entities'].items():
                    if isinstance(entities, list):
                        for entity in entities:
                            tx.run("""
                                MERGE (e:Entity {name: $entity, type: $entity_type})
                                WITH e
                                MATCH (s:Section {name: $section_name})
                                CREATE (s)-[:HAS_ENTITY]->(e)
                            """, entity=entity, entity_type=entity_type, section_name=section_name)

def load_all(session, data):
    with session:
        # Create constraints
        session.execute_write(lambda tx: Neo4jLoader.create_constraints(None, tx))
        
        # Create document
        doc_data = {k: v for k, v in data.items() if k != 'Sections'}
        session.execute_write(lambda tx: Neo4jLoader.create_document(None, tx, doc_data))
        
        # Create sections and entities
        session.execute_write(lambda tx: Neo4jLoader.create_sections(None, tx, data['Sections']))

def main(json_file):
    # Updated Neo4j connection details from your Neo4j Desktop
    uri = "neo4j://127.0.0.1:7687"  # Connection URI shown in your Desktop
    user = "neo4j"
    password = "@Ygg88qoyl"

    try:
        print("Connecting to Neo4j database...")
        print(f"URI: {uri}")
        print(f"Username: {user}")
        
        loader = Neo4jLoader(uri, user, password)
        
        # Test connection
        with loader.driver.session() as session:
            result = session.run("RETURN 1 as test")
            test_value = result.single()
            if test_value:
                print("✓ Successfully connected to Neo4j")
            else:
                print("✗ Connection test failed")
                sys.exit(1)

        # Load JSON data
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        with loader.driver.session() as session:
            load_all(session, data)
        print("✓ Data loaded successfully!")

    except Exception as e:
        print("\n❌ Connection Error:")
        print("-----------------")
        print("Please verify:")
        print("1. Neo4j database is running (shows green 'RUNNING' status)")
        print("2. Connection settings match Neo4j Desktop:")
        print(f"   - URI: {uri}")
        print(f"   - Username: {user}")
        print("3. Password is correct")
        print(f"\nError details: {str(e)}")
        sys.exit(1)
    finally:
        loader.close()

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python load_to_neo4j.py <json_file>")
        sys.exit(1)
    main(sys.argv[1])
