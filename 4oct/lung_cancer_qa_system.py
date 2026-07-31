# lung_cancer_qa_system.py
from neo4j import GraphDatabase
import requests
import json
from typing import List, Dict, Any

class LungCancerQASystem:
    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_password: str, 
                 ollama_url: str = "http://localhost:11434"):
        """
        Initialize the QA system with Neo4j and Ollama connections.
        
        Args:
            neo4j_uri: Neo4j database URI
            neo4j_user: Neo4j username
            neo4j_password: Neo4j password
            ollama_url: Ollama API endpoint
        """
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.ollama_url = ollama_url
        
    def close(self):
        """Close Neo4j connection."""
        self.driver.close()
    
    def retrieve_relevant_sections(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve relevant sections from Neo4j based on keyword matching.
        
        Args:
            query: User question
            limit: Maximum number of sections to retrieve
            
        Returns:
            List of relevant sections with their content
        """
        # Extract keywords from query (simple approach)
        keywords = self._extract_keywords(query)
        print(f"🔑 Extracted keywords: {keywords}")
        
        with self.driver.session() as session:
            # Query to find sections containing keywords
            cypher_query = """
            MATCH (s:Section)
            WHERE ANY(keyword IN $keywords WHERE toLower(s.text) CONTAINS toLower(keyword))
            RETURN s.name AS section_name, s.text AS section_text
            LIMIT $limit
            """
            
            print(f"\n📊 Executing Cypher Query:")
            print(f"   {cypher_query.strip()}")
            print(f"   Parameters: keywords={keywords}, limit={limit}")
            
            result = session.run(cypher_query, keywords=keywords, limit=limit)
            sections = [{"section_name": record["section_name"], 
                        "section_text": record["section_text"]} 
                       for record in result]
            
            print(f"✓ Found {len(sections)} matching sections")
            
            # If no sections found with keywords, get sections with relevant entities
            if not sections:
                print("⚠️  No direct matches, searching by entities...")
                sections = self._retrieve_by_entities(session, keywords, limit)
            
            return sections
    
    def _retrieve_by_entities(self, session, keywords: List[str], limit: int) -> List[Dict[str, Any]]:
        """
        Retrieve sections by matching entities when direct text search fails.
        """
        cypher_query = """
        MATCH (s:Section)-[:HAS_ENTITY]->(e:Entity)
        WHERE ANY(keyword IN $keywords WHERE toLower(e.name) CONTAINS toLower(keyword))
        RETURN DISTINCT s.name AS section_name, s.text AS section_text
        LIMIT $limit
        """
        
        print(f"\n📊 Executing Entity Search Cypher Query:")
        print(f"   {cypher_query.strip()}")
        print(f"   Parameters: keywords={keywords}, limit={limit}")
        
        result = session.run(cypher_query, keywords=keywords, limit=limit)
        sections = [{"section_name": record["section_name"], 
                "section_text": record["section_text"]} 
               for record in result]
        
        print(f"✓ Found {len(sections)} sections via entity matching")
        return sections
    
    def _extract_keywords(self, query: str) -> List[str]:
        """
        Extract meaningful keywords from the query.
        Simple implementation - can be enhanced with NLP.
        """
        # Remove common stop words
        stop_words = {'what', 'how', 'why', 'when', 'where', 'who', 'is', 'are', 
                     'the', 'a', 'an', 'in', 'on', 'at', 'for', 'to', 'of', 'and',
                     'can', 'you', 'tell', 'me', 'about', 'does', 'do'}
        
        words = query.lower().split()
        keywords = [word.strip('?.!,') for word in words if word not in stop_words]
        
        # Add multi-word phrases for better matching
        if 'machine learning' in query.lower():
            keywords.append('machine learning')
        if 'random forest' in query.lower():
            keywords.append('random forest')
        if 'neural network' in query.lower():
            keywords.append('neural network')
        
        return keywords
    
    def retrieve_document_metadata(self) -> Dict[str, Any]:
        """Retrieve document metadata from Neo4j."""
        with self.driver.session() as session:
            cypher_query = """
            MATCH (d:Document)
            RETURN d.file_path AS file_path,
                   d.page_count AS page_count,
                   d.file_size_human AS file_size
            LIMIT 1
            """
            
            print(f"\n📊 Fetching Document Metadata:")
            print(f"   {cypher_query.strip()}")
            
            result = session.run(cypher_query)
            record = result.single()
            if record:
                print("✓ Document metadata retrieved")
                return {
                    "file_path": record["file_path"],
                    "page_count": record["page_count"],
                    "file_size": record["file_size"]
                }
            print("⚠️  No document found")
            return {}
    
    def retrieve_all_sections(self) -> List[str]:
        """Get list of all available sections."""
        with self.driver.session() as session:
            cypher_query = "MATCH (s:Section) RETURN s.name AS section_name ORDER BY section_name"
            
            print(f"\n📊 Executing Cypher Query:")
            print(f"   {cypher_query}")
            
            result = session.run(cypher_query)
            sections = [record["section_name"] for record in result]
            print(f"✓ Retrieved {len(sections)} sections")
            return sections
    
    def retrieve_entities_by_type(self, entity_type: str) -> List[str]:
        """Retrieve entities of a specific type."""
        with self.driver.session() as session:
            cypher_query = """
            MATCH (e:Entity {type: $entity_type})
            RETURN DISTINCT e.name AS entity_name
            ORDER BY entity_name
            """
            
            print(f"\n📊 Executing Cypher Query:")
            print(f"   {cypher_query.strip()}")
            print(f"   Parameters: entity_type='{entity_type}'")
            
            result = session.run(cypher_query, entity_type=entity_type)
            entities = [record["entity_name"] for record in result]
            print(f"✓ Found {len(entities)} entities of type '{entity_type}'")
            return entities
    
    def generate_answer(self, query: str, context: str) -> str:
        """
        Generate answer using Ollama's Qwen3 model with streaming.
        
        Args:
            query: User question
            context: Retrieved context from Neo4j
            
        Returns:
            Generated answer
        """
        prompt = f"""Based on the following context from a lung cancer research paper, answer the question accurately and concisely.

Context:
{context}

Question: {query}

Answer:"""

        try:
            print("⏳ Generating response", end="", flush=True)
            
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": "qwen3:8b",  # Using your installed Qwen3 8B model
                    "prompt": prompt,
                    "stream": True,  # Enable streaming for progress
                    "options": {
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "num_predict": 500,  # Max tokens to generate
                        "num_ctx": 2048  # Context window
                    }
                },
                stream=True,
                timeout=120
            )
            
            if response.status_code == 200:
                full_response = ""
                for line in response.iter_lines():
                    if line:
                        print(".", end="", flush=True)  # Progress dots
                        json_response = json.loads(line)
                        if 'response' in json_response:
                            full_response += json_response['response']
                        if json_response.get('done', False):
                            break
                print()  # New line after dots
                return full_response if full_response else "No answer generated."
            else:
                return f"Error: Ollama API returned status code {response.status_code}"
                
        except requests.exceptions.ConnectionError:
            return "Error: Cannot connect to Ollama. Please ensure Ollama is running (ollama serve)"
        except requests.exceptions.Timeout:
            return "Error: Request to Ollama timed out. Try using a smaller model or increase timeout."
        except Exception as e:
            return f"Error generating answer: {str(e)}"
    
    def answer_question(self, query: str, num_sections: int = 3) -> Dict[str, Any]:
        """
        Main method to answer a question using RAG approach.
        
        Args:
            query: User question
            num_sections: Number of sections to retrieve for context
            
        Returns:
            Dictionary containing answer, context, and metadata
        """
        print(f"\n🔍 Processing query: {query}")
        
        # Retrieve relevant sections
        print("📚 Retrieving relevant context from Neo4j...")
        sections = self.retrieve_relevant_sections(query, limit=num_sections)
        
        if not sections:
            return {
                "answer": "I couldn't find relevant information in the database to answer this question.",
                "context_sections": [],
                "sources": []
            }
        
        # Prepare context (limit to avoid token overflow)
        context = "\n\n".join([
            f"Section: {section['section_name']}\n{section['section_text'][:800]}..."
            for section in sections
        ])
        
        # Generate answer
        print("🤖 Generating answer with Ollama/Qwen3...")
        answer = self.generate_answer(query, context)
        
        return {
            "answer": answer,
            "context_sections": [s["section_name"] for s in sections],
            "sources": sections,
            "num_sections_retrieved": len(sections)
        }

def main():
    """Example usage of the QA system."""
    
    # Initialize the system
    print("🚀 Initializing Lung Cancer QA System...")
    qa_system = LungCancerQASystem(
        neo4j_uri="neo4j://127.0.0.1:7687",
        neo4j_user="neo4j",
        neo4j_password="@Ygg88qoyl"
    )
    
    try:
        # Test connection
        print("✓ Connected to Neo4j")
        
        # Get document info
        doc_info = qa_system.retrieve_document_metadata()
        print(f"📄 Document: {doc_info.get('file_path', 'Unknown')}")
        print(f"📊 Pages: {doc_info.get('page_count', 'Unknown')}")
        
        # Interactive Q&A loop
        print("\n" + "="*60)
        print("Lung Cancer Research Paper Q&A System")
        print("="*60)
        print("Ask questions about the lung cancer detection paper.")
        print("Type 'sections' to see all available sections.")
        print("Type 'quit' or 'exit' to stop.")
        print("="*60 + "\n")
        
        while True:
            user_query = input("\n❓ Your question: ").strip()
            
            if not user_query:
                continue
                
            if user_query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if user_query.lower() == 'sections':
                sections = qa_system.retrieve_all_sections()
                print("\n📑 Available sections:")
                for i, section in enumerate(sections, 1):
                    print(f"  {i}. {section}")
                continue
            
            # Answer the question
            result = qa_system.answer_question(user_query)
            
            print("\n" + "="*60)
            print("💡 ANSWER:")
            print("="*60)
            print(result["answer"])
            print("\n" + "="*60)
            print(f"📚 Sources: {', '.join(result['context_sections'])}")
            print("="*60)
    
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
    
    finally:
        qa_system.close()
        print("\n✓ Disconnected from Neo4j")

if __name__ == "__main__":
    main()