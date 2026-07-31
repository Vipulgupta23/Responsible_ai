import json
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import numpy as np
from tqdm import tqdm

class VectorRetriever:
    """Vector-based retrieval using ChromaDB and BGE embeddings"""
    
    def __init__(self, json_file: str, persist_directory: str = "./chroma_db", 
                 model_name: str = "BAAI/bge-base-en-v1.5"):
        """
        Initialize vector retriever with ChromaDB and BGE embeddings
        
        Args:
            json_file: Path to lung_cancer_fixed.json
            persist_directory: Directory to persist ChromaDB
            model_name: BGE model name (default: bge-base-en-v1.5)
        """
        self.json_file = json_file
        self.persist_directory = persist_directory
        self.model_name = model_name
        
        print(f"🔄 Loading BGE model: {model_name}")
        # Load BGE embedding model
        self.embedding_model = SentenceTransformer(model_name)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        print(f"✅ Model loaded (dimension: {self.embedding_dim})")
        
        # Initialize ChromaDB
        print(f"🔄 Initializing ChromaDB at {persist_directory}")
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(name="lung_cancer_sections")
            print(f"✅ Loaded existing collection with {self.collection.count()} documents")
        except:
            print("📝 Creating new collection...")
            self.collection = self.client.create_collection(
                name="lung_cancer_sections",
                metadata={"hnsw:space": "cosine"}  # Use cosine similarity
            )
            self._load_and_index_data()
    
    def _load_and_index_data(self):
        """Load data from JSON and index into ChromaDB"""
        print(f"📖 Loading data from {self.json_file}")
        
        with open(self.json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        sections = []
        
        # Extract sections from JSON structure
        if isinstance(data, dict):
            # Handle different JSON structures (case-insensitive)
            if 'Sections' in data:
                # Handle nested dictionary structure
                sections_dict = data['Sections']
                if isinstance(sections_dict, dict):
                    # Convert dict of sections to list
                    for section_name, section_data in sections_dict.items():
                        section_obj = {'title': section_name}
                        
                        # Extract text/content with multiple possible keys
                        if isinstance(section_data, dict):
                            if 'text' in section_data:
                                section_obj['content'] = section_data['text']
                            elif 'Text' in section_data:
                                section_obj['content'] = section_data['Text']
                            elif 'content' in section_data:
                                section_obj['content'] = section_data['content']
                            else:
                                # Try to get any text-like content
                                section_obj['content'] = str(section_data.get('entities', ''))
                        elif isinstance(section_data, str):
                            section_obj['content'] = section_data
                        else:
                            section_obj['content'] = str(section_data)
                        
                        # Use section name as ID
                        section_obj['section_id'] = section_name.lower().replace(' ', '_').replace('&', 'and')
                        sections.append(section_obj)
                else:
                    sections = sections_dict
            elif 'sections' in data:
                sections = data['sections']
            elif 'document' in data and 'sections' in data['document']:
                sections = data['document']['sections']
            else:
                # Try to find sections in nested structure
                for key, value in data.items():
                    if isinstance(value, (list, dict)) and 'section' in key.lower():
                        if isinstance(value, dict):
                            # Convert to list
                            for k, v in value.items():
                                sections.append({'title': k, 'content': v, 'section_id': k.lower().replace(' ', '_')})
                        else:
                            sections = value
                        break
        elif isinstance(data, list):
            sections = data
        
        if not sections:
            raise ValueError("Could not find sections in JSON file. Please check the JSON structure.")
        
        print(f"📊 Found {len(sections)} sections to index")
        
        # Prepare data for indexing
        documents = []
        metadatas = []
        ids = []
        
        for i, section in enumerate(tqdm(sections, desc="Processing sections")):
            # Create searchable text (title + content)
            title = section.get('title', section.get('section_title', f'Section {i}'))
            content = section.get('content', section.get('text', section.get('Text', '')))
            
            # Skip if no meaningful content
            if not content or len(str(content).strip()) < 10:
                print(f"⚠️  Skipping section '{title}' - insufficient content")
                continue
            
            # Ensure content is string
            if not isinstance(content, str):
                content = str(content)
            
            # Combine title and content for better retrieval
            searchable_text = f"{title}\n\n{content}"
            
            # Extract section_id
            section_id = section.get('section_id', 
                                    section.get('id', 
                                              title.lower().replace(' ', '_').replace('&', 'and')))
            
            documents.append(searchable_text)
            metadatas.append({
                'section_id': str(section_id),
                'title': title,
                'content': content,
                'index': i
            })
            ids.append(f"doc_{section_id}")
        
        if not documents:
            raise ValueError("No valid sections found to index!")
        
        # Generate embeddings in batches
        print("🔢 Generating embeddings...")
        batch_size = 32
        all_embeddings = []
        
        for i in tqdm(range(0, len(documents), batch_size), desc="Embedding batches"):
            batch = documents[i:i+batch_size]
            embeddings = self.embedding_model.encode(
                batch, 
                normalize_embeddings=True,  # Normalize for cosine similarity
                show_progress_bar=False
            )
            all_embeddings.extend(embeddings.tolist())
        
        # Add to ChromaDB
        print("💾 Indexing into ChromaDB...")
        self.collection.add(
            embeddings=all_embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"✅ Successfully indexed {len(documents)} sections")
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        Retrieve relevant sections using vector similarity
        
        Args:
            query: User query
            top_k: Number of top results to return
            
        Returns:
            List of retrieved sections with scores
        """
        # Generate query embedding
        query_embedding = self.embedding_model.encode(
            query, 
            normalize_embeddings=True
        ).tolist()
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=['documents', 'metadatas', 'distances']
        )
        
        # Format results
        retrieved_sections = []
        
        for i in range(len(results['ids'][0])):
            metadata = results['metadatas'][0][i]
            distance = results['distances'][0][i]
            
            # Convert distance to similarity score (cosine similarity)
            # ChromaDB returns distances, for cosine: similarity = 1 - distance
            similarity_score = 1.0 - distance
            
            retrieved_sections.append({
                'section_id': metadata['section_id'],
                'title': metadata['title'],
                'content': metadata['content'],
                'vector_score': similarity_score,
                'distance': distance,
                'rank': i + 1
            })
        
        return retrieved_sections
    
    def get_section_by_id(self, section_id: str) -> Dict:
        """Retrieve a specific section by ID"""
        results = self.collection.get(
            ids=[f"doc_{section_id}"],
            include=['documents', 'metadatas']
        )
        
        if results['ids']:
            metadata = results['metadatas'][0]
            return {
                'section_id': metadata['section_id'],
                'title': metadata['title'],
                'content': metadata['content']
            }
        return None
    
    def update_section(self, section_id: str, new_content: str):
        """Update a section's embedding"""
        # Generate new embedding
        embedding = self.embedding_model.encode(
            new_content,
            normalize_embeddings=True
        ).tolist()
        
        # Update in ChromaDB
        self.collection.update(
            ids=[f"doc_{section_id}"],
            embeddings=[embedding],
            documents=[new_content]
        )
    
    def delete_section(self, section_id: str):
        """Delete a section from the index"""
        self.collection.delete(ids=[f"doc_{section_id}"])
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the vector collection"""
        count = self.collection.count()
        return {
            'total_sections': count,
            'embedding_dimension': self.embedding_dim,
            'model': self.model_name,
            'similarity_metric': 'cosine'
        }
    
    def search_with_filters(self, query: str, title_contains: str = None, 
                           top_k: int = 10) -> List[Dict]:
        """
        Search with metadata filters
        
        Args:
            query: User query
            title_contains: Filter sections by title substring
            top_k: Number of results
        """
        query_embedding = self.embedding_model.encode(
            query,
            normalize_embeddings=True
        ).tolist()
        
        # Build filter
        where_filter = {}
        if title_contains:
            where_filter = {"title": {"$contains": title_contains}}
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter if where_filter else None,
            include=['documents', 'metadatas', 'distances']
        )
        
        retrieved_sections = []
        for i in range(len(results['ids'][0])):
            metadata = results['metadatas'][0][i]
            distance = results['distances'][0][i]
            similarity_score = 1.0 - distance
            
            retrieved_sections.append({
                'section_id': metadata['section_id'],
                'title': metadata['title'],
                'content': metadata['content'],
                'vector_score': similarity_score,
                'distance': distance,
                'rank': i + 1
            })
        
        return retrieved_sections


# ============= TESTING & UTILITIES =============
def test_vector_retriever():
    """Test the vector retriever independently"""
    print("\n" + "="*70)
    print("TESTING VECTOR RETRIEVER".center(70))
    print("="*70 + "\n")
    
    # Initialize
    retriever = VectorRetriever(
        json_file="lung_cancer_fixed.json",
        persist_directory="./chroma_db"
    )
    
    # Get stats
    stats = retriever.get_collection_stats()
    print("\n📊 Collection Statistics:")
    print("="*70)
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print("="*70 + "\n")
    
    # Test queries
    test_queries = [
        "What are the symptoms of lung cancer?",
        "What machine learning models were used?",
        "Tell me about the diagnostic techniques",
        "What is the accuracy of the model?",
        "What causes lung cancer?"
    ]
    
    for query in test_queries:
        print(f"\n{'='*70}")
        print(f"🔍 Query: {query}")
        print(f"{'='*70}")
        
        results = retriever.retrieve(query, top_k=5)
        
        print(f"\n📊 Top 5 Results:")
        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result['title']}")
            print(f"   Score: {result['vector_score']:.4f} (Distance: {result['distance']:.4f})")
            print(f"   Section ID: {result['section_id']}")
            print(f"   Content preview: {result['content'][:150]}...")
        
        print("\n" + "="*70)


if __name__ == "__main__":
    """Run standalone tests"""
    test_vector_retriever()