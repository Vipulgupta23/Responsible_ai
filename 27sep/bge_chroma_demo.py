from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions

def main():
    print("🚀 Setting up BGE + ChromaDB...")
    
    # Create embedding function
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-base-en-v1.5"
    )
    
    # Initialize ChromaDB
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # Create or get collection
    collection = client.get_or_create_collection(
        name="my_documents",
        embedding_function=sentence_transformer_ef
    )
    
    # Sample documents
    documents = [
        "The Python programming language was created by Guido van Rossum",
        "Paris is the capital city of France and known for the Eiffel Tower",
        "Machine learning is a method of data analysis using algorithms",
        "The Amazon rainforest is the largest tropical rainforest in the world",
        "JavaScript is commonly used for web development and frontend programming",
        "The Great Wall of China is one of the Seven Wonders of the World"
    ]
    
    # Add documents to collection (only if empty)
    if collection.count() == 0:
        print("📝 Adding documents to ChromaDB...")
        collection.add(
            documents=documents,
            ids=[f"doc_{i}" for i in range(len(documents))]
        )
        print(f"✅ Added {len(documents)} documents!")
    else:
        print(f"📊 Collection already has {collection.count()} documents")
    
    # Test queries
    test_queries = [
        "programming languages",
        "famous landmarks in France",
        "data science techniques"
    ]
    
    print("\n🔍 Testing semantic search:")
    print("=" * 50)
    
    for query in test_queries:
        results = collection.query(
            query_texts=[query],
            n_results=2
        )
        
        print(f"\nQuery: '{query}'")
        print("Top matches:")
        for i, doc in enumerate(results['documents'][0]):
            print(f"  {i+1}. {doc}")
    
    print(f"\n🎉 Setup complete! Collection has {collection.count()} documents")
    print("💾 Data saved in: ./chroma_db/")

if __name__ == "__main__":
    main()