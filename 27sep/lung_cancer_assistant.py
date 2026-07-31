from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
import json

def setup_lung_cancer_knowledge_base():
    """Set up ChromaDB with lung cancer medical information"""
    
    print("🏥 Setting up Lung Cancer Medical Knowledge Base...")
    
    # Create embedding function with BGE
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-base-en-v1.5"
    )
    
    # Initialize ChromaDB
    client = chromadb.PersistentClient(path="./lung_cancer_db")
    
    # Create collection
    collection = client.get_or_create_collection(
        name="lung_cancer_knowledge",
        embedding_function=sentence_transformer_ef,
        metadata={"description": "Lung cancer medical information and research"}
    )
    
    return collection

def add_lung_cancer_data(collection):
    """Add comprehensive lung cancer information to the database"""
    
    # Lung cancer medical information
    lung_cancer_documents = [
        # Types of Lung Cancer
        "Non-small cell lung cancer (NSCLC) accounts for 85% of lung cancers and includes adenocarcinoma, squamous cell carcinoma, and large cell carcinoma",
        "Small cell lung cancer (SCLC) is a fast-growing cancer that spreads quickly and accounts for 10-15% of lung cases",
        "Adenocarcinoma is the most common type of lung cancer in non-smokers and often develops in the outer parts of the lungs",
        "Squamous cell carcinoma usually develops in the central part of the lungs near the main airways",
        
        # Symptoms
        "Common lung cancer symptoms include persistent cough, coughing up blood, chest pain, hoarseness, and shortness of breath",
        "Advanced lung cancer symptoms may include weight loss, loss of appetite, fatigue, and recurrent respiratory infections",
        "Early stage lung cancer often has no symptoms, which is why screening is important for high-risk individuals",
        
        # Risk Factors
        "Cigarette smoking is the leading risk factor for lung cancer, responsible for 80-90% of cases",
        "Secondhand smoke exposure increases lung cancer risk by 20-30% compared to non-exposed individuals",
        "Radon gas exposure is the second leading cause of lung cancer and can accumulate in homes",
        "Asbestos exposure significantly increases lung cancer risk, especially in smokers",
        "Family history of lung cancer can increase risk, suggesting genetic factors may play a role",
        
        # Diagnosis Methods
        "Low-dose CT scan is the recommended screening method for high-risk individuals aged 50-80 with smoking history",
        "Biopsy procedures include bronchoscopy, needle biopsy, and surgical biopsy for definitive diagnosis",
        "PET scans help determine the stage of lung cancer by showing metabolic activity of tumors",
        "Molecular testing identifies specific genetic mutations like EGFR, ALK, and ROS1 for targeted therapy",
        
        # Treatment Options
        "Surgery options for early-stage lung cancer include lobectomy, pneumonectomy, and wedge resection",
        "Radiation therapy uses high-energy beams to kill cancer cells and can be used alone or with other treatments",
        "Chemotherapy uses drugs to kill cancer cells and is often used for advanced or metastatic lung cancer",
        "Immunotherapy drugs like checkpoint inhibitors help the immune system recognize and attack cancer cells",
        "Targeted therapy drugs attack specific cancer cell mutations without harming normal cells",
        
        # Prevention and Screening
        "Smoking cessation is the most effective way to prevent lung cancer, with risk decreasing over time after quitting",
        "Radon testing in homes can identify dangerous levels of this radioactive gas that causes lung cancer",
        "Annual lung cancer screening with low-dose CT is recommended for heavy smokers aged 50-80",
        "Healthy diet rich in fruits and vegetables may help reduce lung cancer risk",
        
        # Statistics and Facts
        "Lung cancer is the leading cause of cancer deaths worldwide, accounting for about 25% of all cancer deaths",
        "The 5-year survival rate for lung cancer is about 25%, but early detection increases survival to 60%",
        "About 10-15% of lung cancer cases occur in people who have never smoked",
        "Advances in targeted therapy and immunotherapy have improved outcomes for many lung cancer patients"
    ]
    
    # Add metadata for better filtering
    metadatas = []
    categories = [
        "types", "types", "types", "types",
        "symptoms", "symptoms", "symptoms", 
        "risk_factors", "risk_factors", "risk_factors", "risk_factors", "risk_factors",
        "diagnosis", "diagnosis", "diagnosis", "diagnosis",
        "treatment", "treatment", "treatment", "treatment", "treatment",
        "prevention", "prevention", "prevention", "prevention",
        "statistics", "statistics", "statistics", "statistics"
    ]
    
    for i, category in enumerate(categories):
        metadatas.append({"category": category, "document_id": i})
    
    # Add to collection only if empty
    if collection.count() == 0:
        print("📚 Adding lung cancer medical information...")
        collection.add(
            documents=lung_cancer_documents,
            metadatas=metadatas,
            ids=[f"lung_cancer_{i}" for i in range(len(lung_cancer_documents))]
        )
        print(f"✅ Added {len(lung_cancer_documents)} medical documents!")
    else:
        print(f"📊 Knowledge base already contains {collection.count()} documents")
    
    return lung_cancer_documents

def medical_semantic_search(collection, query, category_filter=None, n_results=5):
    """Perform semantic search on lung cancer knowledge base"""
    
    if category_filter:
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            where={"category": category_filter}
        )
    else:
        results = collection.query(
            query_texts=[query],
            n_results=n_results
        )
    
    return results

def display_results(query, results):
    """Display search results in a user-friendly format"""
    
    print(f"\n🔍 Medical Search Results for: '{query}'")
    print("=" * 60)
    
    if not results['documents'] or len(results['documents'][0]) == 0:
        print("❌ No relevant information found. Try a different query.")
        return
    
    for i, (doc, distance, doc_id) in enumerate(zip(results['documents'][0], 
                                                   results['distances'][0], 
                                                   results['ids'][0])):
        similarity_score = (1 - distance) * 100
        print(f"\n{i+1}. 📄 {doc}")
        print(f"   📊 Relevance: {similarity_score:.1f}% | ID: {doc_id}")

def interactive_medical_assistant():
    """Interactive lung cancer information assistant"""
    
    # Setup knowledge base
    collection = setup_lung_cancer_knowledge_base()
    documents = add_lung_cancer_data(collection)
    
    print("\n" + "="*70)
    print("🏥 LUNG CANCER MEDICAL INFORMATION ASSISTANT")
    print("="*70)
    print("\nCategories available: symptoms, types, risk_factors, diagnosis, treatment, prevention")
    print("Commands: 'category:filter', 'quit', 'stats'")
    print("-" * 70)
    
    # Common medical queries for examples
    example_queries = [
        "What are the early symptoms of lung cancer?",
        "What treatments are available for NSCLC?",
        "How can I reduce my risk of lung cancer?",
        "What is the survival rate for lung cancer?",
        "How is lung cancer diagnosed?"
    ]
    
    print("\n💡 Example queries you can try:")
    for i, example in enumerate(example_queries, 1):
        print(f"   {i}. {example}")
    
    while True:
        print("\n" + "-" * 70)
        user_input = input("\n🔍 Enter your medical question (or 'quit' to exit): ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
            
        if user_input.lower() == 'stats':
            print(f"\n📊 Knowledge Base Statistics:")
            print(f"   • Total documents: {collection.count()}")
            # Count by category
            categories = {}
            for i in range(collection.count()):
                doc = collection.get(ids=[f"lung_cancer_{i}"])
                if doc['metadatas']:
                    category = doc['metadatas'][0]['category']
                    categories[category] = categories.get(category, 0) + 1
            
            for category, count in categories.items():
                print(f"   • {category}: {count} documents")
            continue
        
        # Check for category filter (e.g., "symptoms: cough")
        category_filter = None
        query = user_input
        
        if ':' in user_input:
            parts = user_input.split(':', 1)
            potential_category = parts[0].strip().lower()
            if potential_category in ['symptoms', 'types', 'risk_factors', 'diagnosis', 'treatment', 'prevention', 'statistics']:
                category_filter = potential_category
                query = parts[1].strip()
                print(f"   🔎 Filtering by category: {category_filter}")
        
        # Perform search
        results = medical_semantic_search(collection, query, category_filter)
        display_results(query, results)
        
        # Show related suggestions
        if results['documents'][0]:
            print(f"\n💡 Related questions you might ask:")
            related_questions = generate_related_questions(query, results)
            for q in related_questions:
                print(f"   • {q}")

def generate_related_questions(query, results):
    """Generate related medical questions based on search results"""
    
    related_questions = []
    
    if "symptom" in query.lower():
        related_questions = [
            "What are the risk factors for lung cancer?",
            "How is lung cancer diagnosed early?",
            "What treatments are available for symptomatic patients?"
        ]
    elif "treatment" in query.lower():
        related_questions = [
            "What are the side effects of this treatment?",
            "How effective is this treatment?",
            "What is the cost of this treatment?"
        ]
    elif "risk" in query.lower():
        related_questions = [
            "How can I reduce my lung cancer risk?",
            "What are the early symptoms to watch for?",
            "Who should get lung cancer screening?"
        ]
    else:
        related_questions = [
            "What are the common symptoms?",
            "What treatment options are available?",
            "What is the survival rate?"
        ]
    
    return related_questions[:3]

def batch_medical_queries(collection):
    """Test the system with common medical queries"""
    
    test_queries = [
        ("What are the symptoms of lung cancer?", None),
        ("Types of non-small cell lung cancer", "types"),
        ("How to prevent lung cancer", "prevention"),
        ("Latest treatments for advanced lung cancer", "treatment"),
        ("Risk factors for non-smokers", "risk_factors")
    ]
    
    print("\n" + "="*70)
    print("🧪 BATCH MEDICAL QUERY TESTING")
    print("="*70)
    
    for query, category in test_queries:
        results = medical_semantic_search(collection, query, category)
        display_results(query, results)
        print("\n" + "-"*70)

if __name__ == "__main__":
    try:
        # Run interactive assistant
        interactive_medical_assistant()
        
    except KeyboardInterrupt:
        print("\n\n👋 Thank you for using the Lung Cancer Medical Assistant!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("💡 Make sure you have installed: pip install sentence-transformers chromadb")