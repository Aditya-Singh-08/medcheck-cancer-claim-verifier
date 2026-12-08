# retriever.py
import chromadb
import config

class FactRetriever:
    def __init__(self):
        # Connect to your local ChromaDB folder
        self.client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)

        # Get the collection (uses default embeddings from when it was created)
        self.collection = self.client.get_collection(
            name=config.COLLECTION_NAME
        )

        print(f"Connected to database: {self.collection.count()} documents loaded")

    def retrieve_evidence(self, claim, top_k=config.TOP_K_EVIDENCE):
        """
        Retrieve relevant evidence from the database.
        Returns filtered evidence and similarity scores.
        """
        results = self.collection.query(
            query_texts=[claim],
            n_results=top_k
        )

        evidence_list = results['documents'][0]
        distances = results['distances'][0]

        # Convert Chroma's L2 distance to a readable, monotonic match score.
        # Keep the nearest results even when they are below the verdict cutoff:
        # hiding them made a valid search look like an empty database.
        filtered_evidence = []
        filtered_scores = []

        for doc, dist in zip(evidence_list, distances):
            # Convert L2 distance to similarity score (0-1 range)
            similarity = 1 / (1 + dist)

            filtered_evidence.append(doc)
            filtered_scores.append(similarity)

        return filtered_evidence, filtered_scores
