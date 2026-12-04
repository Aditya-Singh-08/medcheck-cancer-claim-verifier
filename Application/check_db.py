import chromadb
import config

client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)
collections = client.list_collections()
print("Your Collection Names:")
for c in collections:
    print(f"- {c.name}")
