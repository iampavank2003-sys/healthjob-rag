"""Step 2: retrieve the jobs most similar to a candidate profile."""
import sys
import chromadb

collection = chromadb.PersistentClient(path="chroma_db").get_collection("jobs")

def retrieve(profile: str, k: int = 3, city: str | None = None, category: str | None = None):
    """Closest postings to the profile, optionally limited to one city and/or job category."""
    filters = [{key: value} for key, value in (("city", city), ("category", category)) if value]
    where = {"$and": filters} if len(filters) > 1 else (filters[0] if filters else None)
    res = collection.query(query_texts=[profile], n_results=k, where=where)
    return [
        {"id": i, "title": m["title"], "city": m["city"], "text": d, "distance": dist}
        for i, m, d, dist in zip(res["ids"][0], res["metadatas"][0], res["documents"][0], res["distances"][0])
    ]

if __name__ == "__main__":
    profile = " ".join(sys.argv[1:]) or "nurse with 3 years ICU experience"
    for r in retrieve(profile):
        print(f'{r["title"]} ({r["city"]})  distance={r["distance"]:.3f}')
