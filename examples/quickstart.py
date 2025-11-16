import numpy as np
from pufferx.core import Server


def main():
    server = Server()
    ns = server.get_namespace(name="quickstart", dimension=64, nlist=256, seed=42)

    base = np.random.RandomState(42).normal(0, 1, size=(2000, 64)).astype(np.float32)
    ns.train(base, n_iter=8)

    ids = list(range(100))
    ns.add_vectors(ids, base[:100], metadata=[{"tag": "hot"} for _ in ids])

    docs = [f"document {i} quick brown fox {i%3}" for i in range(100)]
    ns.add_documents(list(range(100)), docs)

    q = base[0]
    res = ns.search(q, k=5, nprobe=8, text_query="quick fox")
    print(res)


if __name__ == "__main__":
    main()

