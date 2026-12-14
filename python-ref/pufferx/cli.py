import argparse
import numpy as np
from pathlib import Path

from .core import Server
from .storage import LocalObjectStorageAdapter


def _server(args):
    return Server(LocalObjectStorageAdapter(args.storage))


def cmd_train(args):
    server = _server(args)
    ns = server.get_namespace(name=args.ns, dimension=args.dim, nlist=args.nlist, seed=args.seed)
    rng = np.random.RandomState(args.seed)
    base = rng.normal(0, 1, size=(args.n, args.dim)).astype(np.float32)
    ns.train(base, n_iter=args.iters)
    print(f"trained namespace={args.ns} with n={args.n}, dim={args.dim}, nlist={args.nlist}")


def cmd_add_vectors(args):
    server = _server(args)
    ns = server.get_namespace(name=args.ns, dimension=args.dim, nlist=args.nlist, seed=args.seed)
    rng = np.random.RandomState(args.seed)
    vecs = rng.normal(0, 1, size=(args.n, args.dim)).astype(np.float32)
    ids = list(range(args.start_id, args.start_id + args.n))
    ns.add_vectors(ids, vecs, metadata=[{"id": i} for i in ids])
    if ns._trained:
        ns.flush_hot_index()
    print(f"added {args.n} vectors to {args.ns}")


def cmd_add_docs(args):
    server = _server(args)
    ns = server.get_namespace(name=args.ns, dimension=args.dim, nlist=args.nlist, seed=args.seed)
    docs = [f"document {i} quick brown fox {i%3}" for i in range(args.n)]
    ns.add_documents(list(range(args.start_id, args.start_id + args.n)), docs)
    print(f"added {args.n} docs to {args.ns}")


def cmd_search(args):
    server = _server(args)
    ns = server.get_namespace(name=args.ns, dimension=args.dim, nlist=args.nlist, seed=args.seed)
    rng = np.random.RandomState(args.seed)
    q = rng.normal(0, 1, size=(args.dim,)).astype(np.float32)
    hits = ns.search(q, k=args.k, nprobe=args.nprobe, text_query=args.text)
    for h in hits:
        print(h)


def main():
    p = argparse.ArgumentParser(prog="pufferx", description="PufferX demo CLI")
    p.add_argument("--storage", default=".pufferx", help="Persistent local object directory")
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train")
    pt.add_argument("--ns", required=True)
    pt.add_argument("--dim", type=int, required=True)
    pt.add_argument("--nlist", type=int, default=512)
    pt.add_argument("--n", type=int, default=5000)
    pt.add_argument("--iters", type=int, default=10)
    pt.add_argument("--seed", type=int, default=42)
    pt.set_defaults(func=cmd_train)

    pav = sub.add_parser("add-vectors")
    pav.add_argument("--ns", required=True)
    pav.add_argument("--dim", type=int, required=True)
    pav.add_argument("--nlist", type=int, default=512)
    pav.add_argument("--n", type=int, default=100)
    pav.add_argument("--start-id", type=int, default=0)
    pav.add_argument("--seed", type=int, default=42)
    pav.set_defaults(func=cmd_add_vectors)

    pad = sub.add_parser("add-docs")
    pad.add_argument("--ns", required=True)
    pad.add_argument("--dim", type=int, required=True)
    pad.add_argument("--nlist", type=int, default=512)
    pad.add_argument("--n", type=int, default=200)
    pad.add_argument("--start-id", type=int, default=0)
    pad.add_argument("--seed", type=int, default=42)
    pad.set_defaults(func=cmd_add_docs)

    ps = sub.add_parser("search")
    ps.add_argument("--ns", required=True)
    ps.add_argument("--dim", type=int, required=True)
    ps.add_argument("--nlist", type=int, default=512)
    ps.add_argument("--k", type=int, default=10)
    ps.add_argument("--nprobe", type=int, default=8)
    ps.add_argument("--text", type=str, default=None)
    ps.add_argument("--seed", type=int, default=42)
    ps.set_defaults(func=cmd_search)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

