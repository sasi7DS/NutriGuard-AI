"""Group labels that are the same product (different image or package size).

DSLD links them through labelRelationships. If one copy went to training and another to
testing, the test score would be inflated. Linked labels form groups (connected components);
each group is kept together, and only one label per group is used for modelling."""


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def product_groups(index):
    """index: DataFrame with dsld_id and related_ids (';'-separated).
    Returns a dict dsld_id -> group_id. Only labels present in the index are grouped."""
    present = set(index["dsld_id"])
    uf = _UnionFind()
    for pid, rel in zip(index["dsld_id"], index["related_ids"].fillna("")):
        uf.find(pid)
        for other in filter(None, rel.split(";")):
            if other in present:
                uf.union(pid, other)
    return {pid: f"G{uf.find(pid)}" for pid in index["dsld_id"]}
