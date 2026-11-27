# scripts/test_zero_residency_equiv.py
"""零驻留改造逐位等价性冒烟测试（CPU / stub 编码器）
====================================================================

验证：naive_raf 零驻留流式实现（现切现嵌现销 + 运行 top-k 合并）与
旧驻留实现（全量预嵌 CPU cat + 块外环打分）在完全相同的输入下产出
**逐位一致**的命中选择。

对拍基准 oracle 忠实复刻旧驻留实现（含 .float() 边界转换与 [[ref]]
包装——即本轮优化期间部署过的版本）。

stub embed：确定性、批内逐行独立（逐样本 elementwise 变换），抽象了
"编码器前向确定性 + 行独立"的对拍前提；两路径共享同一 stub 权重。

场景覆盖：
  A. 块边界与微批边界不对齐（跨微批攒块、微批跨块按行切分）
  B. 查询数 > q_group（多查询组）
  C. 距离平局（重复窗口内容 → 引用序号更小者胜，两实现一致）
  D. 库小于微批（单微批、末块不足 block_size 走收尾 flush）
  E. 块大小远大于微批（跨多微批 cat 攒块）
  F. 默认预算（块覆盖全库）+ CandidateWindows 契约
"""
import sys
import types
from pathlib import Path

import numpy as np
import torch

REFACTOR_ROOT = Path(__file__).resolve().parents[1] / "refactor"
sys.path.insert(0, str(REFACTOR_ROOT))

from rag_tsfm.retrieval.algorithm.naive_raf.algorithm import (
    NaiveRafAlgorithm, NaiveRafConfig,
)
from rag_tsfm.retrieval.windows import enumerate_library_windows
from rag_tsfm.retrieval.library import CandidateWindows

CR, HR = 8, 2          # 检索窗口几何
T, D = 8, 16           # stub 嵌入形状（与 CR 一致）


class StubPipeline:
    """确定性 stub 编码器：逐样本 elementwise 变换（批内行独立）。"""

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self._w1 = torch.randn(T, D, generator=g)
        self._w2 = torch.randn(T, D, generator=g)
        self.calls = 0

    @torch.no_grad()
    def embed(self, x):
        self.calls += 1
        e = torch.tanh(x.unsqueeze(-1) * self._w1.unsqueeze(0) + self._w2.unsqueeze(0))
        return e.to(torch.bfloat16), None


# ---------------------------------------------------------------------------
# oracle：旧驻留实现（本轮优化期间部署版）的忠实复刻
# ---------------------------------------------------------------------------
def oracle_resolve(stub, train_seqs, refs, query_windows, batch, budget):
    embeddings = []
    for i in range(0, len(refs), batch):
        chunk_refs = refs[i: i + batch]
        pw = [train_seqs[si][st: st + CR] for si, st in chunk_refs]
        ce, _ = stub.embed(torch.as_tensor(np.stack(pw), dtype=torch.float32))
        embeddings.append(ce.cpu())
    lib_emb = torch.cat(embeddings, dim=0)

    q_emb, _ = stub.embed(torch.as_tensor(np.stack(query_windows), dtype=torch.float32))
    q = q_emb.shape[0]
    n, t, d = lib_emb.shape
    slot_bytes = t * d * 4
    slots = max(2, budget // slot_bytes)
    q_group = min(q, 64)
    block_size = max(1, slots // (q_group + 1))

    best_dist = np.full(q, np.inf)
    best_idx = np.full(q, -1, dtype=np.int64)
    for start in range(0, n, block_size):
        chunk = lib_emb[start: start + block_size]
        nb = chunk.shape[0]
        for q0 in range(0, q, q_group):
            dist = torch.norm(
                q_emb[q0: q0 + q_group].unsqueeze(1) - chunk.unsqueeze(0),
                dim=3, p=2,
            ).sum(dim=2)
            d_np = dist.detach().float().cpu().numpy()
            rows = np.arange(d_np.shape[0])
            local = d_np.argmin(axis=1)
            local_val = d_np[rows, local]
            improve = local_val < best_dist[q0: q0 + d_np.shape[0]]
            r_idx = q0 + np.where(improve)[0]
            best_idx[r_idx] = start + local[improve]
            best_dist[r_idx] = local_val[improve]
    return [[refs[i]] for i in best_idx.tolist()], block_size, (n, t, d)


def make_alg(stub, budget, step_size=1):
    NaiveRafAlgorithm.SCORE_BUDGET_BYTES = budget
    rcfg = types.SimpleNamespace(top_k=1)
    return NaiveRafAlgorithm.build(rcfg, NaiveRafConfig(step_size=step_size), stub)


def run_case(name, train_seqs, queries, batch, budget, tie_probe=None):
    stub_o, stub_n = StubPipeline(), StubPipeline()   # 同种子 → 同权重
    refs = enumerate_library_windows(train_seqs, CR, HR, 1)
    alg = make_alg(stub_n, budget)
    lib = alg.build_library(train_seqs, CR, HR, batch)
    assert isinstance(lib, CandidateWindows) and not hasattr(lib, "embeddings"), \
        f"[{name}] 建库未切换到零驻留 CandidateWindows"

    hits_new = alg.resolve_hits(queries, lib)
    hits_old, block_size, shape = oracle_resolve(stub_o, train_seqs, refs, queries, batch, budget)

    assert hits_new == hits_old, f"[{name}] 命中不一致！"
    if tie_probe is not None:
        qi, expected_min_idx = tie_probe
        got = refs.index(hits_new[qi][0])
        assert got == expected_min_idx, \
            f"[{name}] 平局判定错误: got ref#{got}, expected #{expected_min_idx}"
    print(f"  [PASS] {name}: 命中逐位一致 (库 {len(refs)} 窗, 嵌入 {shape}, "
          f"块大小 {block_size}, 查询 {len(queries)})")
    return True


def make_data(n_series, length, seed):
    g = np.random.default_rng(seed)
    return [g.normal(size=length).astype(np.float64) for _ in range(n_series)]


def make_queries(train_seqs, n_q, seed):
    """随机起点取 CR 长查询——起始点必须按所选序列长度设界，保证切片
    恰为 CR（短切片会被算法的 Cr==C 校验正确拒绝，属测试自身的 bug）。"""
    g = np.random.default_rng(seed)
    queries = []
    for _ in range(n_q):
        seq = train_seqs[int(g.integers(0, len(train_seqs)))]
        s = int(g.integers(0, len(seq) - CR + 1))
        queries.append(seq[s: s + CR])
    return queries


def main():
    torch.manual_seed(0)
    print("== 零驻留改造等价性对拍 ==")

    # A: 块边界(5) 与微批边界(3) 不对齐 → 跨微批攒块 + 微批跨块切分
    data_a = make_data(20, 200, seed=1)
    run_case("A 块/微批边界不对齐", data_a, make_queries(data_a, 7, seed=11),
             batch=3, budget=5 * (7 + 1) * T * D * 4)

    # B: 查询 130 > q_group=64（多查询组；块大小随 q_group 变化）
    data_b = make_data(5, 100, seed=2)
    run_case("B 多查询组", data_b, make_queries(data_b, 130, seed=12),
             batch=7, budget=5 * (64 + 1) * T * D * 4)

    # C: 平局——两个序列在相同位置放同一段内容（枚举序号小的引用必须胜出）
    data_c = make_data(4, 200, seed=3)
    seg = np.arange(CR, dtype=np.float64) * 0.1
    data_c[0][100:100 + CR] = seg
    data_c[1][50:50 + CR] = seg
    refs_c = enumerate_library_windows(data_c, CR, HR, 1)
    dup = [i for i, (si, st) in enumerate(refs_c)
           if (si == 0 and st == 100) or (si == 1 and st == 50)]
    expected = min(dup)
    q_tie = seg.copy()
    run_case("C 平局取更小引用序号", data_c, [q_tie], batch=4,
             budget=5 * 2 * T * D * 4, tie_probe=(0, expected))

    # D: 库小于微批（单微批 + 末块收尾 flush），默认预算块覆盖全库
    data_d = make_data(2, 50, seed=4)
    run_case("D 库<微批+默认预算", data_d, make_queries(data_d, 5, seed=14),
             batch=256, budget=4 << 30)

    # E: 块大小远大于微批（跨多微批 cat 攒块）
    data_e = make_data(10, 300, seed=5)
    run_case("E 块>>微批", data_e, make_queries(data_e, 9, seed=15),
             batch=3, budget=200 * (9 + 1) * T * D * 4)

    print("== 全部场景通过：零驻留流式实现与旧驻留实现命中逐位一致 ==")


if __name__ == "__main__":
    main()
