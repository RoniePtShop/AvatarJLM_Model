import pickle
import torch

path = r".\data\real_captured_data\0000.pkl"
with open(path, "rb") as f:
    d = pickle.load(f)

H = d["hmd_position_global_full_gt_list"]  # (T, 396)
M = d["head_global_trans_list"]             # (T, 4, 4)

# 1) 축별 위치 범위
t = M[:, :3, 3]
for i, a in enumerate("xyz"):
    print(a, round(t[:, i].min().item(), 3), round(t[:, i].max().item(), 3), round(t[:, i].mean().item(), 3))

# 2) 396열 중 머리 위치와 일치하는 열
for i, a in enumerate("xyz"):
    for c in range(H.shape[1]):
        if torch.allclose(H[:, c], t[:, i], atol=1e-4):
            print(f"column {c} == head trans {a}")

# 3) 머리 회전 후보 일치 여부
R = M[:, :3, :3]
cands = {"col0": R[:, :, 0], "col1": R[:, :, 1], "row0": R[:, 0, :], "row1": R[:, 1, :]}
for name, v in cands.items():
    for k in range(3):
        for c in range(H.shape[1]):
            if torch.allclose(H[:, c], v[:, k], atol=1e-4):
                print(f"column {c} == {name}[{k}]")

# 4) 6열 단위 min/max
for g in range(H.shape[1] // 6):
    s = H[:, g * 6:(g + 1) * 6]
    print(g, round(s.min().item(), 3), round(s.max().item(), 3))