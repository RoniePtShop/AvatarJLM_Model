import pickle
import sys
import torch


def mat_from_6d(s: torch.Tensor) -> torch.Tensor:
    """(T, 6) -> (T, 3, 3), 열 기준 로컬 x/y/z 축의 월드 방향."""
    a = s[:, :3]
    b = s[:, 3:6]
    c = torch.cross(a, b, dim=1)
    return torch.stack([a, b, c], dim=-1)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python inspect_joint_axes.py <path_to_pkl>")
        sys.exit(1)

    with open(sys.argv[1], "rb") as f:
        d = pickle.load(f)

    H = d["hmd_position_global_full_gt_list"]  # (T, 396)

    for name, j in [("head", 15), ("lhand", 20), ("rhand", 21)]:
        R = mat_from_6d(H[:, 6 * j : 6 * j + 6])
        print(f"{name} (joint {j}) 로컬 x/y/z 축의 월드 방향 평균")
        for k, axis in enumerate("xyz"):
            mean_vec = R[:, :, k].mean(0).cpu().numpy().round(2)
            print(f"  {axis}: {mean_vec}")

    # 머리(15) 6D 회전은 90:96, 전역 위치 차분(pos[t]-pos[t-1])은 330 + 15*3 = 375:378
    R_head = mat_from_6d(H[:, 90:96])
    v_head = H[:, 375:378]
    for k, axis in enumerate("xyz"):
        dot_mean = (R_head[:, :, k] * v_head).sum(dim=1).mean().item()
        print(f"head {axis} 축과 이동변위(375:378)의 평균 내적: {dot_mean:.4f}")


if __name__ == "__main__":
    main()