"""匈牙利 1-to-1 点评估：距离门内最优匹配，再算点级/类别级指标。"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def match_and_score(gt_points, pred_points, max_dist_px):
    """gt: [(x, y, label)]，pred: [(x, y, cls[, score])]（多余元素忽略）。
    先按位置一对一最优分配（欧氏距离为代价，超门限对被剔除），匹配后再比类别。"""
    n_gt, n_pred = len(gt_points), len(pred_points)
    res = dict(n_gt=n_gt, n_pred=n_pred, n_match=0, n_fp=n_pred, n_fn=n_gt, cls_correct=0,
               point_f1=0.0, point_precision=0.0, point_recall=0.0, cls_f1=0.0,
               mean_match_dist_px=float("nan"))
    if n_gt == 0 or n_pred == 0:
        return res
    G = np.array([[p[0], p[1]] for p in gt_points], float)
    P = np.array([[p[0], p[1]] for p in pred_points], float)
    D = np.linalg.norm(G[:, None, :] - P[None, :, :], axis=-1)
    INF = max_dist_px * 1e6
    C = np.where(D <= max_dist_px, D, INF)
    gi, pi = linear_sum_assignment(C)
    ok = C[gi, pi] < INF
    gi, pi = gi[ok], pi[ok]
    dists = D[gi, pi]
    correct = sum(gt_points[g][2] == pred_points[p][2] for g, p in zip(gi, pi))
    res.update(n_match=len(gi), n_fp=n_pred - len(gi), n_fn=n_gt - len(gi), cls_correct=correct,
               mean_match_dist_px=float(dists.mean()) if len(dists) else float("nan"))
    prec, rec = len(gi) / max(n_pred, 1), len(gi) / max(n_gt, 1)
    res["point_precision"], res["point_recall"] = prec, rec
    res["point_f1"] = 2 * prec * rec / max(prec + rec, 1e-9)
    cprec, crec = correct / max(n_pred, 1), correct / max(n_gt, 1)
    res["cls_f1"] = 2 * cprec * crec / max(cprec + crec, 1e-9)
    return res


def aggregate(metrics_list):
    """跨 tile 微平均：n_gt/n_pred/n_match/cls_correct 求和后计算比率。"""
    tot = {k: 0 for k in ("n_gt", "n_pred", "n_match", "n_fp", "n_fn", "cls_correct")}
    dists = []
    for m in metrics_list:
        for k in tot:
            tot[k] += m[k]
        if not np.isnan(m["mean_match_dist_px"]):
            dists.append(m["mean_match_dist_px"] * m["n_match"])
    prec = tot["n_match"] / max(tot["n_pred"], 1)
    rec = tot["n_match"] / max(tot["n_gt"], 1)
    cprec = tot["cls_correct"] / max(tot["n_pred"], 1)
    crec = tot["cls_correct"] / max(tot["n_gt"], 1)
    return {**tot,
            "point_f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "point_precision": prec, "point_recall": rec,
            "cls_f1": 2 * cprec * crec / max(cprec + crec, 1e-9),
            "mean_match_dist_px": sum(dists) / max(tot["n_match"], 1)}
