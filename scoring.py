"""Pure-Python inference for the exported LightGBM model: no numpy/lightgbm on the server."""
import math

from bisect import bisect_left


def goes_left(node, v):
    if node["decision_type"] == "==":  # categorical split: threshold is "1||4||7"
        return v is not None and str(int(v)) in node["threshold"].split("||")
    if v is None:
        if node["missing_type"] == "NaN":
            return node["default_left"]
        v = 0.0
    return v <= node["threshold"]


def raw_score(trees, x):
    total = 0.0
    for node in trees:
        while "leaf_value" not in node:
            node = node["left_child" if goes_left(node, x[node["split_feature"]]) else "right_child"]
        total += node["leaf_value"]
    return total


def _cover(node):
    return node["leaf_count"] if "leaf_value" in node else node["internal_count"]


def _extend(path, zero, one, feature):
    path = [list(p) for p in path]
    n = len(path)
    path.append([feature, zero, one, 1.0 if n == 0 else 0.0])
    for i in range(n - 1, -1, -1):
        path[i + 1][3] += one * path[i][3] * (i + 1) / (n + 1)
        path[i][3] = zero * path[i][3] * (n - i) / (n + 1)
    return path


def _unwind(path, i):
    path = [list(p) for p in path]
    n = len(path) - 1
    _, zero, one, _ = path[i]
    carry = path[n][3]
    for j in range(n - 1, -1, -1):
        if one:
            old = path[j][3]
            path[j][3] = carry * (n + 1) / ((j + 1) * one)
            carry = old - path[j][3] * zero * (n - j) / (n + 1)
        else:
            path[j][3] = path[j][3] * (n + 1) / (zero * (n - j))
    for j in range(i, n):
        path[j][:3] = path[j + 1][:3]
    return path[:n]


def _walk(node, x, phi, path, zero, one, feature):
    path = _extend(path, zero, one, feature)
    if "leaf_value" in node:
        for i in range(1, len(path)):
            weight = sum(p[3] for p in _unwind(path, i))
            phi[path[i][0]] += weight * (path[i][2] - path[i][1]) * node["leaf_value"]
        return
    f = node["split_feature"]
    hot, cold = node["left_child"], node["right_child"]
    if not goes_left(node, x[f]):
        hot, cold = cold, hot
    in_zero, in_one = 1.0, 1.0
    for i in range(1, len(path)):
        if path[i][0] == f:  # feature already on the path: undo, then re-apply combined
            in_zero, in_one = path[i][1], path[i][2]
            path = _unwind(path, i)
            break
    _walk(hot, x, phi, path, in_zero * _cover(hot) / _cover(node), in_one, f)
    _walk(cold, x, phi, path, in_zero * _cover(cold) / _cover(node), 0.0, f)


def _expected(node):
    if "leaf_value" in node:
        return node["leaf_value"]
    left, right = node["left_child"], node["right_child"]
    return (_cover(left) * _expected(left) + _cover(right) * _expected(right)) / _cover(node)


def shap_values(trees, x):
    """Path-dependent TreeSHAP (Lundberg et al. 2018). Returns (per-feature values, base value)."""
    phi = [0.0] * len(x)
    for tree in trees:
        _walk(tree, x, phi, [], 1.0, 1.0, -1)
    return phi, sum(_expected(t) for t in trees)


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def encode(model, record):
    """Raw application dict -> feature vector in training order."""
    record = dict(record)
    if "loan_to_income" in model["features"]:
        record["loan_to_income"] = record["loan_amnt"] / max(record["annual_inc"], 1.0)
    x = []
    for name in model["features"]:
        v = record.get(name)
        if name in model["categories"] and v is not None:
            v = model["categories"][name].index(v)
        x.append(v)
    return x


def shares(values, edges, n_bins):
    """Share of values per bin; the extra last bin holds missing values."""
    counts = [0] * (n_bins + 1)
    for v in values:
        counts[n_bins if v is None or v != v else bisect_left(edges, v)] += 1
    return [c / max(len(values), 1) for c in counts]


def psi(expected, actual, floor=1e-4):
    """Population Stability Index between two share vectors."""
    total = 0.0
    for e, a in zip(expected, actual):
        e, a = max(e, floor), max(a, floor)
        total += (a - e) * math.log(a / e)
    return total
