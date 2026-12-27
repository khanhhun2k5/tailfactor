import numpy as np
from numba import njit, prange

from tailfactor.kernels import block_weights, sort_values


@njit(cache=True)
def rank_scores(order, ordered, weights, total, scores):
    n, start, below = order.size, 0, 0
    while start < n:
        stop, group = start + 1, weights[order[start]]
        while stop < n and ordered[stop] == ordered[start]:
            group += weights[order[stop]]
            stop += 1
        value = abs((2 * below + group) / total - 1.0)
        for position in range(start, stop):
            scores[order[position]] = value
        below += group
        start = stop


@njit(cache=True)
def mean_coefficient(residual, weights, ks, out):
    """Average off-diagonal two-sided coefficient, from row totals instead of individual pairs."""
    p, n = residual.shape
    total = weights.sum()
    longest = ks.max()
    order, ordered = np.empty(n, np.int32), np.empty(n)
    keys, starts = np.empty(n, np.int32), np.empty(2 * n + 1, np.int32)
    scores, row_totals = np.empty(n), np.zeros(n)
    rows, counts = np.empty((p, 2, longest), np.int32), np.zeros((p, 2, longest), np.int64)
    own = np.empty((p, 2, longest))
    for j in range(p):
        sort_values(residual[j], order, ordered, keys, starts)
        rank_scores(order, ordered, weights, total, scores)
        for t in range(n):
            row_totals[t] += scores[t]
        for side in range(2):
            covered, position = 0, 0
            while covered < longest:
                row = order[position] if side == 0 else order[n - 1 - position]
                rows[j, side, position], counts[j, side, position] = row, weights[row]
                own[j, side, position] = scores[row]
                covered += weights[row]
                position += 1
    for m in range(ks.size):
        value = 0.0
        for j in range(p):
            for side in range(2):
                remaining, position = ks[m], 0
                while remaining > 0:
                    count = min(counts[j, side, position], remaining)
                    value += count * (row_totals[rows[j, side, position]] - own[j, side, position])
                    remaining -= count
                    position += 1
        out[m] = value / (2 * ks[m] * p * (p - 1))


@njit(cache=True)
def prepare(raw, weights):
    """Rows with positive weight, standardized, one asset per row, with their second moments."""
    assets, n = raw.shape
    kept = np.flatnonzero(weights > 0)
    active = weights[kept]
    total = active.sum()
    data, weighted = np.empty((assets, kept.size)), np.empty(kept.size)
    for j in range(assets):
        mean = 0.0
        for t in range(kept.size):
            data[j, t] = raw[j, kept[t]]
            mean += active[t] * data[j, t]
        mean /= total
        variance = 0.0
        for t in range(kept.size):
            data[j, t] -= mean
            variance += active[t] * data[j, t] ** 2
        scale = np.sqrt(variance / total)
        for t in range(kept.size):
            data[j, t] /= scale
    moment = np.empty((assets, assets))
    for i in range(assets):
        for t in range(kept.size):
            weighted[t] = data[i, t] * active[t]
        for j in range(i, assets):
            moment[i, j] = moment[j, i] = np.dot(weighted, data[j]) / total
    return data, moment, active


@njit(cache=True)
def leading_vector(matrix):
    p = matrix.shape[0]
    vector, image = np.full(p, 1 / np.sqrt(p)), np.empty(p)
    for _ in range(5000):
        image[:] = 0.0
        for b in range(p):
            for a in range(p):
                image[a] += matrix[b, a] * vector[b]
        norm = np.sqrt((image * image).sum())
        change = 0.0
        for a in range(p):
            image[a] /= norm
            change = max(change, abs(image[a] - vector[a]))
        vector, image = image, vector
        if change < 1e-10:
            break
    return vector


@njit(cache=True)
def combine(data, members, coefficients):
    score = np.zeros(data.shape[1])
    for a in range(members.size):
        for t in range(score.size):
            score[t] += coefficients[a] * data[members[a], t]
    return score


@njit(cache=True)
def submatrix(moment, members):
    out = np.empty((members.size, members.size))
    for a in range(members.size):
        for b in range(members.size):
            out[a, b] = moment[members[a], members[b]]
    return out


@njit(cache=True)
def subtract(data, members, scale, slopes, score, out):
    for a in range(members.size):
        for t in range(score.size):
            out[a, t] = scale[a] * data[members[a], t] - slopes[a] * score[t]


@njit(cache=True)
def group_means(data, moment, weights, members, ks, out):
    """Rows of out: internal PCA, external PCA, internal LOO, external mean."""
    p, assets = members.size, data.shape[0]
    outside = np.ones(assets, np.bool_)
    outside[members] = False
    others = np.flatnonzero(outside)
    residual, unit, slopes = np.empty((p, data.shape[1])), np.ones(p), np.empty(p)

    inner = submatrix(moment, members)
    vector = leading_vector(inner)
    subtract(data, members, unit, vector, combine(data, members, vector), residual)
    mean_coefficient(residual, weights, ks, out[0])

    outer = submatrix(moment, others)
    for method, combination in ((1, leading_vector(outer)), (3, np.full(others.size, 1 / others.size))):
        variance = 0.0
        for a in range(others.size):
            for b in range(others.size):
                variance += combination[a] * outer[a, b] * combination[b]
        for a in range(p):
            covariance = 0.0
            for b in range(others.size):
                covariance += moment[members[a], others[b]] * combination[b]
            slopes[a] = covariance / variance
        subtract(data, members, unit, slopes, combine(data, others, combination), residual)
        mean_coefficient(residual, weights, ks, out[method])

    rows = inner.sum(axis=1)
    everything, scale = rows.sum(), np.empty(p)
    for a in range(p):
        slopes[a] = (rows[a] - inner[a, a]) / (everything - 2 * rows[a] + inner[a, a])
        scale[a] = 1 + slopes[a]
    subtract(data, members, scale, slopes, combine(data, members, unit), residual)
    mean_coefficient(residual, weights, ks, out[2])


@njit(cache=True, parallel=True)
def many_groups(data, moment, weights, groups, ks):
    out = np.empty((groups.shape[0], 4, ks.size))
    for g in prange(groups.shape[0]):
        group_means(data, moment, weights, groups[g], ks, out[g])
    return out


@njit(cache=True, parallel=True)
def many_blocked_groups(raw, weights, blocked, groups, exponents):
    out = np.empty((groups.shape[0], 4, exponents.size))
    for g in prange(groups.shape[0]):
        local = weights.copy()
        for member in groups[g]:
            for t in range(local.size):
                if blocked[t, member]:
                    local[t] = 0
        data, moment, active = prepare(raw, local)
        ks = np.empty(exponents.size, np.int64)
        for m in range(exponents.size):
            ks[m] = int(np.floor(active.sum() ** exponents[m]))
        group_means(data, moment, active, groups[g], ks, out[g])
    return out


def panel_means(raw, groups, weights, exponents, blocked=None):
    raw = np.ascontiguousarray(raw.T)
    exponents = np.asarray(exponents, dtype=float)
    if blocked is None:
        data, moment, active = prepare(raw, weights)
        ks = np.floor(weights.sum() ** exponents).astype(np.int64)
        return np.stack([many_groups(data, moment, active, members, ks).mean(axis=0) for members in groups.values()])
    return np.stack([many_blocked_groups(raw, weights, blocked, members, exponents).mean(axis=0)
                     for members in groups.values()])


@njit(cache=True)
def loo_asymmetries(columns, weights, k, out):
    """Psi_ij - Psi_ji for i < j after leave-one-out removal, one asset per row of columns."""
    p = columns.shape[0]
    kept = np.flatnonzero(weights > 0)
    active = weights[kept]
    n, total = kept.size, active.sum()
    residual, scores = np.empty((p, n)), np.empty((n, p))
    order, ordered, values = np.empty(n, np.int32), np.empty(n), np.empty(n)
    keys, starts = np.empty(n, np.int32), np.empty(2 * n + 1, np.int32)
    tails = np.empty((p, 2, k), np.int32)
    for j in range(p):
        for t in range(n):
            residual[j, t] = columns[j, kept[t]]
    everything = np.zeros(n)
    for j in range(p):
        for t in range(n):
            everything[t] += residual[j, t]
    mean_all, square_all = 0.0, 0.0
    for t in range(n):
        mean_all += active[t] * everything[t]
    mean_all /= total
    for t in range(n):
        everything[t] -= mean_all
        square_all += active[t] * everything[t] ** 2
    for j in range(p):
        mean, square, cross = 0.0, 0.0, 0.0
        for t in range(n):
            mean += active[t] * residual[j, t]
        mean /= total
        for t in range(n):
            centered = residual[j, t] - mean
            residual[j, t] = centered
            square += active[t] * centered * centered
            cross += active[t] * centered * everything[t]
        slope = (cross - square) / (square_all - 2 * cross + square)
        for t in range(n):
            residual[j, t] -= slope * (everything[t] - residual[j, t])
    for j in range(p):
        sort_values(residual[j], order, ordered, keys, starts)
        rank_scores(order, ordered, active, total, values)
        for t in range(n):
            scores[t, j] = values[t]
        for side in range(2):
            filled, position = 0, 0
            while filled < k:
                row = order[position] if side == 0 else order[n - 1 - position]
                for _ in range(min(active[row], k - filled)):
                    tails[j, side, filled] = row
                    filled += 1
                position += 1
    psi = np.zeros((p, p))
    for i in range(p):
        for side in range(2):
            for m in range(k):
                row = tails[i, side, m]
                for j in range(p):
                    psi[i, j] += scores[row, j]
    position = 0
    for i in range(p):
        for j in range(i + 1, p):
            out[position] = (psi[i, j] - psi[j, i]) / (2 * k)
            position += 1


@njit(cache=True)
def bootstrap_loo_asymmetry(data, k, block, uniforms):
    n, p = data.shape
    columns = np.empty((p, n))
    for j in range(p):
        columns[j] = data[:, j]
    estimate = np.empty(p * (p - 1) // 2)
    loo_asymmetries(columns, np.ones(n, np.int64), k, estimate)
    draws, current = np.empty((uniforms.shape[0], estimate.size), np.float32), np.empty(estimate.size)
    for b in range(uniforms.shape[0]):
        loo_asymmetries(columns, block_weights(n, block, uniforms[b]), k, current)
        draws[b] = current
    return estimate, draws


@njit(cache=True)
def sift_down(values, rows, position):
    size = values.size
    while True:
        child = 2 * position + 1
        if child >= size:
            return
        if child + 1 < size and values[child + 1] > values[child]:
            child += 1
        if values[position] >= values[child]:
            return
        values[position], values[child] = values[child], values[position]
        rows[position], rows[child] = rows[child], rows[position]
        position = child


@njit(cache=True)
def extreme_rows(data, k):
    """Rows of the k smallest and k largest entries of every column, in one pass over the data."""
    n, p = data.shape
    limits, values = np.empty((p, 2), data.dtype), np.empty((p, 2, k), data.dtype)
    rows = np.empty((p, 2, k), np.int64)
    for t in range(n):
        for j in range(p):
            for side in range(2):
                value = data[t, j] if side == 0 else -data[t, j]
                if t < k:
                    values[j, side, t], rows[j, side, t] = value, t
                    if t == k - 1:
                        for position in range(k // 2, -1, -1):
                            sift_down(values[j, side], rows[j, side], position)
                        limits[j, side] = values[j, side, 0]
                elif value < limits[j, side]:
                    values[j, side, 0], rows[j, side, 0] = value, t
                    sift_down(values[j, side], rows[j, side], 0)
                    limits[j, side] = values[j, side, 0]
    return rows


@njit(cache=True)
def large_sample_psi(data, k, reference):
    """Coefficients from the k most extreme rows per tail, ranked against a sorted sample (one asset per row)."""
    p, size = data.shape[1], reference.shape[1]
    rows, psi = extreme_rows(data, k), np.empty((p, p))
    for i in range(p):
        psi[i] = 0.0
        for side in range(2):
            for position in range(k):
                row = rows[i, side, position]
                for j in range(p):
                    value, low, high = data[row, j], 0, size
                    while low < high:
                        middle = (low + high) // 2
                        if reference[j, middle] <= value:
                            low = middle + 1
                        else:
                            high = middle
                    psi[i, j] += abs(2 * low / size - 1)
        psi[i] /= 2 * k
        psi[i, i] = np.nan
    return psi
