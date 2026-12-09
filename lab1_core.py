# ---------------------------------------------------------------- полная модель
def count_naive(a: int, b: int, c: int) -> int:
    count = 0
    for y in range(b):
        res = 1 % b
        for i in range(y):
            res = (res * a) % b
        if res == c:
            count += 1
    return count


def count_fastpow(a: int, b: int, c: int) -> int:
    count = 0
    for y in range(b):
        if pow(a, y, b) == c:
            count += 1
    return count


def count_iter(a: int, b: int, c: int) -> int:
    count = 0
    res = 1 % b
    for i in range(b):
        if res == c % b:
            count += 1
        res = (res * a) % b
    return count


# быстрый вектор N(a,b,c) сразу для всех c (для массовых исследований)
_vec_cache = {}


def counts_vector(a: int, b: int):
    key = (a, b)
    v = _vec_cache.get(key)
    if v is None:
        v = [0] * b
        r = 1 % b
        for _ in range(b):
            v[r] += 1
            r = (r * a) % b
        _vec_cache[key] = v
    return v


def N(a: int, b: int, c: int) -> int:
    return counts_vector(a, b)[c]


# ---------------------------------------------------------------- возмущения
def perturbations(p):
    """Список возмущений U(p): (имя, p'), «один параметр на ±1»."""
    a, b, c = p
    res = []
    for d in (-1, 1):
        res.append((f"a{d:+d}", ((a + d) % b, b, c)))
    for d in (-1, 1):
        res.append((f"c{d:+d}", (a, b, (c + d) % b)))
    for d in (-1, 1):
        b2 = b + d
        if b2 >= 2:
            res.append((f"b{d:+d}", (a % b2, b2, c % b2)))
    return res


def sens(model, p, p2):
    """S(p, p2-p) по формулам раздела 7.1; None, если знаменатель = 0."""
    den = max(abs(q2 - q) / max(abs(q), 1) for q, q2 in zip(p, p2))
    if den == 0:
        return None
    n1, n2 = model(*p), model(*p2)
    num = abs(n2 - n1) / max(n1, 1)
    return num / den


def kappa_lab(model, p):
    """(kappa_lab, имя возмущения, на котором достигнут максимум)."""
    best, who = 0.0, "-"
    for name, p2 in perturbations(p):
        s = sens(model, p, p2)
        if s is None:
            continue
        if s > best:
            best, who = s, name
    return best, who


# ---------------------------------------------------------------- разреженная модель
K = 500


def Y(b: int, k: int = K):
    return sorted({(i * (b - 1)) // (k - 1) for i in range(k)})


def count_sp_naive(a: int, b: int, c: int, k: int = K) -> int:
    cnt = 0
    cm = c % b
    for y in Y(b, k):
        res = 1 % b
        for _ in range(y):
            res = (res * a) % b
        if res == cm:
            cnt += 1
    return cnt


def count_sp_fastpow(a: int, b: int, c: int, k: int = K) -> int:
    cm = c % b
    return sum(1 for y in Y(b, k) if pow(a, y, b) == cm)


def count_sp_iter(a: int, b: int, c: int, k: int = K) -> int:
    ys = Y(b, k)
    j, target = 0, ys[0]
    res = 1 % b
    cm = c % b
    cnt = 0
    for y in range(ys[-1] + 1):
        if y == target:
            if res == cm:
                cnt += 1
            j += 1
            if j < len(ys):
                target = ys[j]
        res = (res * a) % b
    return cnt


def N_sp(a, b, c):
    return count_sp_fastpow(a, b, c)
